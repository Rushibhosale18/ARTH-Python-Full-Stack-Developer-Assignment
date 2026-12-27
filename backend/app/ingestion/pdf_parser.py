"""Structure-aware PDF parser for the FinBase knowledge base.

Key guarantees (verified in Phase 0 DATA_AUDIT.md):
- Converts ZapfDingbats rupee glyph spans to '₹' strictly by FONT check (never by
  regex on letters), leaving real ASCII 'I' / 'n' untouched.
- Applies the same font-aware fix to table cells via table_parser.py.
- Strips the page-1 Table of Contents completely; builds section metadata ONLY
  from actual body headings (never from TOC entries).
- Strips leaked markdown markers ('**' and backticks).
- Flags malformed Indian-comma currency values (e.g. '₹1,00,0', '₹5,00,0')
  without ever silently repairing them.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from app.ingestion.table_parser import (
    ExtractedTable,
    extract_page_tables,
    format_table_row,
)
from app.schemas import BlockType, DocumentMeta, ParsedBlock

# Body heading regexes (never applied to TOC lines).
_TOP_SECTION_RE = re.compile(r"^Section\s+(\d+)\s*:\s*(.+)$")
_EXT_SECTION_RE = re.compile(r"^Section\s+([A-Z0-9]+-EXT-\d+)\s*:\s*(.+)$")
_EXPLICIT_SUBSECTION_RE = re.compile(r"^Section\s+(\d+\.\d+)\s*:\s*(.+)$")
_NUMBERED_SUBSECTION_RE = re.compile(r"^(\d+\.\d+)\s+([A-Z][^\n]+)$")
_FAQ_ITEM_RE = re.compile(r"^(Q\d{1,3})\s*:\s*(.+)$")

# Explicit patterns for FinBase generated rule/clause/audit/row-ID codes ONLY.
# Excludes real product/standard names such as AES-256, SHA-256, PCI-DSS,
# MMTC-PAMP, FIN-BASE, PL-MICRO, PL-CORE, PL-PRIME, PL-EXECUTIVE.
_REAL_CODE_PATTERNS: tuple[str, ...] = (
    r"WLT-CAT-\d+",
    r"WLTH-POL-\d+",
    r"WLTH-SEBI-\d+",
    r"PAY-REC-\d+",
    r"PAY-SOP-\d+",
    r"PAY-ERR-\d+",
    r"CC-BILL-\d+",
    r"CC-RULE-\d+",
    r"CC-SEC-\d+",
    r"SAV-AUD-\d+",
    r"SAV-CAT-\d+",
    r"SAV-RULE-\d+",
    r"SAV-OPS-\d+",
    r"PL-REG-\d+",
    r"PL-VAL-\d+",
    r"PL-\d{2}",
    r"MET-PL-\d+",
    r"KYC-SEC-DIR-\d+",
    r"SEC-LOG-\d+",
    r"SEC-POL-\d+",
    r"FB-PAY-MEC-\d+",
    r"FB-CCO-\d+",
    r"FB-SAV-OPS-\d+",
    r"FB-WLTH-\d+",
    r"FB-OPS-\d+",
    r"FB-SEC-STD-\d+",
    r"FB-STD-KYC-\d+",
    r"FB-STD-FDW-\d+",
    r"REG-\d+",
)
REAL_CODE_RE = re.compile(r"\b(?:" + "|".join(_REAL_CODE_PATTERNS) + r")\b")

# Malformed currency values like ₹1,00,0 or ₹5,00,0 (final comma group < 3 digits).
_MALFORMED_CURRENCY_RE = re.compile(r"₹\s*\d{1,3}(?:,\d{1,3})+")

# Repeated operational / standards section titles (identified generically).
_OPS_TITLE_RE = re.compile(
    r"\b(?:Standards|Operational Procedures|Telemetry|Processing Rules|Gateway Mechanics|Risk & Asset Management)\b",
    re.IGNORECASE,
)

# ZapfDingbats marker used by ReportLab for missing '₹' glyph.
_RUPEE_DINGBAT_FONT = "zapfdingbats"


def spans_to_text(spans: list[dict[str, Any]]) -> str:
    """Convert PyMuPDF line spans to text, restoring '₹' strictly by ZapfDingbats font.

    Never performs regex substitution on plain letters like 'I' or 'n'.
    """
    parts: list[str] = []
    for span in spans:
        font = str(span.get("font", "")).lower()
        txt = str(span.get("text", ""))
        if not txt:
            continue
        if _RUPEE_DINGBAT_FONT in font:
            # In these PDFs every ZapfDingbats glyph is the missing '₹' symbol
            # (decoded as 'I' by PyMuPDF, 'n' by pdfplumber). Restore per char.
            parts.append("₹" * len(txt))
        else:
            parts.append(txt)
    return "".join(parts)


def strip_leaked_markdown(text: str) -> str:
    """Remove literal '**' bold markers and backticks leaked into PDF text."""
    return text.replace("**", "").replace("`", "")


def find_malformed_currency(text: str) -> list[str]:
    """Detect malformed comma-grouped rupee numbers without altering them."""
    found: list[str] = []
    for m in _MALFORMED_CURRENCY_RE.finditer(text):
        raw = m.group(0)
        num_part = re.sub(r"^₹\s*", "", raw)
        groups = num_part.split(",")
        # Valid Indian/Western grouping ends with a 3-digit final group (e.g. 1,000 or 1,00,000).
        if (len(groups[-1]) != 3 or any(len(g) not in (2, 3) for g in groups[1:-1])) and raw not in found:
            found.append(raw)
    return found


def derive_category(title: str) -> str:
    """Derive a normalized product category from the document title."""
    t = title.lower()
    if "fixed deposit" in t or "wealth" in t:
        return "fixed_deposits"
    if "upi" in t or "payment" in t:
        return "payments_upi"
    if "credit card" in t:
        return "credit_cards"
    if "savings" in t:
        return "savings_account"
    if "loan" in t:
        return "personal_loans"
    if "kyc" in t or "security" in t:
        return "kyc_security"
    return "general"


def _extract_doc_meta(file_name: str, p1_lines: list[str]) -> DocumentMeta:
    """Read header metadata from lines on page 1 before 'Table of Contents'."""
    header_lines: list[str] = []
    for ln in p1_lines:
        if ln.strip().lower().startswith("table of contents"):
            break
        header_lines.append(ln.strip())

    # Title may wrap across 2 lines before 'Document Code:'
    title_parts: list[str] = []
    doc_code = eff_date = authority = classification = ""
    for ln in header_lines:
        if ln.startswith("Document Code:"):
            doc_code = ln.split(":", 1)[1].strip()
        elif ln.startswith("Effective Date:"):
            eff_date = ln.split(":", 1)[1].strip()
        elif ln.startswith("Issuing Authority:"):
            authority = ln.split(":", 1)[1].strip()
        elif ln.startswith("Classification:"):
            classification = ln.split(":", 1)[1].strip()
        elif not doc_code:
            title_parts.append(ln)

    title = " ".join(title_parts).strip() or file_name
    return DocumentMeta(
        file_name=file_name,
        title=title,
        category=derive_category(title),
        document_code=doc_code,
        effective_date=eff_date,
        issuing_authority=authority,
        classification=classification,
    )


def _point_inside_any_bbox(
    cx: float, cy: float, bboxes: list[tuple[float, float, float, float]]
) -> bool:
    return any(x0 - 1 <= cx <= x1 + 1 and y0 - 1 <= cy <= y1 + 1 for x0, y0, x1, y1 in bboxes)


def _extract_body_lines_with_y(
    page: fitz.Page, table_bboxes: list[tuple[float, float, float, float]]
) -> list[tuple[float, str]]:
    """Extract font-aware non-table text lines sorted with their vertical y0 position."""
    items: list[tuple[float, str]] = []
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            cx, cy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
            if _point_inside_any_bbox(cx, cy, table_bboxes):
                continue
            txt = strip_leaked_markdown(spans_to_text(line.get("spans", []))).strip()
            if txt:
                items.append((float(ly0), txt))
    return items


def _classify_section(sec_num: str, sec_title: str) -> BlockType:
    if "faq" in sec_title.lower():
        return "faq"
    if _OPS_TITLE_RE.search(sec_title):
        return "ops"
    return "policy"


def _join_wrapped_lines(lines: list[str]) -> str:
    """Join PDF hard-wrapped lines while preserving bullet boundaries and paragraph breaks."""
    if not lines:
        return ""
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        is_bullet = s.startswith(("•", "-", "*"))
        if not out or is_bullet or out[-1].endswith((":", ".", "!", "?", "]")) and len(out[-1]) < 95:
            out.append(s)
        else:
            # Hard-wrapped continuation line
            if is_bullet:
                out.append(s)
            else:
                out[-1] = out[-1] + " " + s
    return "\n".join(out)


def parse_pdf(pdf_path: Path) -> tuple[DocumentMeta, list[ParsedBlock]]:
    """Parse a single PDF into structured ParsedBlocks with font-aware rupee fixing.

    Returns (DocumentMeta, list[ParsedBlock]). Section numbers come strictly from
    body headings — never from the stripped page-1 Table of Contents.
    """
    doc = fitz.open(pdf_path)
    blocks: list[ParsedBlock] = []

    # Extract document header metadata from page 1.
    p1_raw_lines = [
        strip_leaked_markdown(spans_to_text(ln.get("spans", []))).strip()
        for b in doc[0].get_text("dict").get("blocks", [])
        if b.get("type", 0) == 0
        for ln in b.get("lines", [])
    ]
    doc_meta = _extract_doc_meta(pdf_path.name, [x for x in p1_raw_lines if x])

    in_toc = False
    past_header_and_toc = False
    current_sec_num = ""
    current_sec_title = ""
    current_parent_sec = ""
    current_block_type: BlockType = "policy"
    body_sections_seen: list[str] = []

    # Buffers for active prose / FAQ item
    active_lines: list[str] = []
    active_page_start = 1
    active_page_end = 1
    active_faq_id: str | None = None

    # Table state across pages
    prev_page_last_table: ExtractedTable | None = None
    active_table_section: tuple[str, str, str] | None = None  # (sec_num, sec_title, parent)

    def flush_text_block() -> None:
        nonlocal active_lines, active_faq_id
        joined = _join_wrapped_lines(active_lines)
        active_lines = []
        if not joined.strip() or not current_sec_num:
            active_faq_id = None
            return
        codes = sorted(set(REAL_CODE_RE.findall(joined)))
        malformed = find_malformed_currency(joined)
        btype: BlockType = "faq" if active_faq_id else current_block_type
        blocks.append(
            ParsedBlock(
                doc_meta=doc_meta,
                section_number=current_sec_num,
                section_title=current_sec_title,
                parent_section=current_parent_sec,
                block_type=btype,
                page_start=active_page_start,
                page_end=active_page_end,
                text=joined,
                clause_codes=codes,
                faq_id=active_faq_id,
                malformed_values=malformed,
            )
        )
        active_faq_id = None

    for p_idx, page in enumerate(doc):
        page_num = p_idx + 1
        # First detect table bboxes without deciding continuation yet.
        raw_finder = page.find_tables()
        table_bboxes = [tuple(float(v) for v in t.bbox) for t in raw_finder.tables]
        body_lines = _extract_body_lines_with_y(page, table_bboxes)

        # Check if there is a heading above the first table on this page.
        has_heading_above_first_table = False
        if table_bboxes:
            first_tab_y = min(b[1] for b in table_bboxes)
            for ly, ltxt in body_lines:
                if ly < first_tab_y and (
                    _TOP_SECTION_RE.match(ltxt)
                    or _EXPLICIT_SUBSECTION_RE.match(ltxt)
                    or _NUMBERED_SUBSECTION_RE.match(ltxt)
                    or _FAQ_ITEM_RE.match(ltxt)
                ):
                    has_heading_above_first_table = True
                    break

        page_tables = extract_page_tables(
            page=page,
            page_num=page_num,
            spans_to_text_fn=spans_to_text,
            prev_page_last_table=prev_page_last_table,
            has_heading_above_first_table=has_heading_above_first_table,
        )

        # Build unified reading-order event list: (y0, kind, payload)
        events: list[tuple[float, str, Any]] = []
        for ly, ltxt in body_lines:
            events.append((ly, "line", ltxt))
        for tbl in page_tables:
            events.append((tbl.bbox[1], "table", tbl))
        events.sort(key=lambda e: (e[0], 0 if e[1] == "line" else 1))

        for _, kind, payload in events:
            if kind == "line":
                line_txt: str = payload

                # Strip page-1 header metadata & Table of Contents markdown anchor list.
                if page_num == 1 and not past_header_and_toc:
                    if line_txt.lower().startswith("table of contents"):
                        in_toc = True
                        continue
                    if in_toc:
                        # Skip TOC anchor lines (`• [Section X: ...](#section-x)`)
                        if "](#" in line_txt or line_txt.startswith("• ["):
                            continue
                        # Reached first real body heading!
                        if _TOP_SECTION_RE.match(line_txt):
                            in_toc = False
                            past_header_and_toc = True
                        else:
                            continue
                    else:
                        if _TOP_SECTION_RE.match(line_txt):
                            past_header_and_toc = True
                        else:
                            continue

                # Skip stray markdown link lines if any ever appear later.
                if re.search(r"\[Section\s+\d+:.*\]\(#section-\d+\)", line_txt):
                    continue

                # Detect headings (never from TOC).
                m_ext = _EXT_SECTION_RE.match(line_txt)
                m_sub_ex = _EXPLICIT_SUBSECTION_RE.match(line_txt)
                m_top = _TOP_SECTION_RE.match(line_txt)
                m_sub_num = _NUMBERED_SUBSECTION_RE.match(line_txt)
                m_faq = _FAQ_ITEM_RE.match(line_txt)

                if m_ext:
                    flush_text_block()
                    current_sec_num = m_ext.group(1).strip()
                    current_sec_title = m_ext.group(2).strip()
                    current_parent_sec = ""
                    current_block_type = "ops"
                    if current_sec_num not in body_sections_seen:
                        body_sections_seen.append(current_sec_num)
                    active_page_start = active_page_end = page_num
                    active_table_section = (current_sec_num, current_sec_title, current_parent_sec)
                    continue

                if m_sub_ex:
                    flush_text_block()
                    current_sec_num = m_sub_ex.group(1).strip()
                    current_sec_title = m_sub_ex.group(2).strip()
                    current_parent_sec = current_sec_num.split(".")[0]
                    current_block_type = _classify_section(current_sec_num, current_sec_title)
                    if current_sec_num not in body_sections_seen:
                        body_sections_seen.append(current_sec_num)
                    active_page_start = active_page_end = page_num
                    active_table_section = (current_sec_num, current_sec_title, current_parent_sec)
                    continue

                if m_top:
                    flush_text_block()
                    current_sec_num = m_top.group(1).strip()
                    current_sec_title = m_top.group(2).strip()
                    current_parent_sec = ""
                    current_block_type = _classify_section(current_sec_num, current_sec_title)
                    if current_sec_num not in body_sections_seen:
                        body_sections_seen.append(current_sec_num)
                    active_page_start = active_page_end = page_num
                    active_table_section = (current_sec_num, current_sec_title, current_parent_sec)
                    continue

                if m_sub_num and current_block_type != "faq":
                    # Avoid treating a plain sentence starting with "1.5%" or "3.50%" as a heading.
                    cand_num, cand_title = m_sub_num.group(1), m_sub_num.group(2).strip()
                    if len(cand_title) <= 90 and not cand_title.startswith(("p.a", "per ")):
                        flush_text_block()
                        current_sec_num = cand_num
                        current_sec_title = cand_title
                        current_parent_sec = cand_num.split(".")[0]
                        current_block_type = "policy"
                        if current_sec_num not in body_sections_seen:
                            body_sections_seen.append(current_sec_num)
                        active_page_start = active_page_end = page_num
                        active_table_section = (current_sec_num, current_sec_title, current_parent_sec)
                        continue

                if m_faq and current_block_type == "faq":
                    flush_text_block()
                    active_faq_id = m_faq.group(1).strip()
                    active_page_start = active_page_end = page_num
                    active_lines = [line_txt]
                    continue

                # Regular content line belonging to current section / FAQ item
                if not active_lines:
                    active_page_start = page_num
                active_page_end = page_num
                active_lines.append(line_txt)

            elif kind == "table":
                tbl: ExtractedTable = payload
                flush_text_block()
                sec_num = current_sec_num or "0"
                sec_title = current_sec_title or doc_meta.title
                parent_sec = current_parent_sec
                if tbl.continued_from_prev_page and active_table_section is not None:
                    sec_num, sec_title, parent_sec = active_table_section

                row_sentences = [format_table_row(tbl.headers, r) for r in tbl.rows]
                row_sentences = [s for s in row_sentences if s]
                tbl_text = "\n".join(row_sentences)
                codes = sorted(set(REAL_CODE_RE.findall(tbl_text)))
                malformed = find_malformed_currency(tbl_text)
                if not row_sentences:
                    continue

                # Merge true mid-table page splits into the immediately preceding table block
                # (same section, consecutive page, matching headers) so one logical table
                # stays a single chunk unless it exceeds the token budget during chunking.
                can_merge = (
                    tbl.continued_from_prev_page
                    and blocks
                    and blocks[-1].block_type == "table"
                    and blocks[-1].section_number == sec_num
                    and blocks[-1].page_end == page_num - 1
                    and blocks[-1].table_headers == tbl.headers
                )
                if can_merge:
                    prev_blk = blocks[-1]
                    merged_rows = prev_blk.table_rows + tbl.rows
                    merged_text = prev_blk.text + "\n" + tbl_text
                    merged_codes = sorted(set(prev_blk.clause_codes) | set(codes))
                    merged_malformed = list(dict.fromkeys(prev_blk.malformed_values + malformed))
                    blocks[-1] = prev_blk.model_copy(
                        update={
                            "page_end": page_num,
                            "text": merged_text,
                            "table_rows": merged_rows,
                            "clause_codes": merged_codes,
                            "malformed_values": merged_malformed,
                            "table_continued_from_prev_page": True,
                        }
                    )
                else:
                    blocks.append(
                        ParsedBlock(
                            doc_meta=doc_meta,
                            section_number=sec_num,
                            section_title=sec_title,
                            parent_section=parent_sec,
                            block_type="table",
                            page_start=page_num,
                            page_end=page_num,
                            text=tbl_text,
                            clause_codes=codes,
                            table_headers=tbl.headers,
                            table_rows=tbl.rows,
                            table_continued_from_prev_page=tbl.continued_from_prev_page,
                            malformed_values=malformed,
                        )
                    )
                active_table_section = (sec_num, sec_title, parent_sec)

        prev_page_last_table = page_tables[-1] if page_tables else None

    flush_text_block()
    doc.close()

    # Attach exact list of real body sections seen (never TOC).
    doc_meta.body_sections = body_sections_seen
    for blk in blocks:
        blk.doc_meta = doc_meta

    return doc_meta, blocks


def extract_plain_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract basic font-aware page text (used only for the naive fixed-size baseline)."""
    doc = fitz.open(pdf_path)
    out: list[tuple[int, str]] = []
    for p_idx, page in enumerate(doc):
        lines: list[str] = []
        for b in page.get_text("dict").get("blocks", []):
            if b.get("type", 0) != 0:
                continue
            for ln in b.get("lines", []):
                txt = strip_leaked_markdown(spans_to_text(ln.get("spans", []))).strip()
                if txt:
                    lines.append(txt)
        out.append((p_idx + 1, "\n".join(lines)))
    doc.close()
    return out
