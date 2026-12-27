"""Phase 0 Data Audit Script for FinBase Knowledge Base PDFs.

Inspects all six PDFs in backend/data/ using PyMuPDF (and pdfplumber for table
cross-checking) to verify every claim in AGENTS.md and surface anything missed.

No application code is imported or written here; this is purely an audit tool.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pdfplumber

DATA_DIR = Path(__file__).resolve().parent.parent / "backend" / "data"
OUT_JSON = Path(__file__).resolve().parent.parent / "docs" / "data_audit_raw.json"


def norm_template(text: str) -> str:
    """Normalize section numbers, rule/clause/FAQ IDs, and page refs for dedup detection."""
    t = text.strip()
    # Replace FAQ numbers like "FAQ-12", "Q12", "FAQ 12", "[FAQ-001]"
    t = re.sub(r"\b(?:FAQ|Q)[-\s]?\d+\b", "<FAQ_ID>", t, flags=re.I)
    # Replace bracketed/hyphenated codes like PL-STD-001, FDW-OPS-12, RULE-07, CL-01, REF-123
    t = re.sub(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,4}\b", "<CODE>", t)
    # Replace section numbering like "7.1", "Section 7", "Standards 7"
    t = re.sub(r"\bSection\s+\d+(?:\.\d+)*\b", "Section <N>", t, flags=re.I)
    t = re.sub(r"\bStandards\s+\d+\b", "Standards <N>", t, flags=re.I)
    t = re.sub(r"\bClause\s+\d+\b", "Clause <N>", t, flags=re.I)
    t = re.sub(r"\b\d+\.\d+\b", "<N.M>", t)
    # Collapse whitespace
    t = re.sub(r"\s+", " ", t)
    return t


def audit_pdf(pdf_path: Path) -> dict[str, Any]:
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    full_pages: list[str] = [p.get_text("text") for p in doc]
    full_text = "\n".join(full_pages)

    # 1. Header metadata & TOC
    p1_lines = [ln.strip() for ln in full_pages[0].splitlines() if ln.strip()]
    title = p1_lines[0] if p1_lines else ""
    doc_code = next((ln for ln in p1_lines if ln.startswith("Document Code:")), "")
    eff_date = next((ln for ln in p1_lines if ln.startswith("Effective Date:")), "")
    authority = next((ln for ln in p1_lines if ln.startswith("Issuing Authority:")), "")
    classification = next((ln for ln in p1_lines if ln.startswith("Classification:")), "")

    # Markdown-style TOC lines: • [Section X: ...](#section-x)
    toc_lines = []
    for pno, txt in enumerate(full_pages, 1):
        for ln in txt.splitlines():
            if re.search(r"\[.+\]\(#[^\)]+\)", ln):
                toc_lines.append((pno, ln.strip()))

    # Non-ASCII / unusual characters (including U+25A0)
    non_ascii = Counter(ch for ch in full_text if ord(ch) > 127)
    u25a0_contexts = []
    u25a0_before_digit = 0
    u25a0_not_before_digit = 0
    u25a0_other_examples = []
    for m in re.finditer("\u25a0", full_text):
        pos = m.start()
        nxt = full_text[pos + 1 : pos + 2]
        ctx = full_text[max(0, pos - 20) : min(len(full_text), pos + 25)].replace("\n", " ")
        if nxt.isdigit():
            u25a0_before_digit += 1
        else:
            u25a0_not_before_digit += 1
            if len(u25a0_other_examples) < 10:
                u25a0_other_examples.append(ctx)
        if len(u25a0_contexts) < 5:
            u25a0_contexts.append(ctx)

    # Raw rupee symbol U+20B9 count
    rupee_count = full_text.count("\u20b9")

    # Malformed numeric / currency patterns (e.g. "■1,00,0" or "₹1,00,0" or "1,00,0" not followed by digit)
    malformed_currency = []
    for m in re.finditer(r"[\u25a0\u20b9]?\d{1,3}(?:,\d{1,3})+(?![\d])", full_text):
        val = m.group(0)
        # Flag Indian/western comma groups where a non-initial group has length not in (2, 3) or last group != 3
        raw_num = val.lstrip("\u25a0\u20b9")
        groups = raw_num.split(",")
        if any(len(g) not in (2, 3) for g in groups[1:]) or len(groups[-1]) != 3:
            ctx = full_text[max(0, m.start() - 35) : min(len(full_text), m.end() + 35)].replace("\n", " ")
            malformed_currency.append({"value": val, "context": ctx})

    # Find suspicious markdown/raw syntax leaks (**, ##, ```, HTML tags, URLs, etc.)
    md_bold = len(re.findall(r"\*\*[^*]+\*\*", full_text))
    md_links = len(re.findall(r"\[[^\]]+\]\([^\)]+\)", full_text))
    md_hashes = len(re.findall(r"^#{1,6}\s", full_text, flags=re.M))
    backticks = full_text.count("`")
    replacement_char = full_text.count("\ufffd")
    # Also check for repeated whitespace, stray bullets, raw escapes
    email_or_phone = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", full_text)
    urls = re.findall(r"https?://\S+", full_text)

    # Detect page headers / footers repeating across pages
    first_lines = Counter()
    last_lines = Counter()
    for txt in full_pages:
        lns = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if lns:
            first_lines[lns[0]] += 1
            last_lines[lns[-1]] += 1

    # Detect top-level section headings
    section_headings = []
    for pno, txt in enumerate(full_pages, 1):
        for ln in txt.splitlines():
            s = ln.strip()
            if re.match(r"^(?:Section\s+\d+|\d+\.\d*\s+[A-Z]|FAQ|Frequently Asked)", s):
                # skip TOC lines
                if "](#" not in s and len(s) < 120:
                    section_headings.append({"page": pno, "line": s})

    # Split into FAQ region vs non-FAQ region heuristically
    faq_char_count = 0
    faq_start_page = None
    faq_marker_re = re.compile(r"(?:^|\n)(?:Section\s+\d+[:\s]+)?(?:Frequently Asked Questions|Customer FAQs|Comprehensive FAQ|FAQ\b)", re.I)
    m_faq = faq_marker_re.search(full_text)
    # Find page where FAQ questions begin (e.g. "Q1:" or "FAQ-001" or "Q01." or "1. Q:")
    faq_items = []
    faq_pattern = re.compile(
        r"(?:^|\n)((?:Q|FAQ)[-\s]?0*(\d+)[:.\s-].+?)(?=(?:\n(?:Q|FAQ)[-\s]?0*\d+[:.\s-])|\Z)",
        flags=re.S,
    )
    # Also check exact line styles for FAQs
    faq_line_samples = []
    for pno, txt in enumerate(full_pages, 1):
        for ln in txt.splitlines():
            s = ln.strip()
            if re.match(r"^(?:Q|FAQ)[-\s#]?\d+\b", s):
                if faq_start_page is None:
                    faq_start_page = pno
                if len(faq_line_samples) < 5:
                    faq_line_samples.append({"page": pno, "line": s[:140]})

    if faq_start_page is not None:
        faq_text = "\n".join(full_pages[faq_start_page - 1 :])
        # More accurate: start at the exact first Q line on faq_start_page
        p_txt = full_pages[faq_start_page - 1]
        m_first = re.search(r"^(?:Q|FAQ)[-\s#]?\d+\b", p_txt, flags=re.M)
        if m_first:
            faq_text = p_txt[m_first.start() :] + "\n" + "\n".join(full_pages[faq_start_page:])
        faq_char_count = len(faq_text)
        # Extract individual FAQ question lines
        raw_qs = re.findall(r"^(?:Q|FAQ)[-\s#]?\d+[^\n]*", faq_text, flags=re.M)
        faq_items = raw_qs
    else:
        faq_text = ""

    # Deduplicate FAQ questions (normalize leading ID and trailing code markers)
    def norm_faq_q(q: str) -> str:
        s = re.sub(r"^(?:Q|FAQ)[-\s#]?\d+[:.\s-]*", "", q.strip(), flags=re.I)
        s = re.sub(r"\([^)]*\b(?:FAQ|CL|REF|POL|PL|FD|UPI|CC|SAV|KYC|SEC|STD|OPS)\b[^)]*\)", "", s, flags=re.I)
        s = re.sub(r"\[[^\]]*\]", "", s)
        s = re.sub(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,4}\b", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    faq_q_counter = Counter(norm_faq_q(q) for q in faq_items)

    # Also detect FAQ answers by full Q+A blocks
    faq_blocks = []
    if faq_text:
        parts = re.split(r"(?=^(?:Q|FAQ)[-\s#]?\d+\b)", faq_text, flags=re.M)
        faq_blocks = [p.strip() for p in parts if re.match(r"^(?:Q|FAQ)[-\s#]?\d+\b", p.strip())]
    faq_block_templates = Counter(norm_template(b) for b in faq_blocks)

    # Detect exact FAQ boilerplate bullets
    bullet_counter = Counter()
    if faq_text:
        for ln in faq_text.splitlines():
            s = ln.strip()
            if s.startswith(("•", "-", "*")) and len(s) > 15:
                bullet_counter[norm_template(s)] += 1

    # Detect "Standards N" / templated sections
    non_faq_text = full_text[: len(full_text) - faq_char_count] if faq_char_count else full_text
    # Find headings matching `Section N:` or `N. ...`
    sec_splits = re.split(r"(?=^Section\s+\d+\b[^\n]*)", non_faq_text, flags=re.M)
    sec_info = []
    sec_template_groups = defaultdict(list)
    for part in sec_splits:
        part_s = part.strip()
        m_sec = re.match(r"^(Section\s+(\d+)\b[^\n]*)", part_s)
        if not m_sec:
            continue
        heading = m_sec.group(1).strip()
        if "](#" in heading:
            continue
        sec_num = m_sec.group(2)
        body = part_s[len(m_sec.group(1)) :].strip()
        norm_b = norm_template(body)
        sec_template_groups[norm_b].append({"sec_num": sec_num, "heading": heading, "len": len(body)})
        sec_info.append({"sec_num": sec_num, "heading": heading, "len": len(body)})

    repeated_sec_groups = [
        {"count": len(v), "sections": [x["heading"] for x in v], "sample_len": v[0]["len"]}
        for v in sec_template_groups.values()
        if len(v) > 1
    ]
    repeated_sec_groups.sort(key=lambda x: -x["count"])

    # Also detect tables with PyMuPDF and pdfplumber
    pymupdf_tables_by_page = {}
    for pno, page in enumerate(doc, 1):
        tabs = page.find_tables()
        if tabs.tables:
            pymupdf_tables_by_page[pno] = [
                {"rows": len(t.extract()), "cols": len(t.extract()[0]) if t.extract() else 0, "header": t.extract()[0] if t.extract() else []}
                for t in tabs.tables
            ]

    plumber_tables_by_page = {}
    with pdfplumber.open(pdf_path) as pdoc:
        for pno, page in enumerate(pdoc.pages, 1):
            tabs = page.extract_tables()
            if tabs:
                plumber_tables_by_page[pno] = [
                    {"rows": len(t), "cols": len(t[0]) if t else 0, "header": t[0] if t else []}
                    for t in tabs
                ]

    # Check tables that likely continue across consecutive pages
    table_continuations = []
    pnos = sorted(plumber_tables_by_page.keys())
    for i in range(len(pnos) - 1):
        if pnos[i + 1] == pnos[i] + 1:
            t1 = plumber_tables_by_page[pnos[i]][-1]
            t2 = plumber_tables_by_page[pnos[i + 1]][0]
            table_continuations.append({
                "from_page": pnos[i],
                "to_page": pnos[i + 1],
                "from_cols": t1["cols"],
                "to_cols": t2["cols"],
                "from_header": t1["header"],
                "to_first_row": t2["header"],
            })

    # Check section references mentioned inside FAQ text (e.g., "Section 4.2")
    faq_sec_refs = Counter(re.findall(r"\bSection\s+\d+(?:\.\d+)*\b", faq_text, flags=re.I))

    doc.close()
    return {
        "file": pdf_path.name,
        "pages": num_pages,
        "title": title,
        "doc_code": doc_code,
        "effective_date": eff_date,
        "authority": authority,
        "classification": classification,
        "total_chars": len(full_text),
        "faq_chars": faq_char_count,
        "faq_char_pct": round(100 * faq_char_count / len(full_text), 1) if full_text else 0.0,
        "toc_link_lines": len(toc_lines),
        "toc_pages": sorted(set(p for p, _ in toc_lines)),
        "toc_sample": toc_lines[:3],
        "non_ascii_top": [(f"U+{ord(k):04X} ({repr(k)})", v) for k, v in non_ascii.most_common(15)],
        "u25a0_before_digit": u25a0_before_digit,
        "u25a0_not_before_digit": u25a0_not_before_digit,
        "u25a0_other_examples": u25a0_other_examples,
        "u25a0_contexts": u25a0_contexts,
        "raw_rupee_u20b9_count": rupee_count,
        "replacement_char_ufffd": replacement_char,
        "malformed_currency": malformed_currency,
        "md_bold_count": md_bold,
        "md_link_count": md_links,
        "md_hash_heading_count": md_hashes,
        "backtick_count": backticks,
        "emails": sorted(set(email_or_phone)),
        "urls": sorted(set(urls)),
        "repeating_first_lines": first_lines.most_common(3),
        "repeating_last_lines": last_lines.most_common(3),
        "faq_start_page": faq_start_page,
        "faq_line_samples": faq_line_samples,
        "faq_total_items": len(faq_items),
        "faq_blocks_count": len(faq_blocks),
        "faq_distinct_questions": len(faq_q_counter),
        "faq_distinct_blocks": len(faq_block_templates),
        "faq_question_counts": dict(faq_q_counter.most_common(20)),
        "faq_top_boilerplate_bullets": bullet_counter.most_common(10),
        "faq_section_refs": dict(faq_sec_refs.most_common(20)),
        "total_numbered_sections": len(sec_info),
        "repeated_section_groups": repeated_sec_groups,
        "pymupdf_table_pages": len(pymupdf_tables_by_page),
        "pymupdf_table_count": sum(len(v) for v in pymupdf_tables_by_page.values()),
        "plumber_table_pages": len(plumber_tables_by_page),
        "plumber_table_count": sum(len(v) for v in plumber_tables_by_page.values()),
        "table_continuations": table_continuations,
        "pymupdf_tables_sample": {str(k): v for k, v in list(pymupdf_tables_by_page.items())[:8]},
    }


def main() -> None:
    pdfs = sorted(DATA_DIR.glob("sample_*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No sample_*.pdf files found in {DATA_DIR}")

    results = [audit_pdf(p) for p in pdfs]
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp summary
    for r in results:
        print("=" * 80)
        print(f"{r['file']} | {r['pages']} pages | {r['title']}")
        print(f"  {r['doc_code']} | {r['effective_date']}")
        print(f"  Chars: total={r['total_chars']:,} | faq={r['faq_chars']:,} ({r['faq_char_pct']}%)")
        print(f"  TOC link lines: {r['toc_link_lines']} on pages {r['toc_pages']}")
        print(f"  U+25A0: before_digit={r['u25a0_before_digit']}, not_before_digit={r['u25a0_not_before_digit']} | raw ₹={r['raw_rupee_u20b9_count']} | U+FFFD={r['replacement_char_ufffd']}")
        if r["u25a0_other_examples"]:
            print(f"    U+25A0 non-digit examples: {r['u25a0_other_examples'][:3]}")
        print(f"  Non-ASCII top: {r['non_ascii_top'][:8]}")
        print(f"  Markdown leaks: bold={r['md_bold_count']}, links={r['md_link_count']}, hashes={r['md_hash_heading_count']}, backticks={r['backtick_count']}")
        print(f"  Malformed currency: {r['malformed_currency']}")
        print(f"  FAQ: start_p={r['faq_start_page']}, items={r['faq_total_items']}, blocks={r['faq_blocks_count']}, distinct_Q={r['faq_distinct_questions']}, distinct_blocks={r['faq_distinct_blocks']}")
        print(f"  FAQ sec refs: {r['faq_section_refs']}")
        print(f"  Sections: numbered={r['total_numbered_sections']}, repeated_groups={r['repeated_section_groups']}")
        print(f"  Tables: PyMuPDF={r['pymupdf_table_count']} ({r['pymupdf_table_pages']} pp) | pdfplumber={r['plumber_table_count']} ({r['plumber_table_pages']} pp)")
        print(f"  Consecutive-page table pairs: {len(r['table_continuations'])}")
        print(f"  Emails: {r['emails']} | URLs: {r['urls']}")
        print(f"  Repeating first/last lines: {r['repeating_first_lines'][:2]} / {r['repeating_last_lines'][:2]}")


if __name__ == "__main__":
    main()
