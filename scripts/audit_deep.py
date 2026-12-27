"""Deep verification script for Phase 0 audit.

Checks:
- Summary of data_audit_raw.json
- Exact encoding of rupee symbol in PyMuPDF vs pdfplumber across all 6 PDFs
- Every specific factual/conflict/malformed claim (items 1-11) in AGENTS.md
- Extra anomalies missed by AGENTS.md (markdown leaks, cross-doc terms, FAQ dup structure)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import fitz
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "backend" / "data"
RAW_JSON = ROOT / "docs" / "data_audit_raw.json"


def inspect_rupee_encoding() -> None:
    print("\n" + "=" * 80)
    print("RUPEE SYMBOL ENCODING CHECK (PyMuPDF vs pdfplumber)")
    print("=" * 80)
    for pdf in sorted(DATA_DIR.glob("sample_*.pdf")):
        doc = fitz.open(pdf)
        fitz_txt = "\n".join(p.get_text("text") for p in doc)
        # Check font/glyph of 'I' before digit or '\u25a0' before digit
        i_before_digit = re.findall(r"(?<![A-Za-z])I\d[\d,\.]*", fitz_txt)
        sq_before_digit = re.findall(r"\u25a0\d[\d,\.]*", fitz_txt)
        rs_count = len(re.findall(r"\bRs\.?\s*\d", fitz_txt))
        inr_count = len(re.findall(r"\bINR\s*\d", fitz_txt))
        rupee_count = len(re.findall(r"\u20b9\d", fitz_txt))
        # Inspect the raw character/font of first match in rawdict
        raw_glyph_info = []
        for pno, page in enumerate(doc, 1):
            d = page.get_text("dict")
            for b in d["blocks"]:
                for l in b.get("lines", []):
                    for s in l.get("spans", []):
                        t = s["text"]
                        if re.search(r"[\u25a0I]\d", t):
                            m = re.search(r"(?<![A-Za-z])([\u25a0I])(\d[\d,]*)", t)
                            if m and len(raw_glyph_info) < 3:
                                raw_glyph_info.append({
                                    "page": pno,
                                    "font": s["font"],
                                    "char": repr(m.group(1)),
                                    "codepoint": f"U+{ord(m.group(1)):04X}",
                                    "snippet": t[max(0, m.start() - 10) : m.end() + 15],
                                })
        doc.close()

        with pdfplumber.open(pdf) as pdoc:
            pl_txt = "\n".join((p.extract_text() or "") for p in pdoc.pages)
        pl_sq = len(re.findall(r"\u25a0\d", pl_txt))
        pl_i = len(re.findall(r"(?<![A-Za-z])I\d[\d,\.]*", pl_txt))
        pl_rupee = len(re.findall(r"\u20b9\d", pl_txt))
        pl_cid = len(re.findall(r"\(cid:\d+\)", pl_txt))

        print(f"{pdf.name}:")
        print(f"  PyMuPDF:  U+25A0+d={len(sq_before_digit)}, lone 'I'+d={len(i_before_digit)}, ₹+d={rupee_count}, Rs={rs_count}, INR={inr_count}")
        print(f"  plumber:  U+25A0+d={pl_sq}, lone 'I'+d={pl_i}, ₹+d={pl_rupee}, (cid:N)={pl_cid}")
        if raw_glyph_info:
            print(f"  Raw font sample (PyMuPDF): {raw_glyph_info}")
        # Show any suspicious non-rupee lone I before digit (like "I1", "I0", etc.)
        sample_i = sorted(set(i_before_digit))[:12]
        if sample_i:
            print(f"  Sample lone 'I'+digit tokens: {sample_i}")


def inspect_faq_duplication() -> None:
    print("\n" + "=" * 80)
    print("FAQ DUPLICATION CHECK (normalizing trailing codes/numbers)")
    print("=" * 80)
    for pdf in sorted(DATA_DIR.glob("sample_*.pdf")):
        doc = fitz.open(pdf)
        full = "\n".join(p.get_text("text") for p in doc)
        doc.close()
        m_first = re.search(r"^(?:Q|FAQ)[-\s#]?\d+\b", full, flags=re.M)
        if not m_first:
            print(f"{pdf.name}: NO FAQ FOUND")
            continue
        faq_txt = full[m_first.start() :]
        parts = re.split(r"(?=^(?:Q|FAQ)[-\s#]?\d+\b)", faq_txt, flags=re.M)
        blocks = [p.strip() for p in parts if re.match(r"^(?:Q|FAQ)[-\s#]?\d+\b", p.strip())]
        print(f"\n{pdf.name}: {len(blocks)} FAQ blocks")
        print("  SAMPLE BLOCK 0:\n" + "\n".join("    " + ln for ln in blocks[0].splitlines()))
        if len(blocks) > 10:
            print("  SAMPLE BLOCK 10:\n" + "\n".join("    " + ln for ln in blocks[10].splitlines()))
        # Group by stripped question line (remove leading FAQ ID, "(Query Variation #N)", "Ref:", etc.)
        q_norm = Counter()
        for b in blocks:
            first_line = b.splitlines()[0]
            q = re.sub(r"^(?:Q|FAQ)[-\s#]?\d+[:.\s-]*", "", first_line, flags=re.I)
            q = re.sub(r"\([^)]*\)", "", q)
            q = re.sub(r"\s+", " ", q).strip()
            q_norm[q] += 1
        print(f"  Distinct normalized questions: {len(q_norm)} (counts: {Counter(q_norm.values())})")
        for q, c in q_norm.most_common(12):
            print(f"    [{c:2d}x] {q[:100]}")


def inspect_specific_claims() -> None:
    print("\n" + "=" * 80)
    print("SPECIFIC CLAIMS CHECK (Items 3, 6, 7, 8, 9, 10, 11 + extra)")
    print("=" * 80)

    def get_text(name: str) -> str:
        doc = fitz.open(DATA_DIR / name)
        t = "\n".join(f"\n[[PAGE {i+1}]]\n" + p.get_text("text") for i, p in enumerate(doc))
        doc.close()
        return t

    def show_hits(name: str, pattern: str, max_hits: int = 4, radius: int = 180) -> None:
        txt = get_text(name)
        hits = list(re.finditer(pattern, txt, flags=re.I))
        print(f"\n[{name}] /{pattern}/ -> {len(hits)} hit(s)")
        for h in hits[:max_hits]:
            s = max(0, h.start() - radius)
            e = min(len(txt), h.end() + radius)
            # find nearest [[PAGE N]] before h.start()
            pm = list(re.finditer(r"\[\[PAGE (\d+)\]\]", txt[: h.start()]))
            pg = pm[-1].group(1) if pm else "?"
            snippet = txt[s:e].replace("\n", " | ")
            print(f"  (p.{pg}) ...{snippet}...")

    # Item 3: Unique facts inside Standards N sections
    show_hits("sample_3.pdf", r"contactless.{0,50}PIN", max_hits=3, radius=120)
    show_hits("sample_3.pdf", r"EMI.{0,60}conversion|convert.{0,40}EMI", max_hits=3, radius=120)
    show_hits("sample_6.pdf", r"2FA.{0,50}mandatory|two-factor", max_hits=3, radius=120)
    show_hits("sample_6.pdf", r"security cap|daily.{0,30}cap", max_hits=3, radius=120)

    # Item 6: Malformed values
    show_hits("sample_5.pdf", r"1,00,0(?!\d)", max_hits=5, radius=100)
    show_hits("sample_4.pdf", r"5,00,0(?!\d)", max_hits=5, radius=100)

    # Item 7: Conflicts
    show_hits("sample_2.pdf", r"T\+1|T\+2|T\+5", max_hits=6, radius=140)
    show_hits("sample_3.pdf", r"preceding membership year|previous calendar year", max_hits=5, radius=120)
    show_hits("sample_5.pdf", r"18\s*month|PL-MICRO|available tenure", max_hits=6, radius=140)
    show_hits("sample_5.pdf", r"stamp duty|mandate.{0,50}150|150.{0,40}(?:350|400)", max_hits=6, radius=140)

    # Item 8: Wrong section citations in loan FAQs
    show_hits("sample_5.pdf", r"Section\s+6\.[12]", max_hits=4, radius=100)
    show_hits("sample_5.pdf", r"foreclos.{0,120}Section\s+\d+\.\d+", max_hits=4, radius=100)
    show_hits("sample_5.pdf", r"part[- ]?prepay.{0,120}Section\s+\d+\.\d+", max_hits=4, radius=100)

    # Item 9: 18% GST on foreclosure
    show_hits("sample_5.pdf", r"foreclos.{0,120}GST|GST.{0,80}foreclos", max_hits=6, radius=100)

    # Item 10: Services NOT offered (check ALL 6 PDFs, not just sample_1!)
    for i in range(1, 7):
        show_hits(f"sample_{i}.pdf", r"not offered|explicitly excluded|out of scope|does not offer|Section 22", max_hits=3, radius=160)

    # Item 11: Savings incremental slab
    show_hits("sample_4.pdf", r"3\.50%|incremental|slab", max_hits=4, radius=140)

    # Check markdown leaks in sample_6 and backticks everywhere
    for i in range(1, 7):
        name = f"sample_{i}.pdf"
        txt = get_text(name)
        bolds = re.findall(r"\*\*[^*]+\*\*", txt)
        ticks = re.findall(r"`[^`]+`", txt)
        if bolds or ticks:
            print(f"\n[{name}] Markdown leaks -> bold={bolds[:6]}, backticks={ticks[:6]}")

    # Check for weird "■" (U+25A0) or lone "I" in raw text of every PDF
    for i in range(1, 7):
        name = f"sample_{i}.pdf"
        txt = get_text(name)
        # Check for any unusual PDF artifacts like "Rs", "₹", "■", "I" before digit, double spaces, broken tables
        sq = re.findall(r".{0,10}\u25a0.{0,10}", txt)
        if sq:
            print(f"\n[{name}] U+25A0 sample: {sq[:5]}")
        # Check for "Section 21" / "Section 22" / "Section 23" headings
        s_heads = re.findall(r"^Section\s+2[0-9][^\n]*", txt, flags=re.M)
        print(f"[{name}] Section 20+ headings: {s_heads}")


def print_raw_summary() -> None:
    data = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    print("=" * 80)
    print("RAW AUDIT SUMMARY")
    print("=" * 80)
    for r in data:
        print(
            f"{r['file']} | {r['pages']}p | total={r['total_chars']:,} | faq={r['faq_chars']:,} ({r['faq_char_pct']}%) | "
            f"TOC={r['toc_link_lines']} | FAQ_p={r['faq_start_page']} | tables(fitz/pl)="
            f"{r['pymupdf_table_count']}/{r['plumber_table_count']} | consec={len(r['table_continuations'])} | "
            f"md_bold={r['md_bold_count']} md_links={r['md_link_count']} ticks={r['backtick_count']} | "
            f"malformed={len(r['malformed_currency'])}"
        )


def main() -> None:
    print_raw_summary()
    inspect_rupee_encoding()
    inspect_faq_duplication()
    inspect_specific_claims()


if __name__ == "__main__":
    main()
