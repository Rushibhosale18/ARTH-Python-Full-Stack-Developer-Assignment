"""Targeted verification for Phase 0 DATA_AUDIT.md.

Resolves every nuance caught by audit_data.py and audit_deep.py:
- Exact PDF font/glyph mapping for rupee symbol and bullets (PyMuPDF rawdict + pdfplumber cid)
- All unique lone 'I'+digit tokens across all 6 PDFs (false positive check)
- Exact TOC entries vs actual body Section headings in all 6 PDFs
- Exact text of Section 6.1, 6.2, Section 21, and FAQ 1-10 in sample_5.pdf
- Exact text of Card Luxe fee waiver FAQ in sample_3.pdf
- Exact text of 'not offered' / exclusions in sample_1.pdf Section 22 & FAQs
- Exact text of 'security' / Standards N unique facts in ALL 6 PDFs
- Check malformed numbers / dates / typos across ALL 6 PDFs
- Check why sample_1/2/3/4/6 missed Section 21/22 in regex
- Check sample_1/2/3/4/5/6 cross-document consistency (e.g. UPI limit in sample_2 vs sample_4!)
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import fitz
import pdfplumber

DATA_DIR = Path(__file__).resolve().parent.parent / "backend" / "data"


def get_pages(name: str) -> list[str]:
    doc = fitz.open(DATA_DIR / name)
    pages = [p.get_text("text") for p in doc]
    doc.close()
    return pages


def check_rupee_glyph_details() -> None:
    print("=== 1. EXACT RUPEE & BULLET ENCODING ===")
    # Check sample_1 page 1 rawdict + pdfplumber char
    doc = fitz.open(DATA_DIR / "sample_1.pdf")
    p = doc[1]  # page 2 usually has amounts
    fonts_used = set()
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                fonts_used.add(s["font"])
                if "I1,000" in s["text"] or "I10" in s["text"] or "I5" in s["text"]:
                    print("  PyMuPDF span:", s["font"], repr(s["text"][:80]))
                    break
    # Check if actual glyph renders as black square (missing glyph in ReportLab Helvetica/Times)
    doc.close()

    with pdfplumber.open(DATA_DIR / "sample_1.pdf") as pdoc:
        txt = pdoc.pages[1].extract_text() or ""
        cids = Counter(re.findall(r"\(cid:\d+\)", txt))
        print("  pdfplumber p.2 (cid:N) counts:", cids)
        # Print line around (cid:
        for ln in txt.splitlines():
            if "(cid:" in ln and any(ch.isdigit() for ch in ln):
                print("  pdfplumber p.2 sample:", repr(ln[:100]))
                break

    # Check ALL unique lone 'I'+digit tokens and check for any false positive
    for i in range(1, 7):
        name = f"sample_{i}.pdf"
        full = "\n".join(get_pages(name))
        # Also check I followed by digit with possible L suffix
        toks = sorted(set(re.findall(r"(?<![A-Za-z])I\d[\d,\.]*L?", full)))
        # Check if any occur inside words or after Roman letters
        bad = re.findall(r".{0,10}(?<![A-Za-z])I\d[\d,\.]*L?.{0,10}", full)
        # Check suspicious short ones like I1, I2, I3
        short_i = [x.replace("\n", " ") for x in bad if re.search(r"I[0-9](?![,\d])", x)]
        print(f"  {name}: {len(toks)} unique lone-I+digit tokens. Short examples: {short_i[:6]}")


def check_toc_vs_body() -> None:
    print("\n=== 2. TOC ENTRIES VS ACTUAL BODY SECTION HEADINGS ===")
    for i in range(1, 7):
        name = f"sample_{i}.pdf"
        pages = get_pages(name)
        full = "\n".join(f"\n[[P{idx+1}]]\n" + t for idx, t in enumerate(pages))
        toc = re.findall(r"\[Section\s+(\d+):\s*([^\]]+)\]\(#([^\)]+)\)", full)
        # Find actual body section headings (excluding TOC markdown links)
        body_secs = []
        for idx, t in enumerate(pages, 1):
            for ln in t.splitlines():
                s = ln.strip()
                if re.match(r"^Section\s+\d+", s) and "](#" not in s:
                    body_secs.append((idx, s))
        toc_nums = [int(n) for n, _, _ in toc]
        body_nums = []
        for _, s in body_secs:
            m = re.match(r"^Section\s+(\d+)(?:\.(\d+))?", s)
            if m and not m.group(2):
                body_nums.append(int(m.group(1)))
        missing_in_body = sorted(set(toc_nums) - set(body_nums))
        extra_in_body = sorted(set(body_nums) - set(toc_nums))
        print(f"{name}: TOC={len(toc)} (1..{max(toc_nums) if toc_nums else 0}), body top-level={len(body_nums)}, missing_in_body={missing_in_body}, extra_in_body={extra_in_body}")
        if missing_in_body:
            print("  TOC titles missing exact body match:", [(n, t) for n, t, _ in toc if int(n) in missing_in_body])
        # Show last 5 body sections
        print("  Body sections 1..3:", [(p, s[:70]) for p, s in body_secs[:3]])
        print("  Body sections 20+:", [(p, s[:70]) for p, s in body_secs if re.match(r"^Section\s+2\d", s)])


def check_key_sections_verbatim() -> None:
    print("\n=== 3. KEY SECTIONS VERBATIM ===")
    # sample_5 Section 6.1, 6.2 & Section 21 foreclosure line
    p5 = get_pages("sample_5.pdf")
    full5 = "\n".join(f"\n[[P{i+1}]]\n" + t for i, t in enumerate(p5))
    m6 = re.search(r"Section 6:.*?(?=Section 7:)", full5, flags=re.S)
    print("--- sample_5.pdf Section 6 ---")
    print(m6.group(0)[:2000] if m6 else "NOT FOUND")
    m21 = re.search(r"Section 21:.*?(?=Section 22:)", full5, flags=re.S)
    print("--- sample_5.pdf Section 21 ---")
    print(m21.group(0)[:2500] if m21 else "NOT FOUND")

    # sample_5 FAQ distinct 10 questions + answers (first 10 blocks)
    m_faq5 = re.search(r"Section 23:.*?(?=Q011:)", full5, flags=re.S)
    print("--- sample_5.pdf FAQ Q001..Q010 ---")
    if m_faq5:
        for blk in re.split(r"(?=Q00\d:|Q010:)", m_faq5.group(0)):
            first_two = " | ".join(ln.strip() for ln in blk.splitlines()[:4] if ln.strip())
            if first_two.startswith("Q"):
                print(" ", first_two[:220])

    # sample_3 Card Luxe fee waiver policy + FAQ
    p3 = get_pages("sample_3.pdf")
    full3 = "\n".join(f"\n[[P{i+1}]]\n" + t for i, t in enumerate(p3))
    print("\n--- sample_3.pdf Card Luxe fee waiver ---")
    for m in re.finditer(r"waiv.{0,120}", full3, flags=re.I):
        s = max(0, m.start() - 80)
        e = min(len(full3), m.end() + 80)
        snip = full3[s:e].replace("\n", " ")
        if "Q0" not in snip or "Q002:" in snip:
            print(" ", snip)

    # sample_1 Section 22 exclusions
    p1 = get_pages("sample_1.pdf")
    full1 = "\n".join(f"\n[[P{i+1}]]\n" + t for i, t in enumerate(p1))
    m22 = re.search(r"Section 22:.*?(?=Section 23:)", full1, flags=re.S)
    print("\n--- sample_1.pdf Section 22 ---")
    print(m22.group(0)[:2000] if m22 else "NOT FOUND")

    # sample_1 Section 21 FD rate matrix
    m1_21 = re.search(r"(?:Section 21|Fixed Deposit Interest Rate|Tenure Band).*?(?=Section 22:)", full1, flags=re.S | re.I)
    print("\n--- sample_1.pdf Section 1 FD rate table (page 1-2) ---")
    print(p1[0][p1[0].find("Section 1:"):][:1500] if "Section 1:" in p1[0] else p1[1][:1500])

    # sample_1 end of p.8 / p.7 to see where Section 21 is
    for idx in (6, 7):
        if "21" in p1[idx] or "Matrix" in p1[idx]:
            print(f"\n--- sample_1.pdf p.{idx+1} snippet ---")
            print(p1[idx][:1200])

    # sample_6 check Section 20 -> 23 (why Section 21 & 22 were missing!)
    p6 = get_pages("sample_6.pdf")
    full6 = "\n".join(f"\n[[P{i+1}]]\n" + t for i, t in enumerate(p6))
    for kw in ["Zero Liability", "Reporting Timelines", "Video KYC Operating", "21", "22"]:
        ms = [m.start() for m in re.finditer(re.escape(kw), full6)]
        print(f"sample_6 '{kw}': {len(ms)} hits")
    print("--- sample_6.pdf p.7-8 ---")
    print(p6[6][:1000])
    print("--- sample_6.pdf p.8 ---")
    print(p6[7][:1000])


def check_standards_sections_diff() -> None:
    print("\n=== 4. STANDARDS N SECTION DIFF & UNIQUE FACTS ===")
    for i in range(1, 7):
        name = f"sample_{i}.pdf"
        full = "\n".join(get_pages(name))
        # Cut before FAQ
        m_faq = re.search(r"Section 23:", full)
        body = full[: m_faq.start()] if m_faq else full
        secs = re.split(r"(?=^Section\s+\d+:)", body, flags=re.M)
        sec_map = {}
        for s in secs:
            m = re.match(r"^Section\s+(\d+):\s*([^\n]+)", s.strip())
            if m and "](#" not in m.group(0):
                sec_map[int(m.group(1))] = (m.group(2).strip(), s.strip())
        # Group normalized bodies for sections 4..20
        groups: dict[str, list[int]] = {}
        for n in sorted(sec_map):
            if n >= 21:
                continue
            title, txt = sec_map[n]
            nt = re.sub(r"\b\d+(?:\.\d+)?\b", "<N>", txt)
            nt = re.sub(r"\b[A-Z]{2,}-[A-Z0-9-]+\b", "<CODE>", nt)
            nt = re.sub(r"\s+", " ", nt)
            groups.setdefault(nt, []).append(n)
        dup_groups = [v for v in groups.values() if len(v) > 1]
        print(f"\n{name}: top-level sections present={sorted(sec_map.keys())}")
        for g in dup_groups:
            print(f"  Duplicate template group ({len(g)}x): sections {g[0]}..{g[-1]} (exact={g})")
            print("    First 350 chars of section", g[0], ":", sec_map[g[0]][1][:350].replace("\n", " | "))


def check_extra_anomalies() -> None:
    print("\n=== 5. EXTRA ANOMALIES (CROSS-DOC, TABLE SPLIT, TYPOS, FAQ ERRORS) ===")
    # Check UPI daily limit in sample_2 vs sample_4
    for name in ("sample_2.pdf", "sample_4.pdf"):
        full = "\n".join(get_pages(name))
        hits = re.findall(r".{0,40}UPI.{0,60}(?:1,00,000|daily|limit).{0,60}", full, flags=re.I)
        print(f"{name} UPI limit samples ({len(hits)}):")
        seen = set()
        for h in hits:
            hc = re.sub(r"\s+", " ", h).strip()
            if hc not in seen and len(seen) < 4:
                seen.add(hc)
                print(" ", hc)

    # Check Section 21 vs FAQ for ALL docs: loan tenures in sample_5
    full5 = "\n".join(get_pages("sample_5.pdf"))
    m_t = re.search(r"Q009:.*?(?=Q010:)", full5, flags=re.S)
    print("\nsample_5 Q009 (tenures FAQ):", m_t.group(0).replace("\n", " | ")[:350] if m_t else "NOT FOUND")

    # Check sample_3 Section 1.2 + FAQ Q002 (Luxe)
    full3 = "\n".join(get_pages("sample_3.pdf"))
    m_s12 = re.search(r"1\.2\s+.*?1\.3", full3, flags=re.S)
    print("\nsample_3 Sec 1.2:", m_s12.group(0)[:450].replace("\n", " | ") if m_s12 else "NOT FOUND")
    m_q2 = re.search(r"Q002:.*?(?=Q003:)", full3, flags=re.S)
    print("sample_3 Q002 (Luxe):", m_q2.group(0)[:350].replace("\n", " | ") if m_q2 else "NOT FOUND")

    # Check sample_1 duplicate/missing/typo check for numbers like ",0 " or ",,", weird units
    for i in range(1, 7):
        name = f"sample_{i}.pdf"
        full = "\n".join(get_pages(name))
        # Check doubled punctuation or malformed percentages
        weird_pct = re.findall(r"\d+\.\d{3,}%|\d+\s+%", full)
        # Check malformed currency (not ending in 3 digits after comma, or missing digit)
        weird_amt = re.findall(r"I\d{1,3}(?:,\d{1,2})*(?:,\d{1,2})(?!\d)", full)
        # Filter out normal Indian format like I1,50,000 -> ends in 3 digits
        weird_amt = [w for w in weird_amt if not re.match(r"^I\d{1,3}(?:,\d{2})*,\d{3}$", w)]
        weird_dates = re.findall(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", full)
        # Check literal "None" or "TODO" or "NaN" or "null"
        placeholders = re.findall(r"\b(?:TODO|FIXME|TBD|NaN|undefined|lorem ipsum)\b", full, flags=re.I)
        if weird_pct or weird_amt or weird_dates or placeholders:
            print(f"{name}: weird_pct={weird_pct[:5]}, weird_amt={sorted(set(weird_amt))}, dates={weird_dates[:5]}, placeholders={placeholders}")


def main() -> None:
    check_rupee_glyph_details()
    check_toc_vs_body()
    check_key_sections_verbatim()
    check_standards_sections_diff()
    check_extra_anomalies()


if __name__ == "__main__":
    main()
