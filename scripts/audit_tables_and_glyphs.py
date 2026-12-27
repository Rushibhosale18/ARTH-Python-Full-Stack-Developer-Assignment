"""Final small verification check for Phase 0 audit."""

import json
from pathlib import Path
import fitz
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "backend" / "data"

# 1. Exact pdfplumber text around 1,000 in sample_1 + exact ZapfDingbats span in PyMuPDF
with pdfplumber.open(DATA / "sample_1.pdf") as pd:
    t = pd.pages[0].extract_text() or ""
    idx = t.find("1,000")
    print("pdfplumber p.1 around 1,000:", repr(t[max(0, idx - 25) : idx + 25]))
    for ch in pd.pages[0].chars:
        if "Zapf" in (ch.get("fontname") or "") and ch.get("top", 0) > 400:
            print("pdfplumber ZapfDingbats char near bottom:", ch.get("text"), ch.get("fontname"), ch.get("top"))
            break

# 2. Check sample_1 p.1 raw PyMuPDF dict around 1,000
doc = fitz.open(DATA / "sample_1.pdf")
for b in doc[0].get_text("dict")["blocks"]:
    for ln in b.get("lines", []):
        line_txt = "".join(s["text"] for s in ln["spans"])
        if "1,000" in line_txt:
            print("PyMuPDF spans for line with 1,000:")
            for s in ln["spans"]:
                print(" ", s["font"], repr(s["text"]))
doc.close()

# 3. Check ALL consecutive-page table pairs from raw JSON AND check actual split tables (row count mismatch / no header)
raw = json.loads((ROOT / "docs" / "data_audit_raw.json").read_text(encoding="utf-8"))
print("\n=== TABLE CONTINUATIONS ACROSS PAGES ===")
for r in raw:
    print(f"{r['file']}:")
    for tc in r["table_continuations"]:
        print(f"  p{tc['from_page']}->{tc['to_page']} cols {tc['from_cols']}->{tc['to_cols']} | hdr={tc['from_header'][:3]} | next_first_row={tc['to_first_row'][:3]}")

# 4. Also check PyMuPDF tables that have headers NOT matching row 0 (true split tables!)
print("\n=== TRUE MID-TABLE SPLITS (PyMuPDF row 0 looks like data, not header) ===")
for name in [f"sample_{i}.pdf" for i in range(1, 7)]:
    doc = fitz.open(DATA / name)
    for pno, page in enumerate(doc, 1):
        tabs = page.find_tables()
        for ti, tab in enumerate(tabs.tables):
            rows = tab.extract()
            if not rows:
                continue
            r0 = [str(c or "").replace("\n", " ").strip() for c in rows[0]]
            joined0 = " ".join(r0)
            # Header rows rarely contain codes like "-OPS-", "RULE-", "STD-", or leading "I1," / digits-only
            if any(k in joined0 for k in ["-OPS-", "-RULE-", "-STD-", "-GUID-", "I1,", "I5,", "I50,", "T +", "7 days"]):
                print(f"  {name} p.{pno} table#{ti} ({len(rows)} rows): first row = {r0[:4]}")
    doc.close()

# 5. Check sample_2 & sample_4 body Section 21
for name in ("sample_2.pdf", "sample_4.pdf"):
    d = fitz.open(DATA / name)
    full = "\n".join(p.get_text("text") for p in d)
    d.close()
    s = full.find("Section 21: Master")
    e = full.find("Section 23:", s)
    print(f"\n=== {name} body Section 21 ===")
    print(full[s:e][:1400])
