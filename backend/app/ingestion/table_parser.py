"""Font-aware table extraction with cross-page header carry-forward.

Reuses the exact same ZapfDingbats span -> '₹' conversion as body text parsing
so rupee symbols inside table cells are restored by font inspection, never regex.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import fitz  # PyMuPDF

# Prefix patterns that indicate a row is a data row rather than a column header.
_CODE_PREFIX_RE = re.compile(r"^[A-Z]{2,}-[A-Z0-9]+-\d+")
_CURRENCY_START_RE = re.compile(r"^₹\s*\d")
_RANGE_OR_DATE_START_RE = re.compile(r"^(?:\d+\s*(?:days?|months?|years?)|T\s*\+|Above\s+₹|Up\s+to\s+₹)", re.I)


@dataclass
class ExtractedTable:
    """Raw table extracted from a single PDF page with font-aware cell text."""

    page: int
    bbox: tuple[float, float, float, float]
    headers: list[str]
    rows: list[list[str]]
    continued_from_prev_page: bool = False


def clean_cell(text: str) -> str:
    """Normalize whitespace and strip leaked markdown markers from a table cell."""
    t = text.replace("**", "").replace("`", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _looks_like_data_row(row: list[str], prev_headers: list[str]) -> bool:
    """Heuristic (general, non-doc-specific) to detect a mid-table continuation row."""
    if not row:
        return False
    norm_row = [c.lower().strip() for c in row]
    norm_hdr = [h.lower().strip() for h in prev_headers]
    if norm_row == norm_hdr:
        return False

    first = row[0].strip()
    joined = " ".join(row)
    # Strong signals of a data row (not column titles):
    if _CODE_PREFIX_RE.match(first):
        return True
    if any(_CURRENCY_START_RE.match(c.strip()) for c in row):
        return True
    if _RANGE_OR_DATE_START_RE.match(first):
        return True
    if re.search(r"(?:Free|GST|Extra|p\.a\.|per\s+month|per\s+day|U\d{2}|T\s*\+\s*\d)", joined, re.I):
        return True
    return False


def _extract_cell_text(
    page: fitz.Page,
    cell_bbox: tuple[float, float, float, float] | None,
    spans_to_text_fn: Any,
) -> str:
    """Extract font-aware text for a single table cell bbox using PyMuPDF spans."""
    if cell_bbox is None:
        return ""
    x0, y0, x1, y1 = cell_bbox
    # Slight inset avoids bleeding text from neighboring border-touching cells.
    rect = fitz.Rect(x0 + 0.5, y0 + 0.5, max(x0 + 0.6, x1 - 0.5), max(y0 + 0.6, y1 - 0.5))
    d = page.get_text("dict", clip=rect)
    lines: list[str] = []
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            txt = spans_to_text_fn(line.get("spans", []))
            if txt.strip():
                lines.append(txt.strip())
    return clean_cell(" ".join(lines))


def extract_page_tables(
    page: fitz.Page,
    page_num: int,
    spans_to_text_fn: Any,
    prev_page_last_table: ExtractedTable | None,
    has_heading_above_first_table: bool,
) -> list[ExtractedTable]:
    """Extract all tables on a page with font-aware rupee fixing and header carry-forward."""
    finder = page.find_tables()
    if not finder.tables:
        return []

    page_height = page.rect.height
    extracted: list[ExtractedTable] = []

    for idx, tab in enumerate(finder.tables):
        bbox = tuple(float(v) for v in tab.bbox)
        # Prefer per-cell font-aware span extraction so ZapfDingbats -> ₹ works in tables too.
        raw_rows: list[list[str]] = []
        if tab.rows:
            for r in tab.rows:
                row_cells = [
                    _extract_cell_text(page, tuple(c) if c is not None else None, spans_to_text_fn)
                    for c in r.cells
                ]
                if any(row_cells):
                    raw_rows.append(row_cells)
        else:
            for r in tab.extract():
                row_cells = [clean_cell(str(c or "")) for c in r]
                if any(row_cells):
                    raw_rows.append(row_cells)

        if not raw_rows:
            continue

        num_cols = max(len(r) for r in raw_rows)
        # Pad short rows so every row matches header width.
        raw_rows = [r + [""] * (num_cols - len(r)) for r in raw_rows]

        # Cross-page continuation check: first table near top of page with no heading above it.
        continued = False
        if (
            idx == 0
            and prev_page_last_table is not None
            and not has_heading_above_first_table
            and len(prev_page_last_table.headers) == num_cols
            and bbox[1] < page_height * 0.25
            and _looks_like_data_row(raw_rows[0], prev_page_last_table.headers)
        ):
            headers = list(prev_page_last_table.headers)
            data_rows = raw_rows
            continued = True
        else:
            headers = raw_rows[0]
            data_rows = raw_rows[1:]

        extracted.append(
            ExtractedTable(
                page=page_num,
                bbox=bbox,
                headers=headers,
                rows=data_rows,
                continued_from_prev_page=continued,
            )
        )

    return extracted


def format_table_row(headers: list[str], row: list[str]) -> str:
    """Format a single table row as a self-contained sentence pairing column names and values."""
    parts: list[str] = []
    for h, val in zip(headers, row):
        h_clean = h.strip() or "Column"
        v_clean = val.strip()
        if v_clean:
            parts.append(f"{h_clean}: {v_clean}")
    return " | ".join(parts)
