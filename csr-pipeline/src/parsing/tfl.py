"""TFL (tables / figures / listings) parsing.

For every docx in the ``tables/``, ``figures/`` and ``listings/`` folders:

* Tables are saved with (1) a table number and (2) a table title.
* A file may contain several tables. A captioned table whose number is
  deeper than the previous main number (e.g. 14.1.1.2 under 14.1.1) is a
  sub-table, stored with main number/title + sub number/title. Uncaptioned
  tables following a main table are treated as sub-tables with generated
  part numbers.
* RAG matching uses ONLY the number + title/sub-title (the markdown body
  is stored for authoring context but is not what the index matches on).
* Table/listing XML elements are stored verbatim for direct insertion.
* Figures are stored as image blobs + caption; insertion re-attaches the
  binary (raw w:drawing XML is not copyable across documents).
"""
from __future__ import annotations

import base64

from ..docx_utils import (
    TFL_CAPTION_RE,
    contains_drawing,
    extract_images,
    iter_block_items,
    para_text,
    serialize_element,
    table_to_markdown,
)


def _depth(number: str) -> int:
    return number.count(".") + 1


def parse_tfl_document(path: str, category: str) -> list[dict]:
    """Parse one TFL docx into a list of plain records.

    ``category`` is "tables" | "figures" | "listings".
    """
    from docx import Document

    doc = Document(path)
    category = category.lower()

    if category == "figures":
        return _parse_figures(doc, path)

    kind_main, kind_sub = ("tfl_table", "tfl_subtable")
    if category == "listings":
        kind_main, kind_sub = ("tfl_listing", "tfl_sublisting")
    return _parse_tabular(doc, path, category, kind_main, kind_sub)


# ---------------------------------------------------------------------------
# Tables / listings
# ---------------------------------------------------------------------------

def _parse_tabular(doc, path: str, category: str, kind_main: str, kind_sub: str) -> list[dict]:
    blocks = list(iter_block_items(doc))
    records: list[dict] = []
    main: dict | None = None          # last main table record
    pending: dict | None = None       # {"number","title","role"} from caption
    sub_counter = 0

    for block in blocks:
        if hasattr(block, "rows"):  # a table
            md = table_to_markdown(block)
            xml_b64 = serialize_element(block._tbl)
            if pending is not None:
                num, title, role = pending["number"], pending["title"], pending["role"]
                pending = None
                if role == "sub" and main is not None:
                    sub_counter += 1
                    records.append(_record(
                        kind=kind_sub, path=path, category=category,
                        number=num, title=title, xml_b64=xml_b64, markdown=md,
                        parent_number=main["number"], parent_title=main["title"],
                    ))
                else:
                    sub_counter = 0
                    main = _record(
                        kind=kind_main, path=path, category=category,
                        number=num, title=title, xml_b64=xml_b64, markdown=md,
                    )
                    records.append(main)
            elif main is not None:
                # Uncaptioned table after a main table -> generated sub-table.
                sub_counter += 1
                sub_title = _first_row_title(block) or f"Part {sub_counter}"
                records.append(_record(
                    kind=kind_sub, path=path, category=category,
                    number=f"{main['number']}.{sub_counter}", title=sub_title,
                    xml_b64=xml_b64, markdown=md,
                    parent_number=main["number"], parent_title=main["title"],
                ))
            else:
                # Table with no caption at all: synthesize a main record.
                main = _record(
                    kind=kind_main, path=path, category=category,
                    number="0", title=_first_row_title(block) or path,
                    xml_b64=xml_b64, markdown=md,
                )
                records.append(main)
            continue

        text = para_text(block)
        if not text:
            continue
        cap = TFL_CAPTION_RE.match(text)
        if cap:
            number = cap.group(2)
            title = cap.group(3).strip().rstrip(":.")
            # Deeper number than the current main -> sub-table caption.
            is_sub = main is not None and _depth(number) > _depth(main["number"])
            pending = {"number": number, "title": title,
                       "role": "sub" if is_sub else "main"}

    return records


def _first_row_title(block) -> str:
    """Best-effort title for an uncaptioned sub-table: its first row."""
    try:
        cells = [c.text.strip() for c in block.rows[0].cells]
        text = " ".join(c for c in cells if c)
        return text[:80]
    except Exception:
        return ""


def _record(*, kind, path, category, number, title, xml_b64, markdown,
            parent_number="", parent_title="") -> dict:
    label = {"tfl_table": "Table", "tfl_subtable": "Table",
             "tfl_listing": "Listing", "tfl_sublisting": "Listing"}.get(kind, "Table")
    caption = f"{label} {number}: {title}" if title else f"{label} {number}"
    return {
        "kind": kind,
        "doc_name": path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
        "number": number,
        "title": title,
        "caption": caption,
        "match_text": caption,             # RAG matches number + title only
        "text": markdown or caption,       # stored for authoring context
        "xml_b64": xml_b64,
        "parent_number": parent_number,
        "parent_title": parent_title,
        "category": category,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _parse_figures(doc, path: str) -> list[dict]:
    """Collect drawings and pair each with its nearest Figure caption.

    Captions usually precede the drawing; when a drawing has no preceding
    caption we fall back to the nearest following one.
    """
    blocks = list(iter_block_items(doc))
    doc_name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]

    items: list[dict] = []  # {"type": "caption"|"drawing", ...}
    for block in blocks:
        if hasattr(block, "rows"):
            continue
        text = para_text(block)
        cap = TFL_CAPTION_RE.match(text) if text else None
        if cap and cap.group(1).lower().startswith("fig"):
            items.append({"type": "caption", "number": cap.group(2),
                         "title": cap.group(3).strip().rstrip(":.")})
        elif contains_drawing(block):
            for img in extract_images(block, doc):
                items.append({
                    "type": "drawing",
                    "image_b64": base64.b64encode(img["blob"]).decode("ascii"),
                    "width_emu": img["cx"],
                    "height_emu": img["cy"],
                })

    records: list[dict] = []
    for i, item in enumerate(items):
        if item["type"] != "drawing":
            continue
        caption = _nearest_caption(items, i)
        if caption:
            number, title = caption["number"], caption["title"]
            display = f"Figure {number}: {title}"
        else:
            number, title, display = "", "", "Figure (no caption)"
        records.append({
            "kind": "tfl_figure",
            "doc_name": doc_name,
            "number": number,
            "title": title,
            "caption": display,
            "match_text": f"Figure {number} {title}".strip(),
            "text": display,
            "image_b64": item["image_b64"],
            "width_emu": item["width_emu"],
            "height_emu": item["height_emu"],
            "xml_b64": "",
            "parent_number": "",
            "parent_title": "",
            "category": "figures",
        })
    return records


def _nearest_caption(items: list[dict], drawing_index: int) -> dict | None:
    """Nearest preceding Figure caption, else nearest following one."""
    for j in range(drawing_index - 1, -1, -1):
        if items[j]["type"] == "caption":
            return items[j]
    for j in range(drawing_index + 1, len(items)):
        if items[j]["type"] == "caption":
            return items[j]
    return None
