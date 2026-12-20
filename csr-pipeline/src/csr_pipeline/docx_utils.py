"""python-docx helpers shared by the parsers and the output builder.

Everything docx-specific lives here so the rest of the package can stay
stdlib-clean and unit-testable offline.
"""
from __future__ import annotations

import base64
import re

from docx.document import Document as _Document
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import _Cell, Table
from docx.text.paragraph import Paragraph
from lxml import etree

# A paragraph caption like "Table 14.1.1: Summary of Efficacy" or
# "Figure 15.1.1 Forest Plot" or "Listing 16.2.3 Demographics".
TFL_CAPTION_RE = re.compile(
    r"^\s*(Tables?|Figures?|Listings?)\s+((?:\d+)(?:\.\d+)*)\s*[:.\u2013\u2014-]?\s*(.*)$",
    re.IGNORECASE,
)

_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+(\S.*)$")


def iter_block_items(parent):
    """Yield Paragraphs and Tables in document order."""
    if isinstance(parent, _Document):
        parent_elm = parent.element.body
    elif isinstance(parent, _Cell):
        parent_elm = parent._tc
    else:
        raise ValueError(f"unsupported parent: {type(parent)!r}")
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def para_text(p: Paragraph) -> str:
    return p.text.strip()


def style_name(p: Paragraph) -> str:
    try:
        return (p.style.name if p.style is not None else "") or ""
    except Exception:
        return ""


def heading_level(p: Paragraph, known_numbers: set[str] | None = None) -> int | None:
    """Return heading level (1-based) if the paragraph looks like a heading.

    Detection order:
    1. Word styles ("Heading 1", "Heading 2", "Title" -> level 0 sentinel).
    2. Numbered text "6.1 Primary Endpoints" where "6.1" is a known TOC
       number (strong signal) or a plausible section number.
    """
    name = style_name(p)
    text = para_text(p)
    if not text:
        return None
    if name.lower().startswith("heading"):
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 1
    m = _NUMBERED_HEADING_RE.match(text)
    if m and len(text) <= 160:
        number = m.group(1)
        if known_numbers is None or number in known_numbers:
            return number.count(".") + 1
    return None


def parse_numbered_heading(text: str) -> tuple[str, str] | None:
    """Split "6.1 Primary Endpoints" into ("6.1", "Primary Endpoints")."""
    m = _NUMBERED_HEADING_RE.match(text.strip())
    if not m:
        return None
    return m.group(1), m.group(2).strip()


# -- tables -----------------------------------------------------------------

def table_to_markdown(tbl: Table) -> str:
    """Render a docx table as GitHub-flavoured markdown (RAG text)."""
    try:
        rows = []
        for row in tbl.rows:
            cells = []
            for cell in row.cells:
                cells.append(" ".join(cell.text.split()))
            rows.append(cells)
    except Exception:
        return ""
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header = rows[0]
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * width) + "|"]
    for r in rows[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


# -- XML round-trip -----------------------------------------------------------

def serialize_element(el) -> str:
    """Serialize an oxml element to base64 so it survives storage."""
    xml = etree.tostring(el, encoding="unicode")
    return base64.b64encode(xml.encode("utf-8")).decode("ascii")


def deserialize_element(b64: str):
    """Rebuild an oxml element from its base64 serialization."""
    xml = base64.b64decode(b64.encode("ascii")).decode("utf-8")
    return parse_xml(xml)


# -- figures -----------------------------------------------------------------

def contains_drawing(p: Paragraph) -> bool:
    return bool(p._p.findall(".//" + qn("w:drawing")))


def extract_images(p: Paragraph, doc) -> list[dict]:
    """Return image blobs referenced by a paragraph.

    We store the binary and the original extent (EMU) rather than the raw
    drawing XML: copying w:drawing XML between documents carries relationship
    ids that do not exist in the target document, which silently breaks the
    image. Re-adding the blob via python-docx re-creates the relationship.
    """
    images = []
    for drawing in p._p.findall(".//" + qn("w:drawing")):
        blip = drawing.find(".//" + qn("a:blip"))
        if blip is None:
            continue
        rid = blip.get(qn("r:embed"))
        if not rid:
            continue
        try:
            part = doc.part.related_parts[rid]
        except KeyError:
            continue
        extent = drawing.find(".//" + qn("wp:extent"))
        cx = int(extent.get("cx", "0")) if extent is not None else 0
        cy = int(extent.get("cy", "0")) if extent is not None else 0
        images.append({"blob": part.blob, "cx": cx, "cy": cy})
    return images


def looks_like_subtitle(p: Paragraph) -> bool:
    """A short lead-in line under a heading treated as the sub-title."""
    text = para_text(p)
    if not text or len(text) > 160 or heading_level(p) is not None:
        return False
    if TFL_CAPTION_RE.match(text):
        return False
    name = style_name(p).lower()
    if "subtitle" in name or "sub title" in name:
        return True
    runs = [r for r in p.runs if r.text.strip()]
    if runs and all(r.bold for r in runs if r.bold is not None) and any(r.bold for r in runs):
        return True
    if runs and any(r.italic for r in runs if r.italic is not None):
        return True
    return text.endswith(":")
