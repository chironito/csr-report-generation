"""Read a template docx and split it into (a) the skeleton and (b) instructions.

The template docx contains the report structure as headings, with one or
more fenced instruction blocks (see ``template/spec.py``) under each
heading. This module:

* walks the template body in document order,
* records the heading path/index at each instruction block,
* records the dominant body paragraph style (reused for authored prose),
* produces the list of TemplateInstruction objects bound to heading indices.

``parse_template_stream`` is a pure function over (text, style) pairs so the
heading-binding logic is unit-testable without python-docx; ``parse_template``
is the docx adapter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .spec import block_to_instruction, find_blocks

# Headings may rely on Word styles or on numbered titles ("3.12 Results").
NUMBERED_TITLE_RE = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+\S")


def is_template_heading_text(text: str, style: str) -> bool:
    name = (style or "").lower()
    if name.startswith("heading") or name in ("title", "subtitle"):
        return True
    text = text.strip()
    return bool(NUMBERED_TITLE_RE.match(text)) and len(text) <= 160


def is_template_heading(paragraph) -> bool:
    from ..docx_utils import para_text, style_name

    return is_template_heading_text(para_text(paragraph), style_name(paragraph))


@dataclass
class TemplateModel:
    path: str = ""
    instructions: list = field(default_factory=list)   # TemplateInstruction
    heading_count: int = 0
    body_style: str = "Normal"
    caption_style: str = ""


# ---------------------------------------------------------------------------
# Pure core
# ---------------------------------------------------------------------------

def parse_template_stream(paragraphs: list[tuple[str, str]]) -> TemplateModel:
    """Parse a (text, style) stream into bound instructions.

    ``paragraphs`` is a list of (paragraph_text, style_name) in document
    order. Blocks are bound to the heading that precedes them.
    """
    model = TemplateModel()
    heading_path: list[str] = []
    heading_index = -1
    texts: list[str] = []
    para_heading: list[int] = []
    offsets: list[int] = []

    for text, style in paragraphs:
        text = text.strip()
        offsets.append(sum(len(t) + 1 for t in texts))
        texts.append(text)
        para_heading.append(heading_index)
        if text and is_template_heading_text(text, style):
            heading_index += 1
            para_heading[-1] = heading_index
            heading_path.append(text)

    full_text = "\n".join(texts)
    for (start, _end, body) in find_blocks(full_text):
        # Which paragraph does the block start in? -> heading under the block.
        heading_at_block = -1
        for i, off in enumerate(offsets):
            if off <= start:
                heading_at_block = para_heading[i]
            else:
                break
        path_at_block = heading_path[: heading_at_block + 1]
        model.instructions.append(
            block_to_instruction(body, path_at_block, heading_at_block, raw=body)
        )

    model.heading_count = heading_index + 1
    style_counts: dict[str, int] = {}
    for text, style in paragraphs:
        name = (style or "").strip()
        if text.strip() and name and not is_template_heading_text(text.strip(), name):
            if not name.lower().startswith("heading"):
                style_counts[name] = style_counts.get(name, 0) + 1
    if style_counts:
        model.body_style = max(style_counts.items(), key=lambda kv: kv[1])[0]
    return model


# ---------------------------------------------------------------------------
# docx adapters
# ---------------------------------------------------------------------------

def parse_template(path: str) -> TemplateModel:
    from docx import Document

    from ..docx_utils import iter_block_items, para_text, style_name

    doc = Document(path)
    stream = [
        (para_text(b), style_name(b))
        for b in iter_block_items(doc)
        if not hasattr(b, "rows")
    ]
    model = parse_template_stream(stream)
    model.path = path
    return model


def strip_to_skeleton(template_path: str, output_path: str, body_style_out: dict) -> None:
    """Copy the template and remove all body content except headings.

    Keeps: headings (title/sub-title structure), headers and footers (they
    live in separate document parts and are untouched). Removes: body text,
    tables, figures. The authoring agent inserts XML elements under the
    appropriate headings afterwards.
    """
    import shutil

    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.text.paragraph import Paragraph

    from ..docx_utils import para_text, style_name

    shutil.copyfile(template_path, output_path)
    doc = Document(output_path)
    body = doc.element.body

    style_counts: dict[str, int] = {}

    for child in list(body.iterchildren()):
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para_text(para)
            if is_template_heading(para) and text:
                continue
            if text:
                name = style_name(para) or "Normal"
                if not name.lower().startswith("heading"):
                    style_counts[name] = style_counts.get(name, 0) + 1
            body.remove(child)
        elif isinstance(child, CT_Tbl):
            body.remove(child)
        # sectPr and anything else (e.g. bookmarks) are kept.

    if style_counts:
        body_style_out["body_style"] = max(style_counts.items(), key=lambda kv: kv[1])[0]
    doc.save(output_path)
