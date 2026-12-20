"""Protocol / SAP section parsing.

Walks a docx in document order and builds a hierarchy:

    document -> sections (headings) -> sub-sections -> content
                                                    |- text paragraphs
                                                    |- tables (XML kept)
                                                    |- figure captions

Every sub-section carries a title and (when present) a sub-title; the vector
index uses them as the primary match text. Chunking is parent/child:

* parent chunk  = a whole (level-1) section
* child  chunk  = a whole sub-section, split further when oversized

Tables inside a sub-section get their own chunk so the RAG can match on the
table markdown and the builder can insert the stored XML verbatim. Figures
are NOT embedded: only their caption/title is indexed (per spec).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..docx_utils import (
    TFL_CAPTION_RE,
    contains_drawing,
    heading_level,
    iter_block_items,
    looks_like_subtitle,
    para_text,
    parse_numbered_heading,
    serialize_element,
    style_name,
    table_to_markdown,
)
from . import metadata

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ContentBlock:
    kind: str          # "text" | "table" | "figure"
    text: str = ""     # prose text, or table markdown
    caption: str = ""  # e.g. "Table 6.2.1: Analysis sets" / figure caption
    xml_b64: str = ""  # serialized w:tbl element (tables only)


@dataclass
class SubSection:
    number: str = ""
    title: str = ""
    subtitle: str = ""
    level: int = 1
    blocks: list[ContentBlock] = field(default_factory=list)
    children: list["SubSection"] = field(default_factory=list)

    @property
    def full_title(self) -> str:
        return f"{self.number} {self.title}".strip()

    def prose(self) -> str:
        return "\n\n".join(b.text for b in self.blocks if b.kind == "text" and b.text)


@dataclass
class ParsedDocument:
    path: str = ""
    doc_type: str = "protocol"          # protocol | sap
    toc: list[dict] = field(default_factory=list)
    toc_method: str = ""
    references: list[dict] = field(default_factory=list)
    references_method: str = ""
    sections: list[SubSection] = field(default_factory=list)

    def all_subsections(self) -> list[SubSection]:
        out: list[SubSection] = []

        def walk(sec):
            out.append(sec)
            for child in sec.children:
                walk(child)

        for sec in self.sections:
            walk(sec)
        return out


# ---------------------------------------------------------------------------
# Region helpers
# ---------------------------------------------------------------------------

def _toc_line_indices(texts: list[str]) -> set[int]:
    """Block indices occupied by the table of contents (heading + entries)."""
    indices: set[int] = set()
    in_toc = False
    seen_entries = False
    for i, text in enumerate(texts):
        stripped = text.strip()
        if not stripped:
            continue
        if not in_toc:
            if metadata.looks_like_toc_heading(stripped):
                in_toc = True
                indices.add(i)
            continue
        if metadata.toc_entry_number(stripped):
            indices.add(i)
            seen_entries = True
        elif seen_entries:
            break  # first non-entry paragraph after entries ends the TOC
    return indices


def _refs_line_indices(texts: list[str]) -> set[int]:
    """Block indices occupied by the references section (to the doc end)."""
    indices: set[int] = set()
    in_refs = False
    for i, text in enumerate(texts):
        stripped = text.strip()
        if not stripped:
            continue
        if not in_refs:
            if metadata.looks_like_refs_heading(stripped):
                in_refs = True
                indices.add(i)
            continue
        indices.add(i)
    return indices


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_source_document(path: str, llm, doc_type: str = "protocol") -> ParsedDocument:
    from docx import Document

    doc = Document(path)
    blocks = list(iter_block_items(doc))
    texts = ["" if hasattr(b, "rows") else para_text(b) for b in blocks]

    parsed = ParsedDocument(path=path, doc_type=doc_type)

    # TOC and references: regex first, LLM fallback.
    try:
        parsed.toc, parsed.toc_method = metadata.extract_toc(texts, llm)
    except ValueError:
        parsed.toc, parsed.toc_method = [], "none"
    try:
        parsed.references, parsed.references_method = metadata.extract_references(texts, llm)
    except ValueError:
        parsed.references, parsed.references_method = [], "none"

    known_numbers = {e["number"] for e in parsed.toc}
    toc_idx = _toc_line_indices(texts)
    refs_idx = _refs_line_indices(texts)

    # Section walk.
    root = SubSection(level=0, title="(root)")
    stack: list[SubSection] = [root]
    pending_caption = ""

    for idx, block in enumerate(blocks):
        if idx in toc_idx or idx in refs_idx:
            pending_caption = ""
            continue
        if hasattr(block, "rows"):  # Table
            md = table_to_markdown(block)
            if md:
                stack[-1].blocks.append(
                    ContentBlock(kind="table", text=md, caption=pending_caption,
                                 xml_b64=serialize_element(block._tbl))
                )
            pending_caption = ""
            continue
        text = para_text(block)
        if not text:
            continue
        level = heading_level(block, known_numbers)
        if level and _is_real_heading(block, text, known_numbers):
            number, title = parse_numbered_heading(text) or ("", text)
            node = SubSection(number=number, title=title, level=max(level, 1))
            while len(stack) > max(level, 1):
                stack.pop()
            stack[-1].children.append(node)
            stack.append(node)
            pending_caption = ""
            continue
        cap = TFL_CAPTION_RE.match(text)
        if cap:
            if cap.group(1).lower().startswith("fig"):
                # Figures: index the caption only, never the image itself.
                stack[-1].blocks.append(
                    ContentBlock(kind="figure", text=text, caption=text)
                )
            else:
                pending_caption = text
            continue
        if contains_drawing(block):
            continue  # protocol/SAP figure images are not embedded
        if looks_like_subtitle(block) and stack[-1].level >= 1 and not stack[-1].blocks:
            stack[-1].subtitle = text
            continue
        stack[-1].blocks.append(ContentBlock(kind="text", text=text))

    parsed.sections = root.children
    return parsed


def _is_real_heading(block, text: str, known_numbers: set[str]) -> bool:
    """Distinguish real headings from stray numbered lines.

    Word heading styles are always trusted. Bare numbered text is trusted
    when the number exists in the parsed TOC, or (no TOC) when the line is
    short and not a sentence.
    """
    if style_name(block).lower().startswith("heading"):
        return True
    parsed = parse_numbered_heading(text)
    if not parsed:
        return False
    number, _title = parsed
    if number in known_numbers:
        return True
    return len(text) <= 120 and not text.endswith(".")
