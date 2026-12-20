"""Chunk model, parent/child chunk building and text splitting.

Chunk kinds:

* ``section``       - parent chunk: a whole level-1 section
* ``subsection``    - child chunk: a whole sub-section (split if oversized)
* ``table``         - a table inside a sub-section (XML kept for insertion)
* ``figure``        - a figure caption from protocol/SAP (image NOT kept)
* ``tfl_table`` / ``tfl_subtable`` / ``tfl_listing`` / ``tfl_sublisting``
* ``tfl_figure``    - image blob + caption, insertable

``match_text`` is what gets embedded: titles/sub-titles first, plus table
markdown for in-document tables, and ONLY number+title for TFL records.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field, asdict


@dataclass
class Chunk:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    doc_type: str = ""        # protocol | sap | tfl
    doc_name: str = ""
    kind: str = ""
    number: str = ""
    title: str = ""
    subtitle: str = ""
    parent_id: str = ""
    match_text: str = ""      # embedded text
    text: str = ""            # stored text (context / markdown)
    xml_b64: str = ""         # serialized w:tbl for direct insertion
    meta: dict = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)

    def label(self) -> str:
        where = {"protocol": "Protocol", "sap": "SAP", "tfl": "TFL"}.get(self.doc_type, self.doc_type)
        head = " ".join(x for x in (self.number, self.title) if x)
        return f"[{where}] {head}" if head else f"[{where}]"

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "Chunk":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # noqa
        return cls(**{k: v for k, v in data.items() if k in known})


# -- splitting ---------------------------------------------------------------

def split_text(text: str, max_chars: int) -> list[str]:
    """Split a long sub-section into parts at paragraph boundaries."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    parts: list[str] = []
    current = ""
    for para in re.split(r"\n{2,}", text):
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                parts.append(current)
            if len(para) <= max_chars:
                current = para
            else:
                # Single oversized paragraph: hard-wrap on sentence or word.
                current = ""
                for sentence in re.split(r"(?<=[.!?])\s+", para):
                    if len(current) + len(sentence) + 1 <= max_chars:
                        current = f"{current} {sentence}".strip()
                    else:
                        if current:
                            parts.append(current)
                        if len(sentence) <= max_chars:
                            current = sentence
                        else:
                            words = sentence.split(" ")
                            current = ""
                            for word in words:
                                if len(current) + len(word) + 1 <= max_chars:
                                    current = f"{current} {word}".strip()
                                else:
                                    parts.append(current)
                                    current = word
                if current:
                    parts.append(current)
                current = ""
    if current:
        parts.append(current)
    return parts


# -- chunk builders ------------------------------------------------------------

def chunks_from_parsed_doc(parsed, doc_type: str, max_child_chars: int) -> list[Chunk]:
    """Build parent + child + table + figure chunks from a ParsedDocument."""
    chunks: list[Chunk] = []
    for section in parsed.sections:
        parent = Chunk(
            doc_type=doc_type,
            doc_name=_doc_name(parsed.path),
            kind="section",
            number=section.number,
            title=section.title,
            subtitle=section.subtitle,
            match_text=f"{section.number} {section.title} {section.subtitle}".strip(),
            text=section.prose()[:8000],
        )
        chunks.append(parent)
        for sub in section.children:
            _add_subtree(parent, sub, doc_type, parsed, max_child_chars, chunks)
    return chunks


def _add_subtree(parent: Chunk, sub, doc_type: str, parsed, max_child_chars: int,
                 chunks: list[Chunk]) -> None:
    name = _doc_name(parsed.path)
    child = Chunk(
        doc_type=doc_type,
        doc_name=name,
        kind="subsection",
        number=sub.number,
        title=sub.title,
        subtitle=sub.subtitle,
        parent_id=parent.id,
        match_text=f"{sub.number} {sub.title} {sub.subtitle}".strip(),
        text=sub.prose(),
    )
    chunks.append(child)

    # Oversized sub-section: split into smaller child bits.
    if len(child.text) > max_child_chars:
        for i, part in enumerate(split_text(child.text, max_child_chars), start=1):
            chunks.append(Chunk(
                doc_type=doc_type, doc_name=name, kind="subsection",
                number=sub.number, title=sub.title,
                subtitle=f"{sub.subtitle} (part {i})".strip() if sub.subtitle else f"part {i}",
                parent_id=child.id,
                match_text=f"{sub.number} {sub.title} {sub.subtitle} part {i}".strip(),
                text=part,
                meta={"part": i},
            ))

    # Tables: own chunk, XML kept, matched on title/sub-title/table markdown.
    for block in sub.blocks:
        if block.kind == "table":
            chunks.append(Chunk(
                doc_type=doc_type, doc_name=name, kind="table",
                number=sub.number, title=block.caption or sub.title,
                subtitle=sub.subtitle,
                parent_id=child.id,
                match_text=" ".join(
                    x for x in (sub.full_title, sub.subtitle, block.caption, block.text)
                    if x
                ),
                text=block.text,
                xml_b64=block.xml_b64,
                meta={"caption": block.caption},
            ))
        elif block.kind == "figure":
            chunks.append(Chunk(
                doc_type=doc_type, doc_name=name, kind="figure",
                title=block.caption,
                parent_id=child.id,
                match_text=block.caption,
                text=block.caption,
            ))

    for grandchild in sub.children:
        _add_subtree(parent, grandchild, doc_type, parsed, max_child_chars, chunks)


def chunks_from_tfl_records(records: list[dict]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for rec in records:
        chunks.append(Chunk(
            doc_type="tfl",
            doc_name=rec.get("doc_name", ""),
            kind=rec["kind"],
            number=rec.get("number", ""),
            title=rec.get("title", ""),
            match_text=rec.get("match_text", ""),
            text=rec.get("text", ""),
            xml_b64=rec.get("xml_b64", ""),
            meta={k: v for k, v in rec.items()
                  if k in ("caption", "parent_number", "parent_title", "category",
                           "image_b64", "width_emu", "height_emu")},
        ))
    return chunks


def _doc_name(path: str) -> str:
    return path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
