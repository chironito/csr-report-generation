"""Template instruction format (spec + parser).

The template is a normal docx report skeleton whose headings define the
output structure. Under each heading the author writes one or more fenced
instruction blocks:

    {{#csr-instruction
    id: results-primary
    refs:
      - 6.1 Primary Endpoints
      - "Analysis populations defined in the SAP"
    tfls:
      - number: "14.1.1"
        subtables: 14.1.1.1, 14.1.1.2
      - title: Summary of Efficacy
    figures:
      - 15.1.1 Primary Efficacy Forest Plot
    transform: Only per-visit rows, visits as columns
    instruction: |
      Write 3-5 paragraphs summarising the primary efficacy results.
      Reference the analysis populations from the SAP.
    #}}

Rules:

* ``id``        - optional; auto-generated from the heading when absent.
* ``refs``      - free-text references: exact section titles/sub-titles OR
                  descriptions of what is wanted. Used for retrieval and
                  reranking.
* ``tfls``      - tables/listings to insert, by number OR title. Each item
                  may carry ``subtables`` (comma list, or ``all``) and a
                  ``transform`` (LLM manipulation; XML is dropped and a
                  plain table is rebuilt from LLM rows).
* ``figures``   - figures to insert by number or title. Fetch-and-insert
                  only; no transformation is possible.
* ``transform`` - top-level transform applied to every tfl of the block.
* ``instruction``- the authoring brief for the narrative. When a block has
                  tfls/figures but no instruction, it is insert-only and no
                  LLM authors prose for it.
* A block with only ``instruction`` (no tfls/figures) is pure narrative.

The parser is line-based and dependency-free. Fields may appear in any
order; unknown fields are preserved in ``extra``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

FENCE_OPEN_RE = re.compile(r"\{\{#\s*csr-instruction\b")
FENCE_CLOSE_RE = re.compile(r"#\}\}")
TOP_LEVEL_KEY_RE = re.compile(r"^([a-z_][a-z0-9_]*):(.*)$")
LIST_ITEM_RE = re.compile(r"^\s*-\s+(.*)$")
KNOWN_KEYS = {"id", "kind", "refs", "tfls", "figures", "transform", "instruction", "notes"}


@dataclass
class TFLRef:
    """One table/listing reference inside a template block."""

    number: str = ""
    title: str = ""
    subtables: list[str] = field(default_factory=list)   # [] -> main table only
    transform: str = ""

    def key(self) -> str:
        return (self.number or self.title).strip().lower()


@dataclass
class TemplateInstruction:
    id: str = ""
    heading_path: list[str] = field(default_factory=list)
    heading_index: int = -1          # ordinal of the heading this block lives under
    instruction: str = ""
    refs: list[str] = field(default_factory=list)
    tfls: list[TFLRef] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    transform: str = ""
    extra: dict = field(default_factory=dict)
    raw: str = ""

    @property
    def is_insert_only(self) -> bool:
        return not self.instruction.strip() and bool(self.tfls or self.figures)

    @property
    def is_narrative(self) -> bool:
        return bool(self.instruction.strip())


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _split_list_value(value: str) -> list[str]:
    return [_strip_quotes(v) for v in re.split(r"[,;]", value) if v.strip()]


def parse_block_body(body: str) -> dict:
    """Parse the text between the fences into a plain dict."""
    lines = [ln.rstrip() for ln in body.splitlines()]
    fields: dict = {}
    extra: dict = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m = TOP_LEVEL_KEY_RE.match(line.strip())
        if not m:
            # Continuation of the previous field: append to the last string
            # field, or to the last refs/figures list.
            stripped = line.strip()
            for key in reversed(list(fields.keys())):
                val = fields[key]
                if isinstance(val, str):
                    fields[key] = (val + " " + stripped).strip()
                    break
                if isinstance(val, list) and key in ("refs", "figures"):
                    val.append(_strip_quotes(stripped))
                    break
            i += 1
            continue
        key, inline = m.group(1), m.group(2).strip()
        if key == "instruction" or (inline == "|" or inline == ">"):
            # Multiline value: consume until the next top-level key or EOF.
            text_lines: list[str] = []
            if inline not in ("|", ">", ""):
                text_lines.append(_strip_quotes(inline))
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if TOP_LEVEL_KEY_RE.match(nxt) and not LIST_ITEM_RE.match(nxt):
                    break
                if nxt == "#}}" or nxt.startswith("#}}"):
                    break
                text_lines.append(lines[j].strip())
                j += 1
            target = fields if key in KNOWN_KEYS else extra
            target[key] = "\n".join(text_lines).strip()
            i = j
            continue
        if inline:
            value = _strip_quotes(inline)
            if key in ("refs", "figures", "subtables"):
                fields[key] = _split_list_value(inline)
            elif key in KNOWN_KEYS:
                fields[key] = value
            else:
                extra[key] = value
            i += 1
            continue
        # key: with nothing after -> list value expected.
        j = i + 1
        items: list = []
        current_map: dict | None = None
        while j < len(lines):
            nxt = lines[j]
            stripped = nxt.strip()
            lm = LIST_ITEM_RE.match(nxt)
            if lm:
                item = lm.group(1).strip()
                km = TOP_LEVEL_KEY_RE.match(item)
                if km and key == "tfls":
                    current_map = {km.group(1): _strip_quotes(km.group(2))}
                    items.append(current_map)
                else:
                    if _strip_quotes(item):
                        items.append(_strip_quotes(item))
                    current_map = None
                j += 1
                continue
            if not stripped:
                j += 1
                continue
            if current_map is not None:
                km = TOP_LEVEL_KEY_RE.match(stripped)
                if km and km.group(1) in ("subtables", "transform", "number", "title"):
                    k2, v2 = km.group(1), km.group(2).strip()
                    current_map[k2] = (_split_list_value(v2) if k2 == "subtables"
                                       else _strip_quotes(v2))
                    j += 1
                    continue
            break
        fields[key] = items
        i = j
    fields["_extra"] = extra
    return fields


def block_to_instruction(body: str, heading_path: list[str], heading_index: int,
                          raw: str = "") -> TemplateInstruction:
    fields = parse_block_body(body)
    tfls: list[TFLRef] = []
    for item in fields.get("tfls", []):
        if isinstance(item, str):
            tfls.append(TFLRef(number=_number_or_title(item)))
        elif isinstance(item, dict):
            sub = item.get("subtables", [])
            if isinstance(sub, str):
                sub = _split_list_value(sub)
            tfls.append(
                TFLRef(
                    number=str(item.get("number", "")).strip(),
                    title=str(item.get("title", "")).strip(),
                    subtables=[str(s).strip() for s in sub],
                    transform=str(item.get("transform", "")).strip(),
                )
            )
    block_transform = str(fields.get("transform", "")).strip()
    for t in tfls:
        if not t.transform:
            t.transform = block_transform
    inst = TemplateInstruction(
        id=str(fields.get("id", "")).strip() or _auto_id(heading_path, heading_index),
        heading_path=list(heading_path),
        heading_index=heading_index,
        instruction=str(fields.get("instruction", "")).strip(),
        refs=[str(r) for r in fields.get("refs", [])],
        tfls=tfls,
        figures=[str(f) for f in fields.get("figures", [])],
        transform=block_transform,
        extra=fields.get("_extra", {}) or {},
        raw=raw or body,
    )
    return inst


def _number_or_title(value: str) -> str:
    """A bare tfl item is a number when it looks like one, else a title."""
    v = value.strip()
    if re.match(r"^(?:\d+(?:\.\d+)*)$", v):
        return v
    return v


def _auto_id(heading_path: list[str], heading_index: int) -> str:
    base = heading_path[-1] if heading_path else f"heading-{heading_index}"
    base = re.sub(r"^[0-9.\s]+", "", base)  # drop leading "6.1 " numbering
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-") or "section"
    return f"{slug}-{max(heading_index, 0) + 1}"


def find_blocks(text: str) -> list[tuple[int, int, str]]:
    """Find complete fenced blocks in running text.

    Returns [(start_offset, end_offset, body)].
    """
    blocks = []
    pos = 0
    while True:
        m = FENCE_OPEN_RE.search(text, pos)
        if not m:
            break
        start = m.end()
        close = FENCE_CLOSE_RE.search(text, start)
        if not close:
            break
        blocks.append((m.start(), close.end(), text[start:close.start()]))
        pos = close.end()
    return blocks
