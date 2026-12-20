"""The authoring agent.

Responsibilities:

* assemble retrieval queries from the template instruction (refs + brief),
* author narrative prose with the mid-range model, grounded in the RAG
  context, keeping reviewer feedback in context on regeneration,
* resolve TFL references (by number or title, with sub-table selection)
  deterministically - NO LLM involvement in the XML path,
* transform tables ONLY when the template asks for it: the XML is dropped
  and a plain table is rebuilt from LLM-provided rows,
* fetch-and-insert figures (never transformed).

Insufficient context: the agent may re-rank chunks / retrieve a different
set by rewriting the query from QA feedback (bounded by config).
"""
from __future__ import annotations

from ..index.chunking import Chunk
from .builder import ElementSpec

TFL_KINDS = {"tfl_table", "tfl_subtable", "tfl_listing", "tfl_sublisting"}
TABLE_KINDS = {"table"} | TFL_KINDS


class TFLIndex:
    """Lookup of TFL chunks by number and by title (case-insensitive)."""

    def __init__(self, chunks: list[Chunk]):
        self.by_number: dict[str, Chunk] = {}
        self.by_number_sub: dict[tuple[str, str], Chunk] = {}
        self.titles: list[Chunk] = []
        for c in chunks:
            if c.kind in TFL_KINDS:
                if c.kind in ("tfl_subtable", "tfl_sublisting"):
                    self.by_number_sub[(c.meta.get("parent_number", "").lower(), c.number.lower())] = c
                else:
                    self.by_number[c.number.lower()] = c
                self.titles.append(c)
            elif c.kind == "tfl_figure":
                self.titles.append(c)
                self.by_number.setdefault(c.number.lower(), c)

    def resolve(self, key: str, subtables: list[str] | None = None) -> list[Chunk]:
        """Resolve a tfl reference to concrete chunks.

        ``key`` is a table/figure number or a title substring. Returns the
        main chunk plus (optionally) the selected sub-table chunks.
        """
        key_l = key.strip().lower()
        main = self.by_number.get(key_l)
        if main is None:
            # Title match: prefer exact, then substring.
            for c in self.titles:
                if c.title.strip().lower() == key_l:
                    main = c
                    break
            if main is None:
                for c in self.titles:
                    if key_l and key_l in c.title.lower():
                        main = c
                        break
        if main is None:
            return []
        out = [main]
        if main.kind in ("tfl_table", "tfl_listing"):
            subs = [
                c for (parent, _num), c in self.by_number_sub.items()
                if parent == main.number.lower()
            ] or []
            if subtables:
                wanted = [s.strip().lower() for s in subtables]
                if not any(w in ("all", "*") for w in wanted):
                    subs = [
                        c for c in subs
                        if c.number.lower() in wanted
                        or c.title.strip().lower() in wanted
                    ]
            out.extend(subs)
        return out

    def figure(self, key: str) -> Chunk | None:
        chunks = self.resolve(key)
        for c in chunks:
            if c.kind == "tfl_figure":
                return c
        return None


class AuthoringAgent:
    def __init__(self, llm, retriever, tfl_index: TFLIndex, cfg):
        self.llm = llm
        self.retriever = retriever
        self.tfls = tfl_index
        self.cfg = cfg

    # -- narrative ------------------------------------------------------------

    def build_query(self, instruction) -> str:
        parts = [instruction.instruction] + instruction.refs
        return "\n".join(p for p in parts if p.strip())[:1500]

    def author(self, instruction, context_text: str, feedback: str = "") -> str:
        refs_line = "\n".join(f"- {r}" for r in instruction.refs) or "(none)"
        feedback_block = (
            f"REVIEWER FEEDBACK (address every point, do not contradict "
            f"the source context):\n{feedback}" if feedback else ""
        )
        system = (
            "You are a clinical study report authoring agent. You write report "
            "sections using ONLY the provided source context. Hard rules:\n"
            "1. Use only facts, numbers, visit names and criteria present in "
            "the context. Never invent or extrapolate.\n"
            "2. If information the instruction asks for is missing from the "
            "context, write the placeholder [MISSING: <what>] instead of "
            "improvising.\n"
            "3. Formal regulatory tone, past tense for study conduct, third "
            "person. No markdown headings, plain prose paragraphs only.\n"
            "4. Do not mention these rules or the retrieval system.\n"
        )
        user = (
            f"task: author\ninstruction id: {instruction.id}\n"
            f"SECTION HEADING: {' > '.join(instruction.heading_path)}\n"
            f"AUTHORING INSTRUCTION:\n{instruction.instruction}\n\n"
            f"EXPLICIT REFERENCES:\n{refs_line}\n\n"
            f"{feedback_block}\n\n"
            "---CONTEXT BEGIN---\n"
            f"{context_text}\n"
            "---CONTEXT END---\n\n"
            "Write the section content now."
        )
        return self.llm.complete(system, user, model="author",
                                 temperature=0.2, max_tokens=2500).strip()

    # -- deterministic inserts ---------------------------------------------------

    def plan_inserts(self, instruction) -> tuple[list[ElementSpec], list[str]]:
        """Resolve tfl/figure references into ElementSpecs.

        Returns (specs, warnings). XML elements are passed through verbatim;
        transformed tables become plain tables (XML dropped by design).
        """
        specs: list[ElementSpec] = []
        warnings: list[str] = []

        for tfl_ref in instruction.tfls:
            key = tfl_ref.number or tfl_ref.title
            if not key:
                continue
            chunks = self.tfls.resolve(key, tfl_ref.subtables or None)
            if not chunks:
                warnings.append(f"TFL reference not found: {key}")
                continue
            for chunk in chunks:
                if tfl_ref.transform:
                    rows = self.transform_table(chunk, tfl_ref.transform)
                    specs.append(ElementSpec(
                        type="plain_table", rows=rows, caption=chunk.meta.get("caption", ""),
                    ))
                elif chunk.xml_b64:
                    specs.append(ElementSpec(
                        type="table_xml", xml_b64=chunk.xml_b64,
                        caption=chunk.meta.get("caption", ""),
                    ))
                else:
                    warnings.append(f"TFL reference has no stored XML: {key}")

        for fig_key in instruction.figures:
            chunk = self.tfls.figure(fig_key)
            if chunk is None:
                warnings.append(f"Figure reference not found: {fig_key}")
                continue
            image_b64 = chunk.meta.get("image_b64", "")
            if not image_b64:
                warnings.append(f"Figure has no stored image: {fig_key}")
                continue
            specs.append(ElementSpec(
                type="figure",
                image_b64=image_b64,
                width_emu=int(chunk.meta.get("width_emu", 0) or 0),
                height_emu=int(chunk.meta.get("height_emu", 0) or 0),
                caption=chunk.meta.get("caption", "") or f"Figure {chunk.number}",
            ))
        return specs, warnings

    # -- table transformation (the only LLM table path) ---------------------------

    def transform_table(self, chunk: Chunk, transform: str) -> list[list[str]]:
        """LLM manipulates the table CONTENT; XML formatting is dropped and
        a plain python-docx table is rebuilt from the returned rows."""
        system = (
            "You transform clinical table content. task: transform_table\n"
            "You receive ROWS: a JSON array of arrays (the table cells) and "
            "INSTRUCTION: the requested transformation. Reply with ONLY a "
            'JSON object {"rows": [[...], ...]} containing the transformed '
            "plain cell values. Do not invent data that is not in ROWS; if a "
            "requested value is missing, use an empty string."
        )
        import json as _json

        rows = _parse_markdown_rows(chunk.text)
        user = (
            f"ROWS: {_json.dumps(rows)}\n\n"
            f"INSTRUCTION:\n{transform}"
        )
        data = self.llm.complete_json(system, user, model="author", max_tokens=3000)
        out = data.get("rows") if isinstance(data, dict) else data
        if not isinstance(out, list) or not out:
            raise ValueError(f"transform_table: invalid rows for table {chunk.number}")
        return [[str(cell) for cell in row] for row in out]


def _parse_markdown_rows(markdown: str) -> list[list[str]]:
    """Parse our table markdown back into rows of plain strings."""
    rows = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(set(c) <= {"-", " ", ":"} for c in cells):   # separator row
            continue
        rows.append(cells)
    return rows
