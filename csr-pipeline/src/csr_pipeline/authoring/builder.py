"""Output docx construction.

The output report starts as a copy of the template with all body content
removed (titles, sub-titles, headers and footers retained - see
``template/parser.strip_to_skeleton``). The builder then inserts authored
elements under the appropriate headings:

* prose paragraphs (created with python-docx and moved into position),
* source tables: the stored w:tbl XML is deserialized and deep-inserted
  together with its caption paragraph - the LLM never touches the XML,
* transformed tables: plain python-docx tables built from LLM rows,
* figures: stored image blobs re-attached via python-docx (relationship
  IDs are recreated, which raw XML copying cannot do), with caption.

Elements are created at the end of the body via the python-docx API and
then moved into place with lxml ``addnext`` (lxml moves nodes, it never
copies them, so the is safe).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

from ..docx_utils import deserialize_element, para_text
from ..template.parser import is_template_heading


@dataclass
class ElementSpec:
    """One insertable element.

    type: "para" | "table_xml" | "plain_table" | "figure" | "note"
    """

    type: str
    text: str = ""                    # para text / note text
    xml_b64: str = ""                 # table_xml: serialized w:tbl
    caption: str = ""                 # caption placed above tables/figures
    rows: list = field(default_factory=list)   # plain_table: list[list[str]]
    image_b64: str = ""               # figure: image blob
    width_emu: int = 0
    height_emu: int = 0
    style: str = ""


class OutputBuilder:
    def __init__(self, doc, body_style: str = "Normal"):
        """``doc`` is an open python-docx Document (the stripped skeleton)."""
        self.doc = doc
        self.body_style = body_style or "Normal"
        # Headings in skeleton order == template heading indices.
        from ..docx_utils import iter_block_items

        self.headings = [
            b for b in iter_block_items(doc)
            if not hasattr(b, "rows") and is_template_heading(b) and para_text(b)
        ]
        # Cursor per heading: successive insertions under the same heading
        # append after the previous insertion, preserving template order.
        self._cursors: dict[int, object] = {}

    # ------------------------------------------------------------------
    def insert(self, heading_index: int, elements: list[ElementSpec]) -> None:
        """Insert elements directly under the given heading."""
        if heading_index < 0 or heading_index >= len(self.headings):
            ref = None  # no bound heading: append at the end of the body
        else:
            ref = self._cursors.get(heading_index) or self.headings[heading_index]._p
        for spec in elements:
            ref = self._append_after(ref, spec)
        if heading_index >= 0 and ref is not None:
            self._cursors[heading_index] = ref

    # ------------------------------------------------------------------
    def _append_after(self, ref, spec: ElementSpec):
        doc = self.doc
        if spec.type == "para":
            para = doc.add_paragraph(spec.text)
            para.style = self._resolve_style(spec.style or self.body_style)
            el = para._p
        elif spec.type == "note":
            para = doc.add_paragraph(spec.text)
            para.style = self._resolve_style(self.body_style)
            for run in para.runs:
                run.bold = True
            el = para._p
        elif spec.type == "caption":
            para = doc.add_paragraph(spec.caption)
            para.style = self._resolve_style(self.body_style)
            for run in para.runs:
                run.bold = True
            el = para._p
        elif spec.type == "table_xml":
            # Deterministic insertion: the stored XML, never LLM-modified.
            if spec.caption:
                cap = doc.add_paragraph(spec.caption)
                cap.style = self._resolve_style(self.body_style)
                for run in cap.runs:
                    run.bold = True
                cap_el = cap._p
                self._place(ref, cap_el)
                ref = cap_el
            el = deserialize_element(spec.xml_b64)
        elif spec.type == "plain_table":
            if spec.caption:
                cap = doc.add_paragraph(spec.caption)
                cap.style = self._resolve_style(self.body_style)
                for run in cap.runs:
                    run.bold = True
                cap_el = cap._p
                self._place(ref, cap_el)
                ref = cap_el
            tbl = self._make_plain_table(spec.rows)
            el = tbl._tbl
        elif spec.type == "figure":
            if spec.caption:
                cap = doc.add_paragraph(spec.caption)
                cap.style = self._resolve_style(self.body_style)
                for run in cap.runs:
                    run.bold = True
                cap_el = cap._p
                self._place(ref, cap_el)
                ref = cap_el
            para = doc.add_paragraph()
            run = para.add_run()
            kwargs = {}
            if spec.width_emu and spec.height_emu:
                from docx.shared import Emu

                kwargs = {"width": Emu(spec.width_emu), "height": Emu(spec.height_emu)}
            run.add_picture(base64.b64decode(spec.image_b64), **kwargs)
            el = para._p
        else:
            raise ValueError(f"unknown element type: {spec.type}")
        self._place(ref, el)
        return el

    @staticmethod
    def _place(ref, el):
        if ref is None:
            # Created via python-docx API, which already appends at the end
            # of the body (correctly before the final sectPr). Nothing to do.
            return
        ref.addnext(el)   # lxml moves the node

    def _make_plain_table(self, rows):
        rows = [list(r) for r in rows if r]
        ncols = max((len(r) for r in rows), default=0)
        if ncols == 0:
            raise ValueError("plain_table: no rows")
        rows = [r + [""] * (ncols - len(r)) for r in rows]
        tbl = self.doc.add_table(rows=len(rows), cols=ncols)
        try:
            tbl.style = "Table Grid"
        except Exception:
            pass
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                tbl.rows[i].cells[j].text = str(value)
        return tbl

    def _resolve_style(self, name: str):
        try:
            style = self.doc.styles[name]
            return style
        except Exception:
            from docx.enum.style import WD_STYLE_TYPE

            return self.doc.styles.default(WD_STYLE_TYPE.PARAGRAPH)
