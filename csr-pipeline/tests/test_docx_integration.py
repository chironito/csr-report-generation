"""Integration tests that need python-docx.

These run in the deployment environment (where python-docx is installed);
in this offline sandbox they auto-skip.
"""
import importlib.util
import os
import tempfile
import unittest

DOCX_AVAILABLE = importlib.util.find_spec("docx") is not None

if DOCX_AVAILABLE:
    from csr_pipeline.authoring.agent import TFLIndex, _parse_markdown_rows
    from csr_pipeline.index.chunking import Chunk, chunks_from_tfl_records
    from csr_pipeline.llm import MockLLMClient
    from csr_pipeline.parsing.tfl import parse_tfl_document
    from csr_pipeline.parsing.sections import parse_source_document


def _make_tfl_doc(path, with_subs=True):
    from docx import Document

    doc = Document()
    doc.add_paragraph("Table 14.1.1: Summary of Primary Efficacy")

    def add(rows):
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        table.style = "Table Grid"
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                table.rows[i].cells[j].text = v

    add([["Treatment", "N", "Rate"], ["XYZ-101", "240", "0.42"], ["Placebo", "238", "0.87"]])
    if with_subs:
        doc.add_paragraph("Table 14.1.1.1: Moderate Severity")
        add([["Treatment", "N"], ["XYZ-101", "120"]])
        doc.add_paragraph("Table 14.1.1.2: Severe Severity")
        add([["Treatment", "N"], ["XYZ-101", "120"]])
    doc.save(path)
    return path


def _make_protocol(path):
    from docx import Document

    doc = Document()
    doc.add_paragraph("Table of Contents")
    for num, title, page in [("1", "Introduction", "1"), ("2", "Design", "2"),
                             ("6", "Statistics", "3"), ("6.1", "Analysis Sets", "3")]:
        doc.add_paragraph(f"{num} {title} {'.' * 15} {page}")
    doc.add_heading("1 Introduction", level=1)
    doc.add_paragraph("This study evaluates XYZ-101 in adults with asthma.")
    doc.add_heading("6 Statistics", level=1)
    doc.add_heading("6.1 Analysis Sets", level=2)
    doc.add_paragraph("The Full Analysis Set includes all randomized participants.")
    doc.add_paragraph("Table 6.1.1: Analysis Set Sizes")
    doc.add_table(rows=2, cols=2).style = "Table Grid"
    doc.tables[0].rows[0].cells[0].text = "Set"
    doc.tables[0].rows[0].cells[1].text = "N"
    doc.tables[0].rows[1].cells[0].text = "FAS"
    doc.tables[0].rows[1].cells[1].text = "478"
    doc.save(path)
    return path


@unittest.skipUnless(DOCX_AVAILABLE, "python-docx not installed")
class TestTFLParsing(unittest.TestCase):
    def test_main_and_subtables(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _make_tfl_doc(os.path.join(tmp, "t1.docx"))
            records = parse_tfl_document(path, "tables")
            mains = [r for r in records if r["kind"] == "tfl_table"]
            subs = [r for r in records if r["kind"] == "tfl_subtable"]
            self.assertEqual(len(mains), 1)
            self.assertEqual(len(subs), 2)
            self.assertEqual(mains[0]["number"], "14.1.1")
            self.assertEqual(subs[0]["parent_number"], "14.1.1")
            self.assertTrue(all(r["xml_b64"] for r in records))
            # RAG matching text is number+title only (no cell content)
            self.assertNotIn("XYZ-101", subs[0]["match_text"])
            self.assertIn("14.1.1.1", subs[0]["match_text"])

    def test_uncaptioned_table_becomes_subtable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _make_tfl_doc(os.path.join(tmp, "t1.docx"), with_subs=False)
            doc2_path = os.path.join(tmp, "t2.docx")
            from docx import Document

            doc = Document(path)
            doc.add_table(rows=1, cols=1).style = "Table Grid"
            doc.tables[1].rows[0].cells[0].text = "Continuation rows"
            doc.save(doc2_path)
            records = parse_tfl_document(doc2_path, "tables")
            subs = [r for r in records if r["kind"] == "tfl_subtable"]
            self.assertEqual(len(subs), 1)
            self.assertEqual(subs[0]["number"], "14.1.1.1")


@unittest.skipUnless(DOCX_AVAILABLE, "python-docx not installed")
class TestTFLIndex(unittest.TestCase):
    def test_resolve_by_number_and_subtables(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _make_tfl_doc(os.path.join(tmp, "t1.docx"))
            chunks = chunks_from_tfl_records(parse_tfl_document(path, "tables"))
            idx = TFLIndex(chunks)
            resolved = idx.resolve("14.1.1", ["14.1.1.2"])
            self.assertEqual(len(resolved), 2)
            self.assertEqual(resolved[0].kind, "tfl_table")
            self.assertEqual(resolved[1].number, "14.1.1.2")

    def test_resolve_by_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _make_tfl_doc(os.path.join(tmp, "t1.docx"))
            chunks = chunks_from_tfl_records(parse_tfl_document(path, "tables"))
            idx = TFLIndex(chunks)
            resolved = idx.resolve("Summary of Primary Efficacy")
            self.assertEqual(resolved[0].number, "14.1.1")


@unittest.skipUnless(DOCX_AVAILABLE, "python-docx not installed")
class TestSections(unittest.TestCase):
    def test_protocol_parse_and_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _make_protocol(os.path.join(tmp, "p.docx"))
            parsed = parse_source_document(path, MockLLMClient(), "protocol")
            self.assertEqual(parsed.toc_method, "regex")
            self.assertEqual(len(parsed.toc), 4)
            self.assertEqual(len(parsed.sections), 2)  # "1 Introduction", "6 Statistics"
            stats = parsed.sections[1]
            self.assertEqual(stats.title, "Statistics")
            subs = stats.all_subsections()[1:]
            self.assertEqual(subs[0].number, "6.1")
            tables = [b for s in subs for b in s.blocks if b.kind == "table"]
            self.assertEqual(len(tables), 1)
            self.assertTrue(tables[0].xml_b64)
            self.assertIn("FAS", tables[0].text)


@unittest.skipUnless(DOCX_AVAILABLE, "python-docx not installed")
class TestMarkdownRows(unittest.TestCase):
    def test_parse_markdown_rows(self):
        md = "| a | b |\n|---|---|\n| 1 | 2 |"
        self.assertEqual(_parse_markdown_rows(md), [["a", "b"], ["1", "2"]])


if __name__ == "__main__":
    unittest.main()
