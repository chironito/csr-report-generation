import os
import tempfile
import unittest
import zipfile

from csr_pipeline.config import PipelineConfig
from csr_pipeline.index.chunking import Chunk
from csr_pipeline.index.store import LocalVectorStore, cosine
from csr_pipeline.ingestion import ingest_zip
from csr_pipeline.llm import MockLLMClient
from csr_pipeline.qa import QAScores, passes_gate
from csr_pipeline.rag.retriever import Retriever


class TestCosine(unittest.TestCase):
    def test_identical(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)

    def test_orthogonal(self):
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)

    def test_mismatched_length(self):
        self.assertEqual(cosine([1, 0], [1, 0, 0]), 0.0)


class TestLocalStore(unittest.TestCase):
    def _store(self, tmp):
        mock = MockLLMClient()
        texts = [
            "primary efficacy analysis exacerbation rate",
            "safety adverse events laboratory parameters",
            "Table 14.1.1: Summary of Primary Efficacy",
        ]
        embs = mock.embed(texts)
        chunks = [
            Chunk(doc_type="protocol", kind="subsection", number="6.2",
                  title="Primary Efficacy Analysis", match_text=texts[0],
                  text=texts[0], embedding=embs[0]),
            Chunk(doc_type="protocol", kind="subsection", number="6.3",
                  title="Safety Analyses", match_text=texts[1],
                  text=texts[1], embedding=embs[1]),
            Chunk(doc_type="tfl", kind="tfl_table", number="14.1.1",
                  title="Summary of Primary Efficacy", match_text=texts[2],
                  text=texts[2], embedding=embs[2]),
        ]
        path = os.path.join(tmp, "chunks.json")
        store = LocalVectorStore(path)
        store.add_chunks(chunks)
        return store, mock

    def test_search_ranks_relevant_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, mock = self._store(tmp)
            q = mock.embed(["exacerbation rate primary efficacy"])[0]
            hits = store.search(q, k=3)
            self.assertEqual(hits[0][0].number, "6.2")

    def test_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, mock = self._store(tmp)
            q = mock.embed(["summary of primary efficacy"])[0]
            hits = store.search(q, k=3, doc_types=["tfl"])
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0][0].kind, "tfl_table")

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, _ = self._store(tmp)
            store2 = LocalVectorStore(os.path.join(tmp, "chunks.json"))
            self.assertEqual(len(store2.all_chunks()), 3)
            self.assertTrue(all(c.embedding for c in store2.all_chunks()))


class TestRetriever(unittest.TestCase):
    def test_build_context_promotes_parent(self):
        mock = MockLLMClient()
        parent_text = "whole section six about statistical methods"
        child_text = "primary efficacy analysis exacerbation rate"
        embs = mock.embed([parent_text, child_text])
        parent = Chunk(doc_type="protocol", kind="section", number="6",
                       title="Statistical Methods", match_text=parent_text,
                       text=parent_text, embedding=embs[0])
        child = Chunk(doc_type="protocol", kind="subsection", number="6.2",
                      title="Primary Efficacy Analysis", parent_id=parent.id,
                      match_text=child_text, text=child_text, embedding=embs[1])
        store = LocalVectorStore()
        store.add_chunks([parent, child])
        cfg = PipelineConfig()
        retriever = Retriever(store, mock, cfg)
        bundle = retriever.build_context("primary efficacy exacerbation rate")
        kinds = {c.kind for c in bundle.chunks}
        self.assertIn("subsection", kinds)
        self.assertIn("section", kinds)  # parent promoted
        self.assertIn("[Protocol] 6", bundle.text)

    def test_rerank_boosts_referenced_chunk(self):
        mock = MockLLMClient()
        target = Chunk(doc_type="tfl", kind="tfl_table", number="14.1.1",
                       title="Summary of Primary Efficacy",
                       match_text="table efficacy summary results",
                       text="t", embedding=mock.embed(["table efficacy summary results"])[0])
        other = Chunk(doc_type="tfl", kind="tfl_table", number="14.2.1",
                      title="Demographics", match_text="table demographics age sex",
                      text="t", embedding=mock.embed(["table demographics age sex"])[0])
        store = LocalVectorStore()
        store.add_chunks([target, other])
        cfg = PipelineConfig()
        retriever = Retriever(store, mock, cfg)
        hits = retriever.search("table results", k=2)
        ranked = retriever.rerank("table results", hits, refs=["14.1.1 Summary of Primary Efficacy"])
        self.assertEqual(ranked[0][0].number, "14.1.1")


class TestQAGate(unittest.TestCase):
    def setUp(self):
        self.cfg = PipelineConfig()

    def test_pass(self):
        scores = QAScores(faithfulness=0.9, relevance=0.85)
        self.assertTrue(passes_gate(scores, self.cfg))

    def test_boundary_passes(self):
        scores = QAScores(faithfulness=0.8, relevance=0.8)
        self.assertTrue(passes_gate(scores, self.cfg))

    def test_low_faithfulness_fails(self):
        scores = QAScores(faithfulness=0.79, relevance=0.9)
        self.assertFalse(passes_gate(scores, self.cfg))

    def test_toxicity_fails(self):
        scores = QAScores(faithfulness=0.9, relevance=0.9, toxicity=0.1)
        self.assertFalse(passes_gate(scores, self.cfg))

    def test_bias_fails(self):
        scores = QAScores(faithfulness=0.9, relevance=0.9, bias=0.05)
        self.assertFalse(passes_gate(scores, self.cfg))


class TestIngestion(unittest.TestCase):
    def _zip(self, tmp, members, name="inputs.zip"):
        path = os.path.join(tmp, name)
        with zipfile.ZipFile(path, "w") as zf:
            for arcname, content in members:
                zf.writestr(arcname, content)
        return path

    def test_valid_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = self._zip(tmp, [
                ("study/StudyProtocol.docx", b"p"),
                ("study/StudySAP.docx", b"s"),
                ("study/tables/Table_1.docx", b"t"),
                ("study/figures/Fig_1.docx", b"f"),
                ("study/listings/List_1.docx", b"l"),
            ])
            manifest = ingest_zip(zpath, os.path.join(tmp, "ws"))
            self.assertTrue(manifest.ok, manifest.errors)
            self.assertEqual(len(manifest.protocol_paths), 1)
            self.assertEqual(len(manifest.sap_paths), 1)
            self.assertEqual(sorted(manifest.tfl_paths), ["figures", "listings", "tables"])

    def test_missing_protocol_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = self._zip(tmp, [("study/StudySAP.docx", b"s")])
            manifest = ingest_zip(zpath, os.path.join(tmp, "ws"))
            self.assertFalse(manifest.ok)
            self.assertTrue(any("Protocol" in e for e in manifest.errors))

    def test_sap_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = self._zip(tmp, [("StudyProtocol.docx", b"p")])
            manifest = ingest_zip(zpath, os.path.join(tmp, "ws"))
            self.assertTrue(manifest.ok)
            self.assertEqual(manifest.sap_paths, [])

    def test_case_insensitive_folders_and_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = self._zip(tmp, [
                ("pkg/protocol_v2.DOCX", b"p"),   # name check is case-insensitive
                ("pkg/TABLES/t1.docx", b"t"),
            ])
            manifest = ingest_zip(zpath, os.path.join(tmp, "ws"))
            self.assertTrue(manifest.ok)
            self.assertEqual(len(manifest.tfl_paths.get("tables", [])), 1)

    def test_traversal_and_non_docx_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = self._zip(tmp, [
                ("../evil.docx", b"e"),
                ("study/StudyProtocol.docx", b"p"),
                ("study/readme.txt", b"x"),
            ])
            manifest = ingest_zip(zpath, os.path.join(tmp, "ws"))
            self.assertTrue(manifest.ok)
            self.assertEqual(len(manifest.protocol_paths), 1)
            self.assertFalse(os.path.exists(os.path.join(tmp, "evil.docx")))


if __name__ == "__main__":
    unittest.main()
