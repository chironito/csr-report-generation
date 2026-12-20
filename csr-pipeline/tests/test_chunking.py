import unittest

from csr_pipeline.index.chunking import Chunk, split_text


class TestSplitText(unittest.TestCase):
    def test_short_text_single_part(self):
        self.assertEqual(split_text("hello world", 100), ["hello world"])

    def test_empty(self):
        self.assertEqual(split_text("   ", 100), [])

    def test_split_on_paragraphs(self):
        paras = [f"Paragraph {i} " + "x" * 20 for i in range(10)]
        text = "\n\n".join(paras)
        parts = split_text(text, 100)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= 100 for p in parts))
        # content preserved: every paragraph appears, in order
        joined = "\n".join(parts)
        pos = 0
        for para in paras:
            pos = joined.find(para, pos)
            self.assertGreaterEqual(pos, 0)
            pos += len(para)

    def test_oversized_single_paragraph_sentence_wrap(self):
        para = " ".join(f"Sentence number {i} is here." for i in range(30))
        parts = split_text(para, 120)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= 120 for p in parts))
        self.assertIn("Sentence number 29 is here.", parts[-1])


class TestChunk(unittest.TestCase):
    def test_label(self):
        c = Chunk(doc_type="protocol", kind="subsection",
                  number="6.2", title="Primary Efficacy Analysis")
        self.assertEqual(c.label(), "[Protocol] 6.2 Primary Efficacy Analysis")

    def test_json_roundtrip(self):
        c = Chunk(doc_type="tfl", kind="tfl_table", number="14.1.1",
                  title="Summary", match_text="Table 14.1.1: Summary",
                  text="|a|b|", meta={"caption": "Table 14.1.1: Summary"})
        data = c.to_json()
        c2 = Chunk.from_json(data)
        self.assertEqual(c2.number, "14.1.1")
        self.assertEqual(c2.meta["caption"], "Table 14.1.1: Summary")
        self.assertEqual(c2.id, c.id)


if __name__ == "__main__":
    unittest.main()
