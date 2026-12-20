import json
import unittest

from csr_pipeline.llm import MockLLMClient, extract_json


class TestExtractJson(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_json(self):
        text = 'Here you go:\n```json\n{"a": [1, 2]}\n```\nDone.'
        self.assertEqual(extract_json(text), {"a": [1, 2]})

    def test_json_with_nested_braces_in_strings(self):
        text = 'prefix {"a": "value {not a} brace", "b": {"c": 2}} suffix'
        self.assertEqual(extract_json(text), {"a": "value {not a} brace", "b": {"c": 2}})

    def test_raises_when_missing(self):
        with self.assertRaises(Exception):
            extract_json("no json here")


class TestMockLLM(unittest.TestCase):
    def test_embed_keyword_overlap_ranking(self):
        mock = MockLLMClient()
        query = "primary efficacy analysis exacerbation rate"
        candidates = [
            "Primary Efficacy Analysis of exacerbation rate over 24 weeks",  # hit
            "Laboratory parameters and vital signs safety assessment",       # miss
        ]
        q = mock.embed([query])[0]
        cs = mock.embed(candidates)
        def dot(a, b):
            return sum(x * y for x, y in zip(a, b))
        self.assertGreater(dot(q, cs[0]), dot(q, cs[1]))

    def test_task_dispatch(self):
        mock = MockLLMClient()
        out = mock.complete("task: judge\nScore the content.", "...")
        data = json.loads(out)
        self.assertEqual(data["faithfulness"], 1.0)
        self.assertEqual(data["toxicity"], 0.0)

        out = mock.complete("task: review\nReview.", "...")
        self.assertTrue(json.loads(out)["approved"])

    def test_parse_toc_fallback(self):
        mock = MockLLMClient()
        lines = ["1 Introduction", "2 Objectives", "3 Design", "4 Population"]
        out = mock.complete("task: parse_toc", "LINES: " + json.dumps(lines))
        parsed = json.loads(out)
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[1]["title"], "Objectives")


if __name__ == "__main__":
    unittest.main()
