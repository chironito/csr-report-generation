import unittest

from csr_pipeline.parsing.metadata import (
    extract_references,
    extract_toc,
    extract_ref_lines,
    extract_toc_lines,
    parse_refs_regex,
    parse_toc_regex,
)


class FakeLLM:
    """LLM fallback stub returning fixed JSON."""

    def complete_json(self, system, user, **kw):
        if "parse_toc" in system:
            return [
                {"number": "1", "title": "Introduction", "page": 1},
                {"number": "2", "title": "Objectives", "page": 3},
                {"number": "2.1", "title": "Primary", "page": 3},
                {"number": "3", "title": "Design", "page": 5},
            ]
        if "parse_references" in system:
            return [
                {"number": 1, "text": "Smith J. et al. Asthma Res 2020."},
                {"number": 2, "text": "ICH E9. Statistical Principles."},
            ]
        raise AssertionError("unexpected llm call: " + system[:60])


class TestTOC(unittest.TestCase):
    def test_regex_parse_with_dot_leaders(self):
        lines = [
            "1 Introduction ............ 1",
            "2 Study Objectives ........ 3",
            "6 Statistical Methods ..... 12",
            "6.1 Analysis Sets ........ 12",
        ]
        parsed = parse_toc_regex(lines)
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[0]["number"], "1")
        self.assertEqual(parsed[0]["title"], "Introduction")
        self.assertEqual(parsed[0]["page"], 1)
        self.assertEqual(parsed[3]["number"], "6.1")
        self.assertEqual(parsed[3]["title"], "Analysis Sets")

    def test_regex_parse_tab_separated(self):
        parsed = parse_toc_regex(["1 Introduction\t4", "2 Methods\t9", "3 Results\t15"])
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[1]["page"], 9)

    def test_too_few_entries_returns_none(self):
        self.assertIsNone(parse_toc_regex(["1 Intro .... 1", "2 Methods ... 2"]))

    def test_extract_toc_lines(self):
        paragraphs = [
            "Study Protocol",
            "Table of Contents",
            "1 Introduction .......... 1",
            "2 Objectives ............ 3",
            "3 Design ................ 5",
            "This is the body start.",
        ]
        lines = extract_toc_lines(paragraphs)
        self.assertEqual(len(lines), 3)

    def test_extract_toc_regex_success(self):
        paragraphs = [
            "Contents",
            "1 Introduction .... 1",
            "2 Objectives ...... 3",
            "3 Design .......... 5",
            "4 Population ...... 8",
        ]
        entries, method = extract_toc(paragraphs, llm=None)
        self.assertEqual(method, "regex")
        self.assertEqual(entries[2]["title"], "Design")

    def test_extract_toc_llm_fallback(self):
        paragraphs = [
            "Table of Contents",
            "1 Introduction (something odd",
            "no clear pattern here",
            "also no numbers",
            "still nothing parseable",
        ]
        entries, method = extract_toc(paragraphs, llm=FakeLLM())
        self.assertEqual(method, "llm")
        self.assertEqual(entries[0]["title"], "Introduction")

    def test_no_toc_raises(self):
        with self.assertRaises(ValueError):
            extract_toc(["1 Introduction", "2 Methods"], llm=None)


class TestReferences(unittest.TestCase):
    def test_extract_ref_lines_and_parse(self):
        paragraphs = [
            "8 References",
            "[1] Global Initiative for Asthma. GINA Report 2024.",
            "[2] ICH E9 Statistical Principles for Clinical Trials.",
            "Unnumbered continuation line for reference 2.",
        ]
        lines = extract_ref_lines(paragraphs)
        refs = parse_refs_regex(lines)
        self.assertEqual(len(refs), 2)
        self.assertIn("continuation", refs[1]["text"])

    def test_numbered_style(self):
        refs = parse_refs_regex([
            "1. Smith J. Asthma Research 2020.",
            "2. Doe A. Clinical Trials Journal 2021.",
        ])
        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0]["number"], 1)

    def test_llm_fallback(self):
        paragraphs = [
            "References",
            "Completely unstructured bibliography line one.",
            "Completely unstructured bibliography line two.",
        ]
        refs, method = extract_references(paragraphs, llm=FakeLLM())
        self.assertEqual(method, "llm")
        self.assertEqual(refs[1]["text"], "ICH E9. Statistical Principles.")


if __name__ == "__main__":
    unittest.main()
