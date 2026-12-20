"""Offline tests for the template stream parser (heading binding)."""
import unittest

from csr_pipeline.template.parser import (
    TemplateModel,
    is_template_heading_text,
    parse_template_stream,
)


def demo_stream():
    return [
        ("Clinical Study Report XYZ-101", "Title"),
        ("1 Introduction", "Heading 1"),
        ("{{#csr-instruction", "Normal"),
        ("id: intro-overview", "Normal"),
        ("refs:", "Normal"),
        ("  - 1 Introduction", "Normal"),
        ("instruction: |", "Normal"),
        ("Write an overview of the study.", "Normal"),
        ("#}}", "Normal"),
        ("2 Statistical Methods", "Heading 1"),
        ("6.1 Analysis Sets", "Heading 2"),
        ("{{#csr-instruction", "Normal"),
        ("id: stats-methods", "Normal"),
        ("instruction: |", "Normal"),
        ("Describe the analysis sets.", "Normal"),
        ("#}}", "Normal"),
        ("3 Results", "Heading 1"),
        ("{{#csr-instruction", "Normal"),
        ("id: results-primary", "Normal"),
        ("tfls:", "Normal"),
        ('  - number: "14.1.1"', "Normal"),
        ("instruction: |", "Normal"),
        ("Summarise the results.", "Normal"),
        ("#}}", "Normal"),
    ]


class TestIsHeading(unittest.TestCase):
    def test_style_based(self):
        self.assertTrue(is_template_heading_text("anything", "Heading 1"))
        self.assertTrue(is_template_heading_text("Report", "Title"))

    def test_numbered_text_without_style(self):
        self.assertTrue(is_template_heading_text("3 Results", "Normal"))
        self.assertTrue(is_template_heading_text("6.1 Analysis Sets", "Normal"))

    def test_non_heading(self):
        self.assertFalse(is_template_heading_text("Write an overview.", "Normal"))
        self.assertFalse(is_template_heading_text("- 1 Introduction", "Normal"))
        self.assertFalse(is_template_heading_text("id: intro-overview", "Normal"))


class TestParseTemplateStream(unittest.TestCase):
    def test_blocks_bound_to_headings(self):
        model = parse_template_stream(demo_stream())
        # Title, 1 Intro, 2 Stats, 6.1, 3 Results
        self.assertEqual(model.heading_count, 5)
        ids = [i.id for i in model.instructions]
        self.assertEqual(ids, ["intro-overview", "stats-methods", "results-primary"])

        intro = model.instructions[0]
        self.assertEqual(intro.heading_index, 1)
        self.assertEqual(intro.heading_path[-1], "1 Introduction")
        self.assertEqual(intro.refs, ["1 Introduction"])
        self.assertIn("overview", intro.instruction)

        stats = model.instructions[1]
        self.assertEqual(stats.heading_index, 3)  # sub-heading 6.1
        self.assertEqual(stats.heading_path[-1], "6.1 Analysis Sets")

        results = model.instructions[2]
        self.assertEqual(results.heading_index, 4)
        self.assertEqual(results.tfls[0].number, "14.1.1")
        self.assertTrue(results.is_narrative)

    def test_body_style_detection(self):
        model = parse_template_stream(demo_stream())
        self.assertEqual(model.body_style, "Normal")

    def test_unbound_block_gets_minus_one(self):
        stream = [
            ("{{#csr-instruction", "Normal"),
            ("instruction: |", "Normal"),
            ("Standalone block before any heading.", "Normal"),
            ("#}}", "Normal"),
        ]
        model = parse_template_stream(stream)
        self.assertEqual(len(model.instructions), 1)
        self.assertEqual(model.instructions[0].heading_index, -1)
        self.assertTrue(model.instructions[0].id)

    def test_type(self):
        model = parse_template_stream([])
        self.assertIsInstance(model, TemplateModel)
        self.assertEqual(model.instructions, [])


if __name__ == "__main__":
    unittest.main()
