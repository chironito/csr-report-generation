import unittest

from csr_pipeline.template.spec import (
    block_to_instruction,
    find_blocks,
    parse_block_body,
)


BLOCK = """id: results-primary
refs:
  - 6.2 Primary Efficacy Analysis
  - "analysis populations in the SAP"
tfls:
  - number: "14.1.1"
    subtables: 14.1.1.1, 14.1.1.2
  - title: Summary of Demographics
    transform: keep only the ITT rows
figures:
  - 15.1.1 Primary Efficacy Forest Plot
instruction: |
  Write 3-5 paragraphs summarising the primary efficacy results.
  Use the analysis populations from the SAP.
"""


class TestFindBlocks(unittest.TestCase):
    def test_finds_one_block(self):
        text = "Intro text\n{{#csr-instruction\n" + BLOCK + "#}}\nafter"
        blocks = find_blocks(text)
        self.assertEqual(len(blocks), 1)
        start, end, body = blocks[0]
        self.assertIn("results-primary", body)
        self.assertTrue(text[end:].startswith("\nafter"))

    def test_finds_multiple_blocks(self):
        text = ("{{#csr-instruction\nid: a\ninstruction: |\n  first\n#}}\n"
                "middle\n{{#csr-instruction\nid: b\ninstruction: |\n  second\n#}}")
        blocks = find_blocks(text)
        self.assertEqual(len(blocks), 2)
        self.assertIn("second", blocks[1][2])

    def test_unclosed_fence_ignored(self):
        self.assertEqual(find_blocks("{{#csr-instruction\nid: x"), [])


class TestParseBlockBody(unittest.TestCase):
    def test_full_block(self):
        fields = parse_block_body(BLOCK)
        self.assertEqual(fields["id"], "results-primary")
        self.assertEqual(len(fields["refs"]), 2)
        self.assertIn("analysis populations", fields["refs"][1])
        tfls = fields["tfls"]
        self.assertEqual(len(tfls), 2)
        self.assertEqual(tfls[0]["number"], "14.1.1")
        self.assertEqual(tfls[0]["subtables"], ["14.1.1.1", "14.1.1.2"])
        self.assertEqual(tfls[1]["title"], "Summary of Demographics")
        self.assertEqual(tfls[1]["transform"], "keep only the ITT rows")
        self.assertEqual(fields["figures"], ["15.1.1 Primary Efficacy Forest Plot"])
        self.assertIn("primary efficacy results", fields["instruction"])

    def test_insert_only_block(self):
        fields = parse_block_body("tfls:\n  - number: 14.1.1\n")
        self.assertEqual(fields["tfls"][0]["number"], "14.1.1")
        self.assertNotIn("instruction", fields)


class TestBlockToInstruction(unittest.TestCase):
    def test_instruction_object(self):
        inst = block_to_instruction(BLOCK, ["3 Results"], 2)
        self.assertEqual(inst.id, "results-primary")
        self.assertEqual(inst.heading_index, 2)
        self.assertTrue(inst.is_narrative)
        self.assertFalse(inst.is_insert_only)
        self.assertEqual(inst.tfls[0].subtables, ["14.1.1.1", "14.1.1.2"])
        # top-level transform propagates to tfls without their own
        self.assertEqual(inst.tfls[0].transform, "")

    def test_insert_only_flag(self):
        inst = block_to_instruction(
            'tfls:\n  - number: "14.1.1"\nfigures:\n  - "15.1.1"\n',
            ["4 Figures"], 3,
        )
        self.assertTrue(inst.is_insert_only)

    def test_auto_id(self):
        inst = block_to_instruction("instruction: |\n  write something\n", ["1 Intro"], 0)
        self.assertTrue(inst.id.startswith("intro-"))

    def test_block_transform_propagates(self):
        body = "transform: transpose visits\ntfls:\n  - number: 14.1.1\n"
        inst = block_to_instruction(body, ["3 Results"], 1)
        self.assertEqual(inst.tfls[0].transform, "transpose visits")


if __name__ == "__main__":
    unittest.main()
