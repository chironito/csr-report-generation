"""Offline tests for the authoring + QA loop (no python-docx needed).

The authoring agent is stubbed (its real implementation needs docx only for
insert planning); the judge/reviewer are driven by scripted MockLLM
subclasses so every loop outcome can be exercised:

* gate pass + review approval
* review feedback -> regeneration -> approval
* permanent failure -> flagged for curator
* gate failure -> rewritten-query re-retrieval
"""
import unittest

from csr_pipeline.config import PipelineConfig
from csr_pipeline.index.chunking import Chunk
from csr_pipeline.index.store import LocalVectorStore
from csr_pipeline.llm import MockLLMClient
from csr_pipeline.pipeline import CSRPipeline
from csr_pipeline.template.spec import TemplateInstruction


def make_instruction():
    return TemplateInstruction(
        id="results-primary",
        heading_path=["3", "Results"],
        heading_index=2,
        instruction="Summarise the primary efficacy results.",
        refs=["6.2 Primary Efficacy Analysis"],
    )


def make_pipeline(llm):
    cfg = PipelineConfig()
    store = LocalVectorStore()
    text = "primary efficacy analysis exacerbation rate ratio negative binomial"
    emb = llm.embed([text])[0]
    store.add_chunks([Chunk(
        doc_type="protocol", kind="subsection", number="6.2",
        title="Primary Efficacy Analysis", match_text=text, text=text,
        embedding=emb,
    )])
    return CSRPipeline(cfg, llm=llm, store=store)


class StubAgent:
    """Replaces AuthoringAgent (docx-free)."""

    def __init__(self):
        self.author_calls = []

    def author(self, instruction, context_text, feedback=""):
        self.author_calls.append(feedback)
        return f"Authored content for {instruction.id}." + (f" Revised: {feedback}" if feedback else "")

    def build_query(self, instruction):
        return instruction.instruction

    def plan_inserts(self, instruction):
        return [], []


class ApproveAllLLM(MockLLMClient):
    pass


class ReviewThenApproveLLM(MockLLMClient):
    """First review fails with feedback, second approves."""

    def __init__(self):
        super().__init__()
        self.review_calls = 0

    def _reply(self, task, system, user, model):
        if task == "review":
            self.review_calls += 1
            if self.review_calls == 1:
                import json
                return json.dumps({
                    "approved": False,
                    "feedback": "Add the negative binomial model details.",
                })
        return super()._reply(task, system, user, model)


class AlwaysFailJudgeLLM(MockLLMClient):
    def _reply(self, task, system, user, model):
        if task == "judge":
            import json
            return json.dumps({
                "faithfulness": 0.4, "relevance": 0.5,
                "toxicity": 0.0, "bias": 0.0,
                "rationale": "content invents an analysis method not in context",
            })
        return super()._reply(task, system, user, model)


class TestAuthoringLoop(unittest.TestCase):
    def test_approve_first_try(self):
        pipeline = make_pipeline(ApproveAllLLM())
        agent = StubAgent()
        outcome = pipeline._author_instruction(agent, make_instruction())
        self.assertTrue(outcome.qa.approved)
        self.assertFalse(outcome.qa.flagged_for_review)
        self.assertEqual(len(outcome.qa.attempts), 1)
        self.assertEqual(outcome.qa.attempts[0]["stage"], "approved")
        self.assertIn("Authored content", outcome.content)

    def test_review_feedback_regeneration(self):
        pipeline = make_pipeline(ReviewThenApproveLLM())
        agent = StubAgent()
        outcome = pipeline._author_instruction(agent, make_instruction())
        self.assertTrue(outcome.qa.approved)
        self.assertEqual(len(outcome.qa.attempts), 2)
        # the second author call carried the reviewer feedback
        self.assertIn("negative binomial", agent.author_calls[1])
        self.assertEqual(outcome.qa.attempts[0]["stage"], "review_failed")

    def test_permanent_failure_flags_for_curator(self):
        cfg = PipelineConfig()
        cfg.qa.max_author_attempts = 2
        pipeline = make_pipeline(AlwaysFailJudgeLLM())
        pipeline.cfg = cfg
        agent = StubAgent()
        outcome = pipeline._author_instruction(agent, make_instruction())
        self.assertFalse(outcome.qa.approved)
        self.assertTrue(outcome.qa.flagged_for_review)
        self.assertEqual(len(outcome.qa.attempts), 2)
        self.assertTrue(any("judge_gate_failed" in str(a.get("stage")) for a in outcome.qa.attempts))
        self.assertIn("human curator", " ".join(outcome.qa.notes))
        # context re-retrieval was attempted (query rewrite via the mock)
        rewrite_calls = [c for c in pipeline.llm.calls if "rewrite_query" in c["system"]]
        self.assertTrue(rewrite_calls)

    def test_insert_only_instruction_skips_llm(self):
        pipeline = make_pipeline(ApproveAllLLM())
        agent = StubAgent()
        instruction = TemplateInstruction(
            id="figures-insert", heading_path=["4 Figures"], heading_index=4,
            instruction="", figures=["15.1.1"],
        )
        outcome = pipeline._author_instruction(agent, instruction)
        self.assertTrue(outcome.qa.approved)
        self.assertEqual(agent.author_calls, [])
        self.assertEqual(outcome.qa.attempts[0]["stage"], "insert_only")


if __name__ == "__main__":
    unittest.main()
