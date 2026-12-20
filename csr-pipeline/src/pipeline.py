"""End-to-end pipeline orchestration.

Stages:

1. ingest   - unzip + validate (Protocol mandatory, SAP optional, TFL folders)
2. parse    - Protocol/SAP section parsing (TOC + references + sections,
              regex first, LLM fallback) and TFL parsing
3. index    - parent/child chunks embedded into the vector store
4. template - parse the template docx (headings + instruction blocks)
5. author   - per instruction: retrieve context, author (or insert
              deterministically), QA gate (4 metrics), larger-model review,
              regeneration with feedback; build the output docx
6. report   - QA report JSON (scores, attempts, flagged sections)

The references-assignment agent (hyperlinked references from the parsed
bibliography) is intentionally NOT implemented yet.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from .config import PipelineConfig
from .ingestion import ingest_zip
from .llm import make_client
from .qa import QARecord, judge_section, passes_gate, review_section
from .rag.retriever import Retriever
from .template.spec import TemplateInstruction

from .index.chunking import (
    chunks_from_parsed_doc,
    chunks_from_tfl_records,
    Chunk,
)
from .index.store import make_store


@dataclass
class AuthoringOutcome:
    instruction: TemplateInstruction
    content: str = ""
    elements: list = field(default_factory=list)
    qa: QARecord = field(default_factory=QARecord)


class CSRPipeline:
    def __init__(self, cfg: PipelineConfig | None = None, llm=None, store=None):
        self.cfg = cfg or PipelineConfig()
        self.llm = llm or make_client(self.cfg)
        self.store = store or make_store(self.cfg)
        self.retriever = Retriever(self.store, self.llm, self.cfg)

    # ------------------------------------------------------------------
    # 1-3. Ingest, parse, index
    # ------------------------------------------------------------------
    def ingest_and_index(self, zip_path: str, workspace: str) -> dict:
        # Imported here so the QA-loop logic stays importable without
        # python-docx (offline unit tests).
        from .parsing.sections import parse_source_document
        from .parsing.tfl import parse_tfl_document

        manifest = ingest_zip(zip_path, workspace)
        if not manifest.ok:
            return {
                "ok": False,
                "errors": manifest.errors,
                "warnings": manifest.warnings,
            }

        summary = {
            "ok": True,
            "protocol": [os.path.basename(p) for p in manifest.protocol_paths],
            "sap": [os.path.basename(p) for p in manifest.sap_paths],
            "tfl": {k: len(v) for k, v in manifest.tfl_paths.items()},
            "warnings": manifest.warnings,
            "toc_methods": [],
            "reference_methods": [],
            "chunk_counts": {},
        }

        all_chunks: list[Chunk] = []

        # Protocol + SAP.
        for path in manifest.protocol_paths:
            parsed = parse_source_document(path, self.llm, doc_type="protocol")
            summary["toc_methods"].append(
                {"doc": os.path.basename(path), "toc": parsed.toc_method,
                 "references": parsed.references_method}
            )
            all_chunks += chunks_from_parsed_doc(
                parsed, "protocol", self.cfg.chunking.max_child_chunk_chars
            )
        for path in manifest.sap_paths:
            parsed = parse_source_document(path, self.llm, doc_type="sap")
            summary["toc_methods"].append(
                {"doc": os.path.basename(path), "toc": parsed.toc_method,
                 "references": parsed.references_method}
            )
            all_chunks += chunks_from_parsed_doc(
                parsed, "sap", self.cfg.chunking.max_child_chunk_chars
            )

        # TFL folders.
        for category, paths in manifest.tfl_paths.items():
            for path in paths:
                records = parse_tfl_document(path, category)
                all_chunks += chunks_from_tfl_records(records)

        # Embed in batches and store.
        match_texts = [c.match_text or c.text for c in all_chunks]
        embeddings = self._embed_all(match_texts)
        for chunk, emb in zip(all_chunks, embeddings):
            chunk.embedding = emb
        self.store.add_chunks(all_chunks)

        by_kind: dict[str, int] = {}
        for c in all_chunks:
            by_kind[c.kind] = by_kind.get(c.kind, 0) + 1
        summary["chunk_counts"] = by_kind
        return summary

    def _embed_all(self, texts: list[str]) -> list[list[float]]:
        out = []
        batch = 32
        for i in range(0, len(texts), batch):
            out.extend(self.llm.embed(texts[i : i + batch]))
        return out

    # ------------------------------------------------------------------
    # 5-6. Author + QA
    # ------------------------------------------------------------------
    def author_report(self, template_path: str, output_path: str,
                      qa_report_path: str | None = None,
                      progress=None) -> dict:
        from .authoring.agent import AuthoringAgent, TFLIndex
        from .authoring.builder import ElementSpec, OutputBuilder
        from .template.parser import parse_template, strip_to_skeleton

        model = parse_template(template_path)
        if not model.instructions:
            raise ValueError("no csr-instruction blocks found in the template")

        # Skeleton: copy the template, strip text/tables/figures, keep the
        # heading/sub-title structure and the headers/footers.
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        style_out = {"body_style": model.body_style}
        strip_to_skeleton(template_path, output_path, style_out)

        from docx import Document

        doc = Document(output_path)
        builder = OutputBuilder(doc, body_style=style_out["body_style"])
        agent = AuthoringAgent(self.llm, self.retriever,
                               TFLIndex(self.store.all_chunks()), self.cfg)

        qa_report: dict = {
            "template": os.path.basename(template_path),
            "output": output_path,
            "sections": [],
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        failures = 0

        for instruction in model.instructions:
            outcome = self._author_instruction(agent, instruction)
            qa_report["sections"].append({
                "id": instruction.id,
                "heading": " > ".join(instruction.heading_path),
                "insert_only": instruction.is_insert_only,
                **outcome.qa.as_dict(),
            })
            elements = outcome.elements
            if outcome.content:
                elements = [ElementSpec(type="para", text=outcome.content)] + elements
            if outcome.qa.flagged_for_review:
                elements = elements + [ElementSpec(
                    type="note", text="[QA FLAG] This section failed automated "
                    "QA and requires human curator review."
                )]
                failures += 1
            builder.insert(instruction.heading_index, elements)
            if progress:
                progress(instruction, outcome)

        doc.save(output_path)
        if qa_report_path:
            os.makedirs(os.path.dirname(os.path.abspath(qa_report_path)), exist_ok=True)
            with open(qa_report_path, "w", encoding="utf-8") as fh:
                json.dump(qa_report, fh, indent=2)
        qa_report["flagged_count"] = failures
        return qa_report

    # ------------------------------------------------------------------
    def _author_instruction(self, agent: AuthoringAgent,
                            instruction: TemplateInstruction) -> AuthoringOutcome:
        outcome = AuthoringOutcome(instruction=instruction)
        qa = outcome.qa
        qa.instruction_id = instruction.id

        # Deterministic TFL/figure inserts (no LLM in the XML path).
        inserts, warnings = agent.plan_inserts(instruction)
        outcome.elements = inserts
        qa.notes.extend(warnings)

        if instruction.is_insert_only:
            qa.approved = True
            qa.attempts.append({"stage": "insert_only", "elements": len(inserts),
                                "warnings": warnings})
            return outcome

        # Narrative path with the QA loop.
        query = agent.build_query(instruction)
        context = self.retriever.build_context(query, instruction.refs)
        context_text = context.text if context else ""
        feedback = ""
        context_retries = 0

        for attempt in range(1, self.cfg.qa.max_author_attempts + 1):
            if not context_text:
                qa.notes.append("no RAG context retrieved")
            content = agent.author(instruction, context_text, feedback)
            outcome.content = content

            scores = judge_section(self.llm, instruction, context_text, content)
            attempt_rec = {"attempt": attempt, "scores": scores.as_dict()}
            qa.attempts.append(attempt_rec)

            if not passes_gate(scores, self.cfg):
                attempt_rec["stage"] = "judge_gate_failed"
                feedback = scores.rationale or (
                    "Improve faithfulness to the source context and relevance "
                    "to the instruction."
                )
                new_context = self._retry_context(
                    instruction, feedback, context_retries
                )
                if new_context is not None:
                    context_text = new_context
                    context_retries += 1
                continue

            review = review_section(self.llm, instruction, context_text, content)
            attempt_rec["review"] = {"approved": review["approved"],
                                     "feedback": review["feedback"]}
            if review["approved"]:
                attempt_rec["stage"] = "approved"
                qa.approved = True
                return outcome

            attempt_rec["stage"] = "review_failed"
            feedback = review["feedback"] or "Revise per reviewer comments."
            new_context = self._retry_context(instruction, feedback, context_retries)
            if new_context is not None:
                context_text = new_context
                context_retries += 1

        qa.flagged_for_review = True
        qa.notes.append(
            f"section failed automated QA after {self.cfg.qa.max_author_attempts} "
            "attempts; flagged for human curator review"
        )
        return outcome

    def _retry_context(self, instruction, feedback, retries) -> str | None:
        """The agent may re-rank chunks / retrieve a different chunk set when
        it deems the provided context insufficient (QA feedback is the cue).
        Returns the new context text, or None to keep the current context."""
        if retries >= self.cfg.qa.max_context_retries:
            return None
        new_query = self.retriever.rewrite_query(instruction.instruction, feedback)
        context = self.retriever.build_context(new_query, instruction.refs)
        if not context or not context.text.strip():
            return None
        return context.text
