"""Command line interface: python -m csr_pipeline <command> ..."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .config import PipelineConfig
from .pipeline import CSRPipeline


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="csr_pipeline",
        description="Clinical study report generation pipeline "
        "(Protocol/SAP + TFL RAG, template-driven authoring, QA loop).",
    )
    parser.add_argument("--backend", choices=["mock", "azure"], default=None,
                        help="LLM backend (default: CSR_LLM env or mock)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("index", help="ingest a zip and build the RAG index")
    p_ingest.add_argument("--input", required=True, help="input zip path")
    p_ingest.add_argument("--workspace", default="workspace")
    p_ingest.add_argument("--store-path", default="index/chunks.json")

    p_author = sub.add_parser("author", help="author the report from a template")
    p_author.add_argument("--template", required=True, help="template docx")
    p_author.add_argument("--output", required=True, help="output docx path")
    p_author.add_argument("--qa-report", default="qa_report.json")
    p_author.add_argument("--store-path", default="index/chunks.json")

    p_run = sub.add_parser("run", help="end-to-end: index + author")
    p_run.add_argument("--input", required=True, help="input zip path")
    p_run.add_argument("--template", required=True, help="template docx")
    p_run.add_argument("--output", required=True, help="output docx path")
    p_run.add_argument("--qa-report", default="qa_report.json")
    p_run.add_argument("--workspace", default="workspace")
    p_run.add_argument("--store-path", default="index/chunks.json")

    args = parser.parse_args(argv)
    cfg = PipelineConfig.from_env()
    if args.backend:
        cfg.llm_backend = args.backend

    if args.command in ("index", "run"):
        cfg.store = "local"
        pipeline = CSRPipeline(cfg, store=_local_store(args.store_path))
        summary = pipeline.ingest_and_index(args.input, args.workspace)
        print(json.dumps(summary, indent=2))
        if not summary.get("ok"):
            return 1
        if args.command == "index":
            return 0

    if args.command in ("author", "run"):
        if args.command == "author":
            pipeline = CSRPipeline(cfg, store=_local_store(args.store_path))
        report = pipeline.author_report(
            args.template, args.output, args.qa_report,
            progress=lambda ins, out: print(
                f"  authored: {ins.id} "
                f"({'approved' if out.qa.approved else 'FLAGGED'})", file=sys.stderr
            ),
        )
        print(json.dumps({
            "output": report["output"],
            "sections": len(report["sections"]),
            "flagged": report["flagged_count"],
        }, indent=2))
        return 0 if report["flagged_count"] == 0 else 2
    return 0


def _local_store(path: str):
    from .index.store import LocalVectorStore

    return LocalVectorStore(path)


if __name__ == "__main__":
    raise SystemExit(main())
