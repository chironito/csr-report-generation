"""End-to-end demo: build synthetic inputs and run the full pipeline offline.

Usage (requires python-docx for input generation; the pipeline itself runs
with the deterministic mock LLM so no network is needed):

    python scripts/run_demo.py

Produces demo/output/CSR_XYZ-101.docx and demo/output/qa_report.json.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

DEMO = os.path.join(ROOT, "demo")
OUT = os.path.join(DEMO, "output")


def main() -> int:
    inputs = os.path.join(DEMO, "inputs.zip")
    template = os.path.join(DEMO, "template.docx")
    if not (os.path.exists(inputs) and os.path.exists(template)):
        from make_demo_inputs import main as make_inputs

        make_inputs()

    from csr_pipeline.config import PipelineConfig
    from csr_pipeline.index.store import LocalVectorStore
    from csr_pipeline.pipeline import CSRPipeline

    os.makedirs(OUT, exist_ok=True)
    cfg = PipelineConfig()  # mock backend by default
    store = LocalVectorStore(os.path.join(OUT, "chunks.json"))
    pipeline = CSRPipeline(cfg, store=store)

    print("== indexing inputs ==")
    summary = pipeline.ingest_and_index(inputs, os.path.join(OUT, "workspace"))
    print("chunk counts:", summary.get("chunk_counts"))
    print("toc methods:", summary.get("toc_methods"))
    if not summary.get("ok"):
        print("ingestion failed:", summary)
        return 1

    print("\n== authoring report ==")

    def progress(instruction, outcome):
        status = "approved" if outcome.qa.approved else (
            "FLAGGED" if outcome.qa.flagged_for_review else "insert-only"
        )
        print(f"  {instruction.id:20s} {status}")

    report = pipeline.author_report(
        template,
        os.path.join(OUT, "CSR_XYZ-101.docx"),
        os.path.join(OUT, "qa_report.json"),
        progress=progress,
    )
    print(f"\nsections: {len(report['sections'])}, flagged: {report['flagged_count']}")
    print(f"output: {report['output']}")
    print(f"qa report: {os.path.join(OUT, 'qa_report.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
