# CSR Generation Pipeline

Deterministic-first clinical study report generation: Protocol/SAP/TFL
documents are parsed into a parent/child RAG library, a template drives
AI authoring section by section, and an LLM-judge QA loop gates every
authored section before it reaches the output docx.

Design rule inherited from the Syneos CSR revamp: **the LLM never touches
XML**. Tables and figures are stored as document XML/blobs during parsing
and inserted verbatim by the builder. The LLM is used only where regex
parsing fails (fallback) and where prose must be authored. Sections that
fail QA after the retry budget are flagged for the human curator, never
silently improvised.

## Flow

```
inputs.zip ──ingest──> workspace
  │  *Protocol*.docx (mandatory)   ├──parse──> sections + TOC + references
  │  *SAP*.docx (optional)         │            (regex first, LLM fallback)
  │  tables/ figures/ listings/    └──index──> parent/child chunks -> vector store
  └───────────────────────────────────────────────┐
                                                  ▼
template.docx ──parse──> headings + csr-instruction blocks
                                                  │
                                                  ▼
                       authoring agent (mid-range model) + retriever
                                  │            ▲ QA feedback + re-retrieval
                                  ▼            │
                       QA: 4-metric judge gate, larger-model reviewer
                                  │
                                  ▼
                       output docx (template skeleton + XML inserts) + QA report
```

## Quick start

```bash
pip install -r requirements.txt
export $(cat .env.example | grep -v '^#' | cut -d= -f1 | xargs)  # or set real values

# offline demo with the deterministic mock LLM (no network needed)
python scripts/run_demo.py

# or step by step
python -m csr_pipeline index  --input inputs.zip --workspace ws
python -m csr_pipeline author --template template.docx --output report.docx

# end to end
python -m csr_pipeline run --input inputs.zip --template template.docx --output report.docx

# tests
python -m unittest discover -s tests -v
```

## Input package (zip)

| Path | Requirement | Notes |
|---|---|---|
| `*Protocol*.docx` | mandatory | name must contain "Protocol" |
| `*SAP*.docx` | optional | name must contain "SAP" |
| `tables/`, `figures/`, `listings/` | optional | folders matched case-insensitively |

Non-docx files are ignored with a warning. Unsafe paths (`../`, absolute)
are rejected.

## Parsing

**Protocol / SAP** (python-docx walk):

1. Find the Table of Contents; parse entries with regex; if too few
   entries parse, the LLM parses the raw lines into structured JSON.
   The TOC becomes the reference set of valid section numbers/titles.
2. Find the References section; same regex-then-LLM method.
3. Walk the body: headings (Word styles or TOC-numbered text) build a
   section tree. Each sub-section records a **title** and, when present,
   a **sub-title** (short bold/italic lead-in line). Text, tables and
   figure captions are captured in order.
4. Tables keep their original `w:tbl` XML (base64) plus a markdown
   rendering; figures keep only their caption (never the image).
5. Chunking: parent chunk = whole level-1 section; child chunk = whole
   sub-section, split further when oversized. Table chunks carry
   title/sub-title/table-markdown as their match text.

**TFLs**: every table gets a number and title from its caption
("Table 14.1.1: Summary of Primary Efficacy"). A captioned table with a
deeper number (14.1.1.1) is a **sub-table** stored with main number/title
plus sub number/title; uncaptioned tables after a main table become
generated sub-tables. RAG matches on **number + title only**. Table and
listing XML is stored verbatim. Figures store the image blob + extent
(raw `w:drawing` XML cannot cross documents because relationship ids
break) and are inserted by re-attaching the blob.

## Template format

The template docx contains the report structure as headings, with one or
more fenced instruction blocks under each heading:

```
{{#csr-instruction
id: results-primary
refs:
  - 6.1 Analysis Sets
  - "the primary efficacy analysis method from the SAP"
tfls:
  - number: "14.1.1"
    subtables: 14.1.1.1, 14.1.1.2      # optional; omit = main table only
  - title: Summary of Demographics
    transform: keep only the ITT rows  # optional; see below
figures:
  - 15.1.1 Primary Efficacy Forest Plot
instruction: |
  Write 3-5 paragraphs summarising the primary efficacy results.
#}}
```

* `refs` - reference section titles/sub-titles directly, or describe what
  you want (used for retrieval + deterministic reranking).
* `tfls` - tables/listings by number or title, with optional sub-table
  selection and optional per-item or block-level `transform`.
* `figures` - by number or title; fetch-and-insert only.
* `instruction` - the authoring brief. A block with tfls/figures but no
  instruction is insert-only (no LLM call at all).

The parser is a line-based mini-parser (no YAML dependency); unknown
fields are preserved.

## Authoring + QA loop

Per instruction:

1. Retrieve child chunks; rerank boosting chunks whose number/title match
   `refs`; promote parents for narrative grounding.
2. Insert-only blocks: resolve TFL/figure references deterministically,
   deep-insert stored XML/blobs with their captions. No LLM involved.
3. Narrative: the mid-range model authors prose grounded in the context
   with a hard no-invention rule (`[MISSING: ...]` placeholders).
4. **Judge gate**: faithfulness and relevance must be >= 0.8; toxicity
   and bias must be 0.
5. **Reviewer**: a larger model approves or returns feedback; the agent
   regenerates with the feedback in context and may rewrite the retrieval
   query (re-rank / different chunk set) when the context was the problem.
6. After the retry budget, the section is flagged in the QA report and
   annotated `[QA FLAG]` in the output for the human curator.

The **references-assignment agent** (hyperlinking the parsed bibliography
into the generated text) is not implemented yet.

## Output construction

The template is copied and stripped of all body text/tables/figures while
keeping titles, sub-titles, headers and footers. The authoring agent then
inserts authored paragraphs and stored XML elements under the bound
headings. Transformed tables are the only LLM path: XML is dropped and a
plain python-docx table is rebuilt from LLM-provided rows.

## Stores

* `LocalVectorStore` - JSON-backed, for dev/tests/demo.
* `PgVectorStore` - PostgreSQL + pgvector for production (lazy `psycopg`
  import; schema auto-created, cosine search via `<=>`).

## Configuration

See `.env.example`. Backends: `CSR_LLM=mock|azure`, `CSR_STORE=local|pgvector`.
