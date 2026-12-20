"""Clinical Study Report (CSR) generation pipeline.

Deterministic-first parsing of Protocol / SAP / TFL documents into a
parent-child RAG library, template-driven AI authoring, and an LLM-judge
QA loop. LLM calls are used only where regex fails or prose must be
authored; tables and figures are inserted as XML elements and never
generated or edited by an LLM.
"""

__version__ = "0.1.0"
