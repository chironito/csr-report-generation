"""Pipeline configuration (env-var driven)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class QAConfig:
    # A section passes the judge gate when faithfulness/relevance are at
    # least the minimums and toxicity/bias are at most the maximums.
    faithfulness_min: float = 0.8
    relevance_min: float = 0.8
    toxicity_max: float = 0.0
    bias_max: float = 0.0
    # Author -> judge -> reviewer regeneration attempts per section.
    max_author_attempts: int = 3
    # Times the agent may re-rank / re-retrieve a different chunk set.
    max_context_retries: int = 2


@dataclass
class RetrievalConfig:
    top_k: int = 8
    max_context_chars: int = 12000
    # Score boost added per distinct reference-token hit when the agent
    # supplies explicit title/sub-title references.
    rerank_ref_boost: float = 0.15


@dataclass
class ChunkingConfig:
    # Sub-sections longer than this are split into smaller child chunks.
    max_child_chunk_chars: int = 1600


@dataclass
class PipelineConfig:
    qa: QAConfig = field(default_factory=QAConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)

    # "mock" (deterministic, offline) or "azure" (Azure OpenAI).
    llm_backend: str = "mock"
    # "local" (JSON-backed dev store) or "pgvector" (PostgreSQL + pgvector).
    store: str = "local"
    pg_dsn: str = ""

    # Azure OpenAI settings.
    azure_endpoint: str = ""
    azure_api_key: str = ""
    azure_api_version: str = "2024-10-21"
    author_deployment: str = "gpt-4.1-mini"      # mid-range authoring agent
    judge_deployment: str = "gpt-4.1-mini"       # LLM-as-judge metrics
    review_deployment: str = "gpt-4.1"           # larger reviewer model
    embed_deployment: str = "text-embedding-3-large"
    embed_dimensions: int = 3072

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        def env(name: str, default: str = "") -> str:
            return os.environ.get(name, default)

        cfg = cls()
        cfg.llm_backend = env("CSR_LLM", "mock").lower()
        cfg.store = env("CSR_STORE", "local").lower()
        cfg.pg_dsn = env("CSR_PG_DSN", "")
        cfg.azure_endpoint = env("AZURE_OPENAI_ENDPOINT", "")
        cfg.azure_api_key = env("AZURE_OPENAI_API_KEY", "")
        cfg.azure_api_version = env("AZURE_OPENAI_API_VERSION", "2024-10-21")
        cfg.author_deployment = env("CSR_AZURE_AUTHOR_DEPLOYMENT", "gpt-4.1-mini")
        cfg.judge_deployment = env("CSR_AZURE_JUDGE_DEPLOYMENT", "gpt-4.1-mini")
        cfg.review_deployment = env("CSR_AZURE_REVIEW_DEPLOYMENT", "gpt-4.1")
        cfg.embed_deployment = env("CSR_AZURE_EMBED_DEPLOYMENT", "text-embedding-3-large")
        try:
            cfg.embed_dimensions = int(env("CSR_EMBED_DIMENSIONS", "3072"))
        except ValueError:
            pass
        try:
            cfg.qa.max_author_attempts = int(env("CSR_QA_MAX_ATTEMPTS", "3"))
        except ValueError:
            pass
        return cfg
