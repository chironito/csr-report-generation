"""LLM client abstraction.

Two implementations:

* :class:`AzureOpenAIClient` - talks to Azure OpenAI deployments. A mid-range
  model (default ``gpt-4.1-mini``) powers the authoring agent and the judge;
  a larger model (default ``gpt-4.1``) powers the reviewer. Embeddings come
  from a text-embedding deployment.
* :class:`MockLLMClient` - fully deterministic, offline. Used for tests and
  the end-to-end demo. Its ``complete`` dispatches on a ``task:`` tag that
  every pipeline prompt includes, so each pipeline stage gets a canned but
  sensible answer. Embeddings are hashed bag-of-word vectors, which make
  cosine similarity behave like keyword overlap - good enough to exercise
  retrieval logic without network access.
"""
from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from hashlib import md5


class LLMJSONError(RuntimeError):
    """Raised when the model output cannot be parsed as JSON."""


def extract_json(text: str):
    """Extract the first JSON object/array from a completion.

    Tolerates code fences and prose around the JSON.
    """
    text = text.strip()
    # Strip ```json ... ``` fences if present.
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise LLMJSONError(f"no valid JSON found in completion: {text[:200]!r}")


class LLMClient(ABC):
    """Minimal chat + embedding interface used across the pipeline."""

    name = "base"

    @abstractmethod
    def complete(self, system: str, user: str, *, temperature: float = 0.2,
                 max_tokens: int = 2048, model: str = "author") -> str:
        """Run a chat completion. ``model`` is a role: author|judge|review."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""

    def complete_json(self, system: str, user: str, *, max_tokens: int = 2048,
                      model: str = "author", retries: int = 1):
        """Complete and parse JSON, retrying once with a repair nudge."""
        try:
            return extract_json(self.complete(system, user, max_tokens=max_tokens, model=model))
        except LLMJSONError:
            if retries <= 0:
                raise
        repair = (
            "Your previous reply was not valid JSON. Reply with ONLY a "
            "single valid JSON value, no prose, no code fences."
        )
        return extract_json(
            self.complete(system, user + "\n\n" + repair, max_tokens=max_tokens, model=model)
        )


# --------------------------------------------------------------------------
# Azure OpenAI
# --------------------------------------------------------------------------

class AzureOpenAIClient(LLMClient):
    """Azure OpenAI client built on the ``openai`` SDK (imported lazily)."""

    name = "azure"

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import AzureOpenAI  # lazy: SDK may not be installed

            if not self.cfg.azure_endpoint or not self.cfg.azure_api_key:
                raise RuntimeError(
                    "Azure OpenAI requires AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY."
                )
            self._client = AzureOpenAI(
                azure_endpoint=self.cfg.azure_endpoint,
                api_key=self.cfg.azure_api_key,
                api_version=self.cfg.azure_api_version,
            )
        return self._client

    def _deployment(self, role: str) -> str:
        return {
            "author": self.cfg.author_deployment,
            "judge": self.cfg.judge_deployment,
            "review": self.cfg.review_deployment,
        }.get(role, self.cfg.author_deployment)

    def complete(self, system: str, user: str, *, temperature: float = 0.2,
                 max_tokens: int = 2048, model: str = "author") -> str:
        resp = self.client.chat.completions.create(
            model=self._deployment(model),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        # Embedding endpoints cap request size; batch conservatively.
        batch = 16
        for i in range(0, len(texts), batch):
            resp = self.client.embeddings.create(
                model=self.cfg.embed_deployment, input=texts[i : i + batch]
            )
            out.extend(d.embedding for d in resp.data)
        return out


# --------------------------------------------------------------------------
# Mock
# --------------------------------------------------------------------------

_MOCK_DIM = 256


class MockLLMClient(LLMClient):
    """Deterministic offline client keyed on ``task:`` tags in prompts.

    Every pipeline prompt embeds a line like ``task: judge`` so the mock can
    reply appropriately. Tests can subclass and override ``_reply`` to force
    specific behaviour (e.g. a failing QA score).
    """

    name = "mock"

    def __init__(self):
        self.calls: list[dict] = []

    # -- embeddings: hashed bag-of-words -----------------------------------
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    @staticmethod
    def _embed_one(text: str) -> list[float]:
        vec = [0.0] * _MOCK_DIM
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            digest = md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % _MOCK_DIM
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    # -- completions --------------------------------------------------------
    def complete(self, system: str, user: str, *, temperature: float = 0.2,
                 max_tokens: int = 2048, model: str = "author") -> str:
        self.calls.append({"system": system, "user": user, "model": model})
        task = ""
        m = re.search(r"task:\s*([a-z_]+)", system + "\n" + user)
        if m:
            task = m.group(1)
        return self._reply(task, system, user, model)

    def _reply(self, task: str, system: str, user: str, model: str) -> str:
        if task == "parse_toc":
            return json.dumps(self._mock_toc(user))
        if task == "parse_references":
            return json.dumps(self._mock_references(user))
        if task == "judge":
            return json.dumps(
                {
                    "faithfulness": 1.0,
                    "relevance": 1.0,
                    "toxicity": 0.0,
                    "bias": 0.0,
                    "rationale": "Mock judge: content is grounded in the provided context.",
                }
            )
        if task == "review":
            return json.dumps({"approved": True, "feedback": ""})
        if task == "rewrite_query":
            lines = [ln.strip("- ").strip() for ln in user.splitlines() if ln.strip()]
            return json.dumps({"query": " ".join(lines)[:400] or "clinical study report"})
        if task == "transform_table":
            rows = json.loads(user.split("ROWS:", 1)[1].split("\n\nINSTRUCTION", 1)[0]) \
                if "ROWS:" in user else []
            return json.dumps({"rows": rows})
        # Default: authoring.
        instruction_id = ""
        m = re.search(r"instruction id:\s*(\S+)", user)
        if m:
            instruction_id = m.group(1)
        context = re.search(r"---CONTEXT BEGIN---\n(.*?)\n---CONTEXT END---", user, re.S)
        snippet = ""
        if context:
            first = next(
                (ln for ln in context.group(1).splitlines() if ln.strip()), ""
            )
            snippet = first[:160]
        return (
            f"{snippet}\n\nThis section was mock-authored for instruction "
            f"'{instruction_id}'. The narrative summarises the retrieved "
            f"source fragments above without introducing new facts."
        )

    # -- canned TOC / references fallbacks ---------------------------------
    @staticmethod
    def _mock_toc(user: str) -> list[dict]:
        try:
            lines = json.loads(user.split("LINES:", 1)[1].split("\n", 1)[0]) \
                if "LINES:" in user else []
        except Exception:
            lines = []
        if isinstance(lines, str):
            lines = lines.splitlines()
        entries = []
        for line in lines:
            m = re.match(r"^\s*(\d+(?:\.\d+)*)\.?\s+(\S.*?)\s*\.*\s*\d*\s*$", str(line))
            if m:
                entries.append({"number": m.group(1), "title": m.group(2).strip(". ")})
        return entries

    @staticmethod
    def _mock_references(user: str) -> list[dict]:
        try:
            lines = json.loads(user.split("LINES:", 1)[1].split("\n", 1)[0]) \
                if "LINES:" in user else []
        except Exception:
            lines = []
        if isinstance(lines, str):
            lines = lines.splitlines()
        refs = []
        for line in lines:
            m = re.match(r"^\s*[\[(]?(\d+)[\]).,]?\s+(.+)$", str(line))
            if m:
                refs.append({"number": int(m.group(1)), "text": m.group(2).strip()})
        return refs


def make_client(cfg):
    """Factory: build the configured LLM client."""
    if cfg.llm_backend == "azure":
        return AzureOpenAIClient(cfg)
    return MockLLMClient()
