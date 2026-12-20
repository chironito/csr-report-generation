"""Vector stores: JSON-backed local store (dev/tests) and pgvector (prod)."""
from __future__ import annotations

import json
import math
import os


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


class VectorStore:
    """Interface used by the retriever."""

    def add_chunks(self, chunks) -> None:
        raise NotImplementedError

    def all_chunks(self):
        raise NotImplementedError

    def search(self, query_embedding: list[float], k: int = 8,
               doc_types: list[str] | None = None,
               kinds: list[str] | None = None) -> list[tuple]:
        """Return [(chunk, score)] best-first."""
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError


class LocalVectorStore(VectorStore):
    """In-memory store persisted as a single JSON file (dev + tests)."""

    def __init__(self, path: str | None = None):
        self.path = path
        self._chunks = []
        if path and os.path.exists(path):
            self.load()

    def add_chunks(self, chunks) -> None:
        self._chunks.extend(chunks)
        if self.path:
            self.save()

    def all_chunks(self):
        return list(self._chunks)

    def reset(self) -> None:
        self._chunks = []
        if self.path and os.path.exists(path := self.path):
            os.remove(path)

    def search(self, query_embedding, k=8, doc_types=None, kinds=None):
        scored = []
        for chunk in self._chunks:
            if doc_types and chunk.doc_type not in doc_types:
                continue
            if kinds and chunk.kind not in kinds:
                continue
            if not chunk.embedding:
                continue
            scored.append((chunk, cosine(query_embedding, chunk.embedding)))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:k]

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump([c.to_json() for c in self._chunks], fh)

    def load(self) -> None:
        from .chunking import Chunk

        with open(self.path, encoding="utf-8") as fh:
            data = json.load(fh)
        self._chunks = [Chunk.from_json(d) for d in data]


class PgVectorStore(VectorStore):
    """PostgreSQL + pgvector store for production.

    Uses ``psycopg`` (imported lazily). The schema is created on first use;
    embeddings are stored with a configurable dimension that must match the
    embedding deployment.
    """

    DDL = """
    CREATE TABLE IF NOT EXISTS csr_chunks (
        id            TEXT PRIMARY KEY,
        doc_type      TEXT NOT NULL,
        doc_name      TEXT NOT NULL DEFAULT '',
        kind          TEXT NOT NULL,
        number        TEXT NOT NULL DEFAULT '',
        title         TEXT NOT NULL DEFAULT '',
        subtitle      TEXT NOT NULL DEFAULT '',
        parent_id     TEXT NOT NULL DEFAULT '',
        match_text    TEXT NOT NULL DEFAULT '',
        text          TEXT NOT NULL DEFAULT '',
        xml_b64       TEXT NOT NULL DEFAULT '',
        meta          JSONB NOT NULL DEFAULT '{}'::jsonb,
        embedding     VECTOR(%(dim)s)
    );
    CREATE INDEX IF NOT EXISTS csr_chunks_kind_idx ON csr_chunks (kind);
    """

    def __init__(self, dsn: str, dim: int = 3072, table: str = "csr_chunks"):
        self.dsn = dsn
        self.dim = dim
        self.table = table
        self._conn = None

    @property
    def conn(self):
        if self._conn is None:
            import psycopg  # lazy

            self._conn = psycopg.connect(self.dsn)
        return self._conn

    def ensure_schema(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("SELECT 1 FROM information_schema.tables "
                        "WHERE table_name = %s", (self.table,))
            exists = cur.fetchone()
        if not exists:
            with self.conn.cursor() as cur:
                cur.execute(self.DDL, {"dim": self.dim})
        self.conn.commit()

    def add_chunks(self, chunks) -> None:
        from psycopg.types.json import Jsonb  # lazy

        rows = []
        for c in chunks:
            emb = "[" + ",".join(f"{x:.6f}" for x in c.embedding) + "]"
            rows.append((c.id, c.doc_type, c.doc_name, c.kind, c.number, c.title,
                         c.subtitle, c.parent_id, c.match_text, c.text,
                         c.xml_b64, Jsonb(c.meta or {}), emb))
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, doc_type, doc_name, kind, number,"
                " title, subtitle, parent_id, match_text, text, xml_b64, meta, embedding)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
                " ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding,"
                " text = EXCLUDED.text, match_text = EXCLUDED.match_text",
                rows,
            )
        self.conn.commit()

    def all_chunks(self):
        """Load all chunks (embeddings excluded) for TFL/figure lookup."""
        from .chunking import Chunk

        out = []
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT id, doc_type, doc_name, kind, number, title, subtitle,"
                f" parent_id, match_text, text, xml_b64, meta FROM {self.table}"
            )
            for row in cur.fetchall():
                (cid, doc_type, doc_name, kind, number, title, subtitle, parent_id,
                 match_text, text, xml_b64, meta) = row
                out.append(Chunk(id=cid, doc_type=doc_type, doc_name=doc_name,
                                 kind=kind, number=number, title=title,
                                 subtitle=subtitle, parent_id=parent_id,
                                 match_text=match_text, text=text,
                                 xml_b64=xml_b64, meta=meta or {}))
        return out

    def reset(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"TRUNCATE {self.table}")
        self.conn.commit()

    def search(self, query_embedding, k=8, doc_types=None, kinds=None):
        emb = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
        where, params = [], []
        if doc_types:
            where.append("doc_type = ANY(%s)")
            params.append(list(doc_types))
        if kinds:
            where.append("kind = ANY(%s)")
            params.append(list(kinds))
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        sql = (
            f"SELECT id, doc_type, doc_name, kind, number, title, subtitle,"
            f" parent_id, match_text, text, xml_b64, meta,"
            f" 1 - (embedding <=> %s::vector) AS score"
            f" FROM {self.table} {clause}"
            f" ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        from .chunking import Chunk

        out = []
        with self.conn.cursor() as cur:
            cur.execute(sql, (emb, emb, *params, k))
            for row in cur.fetchall():
                (cid, doc_type, doc_name, kind, number, title, subtitle, parent_id,
                 match_text, text, xml_b64, meta, score) = row
                chunk = Chunk(id=cid, doc_type=doc_type, doc_name=doc_name,
                              kind=kind, number=number, title=title,
                              subtitle=subtitle, parent_id=parent_id,
                              match_text=match_text, text=text, xml_b64=xml_b64,
                              meta=meta or {})
                out.append((chunk, float(score)))
        return out


def make_store(cfg, path: str | None = None) -> VectorStore:
    if cfg.store == "pgvector" and cfg.pg_dsn:
        store = PgVectorStore(cfg.pg_dsn, dim=cfg.embed_dimensions)
        store.ensure_schema()
        return store
    return LocalVectorStore(path)
