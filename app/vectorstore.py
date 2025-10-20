"""PGVector-backed vector store with connection pooling and metadata filters.

This module exposes a high-level `VectorStore` abstraction that orchestrates
PGVector inside PostgreSQL.  It is responsible for provisioning the schema,
writing embeddings in batches, executing similarity searches (optionally with
hybrid full-text and metadata filters), and cleaning up state when a session
ends.  The implementation is intentionally opinionated so that the rest of the
application can focus on retrieval-augmented generation without being coupled
to low-level database primitives.

Key characteristics
===================
* **Connection pooling** - uses psycopg2's `SimpleConnectionPool` (or a custom
  pool supplied by the caller) to avoid repeatedly opening new TCP connections.
* **Lazy embeddings** - SentenceTransformer is only instantiated on first use.
* **Schema management** - ensures the `vector` extension, a documents table,
  and performance-oriented indexes (IVFFLAT for vectors, GIN for text/JSONB).
* **Hybrid search hooks** - callers may pass JSON metadata filters and an
  optional full-text query; both are combined with semantic similarity when
  present.
* **Async-friendly API** - the public async methods delegate to their
  synchronous counterparts via `asyncio.to_thread`, keeping the interface
  compatible with Chainlit while staying psycopg2-native.

The default configuration targets cosine distance over 384-dimensional
MiniLM embeddings.  Adjust `dimension`, `ivfflat_lists`, or `fts_language`
according to the models and corpus sizes you operate with.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg2
from loguru import logger
from psycopg2.extensions import connection as PGConnection
from psycopg2.extras import Json, execute_values
from psycopg2.pool import SimpleConnectionPool
from pydantic import BaseModel, ConfigDict

from app.config import (
    DEVICE,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)

from sentence_transformers import SentenceTransformer


class DocumentChunk(BaseModel):
    """Container describing a chunk of text alongside optional metadata."""

    model_config = ConfigDict(frozen=True)

    content: str
    metadata: dict[str, Any] | None = None


class ScoredDocument(BaseModel):
    """A retrieved document chunk annotated with its similarity score."""

    model_config = ConfigDict(frozen=True)

    content: str
    distance: float
    metadata: dict[str, Any] | None


ChunkInput = str | DocumentChunk


class VectorStore:
    """High-level PGVector client with schema management and query helpers."""

    def __init__(
        self,
        *,
        dimension: int = 384,
        table_name: str = "documents",
        embedder: SentenceTransformer | None = None,
        pool: SimpleConnectionPool | None = None,
        min_pool_size: int = 1,
        max_pool_size: int = 4,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        ivfflat_lists: int = 100,
        fts_language: str = "english",
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self.dimension = dimension
        self.table_name = table_name
        self._table_sql = self._format_table_reference(table_name)
        self._fts_language = fts_language
        self._ivfflat_lists = ivfflat_lists
        self._model_name = model_name
        self._embedder: SentenceTransformer | None = embedder
        self._pool: SimpleConnectionPool
        self._owns_pool = pool is None
        self._closed = False

        if pool is None:
            logger.debug(
                "Creating SimpleConnectionPool to %s:%s/%s",
                POSTGRES_HOST,
                POSTGRES_PORT,
                POSTGRES_DB,
            )
            self._pool = SimpleConnectionPool(
                min_pool_size,
                max_pool_size,
                host=POSTGRES_HOST,
                port=POSTGRES_PORT,
                user=POSTGRES_USER,
                password=POSTGRES_PASSWORD,
                dbname=POSTGRES_DB,
                connect_timeout=5,
            )
        else:
            self._pool = pool

        self._initialize_schema()

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------
    @contextmanager
    def _borrow_conn(self) -> Iterator[PGConnection]:
        conn = self._pool.getconn()
        try:
            yield conn
        finally:
            self._pool.putconn(conn)

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info(
                f"Loading sentence transformer model: {self._model_name} into device: {DEVICE}"
            )
            self._embedder = SentenceTransformer(self._model_name, device=DEVICE)
        return self._embedder

    def _initialize_schema(self) -> None:
        with self._borrow_conn() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

                    table_sql = self._table_sql
                    embedding_index_sql = self._format_table_reference(
                        f"{self.table_name}_embedding_idx"
                    )
                    content_index_sql = self._format_table_reference(
                        f"{self.table_name}_content_tsv_idx"
                    )
                    metadata_index_sql = self._format_table_reference(
                        f"{self.table_name}_metadata_idx"
                    )

                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {table_sql} (
                            id BIGSERIAL PRIMARY KEY,
                            content TEXT NOT NULL,
                            metadata JSONB,
                            embedding VECTOR({self.dimension}) NOT NULL
                        )
                        """
                    )

                    if self._ivfflat_lists:
                        cur.execute(
                            f"""
                            CREATE INDEX IF NOT EXISTS {embedding_index_sql}
                            ON {table_sql} USING ivfflat (embedding vector_cosine_ops)
                            WITH (lists = {self._ivfflat_lists})
                            """
                        )

                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS {content_index_sql}
                        ON {table_sql} USING gin (to_tsvector(%s, content))
                        """,
                        (self._fts_language,),
                    )

                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS {metadata_index_sql}
                        ON {table_sql} USING gin (metadata)
                        """
                    )
                conn.commit()
            except psycopg2.Error:
                conn.rollback()
                logger.exception(
                    f"Failed to initialise vector store schema for table '{self.table_name}'",
                )
                raise

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------
    def _normalize_chunks(self, chunks: list[ChunkInput]) -> list[DocumentChunk]:
        normalized: list[DocumentChunk] = []
        for chunk in chunks:
            if isinstance(chunk, DocumentChunk):
                normalized.append(chunk)
            elif isinstance(chunk, str):
                normalized.append(DocumentChunk(content=chunk))
            else:
                msg = f"chunks must be strings or DocumentChunk instances; got {type(chunk)}"
                logger.error(msg)
                raise TypeError(msg)
        return normalized

    def _encode_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embedder = self._get_embedder()
        try:
            vectors = embedder.encode(list(texts), convert_to_numpy=True)
        except TypeError:
            vectors = embedder.encode(list(texts))
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        result: list[list[float]] = []
        for vector in vectors:
            floats = [float(value) for value in vector]
            if len(floats) != self.dimension:
                msg = f"Embedding dimension {len(floats)} does not match configured dimension {self.dimension}"
                logger.error(msg)
                raise ValueError(msg)
            result.append(floats)
        if len(result) != len(texts):
            msg = f"Embedding backend returned {len(result)} vectors for {len(texts)} texts"
            logger.error(msg)
            raise ValueError(msg)
        return result

    def _vector_literal(self, embedding: list[float]) -> str:
        if len(embedding) != self.dimension:
            msg = f"Embedding dimension {len(embedding)} does not match configured dimension {self.dimension}"
            logger.error(msg)
            raise ValueError(msg)
        values = ",".join(f"{float(value):.8f}" for value in embedding)
        return f"[{values}]"

    @staticmethod
    def _format_table_reference(table_name: str) -> str:
        parts = table_name.split(".")
        if any(part == "" for part in parts):
            msg = "table_name must not contain empty identifier components"
            logger.error(msg)
            raise ValueError(msg)
        # part.replace(chr(34), chr(34) + chr(34)) <==> part.replace('"', '""')
        return ".".join(
            f'"{part.replace(chr(34), chr(34) + chr(34))}"' for part in parts
        )

    # ------------------------------------------------------------------
    # Public API (synchronous)
    # ------------------------------------------------------------------
    def add_documents_sync(self, chunks: list[ChunkInput]) -> None:
        normalized = self._normalize_chunks(chunks)
        if not normalized:
            raise ValueError("chunks must not be empty")
        embeddings = self._encode_texts([chunk.content for chunk in normalized])
        rows = []
        for chunk, embedding in zip(normalized, embeddings, strict=True):
            metadata_value = (
                Json(chunk.metadata) if chunk.metadata is not None else None
            )
            rows.append(
                (chunk.content, metadata_value, self._vector_literal(embedding))
            )

        insert_sql = (
            f"INSERT INTO {self._table_sql} (content, metadata, embedding) VALUES %s"
        )

        with self._borrow_conn() as conn:
            try:
                with conn.cursor() as cur:
                    execute_values(
                        cur,
                        insert_sql,
                        rows,
                        template="(%s, %s, %s::vector)",
                    )
                conn.commit()
            except psycopg2.Error:
                conn.rollback()
                logger.exception("Failed to insert %s documents", len(rows))
                raise

            try:
                with conn.cursor() as cur:
                    # * ANALYZE updates PostgreSQL’s table statistics, including the quantization data pgvector’s IVFFLAT index needs to serve neighbors.
                    # * Without it, freshly inserted embeddings sit in the heap but the IVFFLAT index still points to its previous centroids,
                    # * so cosine searches return zero rows even though the data exists.
                    # * Running ANALYZE right after each insert keeps those statistics current,
                    # * letting vector searches immediately see the new chunks instead of waiting for a manual ANALYZE (or autovacuum) cycle.
                    cur.execute(f"ANALYZE {self._table_sql}")
                conn.commit()
            except psycopg2.Error:
                conn.rollback()
                logger.exception(
                    "Failed to refresh vector index statistics for table '%s'",
                    self.table_name,
                )
                raise

    def query_similarity_sync(
        self,
        query: str,
        *,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        full_text: str | None = None,
    ) -> list[ScoredDocument]:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query_vector = self._encode_texts([query])[0]
        vector_literal = self._vector_literal(query_vector)

        where_clauses: list[str] = []
        params: list[Any] = [vector_literal]
        if metadata_filter:
            # * Find rows where the metadata column contains all key-value pairs specified in the provided metadata_filter.
            where_clauses.append("metadata @> %s::jsonb")
            params.append(Json(metadata_filter))
        if full_text:
            # * Find rows where the searchable version of the content column matches the provided full_text search query.
            where_clauses.append("to_tsvector(%s, content) @@ plainto_tsquery(%s, %s)")
            params.extend([self._fts_language, self._fts_language, full_text])
        where_sql = ""
        if where_clauses:
            where_sql = " WHERE " + " AND ".join(where_clauses)
        params.append(top_k)

        select_sql = (
            "SELECT content, metadata, embedding <=> %s::vector AS distance "
            f"FROM {self._table_sql}"
            f"{where_sql} "
            "ORDER BY distance "
            "LIMIT %s"
        )

        with self._borrow_conn() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(select_sql, params)
                    rows = cur.fetchall()
            except psycopg2.Error:
                logger.exception(
                    "Similarity query failed for table '%s'", self.table_name
                )
                raise

        return [
            ScoredDocument(content=row[0], metadata=row[1], distance=float(row[2]))
            for row in rows
        ]

    def clear(self) -> None:
        with self._borrow_conn() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(f"DELETE FROM {self._table_sql}")
                conn.commit()
            except psycopg2.Error:
                conn.rollback()
                logger.exception(
                    "Failed to clear documents table '%s'", self.table_name
                )
                raise

    def drop(self) -> None:
        with self._borrow_conn() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(f"DROP TABLE IF EXISTS {self._table_sql}")
                conn.commit()
            except psycopg2.Error:
                conn.rollback()
                logger.exception("Failed to drop documents table '%s'", self.table_name)
                raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_pool:
            self._pool.closeall()

    # ------------------------------------------------------------------
    # Public API (async wrappers)
    # ------------------------------------------------------------------
    async def add_documents(self, chunks: list[ChunkInput]) -> None:
        await asyncio.to_thread(self.add_documents_sync, chunks)

    async def query_similarity(
        self,
        query: str,
        *,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        full_text: str | None = None,
    ) -> list[ScoredDocument]:
        return await asyncio.to_thread(
            self.query_similarity_sync,
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
            full_text=full_text,
        )

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------
    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            logger.debug(
                "VectorStore.__del__ swallow exception during close", exc_info=True
            )
