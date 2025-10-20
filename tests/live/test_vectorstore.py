"""Live database smoke test (skipped when Postgres or PGVector is unavailable)"""

import os
from typing import Iterable

import psycopg2
import pytest

from app.vectorstore import DocumentChunk, ScoredDocument, VectorStore
from tests.conftest import _embedder_for


def _can_connect_to_live_db() -> bool:
    try:
        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USER", "raguser"),
            password=os.getenv("POSTGRES_PASSWORD", "ragpassword"),
            dbname=os.getenv("POSTGRES_DB", "ragdb"),
            connect_timeout=2,
        )
    except psycopg2.OperationalError:
        return False
    else:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                return cur.fetchone() is not None
        finally:
            conn.close()


@pytest.fixture(scope="module")
def live_store() -> Iterable[VectorStore]:
    if not _can_connect_to_live_db():
        pytest.skip("Postgres with pgvector extension not reachable")

    store = VectorStore(
        dimension=3,
        table_name="unit_vector_docs",
        embedder=_embedder_for(3),  # type: ignore[arg-type]
        ivfflat_lists=32,
    )
    store.clear()
    yield store
    store.drop()
    store.close()


def test_round_trip_against_live_postgres(live_store: VectorStore) -> None:
    live_store.add_documents_sync(
        [
            DocumentChunk(content="alpha"),
            DocumentChunk(content="omega"),
            DocumentChunk(content="alpha beta", metadata={"topic": "mixed"}),
        ]
    )
    results = live_store.query_similarity_sync("alpha", top_k=2)
    assert isinstance(results[0], ScoredDocument)
    assert "alpha" in results[0].content
    assert results[0].distance <= results[1].distance
    live_store.clear()
    post_clear = live_store.query_similarity_sync("alpha", top_k=5)
    assert post_clear == []
