from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from psycopg2.extras import Json

from app.vectorstore import DocumentChunk, VectorStore
from tests.conftest import _embedder_for


def _build_pool_with_cursor() -> tuple[MagicMock, MagicMock, MagicMock]:
    cursor = MagicMock()
    cursor.fetchall.return_value = []

    cursor_ctx = MagicMock()
    cursor_ctx.__enter__.return_value = cursor
    cursor_ctx.__exit__.return_value = False

    conn = MagicMock()
    conn.cursor.return_value = cursor_ctx
    conn.commit = MagicMock()
    conn.rollback = MagicMock()

    pool = MagicMock()
    pool.getconn.return_value = conn
    pool.putconn = MagicMock()
    pool.closeall = MagicMock()

    return pool, conn, cursor


def test_initialize_schema_emits_expected_ddl() -> None:
    pool, conn, cursor = _build_pool_with_cursor()

    VectorStore(
        dimension=3,
        table_name="unit_docs",
        embedder=_embedder_for(3),  # type: ignore[arg-type]
        pool=pool,
        ivfflat_lists=32,
        fts_language="english",
    )

    statements = [str(call.args[0]) for call in cursor.execute.call_args_list]
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in stmt for stmt in statements)
    assert any('CREATE TABLE IF NOT EXISTS "unit_docs"' in stmt for stmt in statements)
    assert any("USING ivfflat" in stmt for stmt in statements)
    assert any("USING gin (to_tsvector" in stmt for stmt in statements)
    assert any("USING gin (metadata)" in stmt for stmt in statements)
    conn.commit.assert_called_once()
    conn.rollback.assert_not_called()
    pool.putconn.assert_called_once_with(conn)


def test_add_documents_sync_batches_insert(monkeypatch: pytest.MonkeyPatch) -> None:
    pool, conn, cursor = _build_pool_with_cursor()
    embedder = _embedder_for(
        3,
        overrides={
            "alpha": [0.1, 0.2, 0.3],
            "beta": [0.3, 0.2, 0.1],
        },
    )

    captured: dict[str, Any] = {}

    def capture_execute_values(
        cur: Any,
        query: str,
        argslist: list[tuple[Any, ...]],
        template: str | None = None,
        page_size: int = 100,
    ) -> None:
        captured["cursor"] = cur
        captured["query"] = query
        captured["rows"] = list(argslist)
        captured["template"] = template

    monkeypatch.setattr("app.vectorstore.execute_values", capture_execute_values)

    store = VectorStore(
        dimension=3,
        table_name="unit_docs",
        embedder=embedder,  # type: ignore[arg-type]
        pool=pool,
    )

    cursor.execute.reset_mock()
    conn.commit.reset_mock()
    conn.rollback.reset_mock()
    pool.putconn.reset_mock()

    store.add_documents_sync(
        [
            DocumentChunk(content="alpha", metadata={"section": 1}),
            "beta",
        ]
    )

    assert captured["cursor"] is cursor
    assert captured["template"] == "(%s, %s, %s::vector)"
    assert captured["query"].startswith('INSERT INTO "unit_docs"')

    rows = captured["rows"]
    assert rows[0][0] == "alpha"
    assert isinstance(rows[0][1], Json)
    assert rows[0][2].startswith("[") and rows[0][2].endswith("]")
    assert rows[1][0] == "beta"
    assert rows[1][1] is None

    commit_calls = conn.commit.call_args_list
    assert len(commit_calls) == 2
    analyze_call = cursor.execute.call_args_list[-1]
    assert "ANALYZE \"unit_docs\"" in str(analyze_call.args[0])
    conn.rollback.assert_not_called()
    pool.putconn.assert_called_once_with(conn)


def test_query_similarity_sync_returns_scored_documents() -> None:
    pool, conn, cursor = _build_pool_with_cursor()
    embedder = _embedder_for(3, overrides={"query": [0.1, 0.2, 0.3]})

    store = VectorStore(
        dimension=3,
        table_name="unit_docs",
        embedder=embedder,  # type: ignore[arg-type]
        pool=pool,
    )

    cursor.execute.reset_mock()
    pool.putconn.reset_mock()

    cursor.fetchall.return_value = [
        ("doc1", {"category": "alpha"}, 0.05),
        ("doc2", None, 0.8),
    ]

    results = store.query_similarity_sync(
        "query",
        top_k=2,
        metadata_filter={"category": "alpha"},
        full_text="alpha",
    )

    assert [doc.content for doc in results] == ["doc1", "doc2"]
    assert results[0].metadata == {"category": "alpha"}
    assert results[1].metadata is None
    assert pytest.approx(results[0].distance) == 0.05

    call_args = cursor.execute.call_args_list[-1]
    sql_statement = str(call_args.args[0])
    params = call_args.args[1]
    assert "ORDER BY distance" in sql_statement
    assert params[-1] == 2
    assert isinstance(params[1], Json)

    pool.putconn.assert_called_once_with(conn)


def test_clear_issues_delete() -> None:
    pool, conn, cursor = _build_pool_with_cursor()
    store = VectorStore(
        dimension=3,
        table_name="unit_docs",
        embedder=_embedder_for(3),  # type: ignore[arg-type]
        pool=pool,
    )

    cursor.execute.reset_mock()
    conn.commit.reset_mock()
    pool.putconn.reset_mock()

    store.clear()

    delete_call = cursor.execute.call_args_list[0]
    delete_sql = str(delete_call.args[0])
    assert 'DELETE FROM "unit_docs"' in delete_sql
    conn.commit.assert_called_once()
    pool.putconn.assert_called_once_with(conn)


def test_close_respects_external_pool() -> None:
    pool, _, _ = _build_pool_with_cursor()
    store = VectorStore(
        dimension=3,
        table_name="unit_docs",
        embedder=_embedder_for(3),  # type: ignore[arg-type]
        pool=pool,
    )

    pool.closeall.reset_mock()

    store.close()
    store.close()  # idempotency

    pool.closeall.assert_not_called()
