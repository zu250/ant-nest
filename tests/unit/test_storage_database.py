"""Tests for the async SQLite gateway: schema, transactions, savepoints, concurrency."""

from __future__ import annotations

import asyncio
from pathlib import Path

import aiosqlite
import pytest

from ant_nest.errors import ConflictError, StorageError
from ant_nest.storage import Database, SCHEMA_VERSION

_TABLES = {
    "engine_leases",
    "goals",
    "plans",
    "tasks",
    "task_dependencies",
    "task_runs",
    "artifacts",
    "validations",
    "memory_entries",
    "llm_calls",
    "budget_reservations",
}


async def _insert_lease(db: Database, name: str, owner: str = "owner") -> None:
    await db.execute(
        "INSERT INTO engine_leases (name, owner_id, acquired_at, heartbeat_at, expires_at) "
        "VALUES (?, ?, '2026-01-01T00:00:00.000000Z', '2026-01-01T00:00:00.000000Z', "
        "'2026-01-01T00:01:00.000000Z')",
        (name, owner),
    )


async def _lease_names(db: Database) -> set[str]:
    rows = await db.fetchall("SELECT name FROM engine_leases")
    return {row["name"] for row in rows}


async def test_initialize_creates_schema_wal_and_reopens(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "ant_nest.db"
    db = Database(db_path)
    assert db.is_initialized is False

    await db.initialize()
    await db.initialize()  # idempotent

    assert db.is_initialized is True
    assert db_path.is_file()
    assert await db.schema_version() == SCHEMA_VERSION

    rows = await db.fetchall(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    )
    assert _TABLES <= {row["name"] for row in rows}

    journal = await db.fetchone("PRAGMA journal_mode")
    foreign_keys = await db.fetchone("PRAGMA foreign_keys")
    assert journal is not None and journal["journal_mode"].lower() == "wal"
    assert foreign_keys is not None and foreign_keys["foreign_keys"] == 1

    await _insert_lease(db, "persisted")
    await db.close()
    assert db.is_initialized is False

    reopened = Database(db_path)
    await reopened.initialize()
    assert await _lease_names(reopened) == {"persisted"}
    await reopened.close()


async def test_methods_require_initialize(tmp_path: Path) -> None:
    db = Database(tmp_path / "not-ready.db")

    with pytest.raises(StorageError, match="尚未初始化"):
        await db.fetchall("SELECT 1")
    with pytest.raises(StorageError, match="尚未初始化"):
        await db.execute("SELECT 1")
    with pytest.raises(StorageError, match="尚未初始化"):
        async with db.transaction():
            pass


async def test_transaction_commit_and_rollback(tmp_path: Path) -> None:
    db = Database(tmp_path / "tx.db")
    await db.initialize()
    try:
        # Autocommit statement outside an explicit transaction.
        await _insert_lease(db, "auto")

        with pytest.raises(ConflictError):
            async with db.transaction():
                await _insert_lease(db, "rolled-back")
                await _insert_lease(db, "rolled-back")  # primary key conflict
        assert await _lease_names(db) == {"auto"}

        with pytest.raises(RuntimeError, match="boom"):
            async with db.transaction():
                await _insert_lease(db, "app-error")
                raise RuntimeError("boom")
        assert await _lease_names(db) == {"auto"}

        async with db.transaction():
            await _insert_lease(db, "committed")
        assert await _lease_names(db) == {"auto", "committed"}
    finally:
        await db.close()


async def test_nested_transaction_uses_savepoints(tmp_path: Path) -> None:
    db = Database(tmp_path / "savepoint.db")
    await db.initialize()
    try:
        async with db.transaction():
            await _insert_lease(db, "outer-1")
            with pytest.raises(ValueError, match="inner failure"):
                async with db.transaction():
                    await _insert_lease(db, "inner-rolled-back")
                    raise ValueError("inner failure")
            async with db.transaction():
                await _insert_lease(db, "inner-committed")
            await _insert_lease(db, "outer-2")

        assert await _lease_names(db) == {"outer-1", "inner-committed", "outer-2"}
    finally:
        await db.close()


async def test_concurrent_transactions_are_serialized(tmp_path: Path) -> None:
    db = Database(tmp_path / "concurrent.db")
    await db.initialize()
    try:
        await db.execute("CREATE TABLE counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL)")
        await db.execute("INSERT INTO counters (name, value) VALUES ('c', 0)")

        async def increment_many(times: int) -> None:
            for _ in range(times):
                async with db.transaction():
                    row = await db.fetchone("SELECT value FROM counters WHERE name = 'c'")
                    assert row is not None
                    await asyncio.sleep(0)
                    await db.execute(
                        "UPDATE counters SET value = ? WHERE name = 'c'",
                        (int(row["value"]) + 1,),
                    )

        await asyncio.gather(*(increment_many(10) for _ in range(5)))
        final = await db.fetchone("SELECT value FROM counters WHERE name = 'c'")
        assert final is not None and final["value"] == 50
    finally:
        await db.close()


async def test_in_memory_database_supports_roundtrip() -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        await _insert_lease(db, "mem")
        assert await _lease_names(db) == {"mem"}
        assert await db.schema_version() == SCHEMA_VERSION
    finally:
        await db.close()


async def test_newer_schema_version_is_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "future.db"
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute("PRAGMA user_version = 999")
        await conn.commit()

    db = Database(db_path)
    with pytest.raises(StorageError, match="高于当前程序支持"):
        await db.initialize()
    assert db.is_initialized is False
