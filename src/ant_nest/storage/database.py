"""Async SQLite gateway for ANT NEST.

A single aiosqlite connection is shared by all repositories. Normal statements
are serialised by an asyncio lock (autocommit mode). ``transaction()`` takes
the lock and issues ``BEGIN IMMEDIATE``; repository methods called inside it
join the same transaction through savepoints, so multi-table state changes can
be composed atomically. Never await unrelated child tasks that use the
database while holding a transaction, and never perform network calls inside
one.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite

from ant_nest.errors import ConflictError, StorageError
from ant_nest.storage.schema import MIGRATIONS, SCHEMA_VERSION

_MEMORY_DATABASE = ":memory:"


@dataclass(frozen=True, slots=True)
class _TransactionState:
    owner: asyncio.Task[Any]
    depth: int


class Database:
    """Owns the SQLite connection, schema migration and transaction scope."""

    def __init__(
        self,
        path: str | Path,
        *,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self._database = str(path)
        self._is_memory = self._database == _MEMORY_DATABASE
        self.path = Path(self._database) if not self._is_memory else None
        self.busy_timeout_ms = int(busy_timeout_ms)
        self._conn: aiosqlite.Connection | None = None
        self._initialized = False
        self._lock = asyncio.Lock()
        self._tx_state: ContextVar[_TransactionState | None] = ContextVar(
            f"ant_nest_tx_state_{id(self)}", default=None
        )

    # ------------------------------------------------------------------ lifecycle
    @property
    def is_initialized(self) -> bool:
        return self._initialized

    async def initialize(self) -> None:
        """Open the database, enable WAL/foreign keys and apply migrations."""
        async with self._lock:
            if self._initialized and self._conn is not None:
                return
            if not self._is_memory and self.path is not None:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise StorageError(
                        f"无法创建数据库目录 {self.path.parent}: {exc}"
                    ) from exc

            try:
                conn = await aiosqlite.connect(
                    self._database,
                    isolation_level=None,
                    timeout=self.busy_timeout_ms / 1000,
                )
            except (OSError, aiosqlite.Error) as exc:
                raise StorageError(f"无法打开数据库 {self._database}: {exc}") from exc

            try:
                conn.row_factory = aiosqlite.Row
                await conn.execute("PRAGMA foreign_keys = ON")
                await conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
                await conn.execute("PRAGMA synchronous = NORMAL")
                await conn.execute("PRAGMA journal_mode = WAL")
                await self._migrate(conn)
            except BaseException:
                await conn.close()
                raise

            self._conn = conn
            self._initialized = True

    async def _migrate(self, conn: aiosqlite.Connection) -> None:
        current = await self._read_user_version(conn)
        if current > SCHEMA_VERSION:
            raise StorageError(
                f"数据库 schema 版本 {current} 高于当前程序支持的版本 {SCHEMA_VERSION}；"
                "请升级 ANT NEST。"
            )
        for target in range(current + 1, SCHEMA_VERSION + 1):
            sql = MIGRATIONS.get(target)
            if sql is None:
                raise StorageError(f"缺少数据库迁移脚本: version {target}")
            script = (
                "BEGIN IMMEDIATE;\n"
                f"{sql}\n"
                f"PRAGMA user_version = {target};\n"
                "COMMIT;"
            )
            try:
                await conn.executescript(script)
            except BaseException:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK")
                raise

    @staticmethod
    async def _read_user_version(conn: aiosqlite.Connection) -> int:
        cursor = await conn.execute("PRAGMA user_version")
        try:
            row = await cursor.fetchone()
        finally:
            await cursor.close()
        return int(row[0]) if row is not None else 0

    async def close(self) -> None:
        """Close the connection. Safe to call more than once."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
            self._conn = None
            self._initialized = False

    def _require_connection(self) -> aiosqlite.Connection:
        if not self._initialized or self._conn is None:
            raise StorageError("数据库尚未初始化，请先调用 await database.initialize()")
        return self._conn

    async def schema_version(self) -> int:
        self._require_connection()
        current = self._tx_state.get()
        if current is not None and current.owner is asyncio.current_task():
            return await self._read_user_version(self._require_connection())
        async with self._lock:
            return await self._read_user_version(self._require_connection())

    # ------------------------------------------------------------------ transactions
    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Run a write transaction, or a nested savepoint when already inside one.

        Nested calls join the outer transaction with a ``SAVEPOINT`` so an
        inner failure can be rolled back without discarding outer work.
        """
        conn = self._require_connection()
        current_task = asyncio.current_task()
        if current_task is None:
            raise StorageError("数据库事务必须在 asyncio 任务中运行")

        state = self._tx_state.get()
        if state is not None and state.owner is current_task:
            depth = state.depth + 1
            savepoint = f"ant_nest_sp_{depth}"
            token = self._tx_state.set(_TransactionState(owner=current_task, depth=depth))
            try:
                await conn.execute(f"SAVEPOINT {savepoint}")
                try:
                    yield conn
                except BaseException:
                    await conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                    await conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                    raise
                else:
                    await conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            finally:
                self._tx_state.reset(token)
            return

        await self._lock.acquire()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            token = self._tx_state.set(_TransactionState(owner=current_task, depth=1))
            try:
                yield conn
            except BaseException:
                try:
                    await conn.execute("ROLLBACK")
                except aiosqlite.Error:
                    pass
                raise
            else:
                try:
                    await conn.execute("COMMIT")
                except BaseException:
                    try:
                        await conn.execute("ROLLBACK")
                    except aiosqlite.Error:
                        pass
                    raise
            finally:
                self._tx_state.reset(token)
        finally:
            self._lock.release()

    # ------------------------------------------------------------------ low-level statements
    def _owns_transaction(self) -> bool:
        state = self._tx_state.get()
        return state is not None and state.owner is asyncio.current_task()

    async def _fetchone_unlocked(
        self, sql: str, params: Sequence[Any] = ()
    ) -> aiosqlite.Row | None:
        conn = self._require_connection()
        try:
            cursor = await conn.execute(sql, tuple(params))
            try:
                return await cursor.fetchone()
            finally:
                await cursor.close()
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"数据库完整性约束失败: {exc}") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"数据库读取失败: {exc}") from exc

    async def _fetchall_unlocked(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[aiosqlite.Row]:
        conn = self._require_connection()
        try:
            cursor = await conn.execute(sql, tuple(params))
            try:
                return list(await cursor.fetchall())
            finally:
                await cursor.close()
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"数据库完整性约束失败: {exc}") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"数据库读取失败: {exc}") from exc

    async def _execute_unlocked(self, sql: str, params: Sequence[Any] = ()) -> int:
        conn = self._require_connection()
        try:
            cursor = await conn.execute(sql, tuple(params))
            try:
                return cursor.rowcount
            finally:
                await cursor.close()
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"数据库完整性约束失败: {exc}") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"数据库写入失败: {exc}") from exc

    async def _executemany_unlocked(
        self, sql: str, params_seq: Sequence[Sequence[Any]]
    ) -> int:
        conn = self._require_connection()
        try:
            cursor = await conn.executemany(
                sql, [tuple(params) for params in params_seq]
            )
            try:
                return cursor.rowcount
            finally:
                await cursor.close()
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"数据库完整性约束失败: {exc}") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"数据库写入失败: {exc}") from exc

    async def fetchone(
        self, sql: str, params: Sequence[Any] = ()
    ) -> aiosqlite.Row | None:
        self._require_connection()
        if self._owns_transaction():
            return await self._fetchone_unlocked(sql, params)
        async with self._lock:
            return await self._fetchone_unlocked(sql, params)

    async def fetchall(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[aiosqlite.Row]:
        self._require_connection()
        if self._owns_transaction():
            return await self._fetchall_unlocked(sql, params)
        async with self._lock:
            return await self._fetchall_unlocked(sql, params)

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        """Execute one statement, returning affected row count."""
        self._require_connection()
        if self._owns_transaction():
            return await self._execute_unlocked(sql, params)
        async with self._lock:
            return await self._execute_unlocked(sql, params)

    async def executemany(
        self, sql: str, params_seq: Sequence[Sequence[Any]]
    ) -> int:
        self._require_connection()
        if self._owns_transaction():
            return await self._executemany_unlocked(sql, params_seq)
        async with self._lock:
            return await self._executemany_unlocked(sql, params_seq)


__all__ = ["Database"]
