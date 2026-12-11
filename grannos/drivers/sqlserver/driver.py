"""SQL Server driver — requires: pip install mssql-python"""

import dataclasses
import logging
import math
import os
import re
import socket
import stat
import threading
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import mssql_python
from mssql_python.cursor import Cursor

from ...log import log_query
from ..comments import blank_comments, first_word
from ...explore_find import lowered_in, prefer_exact, scope_names
from ...explore_symbols import make_symbol
from ...protocol import (
    DescribeResult,
    EntityDescription,
    ExploreItem,
    ExploreSymbol,
    FieldDescription,
    IndexDescription,
    IndexKeyField,
    LobPlaceholder,
    NodeType,
    ReadResult,
    SearchScope,
    TableReference,
    WriteResult,
)
from ..base import (
    BaseDriver,
    build_column_samples,
    CallRowSource,
    check_cancelled,
    ConnectionLostError,
    DriverError,
    DriverSettings,
    find_reference,
    FindNotSupported,
    group_references_by_column,
    group_references_by_ref_column,
    open_blocking,
    read_all,
    run_blocking,
    SAMPLE_SCAN_ROWS,
)
from .meta import SQLServerMeta

T = TypeVar("T")

# mssql-python pools physical connections by default, and a pooled connect
# reuses a link an earlier connection opened — so its socket cannot be found
# across the connect (see _connect_tracking_link), and a link severed by a
# cancel would go back into the pool. grannos holds its connections open for
# their whole life anyway, so pooling buys it nothing.
mssql_python.pooling(enabled=False)

_READ_ONLY_INTENT = "READ_ONLY"


logger = logging.getLogger(__name__)


def _exec(
    cur: Any, sql: str, binds: Sequence[Any] | None = None, *, private: bool = False
) -> None:
    """Log *sql* and run it on *cur*.

    Every statement this module sends to the database goes through here, so
    debug logging of them — and refusing them once the request is cancelled —
    needs no change at the call sites.

    Args:
        cur: Open cursor to execute on.
        sql: Statement text.
        binds: Bind values, logged alongside the statement.
        private: Set for the *user's* own statement, whose binds are user data
            rather than the schema and object names a catalog query binds.
    """
    check_cancelled()
    log_query(logger, str(sql), None if private else binds)
    if binds:
        cur.execute(sql, list(binds))
    else:
        cur.execute(sql)


class SQLServerDriver(SQLServerMeta, BaseDriver):
    """SQL Server driver backed by mssql-python.

    Args:
        params: Connect request fields (``host``, ``port``, ``user``, ``password``,
            ``database``, ``applicationIntent``).
        conn: Open mssql_python connection. Use :meth:`create` instead of constructing directly.
    """

    FIND_PATHS = {
        NodeType.SCHEMA: [["*"]],
        NodeType.TABLE: [["*", "*"]],
        NodeType.VIEW: [["*", "*"]],
        NodeType.COLUMN: [["*", "*", "columns", "*"]],
        NodeType.INDEX: [["*", "*", "indices", "*"]],
    }

    SYMBOL_TYPES = [NodeType.TABLE]

    def __init__(
        self,
        params: dict[str, Any],
        conn: "mssql_python.Connection",
        settings: DriverSettings,
        link: "_Link | None" = None,
    ) -> None:
        super().__init__(params, settings)
        self._conn = conn
        self._link = link
        """The socket under `_conn`, severed to abort a cancelled statement."""
        self._may_have_written = False
        """Whether a statement of the user's may have written since their last
        COMMIT or ROLLBACK."""
        self._autocommit = _autocommits(params)

    @classmethod
    async def create(
        cls, params: dict[str, Any], settings: DriverSettings
    ) -> "SQLServerDriver":
        """Open a SQL Server connection and return a ready-to-use driver.

        Args:
            params: Connect request fields; see class docstring for supported keys.

        Returns:
            A connected SQLServerDriver instance.
        """
        conn, link = await cls._open(params)
        return cls(params, conn, settings, link)

    async def reconnect(self) -> None:
        self._conn, self._link = await self._open(self.params)
        self._may_have_written = False

    async def has_uncommitted_changes(self) -> bool:
        """Whether a statement that may have written ran since the last COMMIT
        or ROLLBACK, in a transaction still open.

        With autocommit on, only a BEGIN TRANSACTION opens one, and
        @@TRANCOUNT says whether it still is. With it off, @@TRANCOUNT is
        1 throughout — the ODBC driver keeps a transaction open even on a
        fresh connection — so the statements the user ran have to tell.
        """
        if not self._may_have_written:
            return False
        if not self._autocommit:
            return True
        return await self._run(self._open_transactions_sync) > 0

    def _open_transactions_sync(self) -> int:
        cur = self._conn.cursor()
        _exec(cur, "SELECT @@TRANCOUNT")  # reads no table: opens no transaction
        row = cur.fetchone()  # ty: ignore[missing-argument]
        return row[0] if row else 0

    async def disconnect(self) -> None:
        try:
            await self._run(self._conn.close)
        except Exception as exc:
            if not _is_link_failure(exc):  # e.g. severed by a cancel
                raise

    @staticmethod
    async def _open(
        params: dict[str, Any],
    ) -> "tuple[mssql_python.Connection, _Link | None]":
        intent = params.get("applicationIntent", "")
        try:
            return await open_blocking(
                lambda: _connect_tracking_link(
                    server=f"{params.get('host', 'localhost')},{params.get('port', 1433)}",
                    uid=params.get("user", ""),
                    pwd=params.get("password", ""),
                    database=params.get("database", ""),
                    intent=intent,
                    autocommit=_autocommits(params),
                    trustservercertificate="yes",
                ),
                lambda opened: opened[0].close(),
            )
        except Exception as exc:
            raise DriverError(str(exc)) from exc

    async def execute(self, query: str, binds: list[Any]) -> ReadResult | WriteResult:
        """Run a SQL statement.

        Args:
            query: SQL statement to execute.
            binds: Positional bind parameters (``?`` placeholders).

        Returns:
            ReadResult for queries that return rows, DMLResult otherwise.

        Raises:
            ConnectionLostError: If the connection was lost during execution.
        """
        try:
            return await self._run(self._execute_sync, query, binds)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise DriverError(str(exc)) from exc

    def _execute_sync(self, sql: str, binds: list[Any]) -> ReadResult | WriteResult:

        check_cancelled()
        log_query(logger, sql)  # the user's own statement: text only, no binds
        code = blank_comments(sql, line=("--",), block=True, quotes="'\"", escape=None)
        word = first_word(code)
        ends_transaction = _END_TRANSACTION_RE.fullmatch(code) is not None
        if word != "select" and not ends_transaction:
            # Set before running: a batch that fails part-way may have written.
            self._may_have_written = True
        cur = self._conn.execute(sql, binds)
        if ends_transaction:
            self._may_have_written = False
        if cur.description is None:
            if word == "select":  # SELECT ... INTO
                self._may_have_written = True
            return WriteResult(rows_affected=max(cur.rowcount, 0))
        columns = [d[0] for d in cur.description]
        if word != "select":
            # An OUTPUT clause or a CTE may front a write, and closing its
            # cursor part-way would abort it: read every row now.
            rows = self._fetch_sync(cur, None)
            return ReadResult(columns=columns, rows=rows, rows_total=len(rows))
        # Without MARS the connection runs nothing else while the cursor is
        # open: exclusive, so the dispatcher closes it before another request.
        source = CallRowSource(
            columns,
            lambda n: self._fetch(cur, n),
            lambda: self._run(cur.close),
            exclusive=True,
        )
        return ReadResult(columns=columns, rows=[], rows_total=None, source=source)

    async def _fetch(self, cur: Any, n: int) -> list[list[Any]]:
        try:
            return await self._run(self._fetch_sync, cur, n)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise DriverError(str(exc)) from exc

    def _fetch_sync(self, cur: Any, n: int | None) -> list[list[Any]]:
        """Read `n` more rows of the user's result, or all of them for None."""
        check_cancelled()
        raw = cur.fetchall() if n is None else cur.fetchmany(n)
        return [[_render_lob(self._register_lob, v) for v in r] for r in raw]

    async def explore_list(self, path: list[str]) -> list[ExploreItem]:
        """List child nodes at the given path in the SQL Server object tree.

        Args:
            path: Path segments (``[]`` for schemas, ``[schema]`` for tables,
                ``[schema, table]`` for groups, etc.).

        Returns:
            Child nodes, or an empty list if the path is unrecognised.
        """
        try:
            return await self._run(self._explore_list_sync, path)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise DriverError(str(exc)) from exc

    def _explore_list_sync(self, path: list[str]) -> list[ExploreItem]:

        cur = self._conn.cursor()
        match path:
            case []:
                _exec(
                    cur,
                    "SELECT name FROM sys.schemas"
                    f" WHERE name NOT IN ({_SYSTEM_SCHEMAS}) ORDER BY name",
                )
                return [
                    ExploreItem(name=r[0], type="schema", expandable=True)
                    for r in cur.fetchall()  # ty: ignore[missing-argument]
                ]

            case [schema]:
                _exec(
                    cur,
                    "SELECT TABLE_NAME, TABLE_TYPE FROM INFORMATION_SCHEMA.TABLES"
                    " WHERE TABLE_SCHEMA = ? ORDER BY TABLE_NAME",
                    (schema,),
                )
                return [
                    ExploreItem(name=r[0], type=r[1].lower(), expandable=True)
                    for r in cur.fetchall()  # ty: ignore[missing-argument]
                ]

            case [_schema, _table]:
                return [
                    ExploreItem(name="columns", type="group", expandable=True),
                    ExploreItem(name="indices", type="group", expandable=True),
                ]

            case [schema, table, "columns"]:
                _exec(
                    cur,
                    "SELECT COLUMN_NAME, DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS"
                    " WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ?"
                    " ORDER BY ORDINAL_POSITION",
                    (schema, table),
                )
                return [
                    ExploreItem(name=r[0], type=r[1], expandable=False)
                    for r in cur.fetchall()  # ty: ignore[missing-argument]
                ]

            case [schema, table, "indices"]:
                _exec(
                    cur,
                    "SELECT i.name, i.type_desc"
                    " FROM sys.indexes i"
                    " JOIN sys.objects o ON i.object_id = o.object_id"
                    " JOIN sys.schemas s ON o.schema_id = s.schema_id"
                    " WHERE s.name = ? AND o.name = ? AND i.name IS NOT NULL"
                    " ORDER BY i.name",
                    (schema, table),
                )
                return [
                    ExploreItem(name=r[0], type=r[1].lower(), expandable=False)
                    for r in cur.fetchall()  # ty: ignore[missing-argument]
                ]

            case _:
                return []

    async def explore_find(
        self, node_type: str, name: str, scopes: list[SearchScope]
    ) -> list[list[str]]:
        """Find a column with one catalog query instead of the generic walk,
        which lists every table's columns one table at a time — an unscoped
        search over a database of a few hundred tables would exceed the
        walker's cap. Other node types are left to the walker.
        """
        if node_type != NodeType.COLUMN:
            raise FindNotSupported
        try:
            return await self._run(self._find_columns_sync, name, scopes)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise DriverError(str(exc)) from exc

    def _find_columns_sync(
        self, name: str, scopes: list[SearchScope]
    ) -> list[list[str]]:
        schemas = scope_names(scopes, NodeType.SCHEMA)
        tables = scope_names(scopes, NodeType.TABLE, NodeType.VIEW)
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME"
            " FROM INFORMATION_SCHEMA.COLUMNS"
            f" WHERE TABLE_SCHEMA NOT IN ({_SYSTEM_SCHEMAS})"
            " AND LOWER(COLUMN_NAME) = LOWER(?)"
            f"{lowered_in('TABLE_SCHEMA', schemas, '?')}"
            f"{lowered_in('TABLE_NAME', tables, '?')}"
            " ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION",
            [name, *schemas, *tables],
        )
        rows = cur.fetchall()  # ty: ignore[missing-argument]
        return prefer_exact([[sc, t, "columns", c] for sc, t, c in rows], name)

    async def explore_symbols(self) -> list[ExploreSymbol]:
        """List every table and view, then every column, in two catalog
        queries over the schemas the root listing shows."""
        try:
            return await self._run(self._symbols_sync)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise DriverError(str(exc)) from exc

    def _symbols_sync(self) -> list[ExploreSymbol]:
        cur = self._conn.cursor()
        where = f" WHERE TABLE_SCHEMA NOT IN ({_SYSTEM_SCHEMAS})"
        _exec(
            cur,
            "SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE FROM INFORMATION_SCHEMA.TABLES"
            f"{where} ORDER BY TABLE_SCHEMA, TABLE_NAME",
        )
        entities = cur.fetchall()  # ty: ignore[missing-argument]
        _exec(
            cur,
            "SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME"
            f" FROM INFORMATION_SCHEMA.COLUMNS{where}"
            " ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION",
        )
        columns = cur.fetchall()  # ty: ignore[missing-argument]
        return [
            make_symbol(
                self.FIND_PATHS,
                NodeType.VIEW if kind == "VIEW" else NodeType.TABLE,
                [sc, t],
            )
            for sc, t, kind in entities
        ] + [
            make_symbol(self.FIND_PATHS, NodeType.COLUMN, [sc, t, "columns", c])
            for sc, t, c in columns
        ]

    async def explore_preview(self, path: list[str]) -> ReadResult | None:
        match path:
            case [schema, table]:
                result = await read_all(
                    await self.execute(
                        f"SELECT TOP 10 * FROM {_quote(schema)}.{_quote(table)}", []
                    )
                )
                return result if isinstance(result, ReadResult) else None
            case _:
                return None

    async def explore_describe(self, path: list[str]) -> DescribeResult:
        """Return entity/field metadata for the node at the given path.

        Args:
            path: Two-element path ``[schema, table]``, ``[schema, table, "indices"]``
                for all indexes, or ``[schema, table, "indices", index_name]`` for one.

        Returns:
            EntityDescription, FieldDescription, IndexDescription, list[IndexDescription],
            or TableReference depending on the path.
        """
        try:
            return await self._explore_describe(path)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise DriverError(str(exc)) from exc

    async def _explore_describe(self, path: list[str]) -> DescribeResult:
        match path:
            case [schema, table]:
                base = await self._run(self._describe_entity_sync, schema, table)
                samples = await self._fetch_samples(schema, table)
                return dataclasses.replace(
                    base,
                    properties=[
                        dataclasses.replace(f, sample=samples.get(f.name, []))
                        for f in base.properties
                    ],
                )
            case [schema, table, "columns", col_name]:
                base = await self._run(
                    self._describe_field_sync, schema, table, col_name
                )
                if base is None:
                    return None
                sample = await self._fetch_sample(schema, table, col_name)
                return dataclasses.replace(base, sample=sample)
            case _:
                return await self._run(self._explore_describe_sync, path)

    def _explore_describe_sync(self, path: list[str]) -> DescribeResult:

        match path:
            case [schema, table, "indices"]:
                return self._describe_indices_sync(schema, table)

            case [schema, table, "indices", index_name]:
                return self._describe_index_sync(schema, table, index_name)

            case [schema, table, "relationships", column]:
                refs = self._outgoing_references_sync(schema, table)
                return find_reference(refs, column)

            case _:
                return None

    def _describe_entity_sync(self, schema: str, table: str) -> EntityDescription:
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_DEFAULT"
            " FROM INFORMATION_SCHEMA.COLUMNS"
            " WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ?"
            " ORDER BY ORDINAL_POSITION",
            (schema, table),
        )
        col_rows = cur.fetchall()  # ty: ignore[missing-argument]

        _exec(
            cur,
            "SELECT c.name FROM sys.key_constraints kc"
            " JOIN sys.index_columns ic"
            "  ON kc.unique_index_id = ic.index_id AND kc.parent_object_id = ic.object_id"
            " JOIN sys.columns c"
            "  ON ic.object_id = c.object_id AND ic.column_id = c.column_id"
            " JOIN sys.objects o ON kc.parent_object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " WHERE s.name = ? AND o.name = ? AND kc.type = 'PK'",
            (schema, table),
        )
        pk_cols: set[str] = {r[0] for r in cur.fetchall()}  # ty: ignore[missing-argument]

        _exec(
            cur,
            "SELECT c.name, CAST(ep.value AS NVARCHAR(MAX))"
            " FROM sys.columns c"
            " JOIN sys.objects o ON c.object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " LEFT JOIN sys.extended_properties ep"
            "  ON ep.major_id = c.object_id AND ep.minor_id = c.column_id"
            "  AND ep.name = 'MS_Description'"
            " WHERE s.name = ? AND o.name = ?",
            (schema, table),
        )
        col_comments: dict[str, str | None] = {
            r[0]: (r[1].strip() if r[1] else None)
            for r in cur.fetchall()  # ty: ignore[missing-argument]
        }

        _exec(
            cur,
            "SELECT CAST(ep.value AS NVARCHAR(MAX))"
            " FROM sys.objects o"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " LEFT JOIN sys.extended_properties ep"
            "  ON ep.major_id = o.object_id AND ep.minor_id = 0"
            "  AND ep.name = 'MS_Description'"
            " WHERE s.name = ? AND o.name = ?",
            (schema, table),
        )
        comment_row = cur.fetchone()  # ty: ignore[missing-argument]
        table_comment: str | None = (
            comment_row[0].strip() if comment_row and comment_row[0] else None
        )

        idx_desc_list = self._describe_indices_sync(schema, table)
        col_excl: dict[str, list[IndexDescription]] = {}
        col_comp: dict[str, list[IndexDescription]] = {}
        for idx_desc in idx_desc_list:
            key_col_names = [f.name for f in idx_desc.fields]
            for cn in key_col_names:
                if len(key_col_names) == 1:
                    col_excl.setdefault(cn, []).append(idx_desc)
                else:
                    col_comp.setdefault(cn, []).append(idx_desc)

        outgoing_by_col = group_references_by_column(
            self._outgoing_references_sync(schema, table)
        )
        incoming_by_col = group_references_by_ref_column(
            self._incoming_references_sync(schema, table)
        )

        return EntityDescription(
            name=table,
            kind="table",
            schema=schema,
            comment=table_comment,
            properties=[
                FieldDescription(
                    name=r[0],
                    types=[r[1]],
                    nullable=r[2] == "YES",
                    pk=r[0] in pk_cols,
                    default=r[3],
                    exclusive_indices=col_excl.get(r[0], []),
                    composite_indices=col_comp.get(r[0], []),
                    comment=col_comments.get(r[0]),
                    outgoing_references=outgoing_by_col.get(r[0], []),
                    incoming_references=incoming_by_col.get(r[0], []),
                )
                for r in col_rows
            ],
        )

    def _describe_field_sync(
        self, schema: str, table: str, col_name: str
    ) -> FieldDescription | None:
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_DEFAULT"
            " FROM INFORMATION_SCHEMA.COLUMNS"
            " WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ? AND COLUMN_NAME = ?",
            (schema, table, col_name),
        )
        rows = cur.fetchall()  # ty: ignore[missing-argument]
        if not rows:
            return None
        r = rows[0]

        _exec(
            cur,
            "SELECT c.name FROM sys.key_constraints kc"
            " JOIN sys.index_columns ic"
            "  ON kc.unique_index_id = ic.index_id AND kc.parent_object_id = ic.object_id"
            " JOIN sys.columns c"
            "  ON ic.object_id = c.object_id AND ic.column_id = c.column_id"
            " JOIN sys.objects o ON kc.parent_object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " WHERE s.name = ? AND o.name = ? AND kc.type = 'PK'",
            (schema, table),
        )
        pk_cols: set[str] = {row[0] for row in cur.fetchall()}  # ty: ignore[missing-argument]

        _exec(
            cur,
            "SELECT CAST(ep.value AS NVARCHAR(MAX))"
            " FROM sys.columns c"
            " JOIN sys.objects o ON c.object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " LEFT JOIN sys.extended_properties ep"
            "  ON ep.major_id = c.object_id AND ep.minor_id = c.column_id"
            "  AND ep.name = 'MS_Description'"
            " WHERE s.name = ? AND o.name = ? AND c.name = ?",
            (schema, table, col_name),
        )
        comment_row = cur.fetchone()  # ty: ignore[missing-argument]
        comment: str | None = (
            comment_row[0].strip() if comment_row and comment_row[0] else None
        )

        idx_desc_list = self._describe_indices_sync(schema, table)
        exclusive_indices = []
        composite_indices = []
        for idx_desc in idx_desc_list:
            key_col_names = [f.name for f in idx_desc.fields]
            if col_name not in key_col_names:
                continue
            if len(key_col_names) == 1:
                exclusive_indices.append(idx_desc)
            else:
                composite_indices.append(idx_desc)
        outgoing_by_col = group_references_by_column(
            self._outgoing_references_sync(schema, table)
        )
        incoming_by_col = group_references_by_ref_column(
            self._incoming_references_sync(schema, table)
        )

        return FieldDescription(
            name=col_name,
            types=[r[1] or ""],
            nullable=r[2] == "YES",
            pk=col_name in pk_cols,
            default=r[3],
            exclusive_indices=exclusive_indices,
            composite_indices=composite_indices,
            comment=comment,
            outgoing_references=outgoing_by_col.get(col_name, []),
            incoming_references=incoming_by_col.get(col_name, []),
        )

    def _describe_indices_sync(self, schema: str, table: str) -> list[IndexDescription]:
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT i.name, i.type_desc, i.is_unique,"
            "       i.is_disabled, i.filter_definition"
            " FROM sys.indexes i"
            " JOIN sys.objects o ON i.object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " WHERE s.name = ? AND o.name = ? AND i.name IS NOT NULL"
            " ORDER BY i.name",
            (schema, table),
        )
        index_rows = cur.fetchall()  # ty: ignore[missing-argument]

        _exec(
            cur,
            "SELECT i.name, c.name, ic.is_descending_key, ic.is_included_column"
            " FROM sys.indexes i"
            " JOIN sys.index_columns ic"
            "  ON i.object_id = ic.object_id AND i.index_id = ic.index_id"
            " JOIN sys.columns c"
            "  ON ic.object_id = c.object_id AND ic.column_id = c.column_id"
            " JOIN sys.objects o ON i.object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " WHERE s.name = ? AND o.name = ? AND i.name IS NOT NULL"
            " ORDER BY i.name, ic.key_ordinal, ic.index_column_id",
            (schema, table),
        )
        index_fields: dict[str, list[IndexKeyField]] = {}
        index_included: dict[str, list[str]] = {}
        for idx_name, col_name, is_desc, is_included in cur.fetchall():  # ty: ignore[missing-argument]
            if is_included:
                index_included.setdefault(idx_name, []).append(col_name)
            else:
                index_fields.setdefault(idx_name, []).append(
                    IndexKeyField(name=col_name, direction="desc" if is_desc else "asc")
                )

        indices = []
        for (
            idx_name,
            type_desc,
            is_unique,
            is_disabled,
            filter_def,
        ) in index_rows:
            is_clustered = (type_desc or "").upper() == "CLUSTERED"
            fields = index_fields.get(idx_name, [])
            included = index_included.get(idx_name, [])
            condition = filter_def.strip() if filter_def else None
            ddl = _build_sqlserver_ddl(
                idx_name,
                schema,
                table,
                type_desc,
                bool(is_unique),
                fields,
                included,
                condition,
            )
            indices.append(
                IndexDescription(
                    name=idx_name,
                    fields=fields,
                    unique=bool(is_unique),
                    tables=[table],
                    index_type=type_desc.lower() if type_desc else None,
                    clustered=bool(is_clustered),
                    visible=not bool(is_disabled),
                    included_columns=included,
                    ddl=ddl,
                )
            )
        return indices

    def _describe_index_sync(
        self, schema: str, table: str, index_name: str
    ) -> IndexDescription | None:
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT i.type_desc, i.is_unique,"
            "       i.is_disabled, i.filter_definition"
            " FROM sys.indexes i"
            " JOIN sys.objects o ON i.object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " WHERE s.name = ? AND o.name = ? AND i.name = ?",
            (schema, table, index_name),
        )
        row = cur.fetchone()  # ty: ignore[missing-argument]
        if row is None:
            return None
        type_desc, is_unique, is_disabled, filter_def = row
        is_clustered = (type_desc or "").upper() == "CLUSTERED"

        _exec(
            cur,
            "SELECT c.name, ic.is_descending_key, ic.is_included_column"
            " FROM sys.indexes i"
            " JOIN sys.index_columns ic"
            "  ON i.object_id = ic.object_id AND i.index_id = ic.index_id"
            " JOIN sys.columns c"
            "  ON ic.object_id = c.object_id AND ic.column_id = c.column_id"
            " JOIN sys.objects o ON i.object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " WHERE s.name = ? AND o.name = ? AND i.name = ?"
            " ORDER BY ic.key_ordinal, ic.index_column_id",
            (schema, table, index_name),
        )
        fields: list[IndexKeyField] = []
        included: list[str] = []
        for col_name, is_desc, is_included in cur.fetchall():  # ty: ignore[missing-argument]
            if is_included:
                included.append(col_name)
            else:
                fields.append(
                    IndexKeyField(name=col_name, direction="desc" if is_desc else "asc")
                )

        condition = filter_def.strip() if filter_def else None
        ddl = _build_sqlserver_ddl(
            index_name,
            schema,
            table,
            type_desc,
            bool(is_unique),
            fields,
            included,
            condition,
        )
        return IndexDescription(
            name=index_name,
            fields=fields,
            unique=bool(is_unique),
            tables=[table],
            index_type=type_desc.lower() if type_desc else None,
            clustered=bool(is_clustered),
            visible=not bool(is_disabled),
            included_columns=included,
            ddl=ddl,
        )

    def _outgoing_references_sync(
        self, schema: str, table: str
    ) -> list[TableReference]:
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT pc.name, rs.name, ro.name, rc.name, fk.name"
            " FROM sys.foreign_keys fk"
            " JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id"
            " JOIN sys.objects po ON fk.parent_object_id = po.object_id"
            " JOIN sys.schemas ps ON po.schema_id = ps.schema_id"
            " JOIN sys.columns pc"
            "  ON fkc.parent_object_id = pc.object_id AND fkc.parent_column_id = pc.column_id"
            " JOIN sys.objects ro ON fk.referenced_object_id = ro.object_id"
            " JOIN sys.schemas rs ON ro.schema_id = rs.schema_id"
            " JOIN sys.columns rc"
            "  ON fkc.referenced_object_id = rc.object_id AND fkc.referenced_column_id = rc.column_id"
            " WHERE ps.name = ? AND po.name = ?",
            (schema, table),
        )
        rows = cur.fetchall()  # ty: ignore[missing-argument]
        unique_cols = self._unique_columns_sync(schema, table)
        return [
            TableReference(
                table=table,
                schema=schema,
                column=r[0],
                ref_table=r[2],
                ref_schema=r[1],
                ref_column=r[3],
                unique=r[0] in unique_cols,
                constraint_name=r[4],
            )
            for r in rows
        ]

    def _incoming_references_sync(
        self, schema: str, table: str
    ) -> list[TableReference]:
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT rc.name, ps.name, po.name, pc.name, fk.name"
            " FROM sys.foreign_keys fk"
            " JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id"
            " JOIN sys.objects po ON fk.parent_object_id = po.object_id"
            " JOIN sys.schemas ps ON po.schema_id = ps.schema_id"
            " JOIN sys.columns pc"
            "  ON fkc.parent_object_id = pc.object_id AND fkc.parent_column_id = pc.column_id"
            " JOIN sys.objects ro ON fk.referenced_object_id = ro.object_id"
            " JOIN sys.schemas rs ON ro.schema_id = rs.schema_id"
            " JOIN sys.columns rc"
            "  ON fkc.referenced_object_id = rc.object_id AND fkc.referenced_column_id = rc.column_id"
            " WHERE rs.name = ? AND ro.name = ?",
            (schema, table),
        )
        references = []
        for r in cur.fetchall():  # ty: ignore[missing-argument]
            unique_cols = self._unique_columns_sync(r[1], r[2])
            references.append(
                TableReference(
                    table=r[2],
                    schema=r[1],
                    column=r[3],
                    ref_table=table,
                    ref_schema=schema,
                    ref_column=r[0],
                    unique=r[3] in unique_cols,
                    constraint_name=r[4],
                )
            )
        return references

    def _unique_columns_sync(self, schema: str, table: str) -> set[str]:
        """Columns covered by a single-column UNIQUE index (PKs included,
        since SQL Server backs every PK with a unique index)."""
        cur = self._conn.cursor()
        _exec(
            cur,
            "SELECT c.name, i.name"
            " FROM sys.indexes i"
            " JOIN sys.index_columns ic"
            "  ON i.object_id = ic.object_id AND i.index_id = ic.index_id"
            " JOIN sys.columns c"
            "  ON ic.object_id = c.object_id AND ic.column_id = c.column_id"
            " JOIN sys.objects o ON i.object_id = o.object_id"
            " JOIN sys.schemas s ON o.schema_id = s.schema_id"
            " WHERE s.name = ? AND o.name = ? AND i.is_unique = 1",
            (schema, table),
        )
        index_cols: dict[str, set[str]] = {}
        for col_name, idx_name in cur.fetchall():  # ty: ignore[missing-argument]
            index_cols.setdefault(idx_name, set()).add(col_name)
        return {next(iter(cols)) for cols in index_cols.values() if len(cols) == 1}

    # The samples are bounded by the query timeout of their cursor rather than
    # by asyncio.wait_for: cancelling a statement on this driver means cutting
    # the connection (see _sever_link), which would roll back the transaction
    # the user has open just because a table was slow to sample. A query
    # timeout makes the ODBC driver cancel the statement alone, and the session
    # carries on. For the same reason they run without an interrupt, so that
    # cancelling the request waits out the (bounded) sample instead.

    async def _fetch_sample(self, schema: str, table: str, col_name: str) -> list[Any]:
        return await run_blocking(
            lambda: self._fetch_sample_sync(schema, table, col_name)
        )

    def _fetch_sample_sync(self, schema: str, table: str, col_name: str) -> list[Any]:
        cur = self._sample_cursor()
        col = _quote(col_name)
        try:
            _exec(
                cur,
                f"SELECT TOP {self._settings.column_sample_size} {col} FROM"
                f" (SELECT DISTINCT {col} FROM {_quote(schema)}.{_quote(table)}"
                f"  WHERE {col} IS NOT NULL) AS _s",
            )
            return [row[0] for row in cur.fetchall()]
        except Exception:
            return []
        finally:
            cur.close()

    async def _fetch_samples(self, schema: str, table: str) -> dict[str, list[Any]]:
        columns, rows = await run_blocking(
            lambda: self._fetch_sample_rows_sync(schema, table)
        )
        return build_column_samples(columns, rows, self._settings.column_sample_size)

    def _fetch_sample_rows_sync(
        self, schema: str, table: str
    ) -> tuple[list[str], list[tuple]]:
        cur = self._sample_cursor()
        try:
            _exec(
                cur,
                f"SELECT TOP {SAMPLE_SCAN_ROWS} * FROM {_quote(schema)}.{_quote(table)}",
            )
            columns = [d[0] for d in cur.description or []]
            rows = cur.fetchall()
            return columns, [tuple(r) for r in rows]
        except Exception:
            return [], []
        finally:
            cur.close()

    def _sample_cursor(self) -> Any:
        """A cursor whose statements time out after the sample timeout.

        ODBC counts the timeout in whole seconds, and 0 means none, so it is
        rounded up to at least one.
        """
        seconds = max(1, math.ceil(self._settings.column_sample_timeout))
        return Cursor(self._conn, timeout=seconds)

    async def _run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        return await run_blocking(lambda: fn(*args, **kwargs), self._sever_link)

    def _sever_link(self) -> None:
        """Abort the running statement by cutting the connection under it.

        mssql-python wraps no ``SQLCancel``, and ``close()`` from another
        thread blocks behind the running statement — holding the GIL, so the
        whole server with it. Shutting the socket down instead fails the
        statement at once with a link failure, and SQL Server aborts a
        request whose client has gone. The connection is dead afterwards:
        the next request reconnects, rolling back any uncommitted transaction.
        """
        if self._link is not None:
            self._link.sever()


def _autocommits(params: dict[str, Any]) -> bool:
    """Whether a connection opened with *params* commits every statement."""
    return params.get("applicationIntent", "") == _READ_ONLY_INTENT


_END_TRANSACTION_RE = re.compile(
    r"""(?ix)\s*
    (?: COMMIT (?:\s+(?:TRAN|TRANSACTION|WORK)\b (?:\s+[\w@#]+)?)?
      | ROLLBACK (?:\s+(?:TRAN|TRANSACTION|WORK)\b)?
    )\s*;?\s*"""
)
"""A statement that is nothing but the end of the transaction. A ROLLBACK
naming a savepoint is left out: the transaction stays open after it."""


_SYSTEM_SCHEMAS = (
    "'sys','INFORMATION_SCHEMA','guest','db_owner','db_accessadmin',"
    "'db_securityadmin','db_ddladmin','db_backupoperator','db_datareader',"
    "'db_datawriter','db_denydatareader','db_denydatawriter'"
)
"""Schemas the explorer hides, as a SQL list: the root listing and a column
find leave out the same ones."""


_open_lock = threading.Lock()
"""Serialises connects, so the sockets each opens can be told apart."""


@dataclasses.dataclass(frozen=True)
class _Link:
    """The TCP socket a connection's ODBC driver opened, by fd and identity.

    The identity (device, inode) guards against the fd having since been
    closed and reused for an unrelated socket — after an ODBC-level
    reconnect, say.
    """

    fd: int
    identity: tuple[int, int]

    def sever(self) -> None:
        try:
            st = os.fstat(self.fd)
            if (st.st_dev, st.st_ino) != self.identity:
                return
            sock = socket.socket(fileno=os.dup(self.fd))
            try:
                sock.shutdown(socket.SHUT_RDWR)
            finally:
                sock.close()  # only the dup: the driver's fd stays open
        except OSError:
            pass  # already closed or shut down


def _connect_tracking_link(
    **kwargs: Any,
) -> "tuple[mssql_python.Connection, _Link | None]":
    """Connect, and find the socket the connection lives on.

    The ODBC driver never exposes its socket, so it is found as the one
    connected TCP socket that appeared across the connect. Anything less
    certain — no fd listing on this platform, another socket opened in the
    meantime — yields no link, and a cancel then waits the statement out.
    """
    with _open_lock:
        before = _tcp_sockets()
        conn = mssql_python.connect(**kwargs)
        after = _tcp_sockets()
    new = after.keys() - before.keys()
    if len(new) != 1:
        logger.warning(
            f"Could not identify this connection's socket ({len(new)} new TCP "
            f"sockets across the connect): a cancelled request will run its "
            f"statement to completion before the cancel takes effect"
        )
        return conn, None
    fd = new.pop()
    return conn, _Link(fd, after[fd])


def _tcp_sockets() -> dict[int, tuple[int, int]]:
    """This process's connected TCP sockets, as fd → (device, inode)."""
    try:
        fds = [int(name) for name in os.listdir("/dev/fd")]
    except OSError:
        return {}
    found: dict[int, tuple[int, int]] = {}
    for fd in fds:
        try:
            st = os.fstat(fd)
            if not stat.S_ISSOCK(st.st_mode):
                continue
            sock = socket.socket(fileno=os.dup(fd))
            try:
                if sock.type == socket.SOCK_STREAM and sock.family in (
                    socket.AF_INET,
                    socket.AF_INET6,
                ):
                    sock.getpeername()  # raises unless connected
                    found[fd] = (st.st_dev, st.st_ino)
            finally:
                sock.close()
        except OSError:
            continue
    return found


# mssql-python's ``driver_error`` for the SQLSTATEs that mean the link itself
# is gone (01002, 08003, 08007, 08S01). OperationalError also covers errors a
# reconnect cannot fix — timeouts, cancels, and 08004, which SQL Server reports
# for error 916 (principal cannot access a database) on a perfectly live link.
_LINK_FAILURES = frozenset(
    {
        "Disconnect error",
        "Connection not open",
        "Connection failure during transaction",
        "Communication link failure",
    }
)


# SQLSTATEs mssql-python has no mapping for, which it raises as a bare
# DatabaseError naming the code. IMC06: the ODBC driver's own connection
# recovery could not restore a broken link (e.g. a transaction was open) and
# marked the connection unrecoverable. 08S02: the physical connection is not
# usable.
_UNMAPPED_LINK_FAILURES = frozenset(
    f"An error occurred with SQLSTATE code: {code}" for code in ("IMC06", "08S02")
)


def _is_link_failure(exc: Exception) -> bool:
    if isinstance(exc, mssql_python.InterfaceError):
        return True
    if isinstance(exc, mssql_python.OperationalError):
        return exc.driver_error in _LINK_FAILURES
    return (
        isinstance(exc, mssql_python.DatabaseError)
        and exc.driver_error in _UNMAPPED_LINK_FAILURES
    )


def _maybe_raise_connection_lost(exc: Exception) -> None:
    if _is_link_failure(exc):
        raise ConnectionLostError(str(exc)) from exc


def _quote(name: str) -> str:
    """*name* as a bracket-delimited identifier, its own ``]`` doubled.

    Names come from the catalog, where anyone able to create a table chooses
    them: left as they are, a ``]`` in one would end the identifier, and the
    rest of the name would run as SQL — a batch of its own — in the session of
    whoever previewed or described the table.
    """
    return "[" + name.replace("]", "]]") + "]"


def _render_lob(
    register_lob: Callable[[bytes | str, str], LobPlaceholder], value: Any
) -> Any:
    """Render a binary value as a :class:`LobPlaceholder` instead of inlining it in the row.

    mssql-python fully materializes BINARY/VARBINARY/IMAGE columns as plain
    ``bytes`` — unlike Oracle's streaming LOB locators — but ``bytes`` still
    isn't JSON-serialisable and can be arbitrarily large, so it's swapped for
    a placeholder like Oracle's CLOB/BLOB handling. Already fully in memory, so
    it's registered for later explore.download(ref=...) retrieval.
    """
    if not isinstance(value, (bytes, bytearray)):
        return value
    return register_lob(bytes(value), f"VARBINARY ({len(value)} bytes)")


def _build_sqlserver_ddl(
    index_name: str,
    schema: str,
    table: str,
    type_desc: str | None,
    is_unique: bool,
    fields: list[IndexKeyField],
    included: list[str],
    condition: str | None,
) -> str | None:
    """Construct a CREATE INDEX DDL string for standard CLUSTERED/NONCLUSTERED indexes."""
    td = (type_desc or "").upper()
    if td not in ("CLUSTERED", "NONCLUSTERED"):
        return None
    parts = ["CREATE"]
    if is_unique:
        parts.append("UNIQUE")
    parts.append(td)
    parts.append(f"INDEX {_quote(index_name)}")
    parts.append(f"ON {_quote(schema)}.{_quote(table)}")
    col_list = ", ".join(f"{_quote(f.name)} {f.direction.upper()}" for f in fields)
    parts.append(f"({col_list})")
    if included:
        parts.append("INCLUDE (" + ", ".join(_quote(c) for c in included) + ")")
    if condition:
        parts.append(f"WHERE {condition}")
    return " ".join(parts)
