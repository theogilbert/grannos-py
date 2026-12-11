"""PostgreSQL driver — requires: pip install psycopg[binary]"""

import asyncio
import re
import uuid
from typing import Any

import psycopg
from psycopg import AsyncConnection, sql

from ...protocol import (
    DescribeResult,
    EntityDescription,
    ExploreItem,
    ExploreSymbol,
    FieldDescription,
    IndexDescription,
    NodeType,
    ReadResult,
    TableReference,
    WriteResult,
)
from ..base import (
    BaseDriver,
    CallRowSource,
    ConnectionLostError,
    DriverError,
    DriverSettings,
    build_column_samples,
    find_reference,
    group_references_by_column,
    group_references_by_ref_column,
    read_all,
)
from ...explore_symbols import make_symbol
from ..comments import blank_comments, first_word
from .copy import (
    CopyFromCommand,
    CopyToCommand,
    build_copy_from_statement,
    build_copy_to_statement,
    parse_copy_from,
    parse_copy_to,
)
from .meta import PostgresMeta
from .queries import (
    _exec,
    build_column_index_lists,
    build_preview_query,
    fetch_all_column_comments,
    fetch_all_column_names,
    fetch_all_tables_and_views,
    fetch_column_details,
    fetch_column_names_and_types,
    fetch_column_sample,
    fetch_incoming_references,
    fetch_index_fields_for_index,
    fetch_index_fields_for_table,
    fetch_index_included_for_index,
    fetch_index_included_for_table,
    fetch_index_meta,
    fetch_index_metas_for_table,
    fetch_index_names_and_types,
    fetch_outgoing_references,
    fetch_pk_columns,
    fetch_schemas,
    fetch_table_comment,
    fetch_table_sample_rows,
    fetch_tables_and_views,
    invalidate_cache,
    render_lob,
)

_COPY_FROM_CHUNK_SIZE = 1024 * 1024


class PostgresDriver(PostgresMeta, BaseDriver):
    """PostgreSQL driver backed by psycopg (v3, native asyncio support).

    Args:
        params: Connect request fields (``host``, ``port``, ``database``, ``user``, ``password``).
        conn: Open psycopg async connection. Use :meth:`create` instead of constructing directly.
    """

    FIND_PATHS = {
        NodeType.SCHEMA: [["*"]],
        NodeType.TABLE: [["*", "*"]],
        NodeType.VIEW: [["*", "*"]],
        NodeType.COLUMN: [["*", "*", "columns", "*"]],
        NodeType.INDEX: [["*", "*", "indexes", "*"]],
    }

    SYMBOL_TYPES = [NodeType.TABLE]

    def __init__(
        self,
        params: dict[str, Any],
        conn: AsyncConnection,
        settings: DriverSettings,
    ) -> None:
        super().__init__(params, settings)
        self._conn = conn
        self._session_statements: dict[str, str] = {}
        """SET statements successfully run on this connection, keyed by
        lower-cased parameter name (a later SET for the same parameter
        replaces the earlier entry). Replayed in reconnect() since a fresh
        Postgres session starts without them."""

    @classmethod
    async def create(
        cls, params: dict[str, Any], settings: DriverSettings
    ) -> "PostgresDriver":
        return cls(params, await cls._open(params), settings)

    @staticmethod
    async def _open(params: dict[str, Any]) -> AsyncConnection:
        try:
            return await psycopg.AsyncConnection.connect(
                host=params.get("host", "localhost"),
                port=params.get("port", 5432),
                dbname=params.get("database", ""),
                user=params.get("user", ""),
                password=params.get("password", ""),
                autocommit=True,
            )
        except psycopg.Error as exc:
            raise DriverError(str(exc).strip()) from exc

    async def reconnect(self) -> None:
        try:
            await self._conn.close()
        except psycopg.Error:
            pass
        self._conn = await self._open(self.params)
        await self._replay_session_statements()

    async def _replay_session_statements(self) -> None:
        for stmt in self._session_statements.values():
            try:
                cur = self._conn.cursor()
                await _exec(cur, sql.SQL(stmt))  # ty: ignore[invalid-argument-type]
            except Exception as exc:
                _maybe_raise_connection_lost(exc)
                if isinstance(exc, psycopg.Error):
                    raise DriverError(str(exc).strip()) from exc
                raise

    async def disconnect(self) -> None:
        await self._conn.close()

    async def has_uncommitted_changes(self) -> bool:
        """Whether the user opened a transaction (BEGIN) that is still open.

        Statements otherwise commit on their own. One that failed counts too:
        nothing in it can be committed, but once the connection is reopened
        the statements meant for it would each commit on their own.
        """
        return self._conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE

    async def execute(
        self, query: str, binds: list[Any] | None = None
    ) -> ReadResult | WriteResult:
        """Run a SQL statement. Positional bind values map to ``%s`` placeholders in the query.

        Args:
            query: SQL statement to execute.
            binds: Optional positional bind parameters (referenced as ``%s`` in the query).

        Returns:
            ReadResult for queries that return rows, WriteResult otherwise.

        Raises:
            ConnectionLostError: If the connection was lost during execution.
        """
        # Postgres reads comments itself, so the query goes out as written;
        # `code` is only for recognising it here.
        code = blank_comments(
            query, line=("--",), block=True, quotes="'\"", escape=None
        )
        copy_cmd = parse_copy_to(query, code)
        if copy_cmd is not None:
            return await self._execute_copy_to(copy_cmd)

        copy_from_cmd = parse_copy_from(query, code)
        if copy_from_cmd is not None:
            return await self._execute_copy_from(copy_from_cmd)

        # psycopg only applies %-style substitution when params is not None, so
        # an empty/absent bind list must be sent as None — otherwise a literal
        # "%" in the query (e.g. a LIKE pattern) is misparsed as a placeholder.
        params = binds or None

        try:
            if _cursorable(code):
                result = await self._execute_cursor(query, code, params)
                if result is not None:
                    return result
            cur = self._conn.cursor()
            await _exec(cur, sql.SQL(query), params, private=True)  # ty: ignore[invalid-argument-type]
            prop = _set_property(code)
            if prop is not None:
                self._session_statements[prop] = query
            if cur.description is not None:
                # The whole result is already in libpq's memory (a client-side
                # cursor), so paging it saves converting and sending the rows
                # nobody reads, and the connection stays free meanwhile.
                columns = [d.name for d in cur.description]
                source = CallRowSource(
                    columns, lambda n: self._fetch_rows(cur.fetchmany(n))
                )
                return ReadResult(
                    columns=columns, rows=[], rows_total=None, source=source
                )
            invalidate_cache(self._conn)
            return WriteResult(rows_affected=max(cur.rowcount, 0))
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            if isinstance(exc, psycopg.Error):
                raise DriverError(str(exc).strip()) from exc
            raise

    async def _execute_cursor(
        self, query: str, code: str, params: list[Any] | None
    ) -> ReadResult | None:
        """Run a lone read as a named server-side cursor, read a page at a time.

        The server computes rows only as the pages are fetched, so a large
        result costs neither the database nor this process more than the pages
        read. A cursor lives in a transaction, which this opens and the source
        ends when it is closed — so the connection must not be in one already
        (the user's own, opened with BEGIN), and the source is exclusive:
        another statement failing inside the transaction would abort it.

        Returns:
            The result, or None when the statement cannot be run as a cursor
            (``SELECT ... INTO``, say) and should go the ordinary way. A cursor
            is only declared here, so the statement has not run yet.
        """
        if self._conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
            return None
        end = len(code.rstrip())
        if end and code[end - 1] == ";":
            query = query[: end - 1]
        await _exec(self._conn.cursor(), "BEGIN")
        cur = self._conn.cursor(name=f"grannos_{uuid.uuid4().hex[:12]}")
        try:
            await _exec(cur, sql.SQL(query), params, private=True)  # ty: ignore[invalid-argument-type]
        except psycopg.errors.QueryCanceled:
            await self._end_transaction()
            raise
        except psycopg.Error as exc:
            _maybe_raise_connection_lost(exc)
            await self._end_transaction()
            return None
        except BaseException:
            await self._end_transaction()
            raise
        columns = [d.name for d in cur.description or []]

        async def release() -> None:
            try:
                await cur.close()
            finally:
                await self._end_transaction()

        source = CallRowSource(
            columns,
            lambda n: self._fetch_rows(cur.fetchmany(n)),
            release,
            exclusive=True,
        )
        return ReadResult(columns=columns, rows=[], rows_total=None, source=source)

    async def _end_transaction(self) -> None:
        """End the transaction a cursor was opened in: commit it as autocommit
        would have, or roll it back if a statement in it failed."""
        status = self._conn.info.transaction_status
        if status == psycopg.pq.TransactionStatus.INTRANS:
            await _exec(self._conn.cursor(), "COMMIT")
        elif status == psycopg.pq.TransactionStatus.INERROR:
            await _exec(self._conn.cursor(), "ROLLBACK")

    def _render_row(self, row: Any) -> list[Any]:
        return [render_lob(self._register_lob, v) for v in row]

    async def _fetch_rows(self, rows: Any) -> list[list[Any]]:
        """Render rows a client-side cursor has handed over."""
        try:
            return [self._render_row(r) for r in await rows]
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            if isinstance(exc, psycopg.Error):
                raise DriverError(str(exc).strip()) from exc
            raise

    async def _execute_copy_to(self, cmd: CopyToCommand) -> WriteResult:
        """Stream a ``COPY ... TO STDOUT`` result straight to a local file.

        Mirrors what psql does for ``\\copy``: Postgres has no such command
        itself, so it's rewritten to the real ``COPY TO STDOUT`` and the
        client (grannos-py, here) writes the streamed bytes to disk.
        """
        stmt = build_copy_to_statement(cmd)
        try:
            cur = self._conn.cursor()
            async with cur.copy(sql.SQL(stmt)) as copy:  # ty: ignore[invalid-argument-type]
                with open(cmd.path, "wb") as f:
                    async for chunk in copy:
                        f.write(bytes(chunk))
            return WriteResult(rows_affected=max(cur.rowcount, 0))
        except OSError as exc:
            raise DriverError(f"could not write to {cmd.path!r}: {exc}") from exc
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            if isinstance(exc, psycopg.Error):
                raise DriverError(str(exc).strip()) from exc
            raise

    async def _execute_copy_from(self, cmd: CopyFromCommand) -> WriteResult:
        """Stream a local file into Postgres via ``COPY ... FROM STDIN``.

        Mirrors what psql does for ``\\copy``: Postgres has no such command
        itself, so it's rewritten to the real ``COPY FROM STDIN`` and the
        client (grannos-py, here) reads the local file and writes it to the
        wire in chunks.
        """
        stmt = build_copy_from_statement(cmd)
        try:
            with open(cmd.path, "rb") as f:
                cur = self._conn.cursor()
                async with cur.copy(sql.SQL(stmt)) as copy:  # ty: ignore[invalid-argument-type]
                    while chunk := f.read(_COPY_FROM_CHUNK_SIZE):
                        await copy.write(chunk)
            invalidate_cache(self._conn)
            return WriteResult(rows_affected=max(cur.rowcount, 0))
        except OSError as exc:
            raise DriverError(f"could not read {cmd.path!r}: {exc}") from exc
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            if isinstance(exc, psycopg.Error):
                raise DriverError(str(exc).strip()) from exc
            raise

    async def explore_list(self, path: list[str]) -> list[ExploreItem]:
        try:
            return await self._explore_list(path)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise

    async def explore_symbols(self) -> list[ExploreSymbol]:
        """List every table and view, then every column, in two catalog
        queries over the schemas the root listing shows."""
        try:
            entities = await fetch_all_tables_and_views(self._conn)
            columns = await fetch_all_column_names(self._conn)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise
        return [
            make_symbol(
                self.FIND_PATHS, NodeType.VIEW if is_view else NodeType.TABLE, [sc, t]
            )
            for sc, t, is_view in entities
        ] + [
            make_symbol(self.FIND_PATHS, NodeType.COLUMN, [sc, t, "columns", c])
            for sc, t, c in columns
        ]

    async def _explore_list(self, path: list[str]) -> list[ExploreItem]:
        match path:
            case []:
                schemas = await fetch_schemas(self._conn)
                return [
                    ExploreItem(name=s, type="schema", expandable=True) for s in schemas
                ]

            case [schema]:
                pairs = await fetch_tables_and_views(self._conn, schema)
                return [
                    ExploreItem(name=name, type=kind, expandable=True)
                    for name, kind in pairs
                ]

            case [_schema, _table]:
                return [
                    ExploreItem(name="columns", type="group", expandable=True),
                    ExploreItem(name="indexes", type="group", expandable=True),
                ]

            case [schema, table, "columns"]:
                pairs = await fetch_column_names_and_types(self._conn, schema, table)
                return [
                    ExploreItem(name=name, type=kind, expandable=False)
                    for name, kind in pairs
                ]

            case [schema, table, "indexes"]:
                pairs = await fetch_index_names_and_types(self._conn, schema, table)
                return [
                    ExploreItem(name=name, type=kind, expandable=False)
                    for name, kind in pairs
                ]

            case _:
                return []

    async def explore_preview(self, path: list[str]) -> ReadResult | None:
        match path:
            case [schema, table]:
                result = await read_all(
                    await self.execute(build_preview_query(schema, table))
                )
                return result if isinstance(result, ReadResult) else None
            case _:
                return None

    async def explore_describe(self, path: list[str]) -> DescribeResult:
        try:
            return await self._explore_describe(path)
        except Exception as exc:
            _maybe_raise_connection_lost(exc)
            raise

    async def _explore_describe(self, path: list[str]) -> DescribeResult:
        match path:
            case [schema, table]:
                return await self._describe_entity(schema, table)

            case [schema, table, "indexes"]:
                return await self._describe_indices(schema, table)

            case [schema, table, "indexes", index_name]:
                return await self._describe_index(schema, table, index_name)

            case [schema, table, "columns", col_name]:
                return await self._describe_field(schema, table, col_name)

            case [schema, table, "relationships", column]:
                return await self._describe_relationship(schema, table, column)

            case _:
                return None

    async def _describe_entity(self, schema: str, table: str) -> EntityDescription:
        col_details = await fetch_column_details(self._conn, schema, table)
        pk_cols = await fetch_pk_columns(self._conn, schema, table)
        indices = await self._describe_indices(schema, table)
        fields_by_index = await fetch_index_fields_for_table(self._conn, schema, table)
        excl, comp = build_column_index_lists(fields_by_index, indices)
        comments = await fetch_all_column_comments(self._conn, schema, table)
        samples = await self._fetch_samples(schema, table)
        comment = await fetch_table_comment(self._conn, schema, table)
        outgoing_by_col = group_references_by_column(
            await fetch_outgoing_references(self._conn, schema, table)
        )
        incoming_by_col = group_references_by_ref_column(
            await fetch_incoming_references(self._conn, schema, table)
        )

        return EntityDescription(
            name=table,
            kind="table",
            schema=schema,
            comment=comment,
            properties=[
                FieldDescription(
                    name=col.name,
                    types=[col.type],
                    nullable=col.nullable,
                    pk=col.name in pk_cols,
                    default=col.default,
                    exclusive_indices=excl.get(col.name, []),
                    composite_indices=comp.get(col.name, []),
                    comment=comments.get(col.name),
                    sample=samples.get(col.name, []),
                    outgoing_references=outgoing_by_col.get(col.name, []),
                    incoming_references=incoming_by_col.get(col.name, []),
                )
                for col in col_details
            ],
        )

    async def _describe_indices(
        self, schema: str, table: str
    ) -> list[IndexDescription]:
        metas = await fetch_index_metas_for_table(self._conn, schema, table)
        fields_by_index = await fetch_index_fields_for_table(self._conn, schema, table)
        included_by_index = await fetch_index_included_for_table(
            self._conn, schema, table
        )

        return [
            IndexDescription(
                name=meta.name,
                fields=fields_by_index.get(meta.name, []),
                unique=meta.unique,
                tables=[table],
                index_type=meta.index_type,
                visible=meta.visible,
                included_columns=included_by_index.get(meta.name, []),
                ddl=meta.ddl,
            )
            for meta in metas
        ]

    async def _describe_index(
        self, schema: str, table: str, index_name: str
    ) -> IndexDescription | None:
        meta = await fetch_index_meta(self._conn, schema, index_name)
        if meta is None:
            return None

        fields = await fetch_index_fields_for_index(self._conn, schema, index_name)
        included = await fetch_index_included_for_index(self._conn, schema, index_name)

        return IndexDescription(
            name=index_name,
            fields=fields,
            unique=meta.unique,
            tables=[table],
            index_type=meta.index_type,
            visible=meta.visible,
            included_columns=included,
            ddl=meta.ddl,
        )

    async def _describe_field(
        self, schema: str, table: str, col_name: str
    ) -> FieldDescription | None:
        col_details = await fetch_column_details(self._conn, schema, table)
        col = next((c for c in col_details if c.name == col_name), None)
        if col is None:
            return None

        pk_cols = await fetch_pk_columns(self._conn, schema, table)
        indices = await self._describe_indices(schema, table)
        fields_by_index = await fetch_index_fields_for_table(self._conn, schema, table)
        excl, comp = build_column_index_lists(fields_by_index, indices)
        comments = await fetch_all_column_comments(self._conn, schema, table)
        sample = await self._fetch_sample(schema, table, col_name)
        outgoing_by_col = group_references_by_column(
            await fetch_outgoing_references(self._conn, schema, table)
        )
        incoming_by_col = group_references_by_ref_column(
            await fetch_incoming_references(self._conn, schema, table)
        )

        return FieldDescription(
            name=col.name,
            types=[col.type],
            nullable=col.nullable,
            pk=col.name in pk_cols,
            default=col.default,
            exclusive_indices=excl.get(col_name, []),
            composite_indices=comp.get(col_name, []),
            comment=comments.get(col_name),
            sample=sample,
            outgoing_references=outgoing_by_col.get(col_name, []),
            incoming_references=incoming_by_col.get(col_name, []),
        )

    async def _describe_relationship(
        self, schema: str, table: str, column: str
    ) -> TableReference | None:
        refs = await fetch_outgoing_references(self._conn, schema, table)
        return find_reference(refs, column)

    async def _fetch_sample(self, schema: str, table: str, col_name: str) -> list[Any]:
        try:
            return await asyncio.wait_for(
                fetch_column_sample(
                    self._conn,
                    schema,
                    table,
                    col_name,
                    self._settings.column_sample_size,
                ),
                timeout=self._settings.column_sample_timeout,
            )
        except TimeoutError:
            return []

    async def _fetch_samples(self, schema: str, table: str) -> dict[str, list[Any]]:
        try:
            columns, rows = await asyncio.wait_for(
                fetch_table_sample_rows(self._conn, schema, table),
                timeout=self._settings.column_sample_timeout,
            )
        except TimeoutError:
            return {}
        return build_column_samples(columns, rows, self._settings.column_sample_size)


_SET_RE = re.compile(
    r"(?is)^\s*SET\s+(?:SESSION\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\bTO\b)\s*"
)


_CURSOR_KEYWORDS = {"select", "values", "table"}


def _cursorable(code: str) -> bool:
    """Whether a statement can be read through a server-side cursor: a lone
    query that only reads.

    A cursor closed part-way leaves its rows unread, which must never cut a
    write short — so a CTE (which may front one) is left out — and it holds a
    single statement only. A dollar quote could hide a semicolon, so one sends
    the statement down the ordinary path too.

    Args:
        code: The statement with its comments blanked.
    """
    if first_word(code) not in _CURSOR_KEYWORDS:
        return False
    quote = None
    for c in code.rstrip().rstrip(";"):
        if quote is not None:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c in "$;":
            return False
    return True


def _set_property(query: str) -> str | None:
    """Return the lower-cased parameter name if *query* is a ``SET
    <parameter> = ...`` / ``SET <parameter> TO ...`` statement, else None.

    ``SET LOCAL ...`` deliberately doesn't match: it's transaction-scoped and
    resets on its own, so replaying it on reconnect would be wrong."""
    match = _SET_RE.match(query)
    return match.group(1).lower() if match else None


def _maybe_raise_connection_lost(exc: Exception) -> None:
    if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)):
        raise ConnectionLostError(str(exc).strip()) from exc
