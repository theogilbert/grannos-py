"""Unit tests for SQLServerDriver — no live database required."""

import asyncio
import os
import socket
from unittest.mock import MagicMock

import mssql_python
import pytest

from grannos.drivers.base import (
    ConnectionLostError,
    DriverError,
    DriverSettings,
    read_all,
)
from grannos.drivers.sqlserver import driver as sqlserver
from grannos.drivers.sqlserver.driver import (
    SQLServerDriver,
    _connect_tracking_link,
    _build_sqlserver_ddl,
    _Link,
    _quote,
    _render_lob,
)
from grannos.protocol import IndexKeyField, LobPlaceholder, ReadResult


def _closed_connection_error() -> mssql_python.InterfaceError:
    return mssql_python.InterfaceError(
        driver_error="Cannot create cursor on closed connection",
        ddbc_error="Cannot create cursor on closed connection",
    )


def _make_driver(cur: MagicMock) -> SQLServerDriver:
    conn = MagicMock()
    conn.execute.return_value = cur
    return SQLServerDriver({}, conn, DriverSettings())


async def read_all_of(driver: SQLServerDriver, query: str) -> object:
    return await read_all(await driver.execute(query, []))


def _null_register_lob(value: object, text: str) -> LobPlaceholder:
    return LobPlaceholder(text=text)


class TestRenderLob:
    def test_passes_through_non_binary_values(self) -> None:
        assert _render_lob(_null_register_lob, "hello") == "hello"
        assert _render_lob(_null_register_lob, 42) == 42
        assert _render_lob(_null_register_lob, None) is None

    def test_renders_bytes_as_byte_count(self) -> None:
        assert _render_lob(_null_register_lob, b"\x01\x02\x03") == LobPlaceholder(
            text="VARBINARY (3 bytes)"
        )

    def test_renders_bytearray_as_byte_count(self) -> None:
        assert _render_lob(_null_register_lob, bytearray(5)) == LobPlaceholder(
            text="VARBINARY (5 bytes)"
        )


class TestExecuteRendersLobs:
    def test_replaces_binary_values_with_placeholders(self) -> None:
        cur = MagicMock()
        cur.description = [("ID",), ("DATA",)]
        cur.fetchmany.side_effect = [[(1, b"\x00\x01")], []]
        driver = _make_driver(cur)
        result = asyncio.run(read_all_of(driver, "SELECT id, data FROM t"))
        assert isinstance(result, ReadResult)
        [[_, lob]] = result.rows
        assert isinstance(lob, LobPlaceholder)
        assert lob.text == "VARBINARY (2 bytes)"
        assert lob.ref is not None


class TestExecutePaging:
    def test_select_is_read_lazily_holding_the_connection(self) -> None:
        cur = MagicMock()
        cur.description = [("ID",)]
        driver = _make_driver(cur)
        result = asyncio.run(driver.execute("-- note\nSELECT id FROM t", []))
        assert isinstance(result, ReadResult)
        assert result.source is not None
        assert result.source.exclusive
        cur.fetchall.assert_not_called()

    def test_closing_a_select_result_closes_its_cursor(self) -> None:
        cur = MagicMock()
        cur.description = [("ID",)]
        driver = _make_driver(cur)
        result = asyncio.run(driver.execute("SELECT id FROM t", []))
        assert isinstance(result, ReadResult)
        assert result.source is not None
        asyncio.run(result.source.close())
        cur.close.assert_called_once()

    def test_output_clause_rows_are_read_whole(self) -> None:
        cur = MagicMock()
        cur.description = [("ID",)]
        cur.fetchall.return_value = [(1,), (2,)]
        driver = _make_driver(cur)
        result = asyncio.run(
            driver.execute("INSERT INTO t OUTPUT inserted.id VALUES (1), (2)", [])
        )
        assert isinstance(result, ReadResult)
        assert result.source is None
        assert result.rows == [[1], [2]]


_EVIL = "x]; DELETE FROM dbo.victim; --"
"""A table name that, bracketed without escaping, ends the identifier and runs
its own statement."""


class TestIdentifierQuoting:
    def test_quote_doubles_closing_brackets(self) -> None:
        assert _quote("a]b") == "[a]]b]"
        assert _quote("plain") == "[plain]"

    def test_preview_escapes_the_table_name(self) -> None:
        cur = MagicMock()
        cur.description = [("ID",)]
        cur.fetchmany.return_value = []
        conn = MagicMock()
        conn.execute.return_value = cur
        driver = SQLServerDriver({}, conn, DriverSettings())
        asyncio.run(driver.explore_preview(["dbo", _EVIL]))
        sql = conn.execute.call_args.args[0]
        assert sql == "SELECT TOP 10 * FROM [dbo].[x]]; DELETE FROM dbo.victim; --]"

    def test_sample_queries_escape_table_and_column_names(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cursor_cls = MagicMock()
        monkeypatch.setattr(sqlserver, "Cursor", cursor_cls)
        cur = cursor_cls.return_value
        cur.description = []
        cur.fetchall.return_value = []
        driver = SQLServerDriver({}, MagicMock(), DriverSettings())
        driver._fetch_sample_rows_sync("dbo", _EVIL)
        driver._fetch_sample_sync("dbo", _EVIL, "c]")
        statements = [c.args[0] for c in cur.execute.call_args_list]
        assert statements[0].endswith(" FROM [dbo].[x]]; DELETE FROM dbo.victim; --]")
        assert "SELECT DISTINCT [c]]] FROM [dbo].[x]]; DELETE" in statements[1]

    def test_index_ddl_escapes_every_name(self) -> None:
        ddl = _build_sqlserver_ddl(
            "i]",
            "s]",
            "t]",
            "NONCLUSTERED",
            False,
            [IndexKeyField(name="k]", direction="asc")],
            ["inc]"],
            None,
        )
        assert ddl == (
            "CREATE NONCLUSTERED INDEX [i]]] ON [s]]].[t]]] ([k]]] ASC) "
            "INCLUDE ([inc]]])"
        )


class TestColumnSamples:
    @pytest.mark.parametrize(("timeout", "seconds"), [(5.0, 5), (0.5, 1), (0.0, 1)])
    def test_sample_cursor_times_out_in_whole_seconds(
        self, monkeypatch: pytest.MonkeyPatch, timeout: float, seconds: int
    ) -> None:
        cursor_cls = MagicMock()
        monkeypatch.setattr(sqlserver, "Cursor", cursor_cls)
        conn = MagicMock()
        driver = SQLServerDriver(
            {}, conn, DriverSettings(column_sample_timeout=timeout)
        )
        driver._fetch_sample_rows_sync("dbo", "t")
        cursor_cls.assert_called_once_with(conn, timeout=seconds)
        cursor_cls.return_value.close.assert_called_once()

    def test_timed_out_sample_leaves_the_connection_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A sample cancelled from the client would sever the link and roll
        # back the user's open transaction: the query timeout must do it.
        cursor_cls = MagicMock()
        cursor_cls.return_value.execute.side_effect = mssql_python.OperationalError(
            driver_error="Timeout expired", ddbc_error="Query timeout expired"
        )
        monkeypatch.setattr(sqlserver, "Cursor", cursor_cls)
        link = MagicMock()
        driver = SQLServerDriver({}, MagicMock(), DriverSettings(), link)
        assert asyncio.run(driver._fetch_samples("dbo", "t")) == {}
        assert asyncio.run(driver._fetch_sample("dbo", "t", "c")) == []
        link.sever.assert_not_called()


class TestHasUncommittedChanges:
    def _driver(
        self,
        trancount: int = 1,
        description: list | None = None,
        autocommit: bool = False,
    ) -> tuple[SQLServerDriver, MagicMock]:
        conn = MagicMock()
        conn.execute.return_value.description = description
        conn.execute.return_value.rowcount = 1
        conn.cursor.return_value.fetchone.return_value = (trancount,)
        params = {"applicationIntent": "READ_ONLY" if autocommit else "READ_WRITE"}
        return SQLServerDriver(params, conn, DriverSettings()), conn

    def _run(self, driver: SQLServerDriver, *statements: str) -> bool:
        async def go() -> bool:
            for statement in statements:
                await driver.execute(statement, [])
            return await driver.has_uncommitted_changes()

        return asyncio.run(go())

    def test_no_statement_means_no_changes(self) -> None:
        assert self._run(self._driver()[0]) is False

    def test_write_is_uncommitted(self) -> None:
        assert self._run(self._driver()[0], "UPDATE t SET n = 1") is True

    def test_select_is_not_a_change(self) -> None:
        driver, _ = self._driver(description=[("N",)])
        assert self._run(driver, "SELECT n FROM t") is False

    def test_select_into_is_a_change(self) -> None:
        assert self._run(self._driver()[0], "SELECT * INTO t2 FROM t") is True

    @pytest.mark.parametrize(
        "statement",
        ["COMMIT", "commit;", "ROLLBACK", "COMMIT TRANSACTION", "ROLLBACK WORK"],
    )
    def test_ending_the_transaction_clears_earlier_changes(
        self, statement: str
    ) -> None:
        driver, _ = self._driver()
        assert self._run(driver, "UPDATE t SET n = 1", statement) is False

    def test_commit_followed_by_a_write_is_a_change(self) -> None:
        driver, _ = self._driver()
        assert self._run(driver, "COMMIT; DELETE FROM t") is True

    def test_rollback_to_a_savepoint_keeps_earlier_changes(self) -> None:
        driver, _ = self._driver()
        assert self._run(driver, "UPDATE t SET n = 1", "ROLLBACK TRAN sp1") is True

    def test_autocommitted_write_is_committed(self) -> None:
        driver, _ = self._driver(trancount=0, autocommit=True)
        assert self._run(driver, "UPDATE t SET n = 1") is False

    def test_write_in_an_explicit_transaction_under_autocommit_is_uncommitted(
        self,
    ) -> None:
        driver, _ = self._driver(trancount=1, autocommit=True)
        assert self._run(driver, "BEGIN TRAN", "UPDATE t SET n = 1") is True

    def test_reconnect_clears_earlier_changes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        driver, conn = self._driver()

        async def reopen(_params: object) -> tuple[MagicMock, None]:
            return conn, None

        monkeypatch.setattr(SQLServerDriver, "_open", staticmethod(reopen))

        async def go() -> bool:
            await driver.execute("DELETE FROM t", [])
            await driver.reconnect()
            return await driver.has_uncommitted_changes()

        assert asyncio.run(go()) is False


class TestConnectionLostTranslation:
    def test_execute_raises_connection_lost(self) -> None:
        conn = MagicMock()
        conn.execute.side_effect = _closed_connection_error()
        driver = SQLServerDriver({}, conn, DriverSettings())
        with pytest.raises(ConnectionLostError):
            asyncio.run(driver.execute("SELECT 1", []))

    def test_communication_link_failure_raises_connection_lost(self) -> None:
        conn = MagicMock()
        conn.execute.side_effect = mssql_python.OperationalError(
            driver_error="Communication link failure", ddbc_error="TCP reset"
        )
        driver = SQLServerDriver({}, conn, DriverSettings())
        with pytest.raises(ConnectionLostError):
            asyncio.run(driver.execute("SELECT 1", []))

    @pytest.mark.parametrize("sqlstate", ["IMC06", "08S02"])
    def test_unmapped_link_failure_raises_connection_lost(self, sqlstate: str) -> None:
        conn = MagicMock()
        conn.execute.side_effect = mssql_python.DatabaseError(
            driver_error=f"An error occurred with SQLSTATE code: {sqlstate}",
            ddbc_error="The connection is marked by the client driver as unrecoverable",
        )
        driver = SQLServerDriver({}, conn, DriverSettings())
        with pytest.raises(ConnectionLostError):
            asyncio.run(driver.execute("SELECT 1", []))

    def test_other_unmapped_sqlstate_is_driver_error(self) -> None:
        conn = MagicMock()
        conn.execute.side_effect = mssql_python.DatabaseError(
            driver_error="An error occurred with SQLSTATE code: 42000",
            ddbc_error="Syntax error",
        )
        driver = SQLServerDriver({}, conn, DriverSettings())
        with pytest.raises(DriverError, match="Syntax error"):
            asyncio.run(driver.execute("SELECT 1", []))

    def test_database_access_denied_is_driver_error(self) -> None:
        # Error 916 arrives as SQLSTATE 08004 on a live connection: a
        # reconnect cannot fix it, so it must not be treated as a lost link.
        conn = MagicMock()
        conn.execute.side_effect = mssql_python.OperationalError(
            driver_error="Server rejected the connection",
            ddbc_error="The server principal is not able to access the database",
        )
        driver = SQLServerDriver({}, conn, DriverSettings())
        with pytest.raises(DriverError, match="not able to access"):
            asyncio.run(driver.execute("SELECT 1", []))

    def test_explore_list_raises_connection_lost(self) -> None:
        conn = MagicMock()
        conn.cursor.side_effect = _closed_connection_error()
        driver = SQLServerDriver({}, conn, DriverSettings())
        with pytest.raises(ConnectionLostError):
            asyncio.run(driver.explore_list([]))

    def test_explore_describe_raises_connection_lost(self) -> None:
        conn = MagicMock()
        conn.cursor.side_effect = _closed_connection_error()
        driver = SQLServerDriver({}, conn, DriverSettings())
        with pytest.raises(ConnectionLostError):
            asyncio.run(driver.explore_describe(["dbo", "orders"]))


def _identity(fd: int) -> tuple[int, int]:
    st = os.fstat(fd)
    return st.st_dev, st.st_ino


class TestLinkSever:
    def test_should_shut_down_socket(self) -> None:
        ours, peer = socket.socketpair()
        with ours, peer:
            _Link(ours.fileno(), _identity(ours.fileno())).sever()
            assert peer.recv(1) == b""  # EOF: the link is cut
            assert ours.fileno() != -1  # the driver's fd itself stays open

    def test_should_leave_reused_fd_alone(self) -> None:
        ours, peer = socket.socketpair()
        with ours, peer:
            _Link(ours.fileno(), (-1, -1)).sever()
            ours.sendall(b"x")
            assert peer.recv(1) == b"x"

    def test_should_ignore_closed_fd(self) -> None:
        ours, peer = socket.socketpair()
        fd, identity = ours.fileno(), _identity(ours.fileno())
        ours.close()
        peer.close()
        _Link(fd, identity).sever()

    async def test_disconnect_should_tolerate_severed_link(self) -> None:
        conn = MagicMock()
        conn.close.side_effect = mssql_python.OperationalError(
            driver_error="Communication link failure", ddbc_error=""
        )
        await SQLServerDriver({}, conn, DriverSettings()).disconnect()


class TestConnectTrackingLink:
    def test_should_find_the_one_new_socket(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        snapshots = iter([{3: (1, 1)}, {3: (1, 1), 7: (1, 2)}])
        monkeypatch.setattr(sqlserver, "_tcp_sockets", lambda: next(snapshots))
        monkeypatch.setattr(mssql_python, "connect", lambda **_: "conn")
        assert _connect_tracking_link() == ("conn", _Link(7, (1, 2)))

    def test_should_warn_when_socket_is_ambiguous(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        snapshots = iter([{}, {7: (1, 2), 8: (1, 3)}])
        monkeypatch.setattr(sqlserver, "_tcp_sockets", lambda: next(snapshots))
        monkeypatch.setattr(mssql_python, "connect", lambda **_: "conn")
        assert _connect_tracking_link() == ("conn", None)
        assert "run its statement to completion" in caplog.text
