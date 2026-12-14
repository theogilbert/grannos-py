import asyncio
import pathlib
from collections.abc import Generator
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

from grannos.dispatcher import Connection, Dispatcher, DispatchError, IdleTimer
from grannos.drivers import _REGISTRY, RegisteredDriver, get_driver
from grannos.drivers.base import (
    CallRowSource,
    ConnectionLostError,
    DriverError,
    DriverSettings,
    ListRowSource,
)
from grannos.protocol import (
    PROTOCOL_VERSION,
    Event,
    CapabilitiesResult,
    ConnectResult,
    DriverHelpResult,
    DriverParam,
    EntityDescription,
    ExecuteFetchResult,
    ExecuteHistogramResult,
    ExecuteMessage,
    ExecuteReadResult,
    ExecuteWriteResult,
    ExploreDescribeResult,
    ExploreDiagramResult,
    ExploreFindResult,
    ExploreSymbol,
    ExploreSymbolsResult,
    ExploreSymbolsStatusResult,
    ExploreItem,
    ExploreListResult,
    FieldDescription,
    HistogramBucket,
    HistogramResult,
    MessageLevel,
    NodeType,
    Method,
    OkResult,
    ParamType,
    ReadResult,
    SearchScope,
    WriteResult,
)


async def noop_progress(status: str, message: str) -> None:
    pass


async def connect(dispatcher: Dispatcher, params: dict[str, Any] | None = None) -> str:
    """Open a connection and return its id, narrowing the dispatch result."""
    result = await dispatcher.dispatch(
        Method.CONNECT, params or {"driver": "mock"}, noop_progress
    )
    assert isinstance(result, ConnectResult)
    return result.connection_id


def _make_mock_driver() -> AsyncMock:
    d = AsyncMock()
    d.DEFAULT_IDLE_TIMEOUT = 600
    d.has_uncommitted_changes.return_value = False
    d.TREE_VERSION = 1
    d.FIND_PATHS = {}
    d.execute.return_value = ReadResult(columns=[], rows=[], rows_total=0)
    d.explore_list.return_value = []
    d.explore_describe.return_value = None
    return d


def _driver_class(
    mock_driver: AsyncMock, params: list[DriverParam] | None = None
) -> AsyncMock:
    cls = AsyncMock()
    cls.create = AsyncMock(return_value=mock_driver)
    if params is not None:
        cls.PARAMS = params
    return cls


@pytest.fixture
def dispatcher(tmp_path: pathlib.Path) -> Dispatcher:
    return Dispatcher(driver_settings=DriverSettings(), cache_dir=tmp_path)


@pytest.fixture
def mock_driver() -> Generator[AsyncMock, None, None]:
    """Yields a mock driver and patches get_driver to return it for the test's duration."""
    d = _make_mock_driver()
    with patch("grannos.dispatcher.get_driver", return_value=_driver_class(d)):
        yield d


@pytest.fixture
def mock_get_driver():
    """Patches get_driver and yields the mock so tests can set its return_value."""
    with patch("grannos.dispatcher.get_driver") as m:
        yield m


@pytest.fixture
def two_drivers():
    """Patches get_driver to return driver_a then driver_b on successive CONNECT calls."""
    driver_a = _make_mock_driver()
    driver_b = _make_mock_driver()
    drivers = iter([_driver_class(driver_a), _driver_class(driver_b)])
    with patch("grannos.dispatcher.get_driver", side_effect=lambda _: next(drivers)):
        yield driver_a, driver_b


@pytest.fixture
async def connected(
    dispatcher: Dispatcher, mock_driver: AsyncMock
) -> tuple[Dispatcher, str, AsyncMock]:
    result = await dispatcher.dispatch(
        Method.CONNECT, {"driver": "mock"}, noop_progress
    )
    assert isinstance(result, ConnectResult)
    return dispatcher, result.connection_id, mock_driver


class TestConnection:
    async def test_context_manager_grants_access(self) -> None:
        conn = Connection("1", AsyncMock(), max_concurrency=1, timeout=0)
        async with conn as c:
            assert c is conn

    async def test_limits_concurrency(self) -> None:
        conn = Connection("1", AsyncMock(), max_concurrency=1, timeout=0)
        order: list[str] = []
        gate = asyncio.Event()
        t1 = asyncio.create_task(self._acquire_conn_and_wait(conn, order, gate, "a"))
        t2 = asyncio.create_task(self._acquire_conn_and_wait(conn, order, gate, "b"))
        await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(t1, t2)
        assert order == ["start:a", "end:a", "start:b", "end:b"]

    @staticmethod
    async def _acquire_conn_and_wait(
        conn: Connection, order: list[str], gate: asyncio.Event, label: str
    ) -> None:
        async with conn:
            order.append(f"start:{label}")
            await gate.wait()
            order.append(f"end:{label}")


class TestIdleTimer:
    async def test_fires_after_timeout(self) -> None:
        on_expire = AsyncMock()
        IdleTimer(0.05, on_expire)
        await asyncio.sleep(0.15)
        on_expire.assert_awaited_once_with(0.05)

    async def test_reset_restarts_countdown(self) -> None:
        on_expire = AsyncMock()
        timer = IdleTimer(0.1, on_expire)
        await asyncio.sleep(0.07)
        timer.reset()
        await asyncio.sleep(0.07)
        on_expire.assert_not_awaited()
        await asyncio.sleep(0.1)
        on_expire.assert_awaited_once()

    async def test_cancel_prevents_expiry(self) -> None:
        on_expire = AsyncMock()
        timer = IdleTimer(0.05, on_expire)
        timer.cancel()
        await asyncio.sleep(0.15)
        on_expire.assert_not_awaited()


class TestCapabilities:
    async def test_should_return_server_name(self, dispatcher: Dispatcher) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        assert result.server == "grannos"

    async def test_should_return_protocol_version(self, dispatcher: Dispatcher) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        assert result.protocol_version == PROTOCOL_VERSION

    async def test_should_always_include_sqlite(self, dispatcher: Dispatcher) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        assert "sqlite" in [t.driver for t in result.drivers]

    async def test_all_drivers_have_at_least_one_param(
        self, dispatcher: Dispatcher
    ) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        assert all(len(tech.params) > 0 for tech in result.drivers)

    async def test_all_params_have_required_fields(
        self, dispatcher: Dispatcher
    ) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        assert all(
            p.key and p.type and p.label for tech in result.drivers for p in tech.params
        )

    async def test_sqlite_supports_writes(self, dispatcher: Dispatcher) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        sqlite = next(t for t in result.drivers if t.driver == "sqlite")
        assert sqlite.supports_writes is True

    async def test_prometheus_does_not_support_writes(
        self, dispatcher: Dispatcher
    ) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        drivers_by_name = {t.driver: t for t in result.drivers}
        if "prometheus" not in drivers_by_name:
            pytest.skip("prometheus driver not installed")
        assert drivers_by_name["prometheus"].supports_writes is False

    async def test_sqlite_does_not_support_histograms(
        self, dispatcher: Dispatcher
    ) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        sqlite = next(t for t in result.drivers if t.driver == "sqlite")
        assert sqlite.supports_histogram is False

    async def test_elasticsearch_supports_histograms(
        self, dispatcher: Dispatcher
    ) -> None:
        result = await dispatcher.dispatch(Method.CAPABILITIES, {}, noop_progress)
        assert isinstance(result, CapabilitiesResult)
        drivers_by_name = {t.driver: t for t in result.drivers}
        if "elasticsearch" not in drivers_by_name:
            pytest.skip("elasticsearch driver not installed")
        assert drivers_by_name["elasticsearch"].supports_histogram is True

    @pytest.mark.parametrize("entry", _REGISTRY, ids=lambda e: e.module)
    def test_symbol_types_are_findable(self, entry: RegisteredDriver) -> None:
        try:
            driver_cls = get_driver(entry.module)
        except ValueError:
            pytest.skip(f"{entry.module} driver not installed")
        assert set(driver_cls.SYMBOL_TYPES) <= set(driver_cls.FIND_PATHS)


class TestDriverHelp:
    async def test_should_return_markdown_content(self, dispatcher: Dispatcher) -> None:
        result = await dispatcher.dispatch(
            Method.DRIVER_HELP, {"driver": "sqlite"}, noop_progress
        )
        assert isinstance(result, DriverHelpResult)
        assert "SQLite" in result.content

    async def test_should_raise_for_unknown_driver(
        self, dispatcher: Dispatcher
    ) -> None:
        with pytest.raises(DispatchError, match="Unknown driver"):
            await dispatcher.dispatch(
                Method.DRIVER_HELP, {"driver": "no_such"}, noop_progress
            )

    async def test_should_raise_when_driver_param_missing(
        self, dispatcher: Dispatcher
    ) -> None:
        with pytest.raises(DispatchError, match="Missing required param"):
            await dispatcher.dispatch(Method.DRIVER_HELP, {}, noop_progress)


class TestConnect:
    async def test_raises_when_required_param_is_missing(
        self, dispatcher: Dispatcher, mock_get_driver: AsyncMock
    ) -> None:
        mock_get_driver.return_value = _driver_class(
            _make_mock_driver(),
            [DriverParam(key="host", type=ParamType.STRING, label="Host")],
        )
        with pytest.raises(DispatchError, match="Host"):
            await dispatcher.dispatch(Method.CONNECT, {"driver": "mock"}, noop_progress)

    async def test_raises_when_required_param_is_empty_string(
        self, dispatcher: Dispatcher, mock_get_driver: AsyncMock
    ) -> None:
        mock_get_driver.return_value = _driver_class(
            _make_mock_driver(),
            [DriverParam(key="host", type=ParamType.STRING, label="Host")],
        )
        with pytest.raises(DispatchError, match="Host"):
            await dispatcher.dispatch(
                Method.CONNECT, {"driver": "mock", "host": ""}, noop_progress
            )

    async def test_succeeds_when_all_required_params_are_provided(
        self, dispatcher: Dispatcher, mock_get_driver: AsyncMock
    ) -> None:
        mock_get_driver.return_value = _driver_class(
            _make_mock_driver(),
            [DriverParam(key="host", type=ParamType.STRING, label="Host")],
        )
        result = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "host": "localhost"}, noop_progress
        )
        assert isinstance(result, ConnectResult)
        assert result.connection_id

    async def test_optional_params_may_be_absent(
        self, dispatcher: Dispatcher, mock_get_driver: AsyncMock
    ) -> None:
        mock_get_driver.return_value = _driver_class(
            _make_mock_driver(),
            [
                DriverParam(
                    key="user", type=ParamType.STRING, label="User", required=False
                )
            ],
        )
        result = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock"}, noop_progress
        )
        assert isinstance(result, ConnectResult)
        assert result.connection_id


class TestDispatch:
    async def test_should_raise_when_method_is_unknown(
        self, dispatcher: Dispatcher
    ) -> None:
        with pytest.raises(DispatchError, match="Unknown method"):
            await dispatcher.dispatch("no_such", {}, noop_progress)  # type: ignore


class TestExecuteHistogram:
    async def test_should_return_buckets_with_duration(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        buckets = [
            HistogramBucket(time=0, count=3),
            HistogramBucket(time=60000, count=0),
        ]
        driver.histogram.return_value = HistogramResult(
            field="@timestamp", interval="1m", buckets=buckets
        )
        result = await disp.dispatch(
            Method.EXECUTE_HISTOGRAM,
            {"connection_id": conn_id, "query": "logs | *"},
            noop_progress,
        )
        assert result == ExecuteHistogramResult(
            field="@timestamp", interval="1m", buckets=buckets, duration_ms=ANY
        )
        driver.histogram.assert_awaited_once_with("logs | *", 50)

    async def test_passes_bucket_count_through_capped(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.histogram.return_value = HistogramResult(
            field="@timestamp", interval="", buckets=[]
        )
        await disp.dispatch(
            Method.EXECUTE_HISTOGRAM,
            {"connection_id": conn_id, "query": "logs | *", "buckets": 120},
            noop_progress,
        )
        driver.histogram.assert_awaited_with("logs | *", 120)
        await disp.dispatch(
            Method.EXECUTE_HISTOGRAM,
            {"connection_id": conn_id, "query": "logs | *", "buckets": 9999},
            noop_progress,
        )
        driver.histogram.assert_awaited_with("logs | *", 500)

    async def test_rejects_bad_bucket_count(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, _ = connected
        for bad in (0, -1, "10", True):
            with pytest.raises(DispatchError, match="buckets"):
                await disp.dispatch(
                    Method.EXECUTE_HISTOGRAM,
                    {"connection_id": conn_id, "query": "logs | *", "buckets": bad},
                    noop_progress,
                )

    async def test_requires_query(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, _ = connected
        with pytest.raises(DispatchError, match="query"):
            await disp.dispatch(
                Method.EXECUTE_HISTOGRAM, {"connection_id": conn_id}, noop_progress
            )


class TestExecute:
    async def test_should_return_columns_and_rows(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[[1], [2]], rows_total=2
        )
        result = await disp.dispatch(
            Method.EXECUTE,
            {"connection_id": conn_id, "query": "SELECT 1"},
            noop_progress,
        )
        assert result == ExecuteReadResult(
            columns=["id"], rows=[[1], [2]], rows_total=2, duration_ms=ANY
        )

    async def test_should_return_rows_affected_for_dml(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.return_value = WriteResult(rows_affected=3)
        result = await disp.dispatch(
            Method.EXECUTE,
            {"connection_id": conn_id, "query": "DELETE FROM t"},
            noop_progress,
        )
        assert result == ExecuteWriteResult(rows_affected=3, duration_ms=ANY)

    async def test_duration_ms_is_non_negative_number(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, _ = connected
        result = await disp.dispatch(
            Method.EXECUTE,
            {"connection_id": conn_id, "query": "SELECT 1"},
            noop_progress,
        )
        assert isinstance(result, ExecuteReadResult)
        assert isinstance(result.duration_ms, float)
        assert result.duration_ms >= 0

    async def test_should_pass_driver_messages_through_for_reads(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        messages = [ExecuteMessage(level=MessageLevel.INFO, text="hello")]
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[[1]], rows_total=1, messages=messages
        )
        result = await disp.dispatch(
            Method.EXECUTE,
            {"connection_id": conn_id, "query": "SELECT 1"},
            noop_progress,
        )
        assert isinstance(result, ExecuteReadResult)
        assert result.messages == messages

    async def test_should_pass_driver_messages_through_for_writes(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        messages = [
            ExecuteMessage(level=MessageLevel.WARNING, text="PLS-00201", line=4, col=5)
        ]
        driver.execute.return_value = WriteResult(rows_affected=0, messages=messages)
        result = await disp.dispatch(
            Method.EXECUTE,
            {
                "connection_id": conn_id,
                "query": "CREATE PROCEDURE p AS BEGIN x(); END;",
            },
            noop_progress,
        )
        assert isinstance(result, ExecuteWriteResult)
        assert result.messages == messages

    async def test_messages_default_to_empty(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.return_value = WriteResult(rows_affected=1)
        result = await disp.dispatch(
            Method.EXECUTE,
            {"connection_id": conn_id, "query": "DELETE FROM t"},
            noop_progress,
        )
        assert isinstance(result, ExecuteWriteResult)
        assert result.messages == []

    async def test_should_raise_when_connection_id_is_unknown(
        self, dispatcher: Dispatcher
    ) -> None:
        with pytest.raises(DispatchError):
            await dispatcher.dispatch(
                Method.EXECUTE,
                {"connection_id": "x", "query": "SELECT 1"},
                noop_progress,
            )

    async def test_connection_lost_during_execute_should_not_run_it_again(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.side_effect = [
            ConnectionLostError("link down"),
            WriteResult(rows_affected=1),
        ]
        with pytest.raises(DriverError, match="did not run it again"):
            await disp.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "UPDATE t SET n = n + 1"},
                noop_progress,
            )
        driver.execute.assert_awaited_once()

    async def test_connection_lost_during_execute_should_say_why(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.side_effect = ConnectionLostError("link down")
        with pytest.raises(DriverError, match="link down") as info:
            await disp.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "SELECT 1"},
                noop_progress,
            )
        assert "uncommitted changes were rolled back" in str(info.value)

    async def test_connection_lost_during_execute_should_reconnect(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.side_effect = [
            ConnectionLostError(),
            ReadResult(columns=["n"], rows=[[42]], rows_total=1),
        ]
        with pytest.raises(DriverError):
            await disp.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "SELECT 1"},
                noop_progress,
            )
        driver.reconnect.assert_awaited_once()
        result = await disp.dispatch(
            Method.EXECUTE,
            {"connection_id": conn_id, "query": "SELECT 1"},
            noop_progress,
        )
        assert result == ExecuteReadResult(
            columns=["n"], rows=[[42]], rows_total=1, duration_ms=ANY
        )

    async def test_connection_lost_during_execute_should_send_reconnecting_progress(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.side_effect = ConnectionLostError()
        progress = AsyncMock()
        with pytest.raises(DriverError):
            await disp.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "SELECT 1"},
                progress,
            )
        progress.assert_any_await("reconnecting", ANY)

    async def test_failed_reconnect_after_lost_connection_should_raise_its_error(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.side_effect = ConnectionLostError()
        driver.reconnect.side_effect = DriverError("host unreachable")
        with pytest.raises(DriverError, match="host unreachable"):
            await disp.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "SELECT 1"},
                noop_progress,
            )


class _RecordingSource(ListRowSource):
    """An in-memory source that records being closed."""

    def __init__(self, n: int, *, exclusive: bool = False) -> None:
        super().__init__(["id"], [[i] for i in range(n)], rows_total=None)
        self.rows_total = None
        self.exclusive = exclusive
        self.closed = False

    async def _release(self) -> None:
        self.closed = True


async def _execute(disp: Dispatcher, conn_id: str, **params: Any) -> ExecuteReadResult:
    result = await disp.dispatch(
        Method.EXECUTE,
        {"connection_id": conn_id, "query": "SELECT 1", **params},
        noop_progress,
    )
    assert isinstance(result, ExecuteReadResult)
    return result


async def _fetch(disp: Dispatcher, conn_id: str, **params: Any) -> ExecuteFetchResult:
    result = await disp.dispatch(
        Method.EXECUTE_FETCH, {"connection_id": conn_id, **params}, noop_progress
    )
    assert isinstance(result, ExecuteFetchResult)
    return result


class TestPaging:
    async def test_first_page_holds_page_size_rows_and_a_result_id(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=_RecordingSource(5)
        )
        result = await _execute(disp, conn_id, page_size=2)
        assert result.rows == [[0], [1]]
        assert result.has_more is True
        assert result.result_id is not None
        assert result.rows_total is None

    async def test_fetch_reads_the_next_page_and_closes_at_the_end(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(5)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        first = await _execute(disp, conn_id, page_size=2)
        second = await _fetch(disp, conn_id, result_id=first.result_id)
        assert second.rows == [[2], [3]]
        assert second.has_more is True
        assert not source.closed
        last = await _fetch(disp, conn_id, result_id=first.result_id)
        assert last.rows == [[4]]
        assert last.has_more is False
        assert last.rows_total == 5
        assert source.closed

    async def test_fetch_count_overrides_the_page_size(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=_RecordingSource(10)
        )
        first = await _execute(disp, conn_id, page_size=2)
        more = await _fetch(disp, conn_id, result_id=first.result_id, count=5)
        assert more.rows == [[2], [3], [4], [5], [6]]

    async def test_result_that_fits_one_page_is_closed_with_a_known_total(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(2)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        result = await _execute(disp, conn_id, page_size=2)
        assert result.has_more is False
        assert result.result_id is None
        assert result.rows_total == 2
        assert source.closed

    async def test_without_page_size_the_whole_result_is_read(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(2500)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        result = await _execute(disp, conn_id)
        assert len(result.rows) == 2500
        assert result.has_more is False
        assert result.rows_total == 2500
        assert source.closed

    async def test_rows_read_whole_by_the_driver_are_paged_too(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[[1], [2], [3]], rows_total=3
        )
        result = await _execute(disp, conn_id, page_size=2)
        assert result.rows == [[1], [2]]
        assert result.has_more is True
        assert result.rows_total == 3

    async def test_new_execute_closes_the_open_result(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(5)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        first = await _execute(disp, conn_id, page_size=2)
        driver.execute.return_value = ReadResult(columns=[], rows=[], rows_total=0)
        await _execute(disp, conn_id, page_size=2)
        assert source.closed
        with pytest.raises(DispatchError, match="no longer open"):
            await _fetch(disp, conn_id, result_id=first.result_id)

    async def test_execute_close_closes_the_result(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(5)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        first = await _execute(disp, conn_id, page_size=2)
        result = await disp.dispatch(
            Method.EXECUTE_CLOSE,
            {"connection_id": conn_id, "result_id": first.result_id},
            noop_progress,
        )
        assert result == OkResult()
        assert source.closed

    async def test_other_requests_close_an_exclusive_result(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(5, exclusive=True)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        await _execute(disp, conn_id, page_size=2)
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        assert source.closed

    async def test_other_requests_leave_a_shared_result_open(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(5)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        first = await _execute(disp, conn_id, page_size=2)
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        assert not source.closed
        more = await _fetch(disp, conn_id, result_id=first.result_id)
        assert more.rows == [[2], [3]]

    async def test_disconnect_closes_the_open_result(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(5)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        await _execute(disp, conn_id, page_size=2)
        await disp.dispatch(
            Method.DISCONNECT, {"connection_id": conn_id}, noop_progress
        )
        assert source.closed

    async def test_fetch_reports_columns_added_by_later_rows(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        docs = [[1], [2], [3, "x"]]

        async def pull(n: int) -> list[list[Any]]:
            out = docs[:n]
            del docs[:n]
            if any(len(r) > 1 for r in out):
                source.columns = ["a", "b"]
            return out

        source = CallRowSource(["a"], pull)
        driver.execute.return_value = ReadResult(
            columns=["a"], rows=[], rows_total=None, source=source
        )
        first = await _execute(disp, conn_id, page_size=1)
        assert first.columns == ["a"]
        more = await _fetch(disp, conn_id, result_id=first.result_id, count=2)
        assert more.columns == ["a", "b"]
        assert more.rows == [[2, None], [3, "x"]]

    async def test_unread_result_is_closed_after_the_idle_timeout(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        source = _RecordingSource(5)
        driver.execute.return_value = ReadResult(
            columns=["id"], rows=[], rows_total=None, source=source
        )
        with patch("grannos.dispatcher.RESULT_IDLE_TIMEOUT", 0.01):
            await _execute(disp, conn_id, page_size=2)
            await asyncio.sleep(0.05)
        assert source.closed

    async def test_rejects_a_non_positive_page_size(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, _ = connected
        with pytest.raises(DispatchError, match="page_size"):
            await _execute(disp, conn_id, page_size=0)


class TestSessionSet:
    async def test_forwards_values_to_driver(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        result = await disp.dispatch(
            Method.SESSION_SET,
            {"connection_id": conn_id, "query_mode": "range"},
            noop_progress,
        )
        assert result == OkResult()
        driver.set_session.assert_awaited_once_with({"query_mode": "range"})

    async def test_excludes_connection_id_from_forwarded_values(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        await disp.dispatch(
            Method.SESSION_SET,
            {"connection_id": conn_id, "query_mode": "range"},
            noop_progress,
        )
        values = driver.set_session.call_args[0][0]
        assert "connection_id" not in values

    async def test_raises_when_connection_id_is_unknown(
        self, dispatcher: Dispatcher
    ) -> None:
        with pytest.raises(DispatchError):
            await dispatcher.dispatch(
                Method.SESSION_SET,
                {"connection_id": "x", "query_mode": "range"},
                noop_progress,
            )


class TestSessionGet:
    async def test_returns_driver_session_values(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.get_session = MagicMock(return_value={"query_mode": "range"})
        result = await disp.dispatch(
            Method.SESSION_GET, {"connection_id": conn_id}, noop_progress
        )
        assert result == {"query_mode": "range"}

    async def test_raises_when_connection_id_is_unknown(
        self, dispatcher: Dispatcher
    ) -> None:
        with pytest.raises(DispatchError):
            await dispatcher.dispatch(
                Method.SESSION_GET, {"connection_id": "x"}, noop_progress
            )


class TestDisconnect:
    async def test_should_return_ok(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, _ = connected
        result = await disp.dispatch(
            Method.DISCONNECT, {"connection_id": conn_id}, noop_progress
        )
        assert result == OkResult()

    async def test_should_succeed_when_connection_id_is_unknown(
        self, dispatcher: Dispatcher
    ) -> None:
        result = await dispatcher.dispatch(
            Method.DISCONNECT, {"connection_id": "x"}, noop_progress
        )
        assert result == OkResult()


class TestExploreList:
    async def test_should_return_items_from_driver(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_list.return_value = [
            ExploreItem(name="t", type="table", expandable=True)
        ]
        result = await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        assert result == ExploreListResult(
            items=[ExploreItem(name="t", type="table", expandable=True)]
        )

    async def test_should_cache_result_on_repeated_calls(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        driver.explore_list.assert_awaited_once()

    async def test_should_cache_separately_per_path(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        await disp.dispatch(
            Method.EXPLORE_LIST,
            {"connection_id": conn_id, "path": ["dbo"]},
            noop_progress,
        )
        assert driver.explore_list.await_count == 2

    async def test_should_refresh_cache_when_reset_cache_is_true(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        await disp.dispatch(
            Method.EXPLORE_LIST,
            {"connection_id": conn_id, "path": [], "reset_cache": True},
            noop_progress,
        )
        assert driver.explore_list.await_count == 2

    async def test_reset_cache_clears_all_paths(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        await disp.dispatch(
            Method.EXPLORE_LIST,
            {"connection_id": conn_id, "path": ["dbo"]},
            noop_progress,
        )
        await disp.dispatch(
            Method.EXPLORE_LIST,
            {"connection_id": conn_id, "path": [], "reset_cache": True},
            noop_progress,
        )
        await disp.dispatch(
            Method.EXPLORE_LIST,
            {"connection_id": conn_id, "path": ["dbo"]},
            noop_progress,
        )
        assert (
            driver.explore_list.await_count == 4
        )  # 2 initial + re-fetch [] + re-fetch ["dbo"]

    async def test_should_keep_separate_caches_per_connection(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        r1 = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock"}, noop_progress
        )
        assert isinstance(r1, ConnectResult)
        r2 = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock"}, noop_progress
        )
        assert isinstance(r2, ConnectResult)
        conn_a, conn_b = r1.connection_id, r2.connection_id
        await dispatcher.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_a, "path": []}, noop_progress
        )
        await dispatcher.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_b, "path": []}, noop_progress
        )
        await dispatcher.dispatch(
            Method.EXPLORE_LIST,
            {"connection_id": conn_a, "path": [], "reset_cache": True},
            noop_progress,
        )
        await dispatcher.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_b, "path": []}, noop_progress
        )
        assert (
            mock_driver.explore_list.await_count == 3
        )  # a, b, a-reset; b still cached


class TestExploreFind:
    async def test_should_return_paths_from_driver(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_find.return_value = [["public", "users", "columns", "id"]]
        result = await disp.dispatch(
            Method.EXPLORE_FIND,
            {
                "connection_id": conn_id,
                "type": "column",
                "name": "id",
                "scope": [{"name": "users", "type": "table"}],
            },
            noop_progress,
        )
        assert result == ExploreFindResult(paths=[["public", "users", "columns", "id"]])
        driver.explore_find.assert_awaited_once_with(
            "column", "id", [SearchScope(name="users", type="table")]
        )

    async def test_should_default_to_an_unscoped_search(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_find.return_value = []
        await disp.dispatch(
            Method.EXPLORE_FIND,
            {"connection_id": conn_id, "type": "table", "name": "users"},
            noop_progress,
        )
        driver.explore_find.assert_awaited_once_with("table", "users", [])

    @pytest.mark.parametrize("missing", ["type", "name"])
    async def test_should_reject_a_request_missing_a_required_param(
        self, connected: tuple[Dispatcher, str, AsyncMock], missing: str
    ) -> None:
        disp, conn_id, _ = connected
        params = {"connection_id": conn_id, "type": "column", "name": "id"}
        del params[missing]
        with pytest.raises(DispatchError, match=missing):
            await disp.dispatch(Method.EXPLORE_FIND, params, noop_progress)

    @pytest.mark.parametrize(
        "scope", ["users", [{"name": "users"}], [{"type": "table"}], ["users"]]
    )
    async def test_should_reject_a_malformed_scope(
        self, connected: tuple[Dispatcher, str, AsyncMock], scope: object
    ) -> None:
        disp, conn_id, _ = connected
        with pytest.raises(DispatchError, match="scope"):
            await disp.dispatch(
                Method.EXPLORE_FIND,
                {
                    "connection_id": conn_id,
                    "type": "column",
                    "name": "id",
                    "scope": scope,
                },
                noop_progress,
            )

    async def test_should_reconnect_and_retry_when_connection_lost(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_find.side_effect = [ConnectionLostError(), [["users"]]]
        result = await disp.dispatch(
            Method.EXPLORE_FIND,
            {"connection_id": conn_id, "type": "table", "name": "users"},
            noop_progress,
        )
        assert result == ExploreFindResult(paths=[["users"]])
        driver.reconnect.assert_awaited_once()


class TestExploreSymbols:
    async def test_should_return_the_symbols_the_driver_lists(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        symbols = [ExploreSymbol(path=["users"], name="users", type=NodeType.TABLE)]
        driver.explore_symbols.return_value = symbols
        result = await disp.dispatch(
            Method.EXPLORE_SYMBOLS, {"connection_id": conn_id}, noop_progress
        )
        assert result == ExploreSymbolsResult(symbols=symbols)

    async def test_should_reconnect_and_retry_when_connection_lost(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_symbols.side_effect = [ConnectionLostError(), []]
        result = await disp.dispatch(
            Method.EXPLORE_SYMBOLS, {"connection_id": conn_id}, noop_progress
        )
        assert result == ExploreSymbolsResult(symbols=[])
        driver.reconnect.assert_awaited_once()


class TestExploreSymbolsStatus:
    async def test_should_report_no_index_before_one_is_listed(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        result = await disp.dispatch(
            Method.EXPLORE_SYMBOLS_STATUS, {"connection_id": conn_id}, noop_progress
        )
        assert result == ExploreSymbolsStatusResult(built=False)
        driver.explore_symbols.assert_not_awaited()

    async def test_should_report_the_index_once_listed(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_symbols.return_value = [
            ExploreSymbol(path=["users"], name="users", type=NodeType.TABLE)
        ]
        await disp.dispatch(
            Method.EXPLORE_SYMBOLS, {"connection_id": conn_id}, noop_progress
        )
        result = await disp.dispatch(
            Method.EXPLORE_SYMBOLS_STATUS, {"connection_id": conn_id}, noop_progress
        )
        assert result == ExploreSymbolsStatusResult(built=True, count=1)

    async def test_should_report_no_index_after_a_reset(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_symbols.return_value = []
        await disp.dispatch(
            Method.EXPLORE_SYMBOLS, {"connection_id": conn_id}, noop_progress
        )
        await disp.dispatch(
            Method.EXPLORE_LIST,
            {"connection_id": conn_id, "path": [], "reset_cache": True},
            noop_progress,
        )
        result = await disp.dispatch(
            Method.EXPLORE_SYMBOLS_STATUS, {"connection_id": conn_id}, noop_progress
        )
        assert result == ExploreSymbolsStatusResult(built=False)

    async def test_should_not_reopen_an_idle_closed_connection(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        r = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.05}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        await asyncio.sleep(0.15)
        await dispatcher.dispatch(
            Method.EXPLORE_SYMBOLS_STATUS,
            {"connection_id": r.connection_id},
            noop_progress,
        )
        mock_driver.reconnect.assert_not_awaited()


class TestExploreDescribe:
    async def test_should_return_details_from_driver(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        td = EntityDescription(
            name="t",
            kind="table",
            properties=[FieldDescription(name="id", types=["INTEGER"])],
        )
        driver.explore_describe.return_value = td
        result = await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        assert result == ExploreDescribeResult(details=td)

    async def test_should_cache_result_on_repeated_calls(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_describe.return_value = EntityDescription(
            name="t",
            kind="table",
            properties=[FieldDescription(name="id", types=["INTEGER"])],
        )
        await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        driver.explore_describe.assert_awaited_once()

    async def test_should_refresh_cache_when_reset_cache_is_true(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"], "reset_cache": True},
            noop_progress,
        )
        assert driver.explore_describe.await_count == 2

    async def test_reset_cache_is_shared_with_explore_list(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"], "reset_cache": True},
            noop_progress,
        )
        await disp.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        assert driver.explore_list.await_count == 2

    async def test_should_not_cache_none_result(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_describe.return_value = None
        await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        assert driver.explore_describe.await_count == 2

    async def test_should_return_null_details_when_driver_returns_none(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_describe.return_value = None
        result = await disp.dispatch(
            Method.EXPLORE_DESCRIBE,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        assert result == ExploreDescribeResult(details=None)


class TestExploreDiagram:
    async def test_should_return_ascii_diagram_from_driver_describe(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_describe.return_value = EntityDescription(
            name="t",
            kind="table",
            properties=[FieldDescription(name="id", types=["INTEGER"], pk=True)],
        )
        result = await disp.dispatch(
            Method.EXPLORE_DIAGRAM,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        assert isinstance(result, ExploreDiagramResult)
        assert "t" in result.diagram
        assert "id" in result.diagram
        assert any(r.path == ["t"] for r in result.regions)
        assert any(r.path == ["t", "columns", "id"] for r in result.regions)

    async def test_should_raise_when_path_does_not_resolve_to_a_table(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_describe.return_value = None
        with pytest.raises(DispatchError):
            await disp.dispatch(
                Method.EXPLORE_DIAGRAM,
                {"connection_id": conn_id, "path": ["t"]},
                noop_progress,
            )

    async def test_reconnects_when_connection_is_lost(
        self, connected: tuple[Dispatcher, str, AsyncMock]
    ) -> None:
        disp, conn_id, driver = connected
        driver.explore_describe.side_effect = [
            ConnectionLostError(),
            EntityDescription(name="t", kind="table", properties=[]),
        ]
        await disp.dispatch(
            Method.EXPLORE_DIAGRAM,
            {"connection_id": conn_id, "path": ["t"]},
            noop_progress,
        )
        driver.reconnect.assert_awaited_once()


class TestConcurrency:
    async def test_should_serialise_concurrent_requests_on_same_connection(
        self, tmp_path: pathlib.Path, mock_driver: AsyncMock
    ) -> None:
        order: list[str] = []
        gate = asyncio.Event()
        mock_driver.execute.side_effect = self._slow_execute(order, gate)
        dispatcher = Dispatcher(
            driver_settings=DriverSettings(), cache_dir=tmp_path, max_concurrency=1
        )
        conn_id = await connect(dispatcher)
        t1 = asyncio.create_task(
            dispatcher.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "SELECT 1"},
                noop_progress,
            )
        )
        t2 = asyncio.create_task(
            dispatcher.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "SELECT 2"},
                noop_progress,
            )
        )
        await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(t1, t2)
        assert order == ["start", "end", "start", "end"]

    async def test_should_allow_concurrent_requests_on_different_connections(
        self, tmp_path: pathlib.Path, two_drivers: tuple[AsyncMock, AsyncMock]
    ) -> None:
        driver_a, driver_b = two_drivers
        started: list[str] = []
        gate = asyncio.Event()
        driver_a.execute.side_effect = self._slow_execute_labeled(started, gate, "a")
        driver_b.execute.side_effect = self._slow_execute_labeled(started, gate, "b")
        dispatcher = Dispatcher(
            driver_settings=DriverSettings(), cache_dir=tmp_path, max_concurrency=1
        )
        conn_a = await connect(dispatcher)
        conn_b = await connect(dispatcher)
        t1 = asyncio.create_task(
            dispatcher.dispatch(
                Method.EXECUTE, {"connection_id": conn_a, "query": "q"}, noop_progress
            )
        )
        t2 = asyncio.create_task(
            dispatcher.dispatch(
                Method.EXECUTE, {"connection_id": conn_b, "query": "q"}, noop_progress
            )
        )
        await asyncio.sleep(0)
        assert set(started) == {"a", "b"}
        gate.set()
        await asyncio.gather(t1, t2)

    @staticmethod
    def _slow_execute(order: list[str], gate: asyncio.Event):
        async def _fn(*_: object) -> ReadResult:
            order.append("start")
            await gate.wait()
            order.append("end")
            return ReadResult(columns=[], rows=[], rows_total=0)

        return _fn

    @staticmethod
    def _slow_execute_labeled(started: list[str], gate: asyncio.Event, label: str):
        async def _fn(*_: object) -> ReadResult:
            started.append(label)
            await gate.wait()
            return ReadResult(columns=[], rows=[], rows_total=0)

        return _fn


class TestIdleTimeout:
    async def test_connection_closed_after_idle_timeout(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.05}, noop_progress
        )
        await asyncio.sleep(0.15)
        mock_driver.disconnect.assert_awaited_once()

    async def test_idle_timeout_sends_event(
        self, tmp_path: pathlib.Path, mock_driver: AsyncMock
    ) -> None:
        events: list[Event] = []

        async def send_event(event: Event) -> None:
            events.append(event)

        disp = Dispatcher(
            driver_settings=DriverSettings(), cache_dir=tmp_path, send_event=send_event
        )
        r = await disp.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.05}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        await asyncio.sleep(0.15)
        assert events == [
            Event(
                event="idle_timeout",
                params={"connection_id": r.connection_id, "idle_timeout": 0.05},
            )
        ]

    async def test_timer_resets_on_request(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        r = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.1}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        await asyncio.sleep(0.07)
        await dispatcher.dispatch(
            Method.EXECUTE,
            {"connection_id": r.connection_id, "query": "SELECT 1"},
            noop_progress,
        )
        await asyncio.sleep(0.07)
        mock_driver.disconnect.assert_not_awaited()
        await asyncio.sleep(0.1)
        mock_driver.disconnect.assert_awaited_once()

    async def test_default_timeout_does_not_fire_immediately(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        await dispatcher.dispatch(Method.CONNECT, {"driver": "mock"}, noop_progress)
        await asyncio.sleep(0.1)
        mock_driver.disconnect.assert_not_awaited()

    async def test_explicit_disconnect_cancels_timer(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        r = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.1}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        await dispatcher.dispatch(
            Method.DISCONNECT, {"connection_id": r.connection_id}, noop_progress
        )
        mock_driver.disconnect.assert_awaited_once()
        await asyncio.sleep(0.15)
        assert mock_driver.disconnect.await_count == 1

    async def test_should_reconnect_before_executing_after_timeout_fired(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        calls: list[str] = []
        mock_driver.reconnect.side_effect = lambda: calls.append("reconnect")

        async def execute(query: str, binds: list[Any]) -> ReadResult:
            calls.append("execute")
            return ReadResult(columns=[], rows=[], rows_total=0)

        mock_driver.execute.side_effect = execute
        r = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.05}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        await asyncio.sleep(0.15)
        await dispatcher.dispatch(
            Method.EXECUTE,
            {"connection_id": r.connection_id, "query": "SELECT 1"},
            noop_progress,
        )
        await dispatcher.dispatch(
            Method.EXECUTE,
            {"connection_id": r.connection_id, "query": "SELECT 1"},
            noop_progress,
        )
        assert calls == ["reconnect", "execute", "execute"]

    async def _idle_close(self, dispatcher: Dispatcher) -> str:
        r = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.05}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        await asyncio.sleep(0.15)
        return r.connection_id

    async def test_lost_uncommitted_changes_should_refuse_the_next_execute_once(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        mock_driver.has_uncommitted_changes.return_value = True
        conn_id = await self._idle_close(dispatcher)
        params = {"connection_id": conn_id, "query": "INSERT INTO t VALUES (2)"}
        with pytest.raises(
            DriverError, match="uncommitted changes, which were rolled back"
        ):
            await dispatcher.dispatch(Method.EXECUTE, params, noop_progress)
        mock_driver.execute.assert_not_awaited()
        mock_driver.reconnect.assert_awaited_once()
        await dispatcher.dispatch(Method.EXECUTE, params, noop_progress)
        mock_driver.execute.assert_awaited_once()

    async def test_lost_uncommitted_changes_should_still_be_reported_after_explore(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        mock_driver.has_uncommitted_changes.return_value = True
        conn_id = await self._idle_close(dispatcher)
        await dispatcher.dispatch(
            Method.EXPLORE_LIST, {"connection_id": conn_id, "path": []}, noop_progress
        )
        with pytest.raises(DriverError, match="rolled back"):
            await dispatcher.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "COMMIT"},
                noop_progress,
            )

    async def test_idle_close_without_uncommitted_changes_should_not_refuse_execute(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        conn_id = await self._idle_close(dispatcher)
        await dispatcher.dispatch(
            Method.EXECUTE,
            {"connection_id": conn_id, "query": "SELECT 1"},
            noop_progress,
        )
        mock_driver.execute.assert_awaited_once()

    async def test_failing_uncommitted_changes_check_should_assume_changes_were_lost(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        mock_driver.has_uncommitted_changes.side_effect = DriverError("link down")
        conn_id = await self._idle_close(dispatcher)
        mock_driver.disconnect.assert_awaited_once()
        with pytest.raises(DriverError, match="rolled back"):
            await dispatcher.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": "SELECT 1"},
                noop_progress,
            )

    async def test_timer_does_not_fire_while_a_concurrent_request_is_running(
        self, tmp_path: pathlib.Path, mock_driver: AsyncMock
    ) -> None:
        gate = asyncio.Event()

        async def execute(query: str, binds: list[Any]) -> ReadResult:
            if query == "slow":
                await gate.wait()
            return ReadResult(columns=[], rows=[], rows_total=0)

        mock_driver.execute.side_effect = execute
        disp = Dispatcher(
            driver_settings=DriverSettings(), cache_dir=tmp_path, max_concurrency=2
        )
        conn_id = await connect(disp, {"driver": "mock", "idle_timeout": 0.05})

        def run(query: str) -> Any:
            return disp.dispatch(
                Method.EXECUTE,
                {"connection_id": conn_id, "query": query},
                noop_progress,
            )

        slow = asyncio.create_task(run("slow"))
        await asyncio.sleep(0.01)
        await run("fast")
        await asyncio.sleep(0.15)
        mock_driver.disconnect.assert_not_awaited()
        gate.set()
        await slow
        await asyncio.sleep(0.15)
        mock_driver.disconnect.assert_awaited_once()

    async def test_timer_restarts_when_a_waiting_request_is_cancelled(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        gate = asyncio.Event()

        async def execute(query: str, binds: list[Any]) -> ReadResult:
            await gate.wait()
            return ReadResult(columns=[], rows=[], rows_total=0)

        mock_driver.execute.side_effect = execute
        conn_id = await connect(dispatcher, {"driver": "mock", "idle_timeout": 0.05})
        params = {"connection_id": conn_id, "query": "SELECT 1"}
        running = asyncio.create_task(
            dispatcher.dispatch(Method.EXECUTE, params, noop_progress)
        )
        waiting = asyncio.create_task(
            dispatcher.dispatch(Method.EXECUTE, params, noop_progress)
        )
        await asyncio.sleep(0.01)
        waiting.cancel()
        gate.set()
        await running
        await asyncio.sleep(0.15)
        mock_driver.disconnect.assert_awaited_once()

    async def test_request_waits_for_an_idle_close_in_progress(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        calls: list[str] = []
        gate = asyncio.Event()

        async def disconnect() -> None:
            calls.append("disconnect started")
            await gate.wait()
            calls.append("disconnect finished")

        async def execute(query: str, binds: list[Any]) -> ReadResult:
            calls.append("execute")
            return ReadResult(columns=[], rows=[], rows_total=0)

        mock_driver.disconnect.side_effect = disconnect
        mock_driver.reconnect.side_effect = lambda: calls.append("reconnect")
        mock_driver.execute.side_effect = execute
        r = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.05}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        await asyncio.sleep(0.1)
        task = asyncio.create_task(
            dispatcher.dispatch(
                Method.EXECUTE,
                {"connection_id": r.connection_id, "query": "SELECT 1"},
                noop_progress,
            )
        )
        await asyncio.sleep(0.05)
        assert calls == ["disconnect started"]
        gate.set()
        await task
        assert calls == [
            "disconnect started",
            "disconnect finished",
            "reconnect",
            "execute",
        ]

    async def test_no_disconnect_when_driver_default_timeout_is_zero(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        mock_driver.DEFAULT_IDLE_TIMEOUT = 0
        mock_driver.TREE_VERSION = 1
        await dispatcher.dispatch(Method.CONNECT, {"driver": "mock"}, noop_progress)
        await asyncio.sleep(0.1)
        mock_driver.disconnect.assert_not_awaited()

    async def test_timer_does_not_fire_while_query_is_running(
        self, dispatcher: Dispatcher, mock_driver: AsyncMock
    ) -> None:
        gate = asyncio.Event()
        mock_driver.execute.side_effect = self._slow_execute(gate)
        r = await dispatcher.dispatch(
            Method.CONNECT, {"driver": "mock", "idle_timeout": 0.05}, noop_progress
        )
        assert isinstance(r, ConnectResult)
        task = asyncio.create_task(
            dispatcher.dispatch(
                Method.EXECUTE,
                {"connection_id": r.connection_id, "query": "SELECT 1"},
                noop_progress,
            )
        )
        await asyncio.sleep(0.15)
        mock_driver.disconnect.assert_not_awaited()
        gate.set()
        await task

    @staticmethod
    def _slow_execute(gate: asyncio.Event):
        async def _fn(*_: object) -> ReadResult:
            await gate.wait()
            return ReadResult(columns=[], rows=[], rows_total=0)

        return _fn
