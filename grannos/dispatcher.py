import asyncio
import logging
import pathlib
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from .diagram import DiagramError, build_diagram
from .drivers import get_driver, get_driver_help, list_drivers
from .drivers.base import (
    BaseDriver,
    ConnectionLostError,
    DriverError,
    DriverSettings,
    ListRowSource,
    RowSource,
    read_all,
)
from .explore_cache import CachingDriver, ConnectionCache, cache_file
from .protocol import (
    PROTOCOL_VERSION,
    CapabilitiesResult,
    ConnectResult,
    DescribeResult,
    DownloadResult,
    DriverHelpResult,
    Event,
    EventCallback,
    ExecuteFetchResult,
    ExecuteHistogramResult,
    ExecuteReadResult,
    ExecuteWriteResult,
    ExploreDescribeResult,
    ExploreDiagramResult,
    ExploreFindResult,
    ExploreListResult,
    ExplorePreviewResult,
    ExploreSymbolsResult,
    ExploreSymbolsStatusResult,
    Method,
    MethodResult,
    OkResult,
    ProgressCallback,
    SearchScope,
    WriteResult,
)

logger = logging.getLogger(__name__)

RESULT_IDLE_TIMEOUT = 300.0
"""Seconds an open result may go unread before the server closes it. Shorter
than the server-side expiry of a Mongo cursor (10 minutes), and the keep-alive
of an Elasticsearch point in time is set to outlast it."""


class OpenResult:
    """A paged result kept open on a connection for ``execute.fetch``.

    Args:
        source: The driver's open result.
        page_size: Rows per ``execute.fetch`` when the request names no count.
        read: Rows already sent.
        on_expire: Called once the result has gone unread for
            :data:`RESULT_IDLE_TIMEOUT` seconds.
    """

    def __init__(
        self,
        source: RowSource,
        page_size: int,
        read: int,
        on_expire: Callable[["OpenResult"], Awaitable[None]],
    ) -> None:
        self.id = uuid.uuid4().hex
        self.source = source
        self.page_size = page_size
        self.read = read
        self._timer = IdleTimer(RESULT_IDLE_TIMEOUT, lambda _: on_expire(self))

    def touch(self) -> None:
        """Restart the idle timer after a fetch."""
        self._timer.reset()

    async def close(self) -> None:
        self._timer.cancel()
        try:
            await self.source.close()
        except Exception as exc:
            logger.warning(f"Closing result {self.id} failed: {exc}")


class Connection:
    """Bundles a driver and concurrency semaphore for one open connection."""

    def __init__(
        self,
        id: str,
        driver: CachingDriver,
        max_concurrency: int,
        timeout: float,
        send_event: EventCallback | None = None,
    ) -> None:
        self.id = id
        self.driver = driver
        self._send_event = send_event
        """Pushes the idle_timeout event to the client; None to stay silent."""

        self._idle_timer: IdleTimer | None = None
        """Idle timeout watchdog; None when idle timeout is disabled (timeout=0)."""
        if timeout > 0:
            self._idle_timer = IdleTimer(timeout, self._on_idle_expire)
        self._semaphore = asyncio.Semaphore(max_concurrency)
        """Limits concurrent access to max_concurrency requests."""
        self._active = 0
        """Requests running or waiting for the semaphore: the idle timer is
        only re-armed once the last of them is done."""
        self.result: OpenResult | None = None
        """The paged result open for execute.fetch, at most one per connection:
        a new execute closes it."""
        self._idle_closed = False
        """Set once the idle timer has closed the driver's connection, which
        the next request reopens before it runs."""
        self._lost_changes_after: float | None = None
        """The idle timeout that closed the connection while it held
        uncommitted changes, until the next execute reports them lost."""

    def reset_cache(self, path: list[str]) -> None:
        self.driver.reset_cache(path)

    def open_result(self, source: RowSource, page_size: int, read: int) -> OpenResult:
        """Keep `source` open for execute.fetch, replacing no other result
        (callers close the previous one first)."""
        self.result = OpenResult(source, page_size, read, self._on_result_expire)
        return self.result

    async def close_result(self) -> None:
        """Close the open result, if any."""
        result, self.result = self.result, None
        if result is not None:
            await result.close()

    async def _on_result_expire(self, result: OpenResult) -> None:
        async with self._semaphore:
            if self.result is result:
                logger.info(
                    f"Result {result.id} unread for {RESULT_IDLE_TIMEOUT}s — closing"
                )
                await self.close_result()

    async def close(self) -> None:
        if self._idle_timer:
            self._idle_timer.cancel()
        await self.close_result()
        await self.driver.disconnect()

    async def __aenter__(self) -> "Connection":
        self._active += 1
        if self._idle_timer:
            self._idle_timer.cancel()
        try:
            await self._semaphore.acquire()
        except BaseException:  # cancelled while waiting its turn
            self._request_done()
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        self._semaphore.release()
        self._request_done()

    def _request_done(self) -> None:
        self._active -= 1
        if self._active == 0 and self._idle_timer:
            self._idle_timer.reset()

    async def reopen_if_idle_closed(self) -> None:
        """Reopen the connection if the idle timer closed it.

        Done before the request rather than left to the driver to notice the
        closed handle, which it reports as a lost connection — and a statement
        is never run again after one, since it may already have taken effect.
        """
        if self._idle_closed:
            await self.driver.reconnect()
            self._idle_closed = False

    def check_no_lost_changes(self) -> None:
        """Refuse the statement about to run, once, if the idle timer closed
        the connection while it held uncommitted changes.

        The close rolled them back. Running the next statement in the new
        session regardless could commit it without the rest of its
        transaction, and the user would never learn the rest was gone.

        Raises:
            DriverError: If the changes were lost since the last execute.
        """
        timeout, self._lost_changes_after = self._lost_changes_after, None
        if timeout is not None:
            raise DriverError(
                f"The connection was closed after {timeout:g}s idle while it "
                "held uncommitted changes, which were rolled back. It has been "
                "reopened, but this statement was not run: run it again to go "
                "on in a new transaction."
            )

    async def _on_idle_expire(self, timeout: float) -> None:
        # Held for the whole close, so a request arriving meanwhile waits for
        # it to finish instead of running on a connection being closed.
        async with self._semaphore:
            logger.info(f"Connection {self.id} idle for {timeout}s — closing")
            await self.close_result()
            try:
                lost = await self.driver.has_uncommitted_changes()
            except Exception as exc:
                logger.warning(
                    f"Could not tell if connection {self.id} has "
                    f"uncommitted changes, assuming it has: {exc}"
                )
                lost = True
            await self.driver.disconnect()
            self._idle_closed = True
            if lost:
                self._lost_changes_after = timeout
        if self._send_event:
            await self._send_event(
                Event(
                    event="idle_timeout",
                    params={"connection_id": self.id, "idle_timeout": timeout},
                )
            )


class DispatchError(Exception):
    """Raised for client-visible errors: unknown method/driver, bad connection id, missing param."""


class ConnectionStore:
    """Manages connection lifecycle: open, close, idle timeout, and explore cache per connection.

    Args:
        cache_dir: Directory for persisting explore caches between sessions.
        max_concurrency: Maximum concurrent requests per connection.
        send_event: Pushes unsolicited events (e.g. idle_timeout) to the client.
    """

    def __init__(
        self,
        cache_dir: pathlib.Path,
        max_concurrency: int,
        send_event: EventCallback | None = None,
    ) -> None:
        self._connections: dict[str, Connection] = {}
        self._send_event = send_event
        self._max_concurrency = max_concurrency
        self._cache_dir = cache_dir
        self._next_id = 0

    def open(
        self, driver: BaseDriver, params: dict[str, Any], timeout: float | None
    ) -> Connection:
        """Register a new connection with its cache and idle watchdog. Returns the connection."""
        conn_id = str(self._next_id)
        self._next_id += 1
        cache = ConnectionCache(
            params, cache_file(params, self._cache_dir, driver.TREE_VERSION)
        )
        effective_timeout = (
            timeout if timeout is not None else driver.DEFAULT_IDLE_TIMEOUT
        )
        conn = Connection(
            conn_id,
            CachingDriver(driver, cache),
            self._max_concurrency,
            effective_timeout,
            self._send_event,
        )
        self._connections[conn_id] = conn
        return conn

    async def close(self, conn_id: str) -> None:
        """Disconnect and deregister a connection. No-op if not found."""
        conn = self._connections.pop(conn_id, None)
        if conn:
            await conn.close()

    def get(self, conn_id: str) -> Connection | None:
        return self._connections.get(conn_id)


class Dispatcher:
    """Routes method calls to handlers.

    Args:
        cache_dir: Directory for persisting explore caches.
        max_concurrency: Maximum concurrent requests allowed per connection.
        column_sample_size: Number of distinct non-null values sampled per column in describe results.
        send_event: Pushes unsolicited events (e.g. idle_timeout) to the client.
    """

    def __init__(
        self,
        cache_dir: pathlib.Path,
        driver_settings: DriverSettings,
        max_concurrency: int = 1,
        send_event: EventCallback | None = None,
    ) -> None:
        self._store = ConnectionStore(cache_dir, max_concurrency, send_event)
        self._driver_settings = driver_settings
        self._conn_handlers = self._build_conn_handlers()

    async def dispatch(
        self, method: Method, params: dict[str, Any], send_progress: ProgressCallback
    ) -> MethodResult:
        """Dispatch a method call to its handler, serialized per connection.

        Args:
            method: Method name.
            params: Method parameters; most include a ``connection_id``.
            send_progress: Callback for emitting progress notifications.

        Returns:
            Method-specific result dict.

        Raises:
            DispatchError: If the method is unknown, the ``connection_id`` does not
                refer to an open connection, or a required param is missing.
        """
        match method:
            case Method.CAPABILITIES:
                return await self._handle_capabilities(params, send_progress)
            case Method.DRIVER_HELP:
                return await self._handle_driver_help(params, send_progress)
            case Method.CONNECT:
                return await self._handle_connect(params, send_progress)
            case Method.DISCONNECT:
                return await self._handle_disconnect(params, send_progress)
            case _ if method in self._conn_handlers:
                conn = self._require_conn(params)
                async with conn:
                    if method != Method.EXPLORE_SYMBOLS_STATUS:
                        # A status reads only the cache: it must not wake a
                        # connection the idle timer closed.
                        await conn.reopen_if_idle_closed()
                    if (
                        method not in (Method.EXECUTE_FETCH, Method.EXECUTE_CLOSE)
                        and conn.result is not None
                        and conn.result.source.exclusive
                    ):
                        # The open result holds the connection: nothing else
                        # can run on it until the result is let go.
                        await conn.close_result()
                    return await self._conn_handlers[method](
                        conn, params, send_progress
                    )
            case _:
                raise DispatchError(f"Unknown method: {method!r}")

    def _build_conn_handlers(
        self,
    ) -> dict[Method, Callable[..., Awaitable[MethodResult]]]:
        return {
            Method.EXECUTE: self._handle_execute,
            Method.EXECUTE_HISTOGRAM: self._handle_execute_histogram,
            Method.EXECUTE_FETCH: self._handle_execute_fetch,
            Method.EXECUTE_CLOSE: self._handle_execute_close,
            Method.EXPLORE_LIST: self._handle_explore_list,
            Method.EXPLORE_FIND: self._handle_explore_find,
            Method.EXPLORE_SYMBOLS: self._handle_explore_symbols,
            Method.EXPLORE_SYMBOLS_STATUS: self._handle_explore_symbols_status,
            Method.EXPLORE_DESCRIBE: self._handle_explore_describe,
            Method.EXPLORE_PREVIEW: self._handle_explore_preview,
            Method.EXPLORE_DIAGRAM: self._handle_explore_diagram,
            Method.EXPLORE_DOWNLOAD: self._handle_explore_download,
            Method.SESSION_SET: self._handle_session_set,
            Method.SESSION_GET: self._handle_session_get,
        }

    async def _handle_capabilities(
        self,
        _params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> CapabilitiesResult:
        return CapabilitiesResult(
            server="grannos",
            protocol_version=PROTOCOL_VERSION,
            drivers=list_drivers(),
        )

    async def _handle_driver_help(
        self,
        params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> DriverHelpResult:
        driver_name = self._require_param(params, "driver")
        try:
            return DriverHelpResult(content=get_driver_help(driver_name))
        except ValueError as exc:
            raise DispatchError(str(exc)) from exc

    async def _handle_connect(
        self,
        params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> ConnectResult:
        driver_name = self._require_param(params, "driver")
        try:
            driver_cls = get_driver(driver_name)
        except ValueError as exc:
            raise DispatchError(str(exc)) from exc
        missing = [
            p.label for p in driver_cls.PARAMS if p.required and not params.get(p.key)
        ]
        if missing:
            raise DispatchError(f"Missing required parameter(s): {', '.join(missing)}")
        driver = await driver_cls.create(params, self._driver_settings)

        raw_timeout = params.get("idle_timeout")
        timeout = float(raw_timeout) if raw_timeout is not None else None
        conn = self._store.open(driver, params, timeout)
        return ConnectResult(connection_id=conn.id)

    async def _handle_disconnect(
        self,
        params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> OkResult:
        conn_id = params.get("connection_id") or ""
        await self._store.close(conn_id)
        return OkResult()

    async def _handle_execute(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExecuteReadResult | ExecuteWriteResult:
        query: str = self._require_param(params, "query")
        binds: list[Any] = params.get("params") or []
        page_size = _parse_count(params.get("page_size"), "page_size")
        conn.check_no_lost_changes()
        await conn.close_result()
        t0 = time.perf_counter()

        async def run() -> ExecuteReadResult | ExecuteWriteResult:
            result = await conn.driver.execute(query, binds)
            if page_size is None:
                # A client that does not page gets the whole result.
                result = await read_all(result)
            if isinstance(result, WriteResult):
                return ExecuteWriteResult(
                    rows_affected=result.rows_affected,
                    duration_ms=0.0,
                    messages=result.messages,
                )
            source = result.source
            if source is None and page_size is not None:
                source = ListRowSource(result.columns, result.rows, result.rows_total)
            if source is None:
                return ExecuteReadResult(
                    columns=result.columns,
                    rows=result.rows,
                    rows_total=result.rows_total,
                    duration_ms=0.0,
                    messages=result.messages,
                )
            assert page_size is not None
            try:
                rows, more = await source.fetch(page_size)
                messages = result.messages + await source.messages()
            except BaseException:
                await source.close()
                raise
            result_id = None
            if more:
                result_id = conn.open_result(source, page_size, len(rows)).id
            else:
                await source.close()
            total = source.rows_total
            return ExecuteReadResult(
                columns=list(source.columns),
                rows=rows,
                rows_total=total if total is not None or more else len(rows),
                duration_ms=0.0,
                messages=messages,
                result_id=result_id,
                has_more=more,
            )

        try:
            out = await run()
        except ConnectionLostError as exc:
            # Not run again: the statement may have taken effect before the
            # link went, and a fresh session lacks whatever the lost one had
            # done but not committed — running it there could commit half a
            # transaction.
            await self._reconnect(conn, send_progress)
            raise DriverError(
                f"Lost the connection while running the statement"
                f"{f' ({exc})' if str(exc) else ''}. Reconnected, but did not "
                "run it again: it may or may not have taken effect, and any "
                "uncommitted changes were rolled back."
            ) from exc
        out.duration_ms = round((time.perf_counter() - t0) * 1000, 3)
        return out

    async def _handle_execute_fetch(
        self,
        conn: Connection,
        params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> ExecuteFetchResult:
        result_id: str = self._require_param(params, "result_id")
        result = conn.result
        if result is None or result.id != result_id:
            raise DispatchError(
                "This result is no longer open — run the query again to read more rows"
            )
        count = _parse_count(params.get("count"), "count") or result.page_size
        t0 = time.perf_counter()
        try:
            rows, more = await result.source.fetch(count)
        except ConnectionLostError as exc:
            await conn.close_result()
            raise DriverError(
                f"{exc or 'Connection lost'} — run the query again to read more rows"
            ) from exc
        except BaseException:
            await conn.close_result()
            raise
        result.read += len(rows)
        total = result.source.rows_total
        columns = list(result.source.columns)
        if more:
            result.touch()
        else:
            await conn.close_result()
            total = total if total is not None else result.read
        return ExecuteFetchResult(
            columns=columns,
            rows=rows,
            has_more=more,
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            rows_total=total,
        )

    async def _handle_execute_close(
        self,
        conn: Connection,
        params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> OkResult:
        result_id: str = self._require_param(params, "result_id")
        if conn.result is not None and conn.result.id == result_id:
            await conn.close_result()
        return OkResult()

    async def _handle_execute_histogram(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExecuteHistogramResult:
        query: str = self._require_param(params, "query")
        buckets = _parse_buckets(params.get("buckets"))
        t0 = time.perf_counter()
        result = await self._reconnect_and_retry(
            conn, lambda: conn.driver.histogram(query, buckets), send_progress
        )
        duration_ms = round((time.perf_counter() - t0) * 1000, 3)
        return ExecuteHistogramResult(
            field=result.field,
            interval=result.interval,
            buckets=result.buckets,
            duration_ms=duration_ms,
        )

    async def _handle_explore_list(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExploreListResult:
        path: list[str] = params.get("path") or []
        if params.get("reset_cache"):
            conn.reset_cache(path)
        items = await self._reconnect_and_retry(
            conn, lambda: conn.driver.explore_list(path), send_progress
        )
        return ExploreListResult(items=items)

    async def _handle_explore_find(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExploreFindResult:
        node_type = self._require_param(params, "type")
        name = self._require_param(params, "name")
        scopes = _parse_scopes(params.get("scope") or [])
        paths = await self._reconnect_and_retry(
            conn,
            lambda: conn.driver.explore_find(node_type, name, scopes),
            send_progress,
        )
        return ExploreFindResult(paths=paths)

    async def _handle_explore_symbols(
        self,
        conn: Connection,
        _params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExploreSymbolsResult:
        return await self._reconnect_and_retry(
            conn, conn.driver.symbol_index, send_progress
        )

    async def _handle_explore_symbols_status(
        self,
        conn: Connection,
        _params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> ExploreSymbolsStatusResult:
        return conn.driver.symbol_index_status()

    async def _handle_explore_describe(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExploreDescribeResult:
        path: list[str] = params.get("path") or []
        if params.get("reset_cache"):
            conn.reset_cache(path)
        desc = await self._reconnect_and_retry(
            conn, lambda: conn.driver.explore_describe(path), send_progress
        )
        return ExploreDescribeResult(details=desc)

    async def _handle_explore_preview(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExplorePreviewResult:
        path: list[str] = params.get("path") or []
        t0 = time.perf_counter()
        result = await self._reconnect_and_retry(
            conn, lambda: conn.driver.explore_preview(path), send_progress
        )
        duration_ms = round((time.perf_counter() - t0) * 1000, 3)
        if result is None:
            return ExplorePreviewResult(
                columns=None, rows=None, rows_total=None, duration_ms=duration_ms
            )
        return ExplorePreviewResult(
            columns=result.columns,
            rows=result.rows,
            rows_total=result.rows_total,
            duration_ms=duration_ms,
        )

    async def _handle_explore_diagram(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> ExploreDiagramResult:
        path: list[str] = params.get("path") or []

        async def describe(p: list[str]) -> DescribeResult:
            return await self._reconnect_and_retry(
                conn, lambda: conn.driver.explore_describe(p), send_progress
            )

        try:
            result = await build_diagram(path, describe)
        except DiagramError as exc:
            raise DispatchError(str(exc)) from exc
        return ExploreDiagramResult(diagram=result.diagram, regions=result.regions)

    async def _handle_explore_download(
        self,
        conn: Connection,
        params: dict[str, Any],
        send_progress: ProgressCallback,
    ) -> DownloadResult:
        ref: str | None = params.get("ref")
        dest_path: str | None = params.get("dest_path")
        if ref is not None:
            result = await self._reconnect_and_retry(
                conn,
                lambda: conn.driver.explore_download_ref(ref, dest_path),
                send_progress,
            )
        else:
            path: list[str] = params.get("path") or []
            result = await self._reconnect_and_retry(
                conn,
                lambda: conn.driver.explore_download(path, dest_path),
                send_progress,
            )
        return result

    async def _handle_session_set(
        self,
        conn: Connection,
        params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> OkResult:
        values = {k: v for k, v in params.items() if k != "connection_id"}
        await conn.driver.set_session(values)
        return OkResult()

    async def _handle_session_get(
        self,
        conn: Connection,
        _params: dict[str, Any],
        _send_progress: ProgressCallback,
    ) -> dict[str, Any]:
        return conn.driver.get_session()

    async def _reconnect_and_retry(
        self,
        conn: Connection,
        coro_fn: Callable[[], Awaitable[Any]],
        send_progress: ProgressCallback,
    ) -> Any:
        """Run `coro_fn`, and once more on a new connection if it lost its own.

        Only for requests that read: a statement is never run again (see
        :meth:`_handle_execute`).
        """
        try:
            return await coro_fn()
        except ConnectionLostError:
            await self._reconnect(conn, send_progress)
            await send_progress("executing", "Reconnected — executing request…")
            try:
                return await coro_fn()
            except ConnectionLostError as exc:
                raise DriverError(str(exc) or "connection lost") from exc

    async def _reconnect(
        self, conn: Connection, send_progress: ProgressCallback
    ) -> None:
        await send_progress("reconnecting", "Connection lost — reconnecting…")
        # Whatever result was open went down with the connection.
        await conn.close_result()
        await conn.driver.reconnect()

    def _require_conn(self, params: dict[str, Any]) -> Connection:
        conn_id = params.get("connection_id") or ""
        conn = self._store.get(conn_id)
        if conn is None:
            raise DispatchError(f"Unknown connection_id: {conn_id!r}")
        return conn

    def _require_param(self, params: dict[str, Any], key: str) -> Any:
        if key not in params:
            raise DispatchError(f"Missing required param: {key!r}")
        return params[key]


DEFAULT_HISTOGRAM_BUCKETS = 50
MAX_HISTOGRAM_BUCKETS = 500


def _parse_buckets(raw: Any) -> int:
    """Parse ``execute.histogram``'s optional ``buckets`` param.

    Raises:
        DispatchError: If *raw* is present but not a positive integer.
    """
    if raw is None:
        return DEFAULT_HISTOGRAM_BUCKETS
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise DispatchError(f"buckets must be a positive integer, got {raw!r}")
    return min(raw, MAX_HISTOGRAM_BUCKETS)


def _parse_count(raw: Any, name: str) -> int | None:
    """Parse an optional positive row count (``page_size``, ``count``).

    Raises:
        DispatchError: If *raw* is present but not a positive integer.
    """
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise DispatchError(f"{name} must be a positive integer, got {raw!r}")
    return raw


def _parse_scopes(raw: Any) -> list[SearchScope]:
    """Parse explore.find's ``scope`` param into SearchScope objects.

    Raises:
        DispatchError: If *raw* is not an array of ``{name, type}`` objects.
    """
    if not isinstance(raw, list):
        raise DispatchError("scope must be an array of {name, type} objects")
    scopes = []
    for entry in raw:
        if not isinstance(entry, dict) or "name" not in entry or "type" not in entry:
            raise DispatchError(
                f"Invalid scope entry {entry!r}: expected an object with 'name' and 'type'"
            )
        scopes.append(SearchScope(name=entry["name"], type=entry["type"]))
    return scopes


class IdleTimer:
    """Manages a connection's idle timeout watchdogs.

    Args:
        timeout: Number of seconds after which a connection should be closed.
        on_expire: The operation to execute once the connection has been idle too long.
    """

    def __init__(
        self, timeout: float, on_expire: Callable[[float], Awaitable[None]]
    ) -> None:
        self._on_expire = on_expire
        """Callback invoked when the idle watchdog fires."""
        self._timeout: float = timeout
        """Registered timeout duration in seconds."""
        self._firing = False
        """True while `on_expire` runs, which a cancel must not interrupt."""
        self._task: asyncio.Task = asyncio.create_task(self._watchdog())
        """Active watchdog task."""

    def reset(self) -> None:
        """Restart the idle timer."""
        self.cancel()
        self._task = asyncio.create_task(self._watchdog())

    def cancel(self) -> None:
        """Cancel the idle timer, unless it has already fired: cancelling
        `on_expire` part-way would leave what it was closing half-closed."""
        if not self._firing:
            self._task.cancel()

    async def _watchdog(self) -> None:
        await asyncio.sleep(self._timeout)
        self._firing = True
        try:
            await self._on_expire(self._timeout)
        finally:
            self._firing = False
