import asyncio
import base64
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, time
from decimal import Decimal
from typing import Any, ClassVar, Self, TypeVar

from ..protocol import (
    DescribeResult,
    DownloadResult,
    DriverParam,
    ExecuteMessage,
    ExploreItem,
    ExploreSymbol,
    HistogramResult,
    Language,
    LobPlaceholder,
    NodeType,
    ReadResult,
    SearchScope,
    TableReference,
    WriteResult,
)

T = TypeVar("T")

INTERRUPT_BACKSTOP = 0.1
"""Seconds after a cancel's interrupt before it is sent once more."""

_call = threading.local()
"""Per worker thread: the cancel flag of the run_blocking call it is running."""


class CallCancelled(BaseException):
    """Raised on a worker thread by :func:`check_cancelled`.

    A BaseException, like ``asyncio.CancelledError``, so the ``except
    Exception`` around a best-effort query (a column sample, say) does not
    swallow it and carry on to the next statement.
    """


def check_cancelled() -> None:
    """Refuse to start a statement once the call running it has been cancelled.

    Drivers call this from their statement chokepoint, just before sending a
    statement. Outside a :func:`run_blocking` call it does nothing.

    Raises:
        CallCancelled: If the awaiting task has been cancelled.
    """
    cancelled: threading.Event | None = getattr(_call, "cancelled", None)
    if cancelled is not None and cancelled.is_set():
        raise CallCancelled


async def run_blocking(
    fn: Callable[[], T], interrupt: Callable[[], None] | None = None
) -> T:
    """Run blocking `fn` in the default executor, honouring task cancellation.

    Cancelling the awaiting task cannot stop the worker thread, so a plain
    ``run_in_executor`` would leave the query running on the connection while
    the dispatcher hands that same connection to the next request. Instead, a
    cancel stops `fn` on two fronts: it raises a flag that makes
    :func:`check_cancelled` refuse the statements `fn` has yet to start, and
    calls `interrupt` to abort the one it is running. It then waits for `fn`
    to return before re-raising, so the connection is idle again once the
    cancel completes.

    An interrupt only aborts a statement already executing, so one leaves a
    gap: a statement that passed :func:`check_cancelled` just before the flag
    went up, but had not reached the database when the interrupt landed. A
    second interrupt, :data:`INTERRUPT_BACKSTOP` later, closes it.

    Args:
        fn: The blocking call, run on a worker thread.
        interrupt: Thread-safe call that aborts the statement `fn` is running.
            None for a client with no way to do so: the statement running
            when the cancel lands then runs to completion, but none after it.
    """
    cancelled = threading.Event()

    def call() -> T:
        _call.cancelled = cancelled
        try:
            check_cancelled()  # cancelled while still queued for a thread
            return fn()
        finally:
            _call.cancelled = None

    fut = asyncio.get_running_loop().run_in_executor(None, call)
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        cancelled.set()
        _interrupt(fut, interrupt)
        await _wait_quietly(fut, INTERRUPT_BACKSTOP)
        _interrupt(fut, interrupt)
        await _wait_quietly(fut, None)
        raise


async def open_blocking(fn: Callable[[], T], close: Callable[[T], None]) -> T:
    """Run blocking connect `fn` in the default executor, honouring cancellation.

    A connect cannot be interrupted, and waiting it out as :func:`run_blocking`
    does would hold a cancelled connect to an unreachable host for its whole
    timeout. So a cancel returns at once instead, and the connection `fn`
    goes on to open — one nothing else will ever hold — is passed to `close`
    when it arrives.

    Args:
        fn: The blocking connect, run on a worker thread.
        close: Closes what `fn` returned. Run on a worker thread; its errors
            are ignored.
    """
    fut = asyncio.get_running_loop().run_in_executor(None, fn)
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        fut.add_done_callback(lambda f: _close_orphan(f, close))
        raise


def _close_orphan(fut: asyncio.Future, close: Callable[[Any], None]) -> None:
    if fut.cancelled() or fut.exception() is not None:
        return
    conn = fut.result()

    def close_quietly() -> None:
        try:
            close(conn)
        except Exception:
            pass

    try:
        asyncio.get_running_loop().run_in_executor(None, close_quietly)
    except RuntimeError:  # the executor is already shut down
        close_quietly()


def _interrupt(fut: asyncio.Future, interrupt: Callable[[], None] | None) -> None:
    if interrupt is None or fut.done():
        return
    try:
        interrupt()
    except Exception:
        pass  # e.g. connection already closed: just wait it out


async def _wait_quietly(fut: asyncio.Future, timeout: float | None) -> None:
    """Wait for `fut`, ignoring further cancels: the call is cancelling already."""
    deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
    while not fut.done():
        remaining = (
            None if deadline is None else deadline - asyncio.get_running_loop().time()
        )
        if remaining is not None and remaining <= 0:
            return
        try:
            await asyncio.wait([fut], timeout=remaining)
        except asyncio.CancelledError:
            pass


def find_reference(refs: list[TableReference], column: str) -> TableReference | None:
    """Find one of a table's own outgoing FK references by local column, for a
    describe path ending in ``["relationships", column]``. Since
    :class:`TableReference` is self-contained (carries both the local and
    referenced side), the match can be returned directly — no reconstruction
    needed.

    Returns:
        None if *column* does not name one of the table's own foreign keys.
    """
    return next((r for r in refs if r.column == column), None)


def group_references_by_column(
    refs: list[TableReference],
) -> dict[str, list[TableReference]]:
    """Group a table's own outgoing FK references by local column, for populating
    ``FieldDescription.outgoing_references``."""
    by_column: dict[str, list[TableReference]] = {}
    for ref in refs:
        by_column.setdefault(ref.column, []).append(ref)
    return by_column


def group_references_by_ref_column(
    refs: list[TableReference],
) -> dict[str, list[TableReference]]:
    """Group FK references that point *at* a table by the local column they
    target (``ref_column``, not ``column`` — the owning side lives on another
    table), for populating ``FieldDescription.incoming_references``."""
    by_ref_column: dict[str, list[TableReference]] = {}
    for ref in refs:
        by_ref_column.setdefault(ref.ref_column, []).append(ref)
    return by_ref_column


class RowSource(ABC):
    """An open query result, read a page at a time.

    A driver returns one as :attr:`ReadResult.source` rather than reading every
    row up front; the dispatcher then reads the first page and keeps the source
    open for ``execute.fetch`` until it is exhausted or closed. Subclasses
    implement :meth:`_pull`; :meth:`fetch` adds a one-row lookahead on top, so
    the last page reports ``has_more`` false without a further, empty fetch.

    Args:
        columns: The result's column names. A document result whose later rows
            bring new fields appends them here as it reads; it never reorders
            or drops a name.
        exclusive: True when the source holds the connection so that no other
            statement can run on it until the source is closed (a psycopg
            stream, a DuckDB pending result, a SQL Server cursor without MARS).
            The dispatcher closes an exclusive source before any other request
            on its connection.
        rows_total: Total rows the query matches, when the driver knows it
            without reading them all (an Elasticsearch hit count).
    """

    def __init__(
        self,
        columns: list[str],
        *,
        exclusive: bool = False,
        rows_total: int | None = None,
    ) -> None:
        self.columns = columns
        self.exclusive = exclusive
        self.rows_total = rows_total
        self._ahead: list[list[Any]] = []
        """Rows read past the last page returned."""
        self._done = False
        """Whether _pull has reported the end of the result."""
        self._closed = False

    @abstractmethod
    async def _pull(self, n: int) -> list[list[Any]]:
        """Read up to `n` more rows; an empty list means the result is exhausted.

        Fewer than `n` rows does not by itself mean the end (a filtered S3
        listing can come back short), so :meth:`fetch` asks again until a pull
        comes back empty.
        """

    async def _release(self) -> None:
        """Free what the open result holds (cursor, session, point in time)."""

    async def messages(self) -> list[ExecuteMessage]:
        """Out-of-band messages the statement produced, read after the first page."""
        return []

    async def fetch(self, n: int) -> tuple[list[list[Any]], bool]:
        """Read the next `n` rows.

        Returns:
            The rows, each padded to the current :attr:`columns`, and whether
            more remain.
        """
        rows = self._ahead
        while len(rows) <= n and not self._done:
            more = await self._pull(n + 1 - len(rows))
            if not more:
                self._done = True
            rows = rows + more
        page, self._ahead = rows[:n], rows[n:]
        width = len(self.columns)
        page = [r + [None] * (width - len(r)) if len(r) < width else r for r in page]
        return page, bool(self._ahead)

    async def close(self) -> None:
        """Release the result; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        await self._release()


class ListRowSource(RowSource):
    """A result already read whole, handed out a page at a time — so a client
    pages every result the same way, whichever driver produced it."""

    def __init__(
        self, columns: list[str], rows: list[list[Any]], rows_total: int | None = None
    ) -> None:
        super().__init__(
            columns, rows_total=rows_total if rows_total is not None else len(rows)
        )
        self._rows = rows
        self._pos = 0

    async def _pull(self, n: int) -> list[list[Any]]:
        chunk = self._rows[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk


class CallRowSource(RowSource):
    """A :class:`RowSource` over a driver's own pull and release callables,
    for drivers whose open result needs no state beyond what those close over.

    Args:
        columns: See :class:`RowSource`.
        pull: Reads up to n more rows, empty at the end (see
            :meth:`RowSource._pull`).
        release: Frees the open result; None if there is nothing to free.
        exclusive: See :class:`RowSource`.
        rows_total: See :class:`RowSource`.
    """

    def __init__(
        self,
        columns: list[str],
        pull: Callable[[int], Awaitable[list[list[Any]]]],
        release: Callable[[], Awaitable[None]] | None = None,
        *,
        exclusive: bool = False,
        rows_total: int | None = None,
    ) -> None:
        super().__init__(columns, exclusive=exclusive, rows_total=rows_total)
        self._pull_fn = pull
        self._release_fn = release

    async def _pull(self, n: int) -> list[list[Any]]:
        return await self._pull_fn(n)

    async def _release(self) -> None:
        if self._release_fn is not None:
            await self._release_fn()


async def read_all(result: ReadResult | WriteResult) -> ReadResult | WriteResult:
    """Read a result's :class:`RowSource` to the end into its ``rows``, and close it.

    For callers that want a whole result at once rather than a page at a time.
    A result with no source, or a WriteResult, is returned as it is.
    """
    if not isinstance(result, ReadResult) or result.source is None:
        return result
    source = result.source
    rows: list[list[Any]] = []
    try:
        more = True
        while more:
            chunk, more = await source.fetch(READ_ALL_CHUNK)
            rows.extend(chunk)
        messages = result.messages + await source.messages()
    finally:
        await source.close()
    # Rows read early were padded to the columns known then.
    width = len(source.columns)
    rows = [r + [None] * (width - len(r)) if len(r) < width else r for r in rows]
    total = source.rows_total if source.rows_total is not None else len(rows)
    return ReadResult(
        columns=list(source.columns), rows=rows, rows_total=total, messages=messages
    )


READ_ALL_CHUNK = 1000
"""Rows :func:`read_all` reads per fetch."""


@dataclass(frozen=True)
class DriverSettings:
    """Server-level configuration injected into every driver on connect."""

    column_sample_size: int = 3
    """Number of distinct non-null values sampled per column in describe results."""

    column_sample_timeout: float = 5.0
    """Seconds to wait for each column sample query before returning no sample."""


class DriverError(Exception):
    """Raised by drivers for errors that should be surfaced verbatim to the client."""


class ConnectionLostError(Exception):
    """Raised when the database connection is lost and a reconnect should be attempted."""


class FindNotSupported(Exception):
    """Raised by :meth:`BaseDriver.explore_find` to hand a search back to the
    generic tree walker.

    Raised by the base implementation for every search, and by an overriding
    driver for the node types its own catalog lookup does not cover — so an
    override can special-case one kind of node without reimplementing the rest.
    Deliberately not ``NotImplementedError``, which a driver's underlying
    library may raise for unrelated reasons; swallowing that would silently
    convert a bug into a slow tree walk."""


class DriverMeta:
    """What a driver advertises to clients, declared apart from its implementation.

    Each driver's subclass lives in its package's ``meta`` module and imports none
    of the driver's client packages, so ``capabilities`` and ``driver.help`` can
    be answered without loading them — those imports cost the bulk of server
    startup. The driver class inherits its own subclass ahead of
    :class:`BaseDriver`.
    """

    REQUIRES: ClassVar[tuple[str, ...]] = ()
    """Top-level packages the driver imports, checked with
    :func:`importlib.util.find_spec` to tell whether it is installed."""

    LABEL: str = ""
    """Human-readable display name declared by each driver subclass."""

    PARAMS: list[DriverParam] = []
    """Connection parameters declared by each driver subclass."""

    SESSION_PARAMS: list[DriverParam] = []
    """Runtime-only settings declared by a driver subclass, changeable on a live
    connection via :meth:`set_session`/:meth:`get_session` — never sent as part
    of ``connect`` params and never persisted alongside a saved connection.
    Empty for drivers with no such settings."""

    LANGUAGES: ClassVar[list[Language]] = []
    """Query languages this driver supports (see :class:`~grannos.protocol.Language`).

    Drivers with no language affinity leave this empty.
    """

    HELP: str = ""
    """Markdown help text declared by each driver subclass."""

    SUPPORTS_WRITES: ClassVar[bool] = True
    """Whether this driver's query language can express write operations.

    True for nearly every driver; a genuinely read-only driver (e.g. Prometheus,
    whose PromQL has no write syntax at all) overrides this to False so clients
    can skip write-related connection settings (e.g. "always allow writes")
    that would otherwise never apply.
    """

    SUPPORTS_HISTOGRAM: ClassVar[bool] = False
    """Whether this driver implements :meth:`histogram`. Advertised to clients
    as ``supports_histogram`` so they only offer the view where it works."""


class BaseDriver(DriverMeta, ABC):
    """Base class for all database drivers.

    Args:
        params: Raw connect request fields (e.g. ``{"driver": "sqlite", "database": "..."}``).
    """

    FIND_PATHS: ClassVar[dict[NodeType, list[list[str]]]] = {}
    """Where each kind of node lives in this driver's object tree, as path
    templates keyed by node type — the declaration backing ``explore.find``.

    A ``"*"`` segment stands for one level of children, any other segment for a
    literal group name; a template's last segment is the node itself. A type may
    list several templates (a Neo4j property lives under both entities and
    relationships), and several types may share one (a SQL table and view sit at
    the same level — nothing at that level says which is which, and a client
    reading a ``FROM`` clause cannot tell either).

    Empty for a driver whose tree has no fixed shape (e.g. S3's arbitrarily
    nested prefixes), which makes it unsearchable. See
    :mod:`grannos.explore_find`.
    """

    SYMBOL_TYPES: ClassVar[list[NodeType]] = []
    """The kinds of node ``explore.symbols`` lists when this driver does not
    override :meth:`explore_symbols`: each listed through its ``FIND_PATHS``
    templates, in this order, so put entities before their fields. Leave out a
    kind whose listing costs a query per parent (a column found table by
    table) unless the parents are few. A table type yields views too, sharing
    their templates."""

    TREE_VERSION: ClassVar[int] = 1
    """Version of the shape of this driver's explore tree. Bump it when paths
    change meaning, so explore caches persisted under the old shape are left
    behind rather than served: it is part of the cache file's name."""

    DEFAULT_IDLE_TIMEOUT: ClassVar[float] = 600
    """The default idle timeout for this driver.

    Connections idle for longer than the specified time will be automatically closed.
    The value can be set to 0 to disable closing the connection when idle too long.
    """

    _LOB_CACHE_MAX: ClassVar[int] = 200
    """Bound on the number of LobPlaceholder values kept in memory for later
    explore.download(ref=...) retrieval; oldest entries are evicted first."""

    def __init__(self, params: dict[str, Any], settings: DriverSettings) -> None:
        self.params = params
        self._settings = settings
        self._lob_cache: dict[str, bytes | str] = {}
        """ref -> raw value, populated by _register_lob."""
        self._lob_cache_order: list[str] = []
        """Insertion order of _lob_cache keys, for FIFO eviction."""

    @classmethod
    @abstractmethod
    async def create(cls, params: dict[str, Any], settings: DriverSettings) -> Self:
        """Open a new connection and return a ready-to-use driver instance.

        Args:
            params: Raw connect request fields.

        Returns:
            A fully connected driver instance.
        """
        ...

    @abstractmethod
    async def reconnect(self) -> None:
        """Re-establish the database connection on the current instance."""
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Close the database connection."""
        ...

    async def has_uncommitted_changes(self) -> bool:
        """Whether closing the connection now would roll back changes the
        user made and has not committed.

        Asked by the idle timer before it closes the connection, so that the
        next statement is refused instead of running in a new session that has
        silently lost them. Called with no request running. The default suits a
        driver whose every statement commits on its own.
        """
        return False

    @abstractmethod
    async def execute(self, query: str, binds: list[Any]) -> ReadResult | WriteResult:
        """Run a database query and return the result.

        Args:
            query: Query to execute.
            binds: Positional bind parameters.

        Returns:
            ReadResult for queries that return rows, WriteResult for write
            operations. A driver that can read its rows lazily returns them
            as the ReadResult's ``source`` (see :class:`RowSource`) with
            ``rows`` empty, and the dispatcher reads them a page at a time.

        Raises:
            ConnectionLostError: If the connection was lost during execution.
        """
        ...

    @abstractmethod
    async def explore_list(self, path: list[str]) -> list[ExploreItem]:
        """List child nodes at the given path in the object tree.

        Args:
            path: Ordered path segments from the root (e.g. ``["dbo", "users"]``).

        Returns:
            Child nodes, or an empty list if the path is unrecognised.
        """
        ...

    async def explore_find(
        self, node_type: str, name: str, scopes: list[SearchScope]
    ) -> list[list[str]]:
        """Resolve a symbol to the paths of the nodes matching it.

        Not implemented here: the base behaviour is to defer to the generic
        walker over :data:`FIND_PATHS`, which runs one level up (in
        ``CachingDriver``) so its ``explore_list`` calls are served from the
        connection's explore cache. A driver whose catalog can answer a search
        in a single query overrides this and raises :class:`FindNotSupported`
        for whatever node types that query does not cover.

        Args:
            node_type: Kind of node to find (e.g. ``"column"``).
            name: Symbol name as written by the client; match it
                case-insensitively.
            scopes: Ancestor restrictions — see
                :class:`~grannos.protocol.SearchScope`.

        Returns:
            Describe-paths of the matching nodes: empty if the symbol resolves
            to nothing, more than one entry if it is ambiguous.

        Raises:
            FindNotSupported: To hand the search to the generic walker.
        """
        raise FindNotSupported

    async def explore_symbols(self) -> list[ExploreSymbol] | None:
        """List every searchable node of this connection, for ``explore.symbols``.

        Not implemented here: None hands the listing to the generic walker over
        :data:`SYMBOL_TYPES` (see :mod:`grannos.explore_symbols`). A driver whose
        catalog can list its entities and their fields in a query or two
        overrides this, building each symbol with
        :func:`~grannos.explore_symbols.make_symbol`.

        Returns:
            The symbols, entities before fields — or None for the walker.
        """
        return None

    async def explore_preview(self, path: list[str]) -> ReadResult | None:
        """Return a sample of rows for the node at the given path.

        Args:
            path: Ordered path segments identifying a table or collection node.

        Returns:
            Up to 10 rows as a ReadResult, or None if the node type does not
            support row preview.
        """
        return None

    @abstractmethod
    async def explore_describe(self, path: list[str]) -> DescribeResult:
        """Return metadata for the node at the given path.

        Contract: when a path yields an ``EntityDescription``, describing the
        child path ``[*path, "columns", field_name]`` must yield the exact
        same ``FieldDescription`` object found in ``EntityDescription.properties``
        — the explore cache pre-populates per-field (and per-relationship)
        entries from the entity result relying on this being exact, not just
        equivalent.

        Args:
            path: Ordered path segments identifying a node.

        Returns:
            Entity/field/index/relationship metadata, or None if the path does
            not resolve to a describable node.
        """
        ...

    def _register_lob(self, value: bytes | str, text: str) -> LobPlaceholder:
        """Build a LobPlaceholder for `value`, caching it under a fresh ref so
        explore_download_ref can retrieve the full value later.

        Only safe for values already fully materialized in memory (e.g. a
        `bytes` column value already fetched from the driver) — never for a
        lazy handle whose later use could fail or crash (e.g. Oracle's LOB
        locator, which crashes the process if read after its cursor closes).
        Drivers with such a handle should keep constructing a plain
        `LobPlaceholder(text=...)` with no ref instead of calling this.

        Args:
            value: The raw cell value (already fetched, not a lazy handle).
            text: Server-formatted placeholder text to display.

        Returns:
            A LobPlaceholder carrying a ref to `value`.
        """
        ref = uuid.uuid4().hex
        self._lob_cache[ref] = value
        self._lob_cache_order.append(ref)
        if len(self._lob_cache_order) > self._LOB_CACHE_MAX:
            oldest = self._lob_cache_order.pop(0)
            self._lob_cache.pop(oldest, None)
        return LobPlaceholder(text=text, ref=ref)

    async def explore_download(
        self, path: list[str], dest_path: str | None
    ) -> DownloadResult:
        """Fetch the full content of the node at the given path (e.g. an S3 object).

        Args:
            path: Ordered path segments identifying a downloadable node.
            dest_path: When given, write content directly to this local path
                instead of returning it inline (the backend is always a local
                subprocess, so this needs no network hop) — the result then
                carries `written_to` instead of `content_base64`.

        Returns:
            The node's full content.

        Raises:
            DriverError: If this driver has no downloadable content, or path
                does not resolve to a downloadable node.
        """
        raise DriverError(f"{type(self).__name__} does not support explore.download")

    async def explore_download_ref(
        self, ref: str, dest_path: str | None
    ) -> DownloadResult:
        """Fetch the full content of a previously-registered LobPlaceholder value.

        Concrete (not per-driver): every driver that registers LOB values via
        `_register_lob` gets this for free.

        Args:
            ref: A `LobPlaceholder.ref` value from an earlier result row.
            dest_path: When given, write content directly to this local path
                instead of returning it inline.

        Returns:
            The cell's full content.

        Raises:
            DriverError: If `ref` is unknown or has been evicted from the
                cache (e.g. the query was re-run, or the cache filled up) —
                the client should re-run the query to get a fresh ref.
        """
        value = self._lob_cache.get(ref)
        if value is None:
            raise DriverError(
                "This value is no longer available for download — re-run the query to fetch it again"
            )
        if isinstance(value, str):
            data = value.encode("utf-8")
            content_type = "text/plain"
            filename = "lob.txt"
        else:
            data = bytes(value)
            content_type = "application/octet-stream"
            filename = "lob.bin"
        return await asyncio.get_running_loop().run_in_executor(
            None, _write_or_encode, data, filename, content_type, dest_path
        )

    async def histogram(self, query: str, buckets: int) -> HistogramResult:
        """Count the documents `query` matches per time bucket.

        The same query string ``execute`` takes, answered with a count per
        bucket of its time field instead of its rows — the shape behind a
        "documents over time" chart. Only drivers with ``SUPPORTS_HISTOGRAM``
        implement it.

        Args:
            query: The query, exactly as it would be passed to :meth:`execute`.
            buckets: How many buckets to divide the time span into. A driver
                returns at most this many, and as near it as its bucket
                alignment allows — a client can size the count to the
                columns it has and expect them filled.

        Raises:
            DriverError: If this driver has no notion of a time histogram.
        """
        raise DriverError(f"{type(self).__name__} does not support histograms")

    async def set_session(self, values: dict[str, Any]) -> None:
        """Update one or more runtime session settings declared in SESSION_PARAMS.

        Args:
            values: New values for a subset of this driver's SESSION_PARAMS keys.

        Raises:
            DriverError: If this driver declares no SESSION_PARAMS.
        """
        raise DriverError(f"{type(self).__name__} has no session-level settings")

    def get_session(self) -> dict[str, Any]:
        """Return the current values of this driver's SESSION_PARAMS settings.

        Returns:
            A dict keyed by SESSION_PARAMS keys; empty for drivers with none.
        """
        return {}


def _write_or_encode(
    data: bytes, filename: str, content_type: str, dest_path: str | None
) -> DownloadResult:
    """Blocking helper for explore_download/explore_download_ref: write `data`
    to `dest_path` if given, else base64-encode it inline. Run via
    run_in_executor since both branches do blocking work.
    """
    if dest_path is not None:
        with open(dest_path, "wb") as f:
            f.write(data)
        return DownloadResult(
            filename=filename,
            content_type=content_type,
            size=len(data),
            written_to=dest_path,
        )
    return DownloadResult(
        filename=filename,
        content_type=content_type,
        size=len(data),
        content_base64=base64.b64encode(data).decode(),
    )


SAMPLE_SCAN_ROWS = 50
"""Table rows a driver scans in one query to derive per-column samples."""

_SAMPLEABLE_TYPES = (str, int, float, date, time, Decimal)
"""Sample value types the wire protocol can serialise (``date`` covers ``datetime``).
Others (LOB handles, bytes, intervals) are skipped."""


def build_column_samples(
    columns: list[str], rows: list[tuple], n: int
) -> dict[str, list[Any]]:
    """Map each column name to up to *n* distinct non-null values from *rows*.

    Values whose type is not in :data:`_SAMPLEABLE_TYPES` are skipped. Sparse
    or low-cardinality columns may yield fewer than *n* values.
    """
    samples: dict[str, list[Any]] = {name: [] for name in columns}
    for i, name in enumerate(columns):
        seen = samples[name]
        for row in rows:
            value = row[i]
            if value is None or not isinstance(value, _SAMPLEABLE_TYPES):
                continue
            if value not in seen:
                seen.append(value)
                if len(seen) == n:
                    break
    return samples
