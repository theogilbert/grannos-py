"""Elasticsearch driver — requires: pip install elasticsearch aiohttp"""

import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import elasticsearch

from ...log import log_query
from ...explore_symbols import make_symbol
from ...protocol import (
    EntityDescription,
    ExecuteMessage,
    ExploreItem,
    ExploreSymbol,
    FieldDescription,
    HistogramBucket,
    HistogramResult,
    MessageLevel,
    NodeType,
    ReadResult,
    WriteResult,
)
from ...tabular import DocRowSource, flatten_docs
from ..base import BaseDriver, ConnectionLostError, DriverError, DriverSettings
from ..comments import blank_comments
from .meta import DEFAULT_TIME_FIELD, ElasticsearchMeta

_DEFAULT_SEARCH_SIZE = 1000
"""Hits a search returns when it is not paged: a Dev Tools ``_search`` with no
``size``, or a Lucene search where no point in time could be opened."""

_PIT_KEEP_ALIVE = "6m"
"""How long a paged Lucene search's point in time outlives its last page:
past the dispatcher's RESULT_IDLE_TIMEOUT, which closes it first."""

_DURATION_UNITS = {
    "ms": 0.001,
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
    "y": 365 * 86400,
}
_DURATION_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)(ms|s|m|h|d|w|y)$")
_EPOCH_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
# An ES|QL identifier that needs no backquoting.
_PLAIN_IDENTIFIER_RE = re.compile(r"^[A-Za-z_@][A-Za-z0-9_@.]*$")
# ES|QL source commands a time filter may be appended to.
_ESQL_SOURCE_RE = re.compile(r"^(from|ts|metrics)\b", re.IGNORECASE)
_ESQL_SORT_RE = re.compile(r"^sort\b", re.IGNORECASE)
_ESQL_LIMIT_RE = re.compile(r"^limit\b", re.IGNORECASE)
_ESQL_STATS_RE = re.compile(r"^stats\b", re.IGNORECASE)
# Explicit row cap on the generated histogram STATS — ES|QL's own default when
# none is given, spelled out so the server does not warn about it. Well above
# the bucket count the dispatcher allows.
_ESQL_HISTOGRAM_LIMIT = 1000


logger = logging.getLogger(__name__)


_ALIASES = "aliases"
"""Top-level group of the explore tree holding every alias."""

_INDICES = "indices"
"""Top-level group of the explore tree holding every index."""


class ElasticsearchDriver(ElasticsearchMeta, BaseDriver):
    """Elasticsearch driver backed by the official elasticsearch-py client.

    Args:
        params: Connect request fields (``host``, ``port``, ``username``, ``password``,
            ``query_mode``).
        client: Open Elasticsearch client. Use :meth:`create` instead of constructing directly.
    """

    # A query names its target without saying whether it is an index or an
    # alias — Elasticsearch forbids one name for both — so a search for an
    # index finds an alias too.
    FIND_PATHS = {
        NodeType.INDEX: [[_INDICES, "*"], [_ALIASES, "*"]],
        NodeType.FIELD: [[_INDICES, "*", "mappings", "*"]],
        NodeType.ALIAS: [[_ALIASES, "*"]],
    }

    SYMBOL_TYPES = [NodeType.INDEX, NodeType.ALIAS]

    # 2: aliases and indices moved under top-level groups.
    TREE_VERSION = 2

    def __init__(
        self,
        params: dict[str, Any],
        client: elasticsearch.AsyncElasticsearch,
        settings: DriverSettings,
    ) -> None:
        super().__init__(params, settings)
        self._client = client
        self._ever_connected = False
        self._session_values: dict[str, Any] = {
            p.key: p.default for p in self.SESSION_PARAMS
        }
        """Runtime SESSION_PARAMS values, seeded from their declared defaults."""

    @classmethod
    async def create(
        cls, params: dict[str, Any], settings: DriverSettings
    ) -> "ElasticsearchDriver":
        driver = cls(params, cls._open(params), settings)
        # The client connects lazily: without a request, a wrong host or a
        # rejected password would only surface on the first query.
        try:
            await driver._verify()
        except BaseException:
            await driver.disconnect()
            raise
        return driver

    @staticmethod
    def _open(params: dict[str, Any]) -> elasticsearch.AsyncElasticsearch:
        host = params.get("host", "localhost")
        port = int(params.get("port", 9200))
        protocol = params.get("protocol", "https")
        kwargs: dict[str, Any] = {"hosts": [f"{protocol}://{host}:{port}"]}
        username = params.get("username")
        password = params.get("password")
        if username and password:
            kwargs["basic_auth"] = (username, password)
        return elasticsearch.AsyncElasticsearch(**kwargs)

    async def reconnect(self) -> None:
        await self._client.close()
        self._client = self._open(self.params)
        self._ever_connected = False

    async def disconnect(self) -> None:
        await self._client.close()

    async def _verify(self) -> None:
        """Send `GET /`, the lightest request the server authenticates.

        A 403 still passes: the credentials were accepted, the user merely
        lacks the `monitor` cluster privilege the root endpoint wants — which
        a user granted only index privileges does not need for querying.
        """
        log_query(logger, "info")
        try:
            await self._client.info()
        except elasticsearch.AuthorizationException:
            pass
        except Exception as exc:
            raise DriverError(str(exc)) from exc
        self._ever_connected = True

    async def execute(self, query: str, binds: list[Any]) -> ReadResult | WriteResult:
        try:
            result = await self._execute(query)
            self._ever_connected = True
            return result
        except Exception as exc:
            if isinstance(exc, elasticsearch.ConnectionError):
                if self._ever_connected:
                    raise ConnectionLostError(str(exc)) from exc
                raise DriverError(str(exc)) from exc
            raise DriverError(str(exc)) from exc

    async def _execute(self, query: str) -> ReadResult:
        mode = self.params.get("query_mode", "lucene")
        if mode == "lucene":
            return await self._execute_lucene(_blank_lucene_comments(query))
        elif mode == "dev_tools":
            return await self._execute_dev_tools(_blank_dev_tools_comments(query))
        elif mode == "esql":
            result = await self._execute_esql(query)
            # Past a STATS the rows are aggregates, not documents: the time
            # field is gone by design, not by misconfiguration.
            if _esql_has_stats(query):
                return result
            return self._warn_missing_time_field(result)
        else:
            raise DriverError(f"Unknown query_mode: {mode!r}")

    def _warn_missing_time_field(self, result: ReadResult) -> ReadResult:
        """Flag a result whose documents lack the session's time field.

        The time range and histogram both go by that field, so a name that
        matches nothing silently disables them — a mistyped `time_field`, or
        an index that dates its documents differently. An empty result says
        nothing about the field either way and is left alone.
        """
        if result.rows:
            result.messages.extend(self._time_field_warnings(result.columns))
        return result

    def _time_field_warnings(self, columns: list[str]) -> list[ExecuteMessage]:
        """The warning for documents with these columns lacking the time field."""
        field = self._time_field()
        if field in columns:
            return []
        return [
            ExecuteMessage(
                level=MessageLevel.WARNING,
                text=(
                    f'The session time field "{field}" is not in this result. '
                    "The time range and histogram apply to it — check "
                    "time_field in the session settings."
                ),
            )
        ]

    async def _execute_lucene(self, query: str) -> ReadResult:
        """Search a Lucene query's hits, a page at a time.

        The pages are read from a point in time with ``search_after``, so they
        are consistent with one another and go past the 10,000 hits ``from``
        can reach. Where no point in time can be opened (a privilege the user
        lacks), the first ``_DEFAULT_SEARCH_SIZE`` hits are returned instead.
        """
        kwargs, applied = self._lucene_search(query)
        sort = self._sort_clause()
        if sort:
            applied.append(f"sort={json.dumps(sort)}")
        log_query(logger, f"{query} [{' '.join(applied)}]" if applied else query)
        index = kwargs.pop("index")
        try:
            pit = await self._client.open_point_in_time(
                index=index, keep_alive=_PIT_KEEP_ALIVE
            )
        except elasticsearch.ApiError as exc:
            logger.info(f"No point in time on {index!r} ({exc}); not paging")
            # Without it Elasticsearch stops counting at 10,000 hits.
            one_shot: dict[str, Any] = {
                **kwargs,
                "index": index,
                "size": _DEFAULT_SEARCH_SIZE,
            }
            one_shot["track_total_hits"] = True
            if sort:
                one_shot["sort"] = sort
            resp = await self._client.search(**one_shot)
            return self._warn_missing_time_field(self._hits_to_result(resp))
        source = _HitsSource(self, kwargs, sort or [], pit["id"])
        return ReadResult(columns=[], rows=[], rows_total=None, source=source)

    def _lucene_search(self, query: str) -> tuple[dict[str, Any], list[str]]:
        """The `search` arguments selecting the documents a Lucene query names.

        Returns the index and query part of the call — no size or sort — and
        the list of session settings folded in, for the query log.
        """
        if " | " not in query:
            raise DriverError(
                "Query must be in the format: <index> | <query>\n"
                "Example: orders | status:open AND total:>50"
            )
        index, _, lucene = query.partition(" | ")
        kwargs: dict[str, Any] = {"index": index.strip()}
        applied = []
        # The session time range cannot ride along with `q` (a URI parameter),
        # so a bounded search restates the Lucene string as a `query_string`
        # inside a bool whose filter carries the range.
        time_filter = self._time_filter()
        if time_filter is None:
            kwargs["q"] = lucene.strip()
        else:
            kwargs["query"] = {
                "bool": {
                    "must": [{"query_string": {"query": lucene.strip()}}],
                    "filter": [time_filter],
                }
            }
            applied.append(f"range={json.dumps(time_filter['range'])}")
        return kwargs, applied

    async def _execute_dev_tools(self, query: str) -> ReadResult:
        _VALID_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"}
        lines = query.strip().splitlines()
        tokens = lines[0].strip().split(None, 1)
        if len(tokens) != 2 or tokens[0].upper() not in _VALID_METHODS:
            raise DriverError(
                "Dev Tools query must be in Kibana Dev Tools format:\n"
                "  METHOD /path\n"
                "  {optional body}\n"
                "Example:\n"
                "  GET /orders/_search\n"
                '  {"query": {"match_all": {}}}'
            )
        method, path = tokens[0].upper(), tokens[1].strip()
        body_str = "\n".join(lines[1:]).strip()
        body, headers = self._parse_body(body_str)
        if isinstance(body, dict) and "_search" in path:
            body.setdefault("size", _DEFAULT_SEARCH_SIZE)
            body.setdefault("track_total_hits", True)
        log_query(logger, query)
        raw = await self._client.perform_request(
            method, path, body=body, headers=headers
        )
        resp = raw.body if hasattr(raw, "body") else raw
        if isinstance(resp, dict) and "error" in resp:
            error = resp["error"]
            status = resp.get("status", "error")
            if isinstance(error, dict):
                raise DriverError(
                    f"Elasticsearch error ({status}): [{error.get('type', 'error')}] {error.get('reason', error)}"
                )
            raise DriverError(f"Elasticsearch error ({status}): {error}")
        if isinstance(resp, dict) and "hits" in resp:
            return self._hits_to_result(resp)
        if isinstance(resp, dict):
            return flatten_docs(list(resp.keys()), [[resp[k] for k in resp]])  # ty: ignore[invalid-argument-type]
        return ReadResult(columns=["response"], rows=[[str(resp)]], rows_total=1)

    async def _execute_esql(self, query: str) -> ReadResult:
        effective = self._apply_esql_settings(query)
        log_query(logger, effective)
        try:
            resp = await self._client.esql.query(query=effective, format="json")
        except elasticsearch.ApiError as exc:
            raise _esql_error(exc) from exc
        columns = [col["name"] for col in resp["columns"]]
        rows = resp["values"]
        return ReadResult(columns=columns, rows=rows, rows_total=len(rows))

    async def histogram(self, query: str, buckets: int) -> HistogramResult:
        mode = self.params.get("query_mode", "lucene")
        if mode == "dev_tools":
            raise DriverError(
                "Histograms are not available in Dev Tools mode — a Dev Tools "
                "request is sent exactly as written. Use the Lucene or ES|QL "
                "query mode, or add a date_histogram aggregation to the request."
            )
        if mode not in ("lucene", "esql"):
            raise DriverError(f"Unknown query_mode: {mode!r}")
        try:
            if mode == "lucene":
                return await self._histogram_lucene(
                    _blank_lucene_comments(query), buckets
                )
            return await self._histogram_esql(query, buckets)
        except elasticsearch.ConnectionError as exc:
            if self._ever_connected:
                raise ConnectionLostError(str(exc)) from exc
            raise DriverError(str(exc)) from exc
        except elasticsearch.ApiError as exc:
            raise (
                _esql_error(exc) if mode == "esql" else DriverError(str(exc))
            ) from exc

    async def _histogram_lucene(self, query: str, buckets: int) -> HistogramResult:
        """Bucket a Lucene query's matches with a fixed-interval `date_histogram`.

        The interval is the span divided into `buckets` (see `_bucket_step`),
        so the chart always fills the columns asked for — at the price of a
        round interval. The span is the session time range; a bound it leaves
        open is first read off the matches with `min`/`max` aggregations.
        `extended_bounds` then pins the histogram to that span, empty buckets
        included, so a range wider than its data still charts edge to edge.
        """
        field = self._time_field()
        kwargs, applied = self._lucene_search(query)
        kwargs["size"] = 0
        kwargs["track_total_hits"] = False
        lo, hi = self._time_bounds_ms()
        if lo is None or hi is None:
            extent_kwargs: dict[str, Any] = dict(
                kwargs,
                aggs={"lo": {"min": {"field": field}}, "hi": {"max": {"field": field}}},
            )
            log_query(logger, f"{query} [{' '.join([*applied, f'extent={field}'])}]")
            resp = await self._client.search(**extent_kwargs)
            self._ever_connected = True
            aggs = resp.get("aggregations", {})
            lo = lo if lo is not None else _agg_ms(aggs.get("lo"))
            hi = hi if hi is not None else _agg_ms(aggs.get("hi"))
            if lo is None or hi is None:
                return HistogramResult(field=field, interval="", buckets=[])
        if hi < lo:
            return HistogramResult(field=field, interval="", buckets=[])
        step = _bucket_step(lo, hi, buckets)
        kwargs["aggs"] = {
            "histogram": {
                "date_histogram": {
                    "field": field,
                    "fixed_interval": f"{step}ms",
                    "min_doc_count": 0,
                    "format": "strict_date_optional_time",
                    "extended_bounds": {
                        "min": _es_datetime_ms(lo),
                        "max": _es_datetime_ms(hi),
                    },
                }
            }
        }
        applied.append(f"histogram={field}/{step}ms")
        log_query(logger, f"{query} [{' '.join(applied)}]")
        resp = await self._client.search(**kwargs)
        self._ever_connected = True
        agg = resp.get("aggregations", {}).get("histogram", {})
        return HistogramResult(
            field=field,
            interval=_duration(step),
            buckets=[
                HistogramBucket(time=int(b["key"]), count=int(b["doc_count"]))
                for b in agg.get("buckets", [])
            ],
        )

    async def _histogram_esql(self, query: str, buckets: int) -> HistogramResult:
        """Bucket an ES|QL query's rows with `STATS COUNT(*) BY BUCKET(...)`.

        The query is kept up to its first `STATS` — the last point where the
        rows are still documents and the time field is still in scope — with
        the session time range spliced in as for `execute`. The bucket width
        is the span divided into `buckets` (see `_bucket_step`); a bound the
        session leaves open is first read off the data with `MIN`/`MAX`.
        ES|QL emits no bucket for an empty interval; those are filled in
        afterwards, out to the span's edges.
        """
        esql = query.strip()
        commands = _split_commands(esql)
        if not _ESQL_SOURCE_RE.match(esql[slice(*commands[0])]):
            raise DriverError("A histogram needs a query that reads an index (FROM …)")
        if clause := self._esql_time_clause():
            at = commands[0][1]
            esql = f"{esql[:at]} | WHERE {clause}{esql[at:]}"
            commands = _split_commands(esql)
        # Cut at the end of the last command kept, ahead of any comment
        # trailing it, so the aggregation appended below is not commented out.
        kept = commands
        for i, (start, end) in enumerate(commands):
            if _ESQL_STATS_RE.match(esql[start:end]):
                kept = commands[:i]
                break
        esql = esql[: kept[-1][1]]
        field = self._time_field()
        ident = _esql_identifier(field)
        lo, hi = self._time_bounds_ms()
        if lo is None or hi is None:
            extent = await self._esql(
                f"{esql} | STATS lo = MIN({ident}), hi = MAX({ident}) | LIMIT 1"
            )
            row = extent["values"][0] if extent["values"] else [None, None]
            lo = lo if lo is not None else _epoch_ms_or_none(row[0])
            hi = hi if hi is not None else _epoch_ms_or_none(row[1])
            if lo is None or hi is None:
                return HistogramResult(field=field, interval="", buckets=[])
        if hi < lo:
            return HistogramResult(field=field, interval="", buckets=[])
        step = _bucket_step(lo, hi, buckets)
        resp = await self._esql(
            f"{esql} | STATS count = COUNT(*) BY time = BUCKET({ident}, {step} milliseconds)"
            f" | SORT time | LIMIT {_ESQL_HISTOGRAM_LIMIT}"
        )
        raw = [
            HistogramBucket(time=_epoch_ms(time), count=int(count))
            for count, time in resp["values"]
            if time is not None
        ]
        return _fill_span(field, raw, step, lo, hi)

    async def _esql(self, esql: str) -> dict[str, Any]:
        """Run one ES|QL statement, logged, returning the raw JSON response."""
        log_query(logger, esql)
        resp = await self._client.esql.query(query=esql, format="json")
        self._ever_connected = True
        return resp  # ty: ignore[invalid-return-type]

    def _apply_esql_settings(self, query: str) -> str:
        """Fold the session time range and sort field into an ES|QL query.

        The time filter goes straight after the source command, where the
        timestamp field is still in scope (a `STATS` further down the pipe may
        drop it); the sort goes at the end, but ahead of a trailing `LIMIT` so
        the limit takes the first rows of the sorted result rather than sorting
        an arbitrary slice. Both are skipped when the query already says
        otherwise: an explicit `SORT` wins over the session setting, and a query
        drawing on no index at all (`ROW`, `SHOW`) is left alone entirely —
        neither the time field nor the sort field exists in its output.
        """
        esql = query.strip()
        commands = _split_commands(esql)
        if not _ESQL_SOURCE_RE.match(esql[slice(*commands[0])]):
            return esql
        if clause := self._esql_time_clause():
            at = commands[0][1]
            esql = f"{esql[:at]} | WHERE {clause}{esql[at:]}"
            commands = _split_commands(esql)
        sort_field = self._session_values.get("sort_field")
        if sort_field and not any(
            _ESQL_SORT_RE.match(esql[slice(*span)]) for span in commands
        ):
            order = str(self._session_values.get("sort_order") or "desc").upper()
            at = commands[-1][1]
            if len(commands) > 1 and _ESQL_LIMIT_RE.match(esql[slice(*commands[-1])]):
                at = commands[-2][1]
            sort = f" | SORT {_esql_identifier(str(sort_field))} {order}"
            esql = f"{esql[:at]}{sort}{esql[at:]}"
        return esql

    def _time_field(self) -> str:
        return str(self._session_values.get("time_field") or DEFAULT_TIME_FIELD)

    def _time_bounds(self) -> dict[str, str]:
        """Resolved `gte`/`lte` bounds for the session time range, if any."""
        bounds = {}
        for key, op in (("time_from", "gte"), ("time_to", "lte")):
            if value := self._session_values.get(key):
                bounds[op] = _es_datetime(_resolve_time(str(value)))
        return bounds

    def _time_bounds_ms(self) -> tuple[int | None, int | None]:
        """The session time range as Unix milliseconds, `None` for an open end."""
        return tuple(  # ty: ignore[invalid-return-type]
            _ms(_resolve_time(str(value)))
            if (value := self._session_values.get(key))
            else None
            for key in ("time_from", "time_to")
        )

    def _time_filter(self) -> dict[str, Any] | None:
        """The session time range as a `range` query clause, or None if unset."""
        bounds = self._time_bounds()
        return {"range": {self._time_field(): bounds}} if bounds else None

    def _esql_time_clause(self) -> str | None:
        """The session time range as an ES|QL boolean expression, or None."""
        field = _esql_identifier(self._time_field())
        bounds = self._time_bounds()
        parts = [
            f'{field} {op} TO_DATETIME("{value}")'
            for op, value in (
                (">=", bounds.get("gte")),
                ("<=", bounds.get("lte")),
            )
            if value
        ]
        return " AND ".join(parts) or None

    def _sort_clause(self) -> list[dict[str, Any]] | None:
        """The session sort field as a search `sort` clause, or None if unset."""
        field = self._session_values.get("sort_field")
        if not field:
            return None
        order = str(self._session_values.get("sort_order") or "desc")
        return [{str(field): {"order": order}}]

    async def set_session(self, values: dict[str, Any]) -> None:
        known = {p.key for p in self.SESSION_PARAMS}
        if unknown := sorted(set(values) - known):
            raise DriverError(f"Unknown session setting: {', '.join(unknown)}")
        defaults = {p.key: p.default for p in self.SESSION_PARAMS}
        updated = dict(self._session_values)
        for key, value in values.items():
            text = "" if value is None else str(value).strip()
            if not text:
                updated[key] = defaults[key]
                continue
            if key in ("time_from", "time_to"):
                _resolve_time(text)  # reject a bad bound here, not at query time
            elif key == "sort_order":
                text = text.lower()
                if text not in ("asc", "desc"):
                    raise DriverError(
                        f"Unknown sort_order: {value!r} (expected 'asc' or 'desc')"
                    )
            updated[key] = text
        # The two bounds are checked together after both have been resolved,
        # so an inverted range is refused here (where the form shows it
        # inline) rather than yielding an empty result at query time.
        time_from, time_to = updated.get("time_from"), updated.get("time_to")
        if time_from and time_to:
            if _resolve_time(str(time_to)) < _resolve_time(str(time_from)):
                raise DriverError(
                    f"time_to {time_to!r} is before time_from {time_from!r}"
                )
        self._session_values = updated

    def get_session(self) -> dict[str, Any]:
        return dict(self._session_values)

    @staticmethod
    def _parse_body(
        body_str: str,
    ) -> tuple[dict[str, Any] | bytes | None, dict[str, str] | None]:
        """Parse a Dev Tools request body into (body, headers).

        Uses raw_decode to consume one JSON object at a time so multi-line
        objects within a multi-doc payload (e.g. _msearch) are handled correctly.
        One document → JSON body; multiple documents → NDJSON bytes.
        """
        if not body_str:
            return None, None
        decoder = json.JSONDecoder()
        docs: list[Any] = []
        s = body_str.strip()
        while s:
            try:
                obj, idx = decoder.raw_decode(s)
            except json.JSONDecodeError as exc:
                raise DriverError(f"Invalid request body: {exc}") from exc
            docs.append(obj)
            s = s[idx:].strip()
        if len(docs) == 1:
            return docs[0], {
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        ndjson = "\n".join(json.dumps(doc) for doc in docs) + "\n"
        return ndjson.encode(), {
            "Content-Type": "application/x-ndjson",
            "Accept": "application/json",
        }

    def _hits_to_result(self, resp: Any) -> ReadResult:
        hits = resp["hits"]["hits"]
        # `total` is absent when the caller turned `track_total_hits` off.
        total = resp["hits"].get("total", len(hits))
        rows_total = total["value"] if isinstance(total, dict) else int(total)
        if not hits:
            return ReadResult(columns=[], rows=[], rows_total=rows_total)
        docs = [{"_id": hit["_id"], **hit.get("_source", {})} for hit in hits]
        columns = list(dict.fromkeys(k for doc in docs for k in doc))
        rows = [[doc.get(col) for col in columns] for doc in docs]
        return flatten_docs(columns, rows, rows_total=rows_total)

    @contextmanager
    def _explore_errors(self, path: list[str]) -> Iterator[None]:
        """Turn the client's errors while browsing `path` into ones the
        dispatcher reports — uncaught, they surface as an "internal error".

        A 404 on an index or alias means it was deleted since the tree listed
        it (or it never matched anything), so it is named as such.
        """
        try:
            yield
        except elasticsearch.NotFoundError as exc:
            match path:
                case [group, name, *_] if group in (_INDICES, _ALIASES):
                    kind = "Index" if group == _INDICES else "Alias"
                    raise DriverError(
                        f"{kind} {name!r} no longer exists — "
                        "refresh the explorer to drop it."
                    ) from exc
            raise DriverError(str(exc)) from exc
        except elasticsearch.ConnectionError as exc:
            if self._ever_connected:
                raise ConnectionLostError(str(exc)) from exc
            raise DriverError(str(exc)) from exc
        except elasticsearch.ApiError as exc:
            raise DriverError(str(exc)) from exc

    async def explore_list(self, path: list[str]) -> list[ExploreItem]:
        with self._explore_errors(path):
            return await self._explore_list(path)

    async def _explore_list(self, path: list[str]) -> list[ExploreItem]:
        match path:
            case []:
                return [
                    ExploreItem(name=_ALIASES, type="group", expandable=True),
                    ExploreItem(name=_INDICES, type="group", expandable=True),
                ]
            case [group] if group == _INDICES:
                log_query(logger, "cat.indices")
                resp = await self._client.cat.indices(
                    format="json", h="index", s="index"
                )
                return [
                    ExploreItem(name=entry["index"], type="index", expandable=True)  # ty: ignore[invalid-argument-type]
                    for entry in resp
                    if not entry["index"].startswith(".")  # ty: ignore[invalid-argument-type]
                ]
            case [group] if group == _ALIASES:
                log_query(logger, "cat.aliases")
                resp = await self._client.cat.aliases(format="json", h="alias")
                names = {entry["alias"] for entry in resp}  # ty: ignore[invalid-argument-type]
                return [
                    ExploreItem(name=alias, type="alias", expandable=True)
                    for alias in sorted(names)
                    if not alias.startswith(".")
                ]
            case [group, alias] if group == _ALIASES:
                log_query(logger, f"indices.get_alias name={alias}")
                resp = await self._client.indices.get_alias(name=alias)
                return [
                    ExploreItem(name=index, type="index", expandable=False)
                    for index in sorted(resp)
                ]
            case [group, _index] if group == _INDICES:
                return [
                    ExploreItem(name="mappings", type="group", expandable=True),
                    ExploreItem(name="aliases", type="group", expandable=True),
                ]
            case [group, index, "mappings"] if group == _INDICES:
                return [
                    ExploreItem(name=field, type=kind, expandable=False)
                    for field, kind in (await self._fields(index)).items()
                ]
            case [group, index, "aliases"] if group == _INDICES:
                log_query(logger, f"indices.get_alias {index}")
                resp = await self._client.indices.get_alias(index=index)
                aliases = resp.get(index, {}).get("aliases", {})
                return [
                    ExploreItem(name=alias, type="alias", expandable=False)
                    for alias in aliases
                ]
            case _:
                return []

    async def explore_symbols(self) -> list[ExploreSymbol]:
        """List every index and alias the tree shows, then every index's
        fields, reading all the mappings in one call rather than one per index."""
        with self._explore_errors([]):
            indices = [i.name for i in await self._explore_list([_INDICES])]
            aliases = [a.name for a in await self._explore_list([_ALIASES])]
            fields: list[list[str]] = []
            if indices:
                log_query(logger, "indices.get_mapping *")
                resp = await self._client.indices.get_mapping(index="*")
                for index in indices:
                    found: dict[str, str] = {}
                    mappings = resp.get(index, {}).get("mappings", {})
                    _flatten_fields(mappings.get("properties", {}), "", found)
                    fields += [[_INDICES, index, "mappings", f] for f in found]
        return (
            [
                make_symbol(self.FIND_PATHS, NodeType.INDEX, [_INDICES, i])
                for i in indices
            ]
            + [
                make_symbol(self.FIND_PATHS, NodeType.ALIAS, [_ALIASES, a])
                for a in aliases
            ]
            + [make_symbol(self.FIND_PATHS, NodeType.FIELD, path) for path in fields]
        )

    async def explore_describe(
        self, path: list[str]
    ) -> EntityDescription | FieldDescription | None:
        with self._explore_errors(path):
            return await self._explore_describe(path)

    async def _explore_describe(
        self, path: list[str]
    ) -> EntityDescription | FieldDescription | None:
        match path:
            case [group, name] if group in (_INDICES, _ALIASES):
                # An alias's mapping is the merged mapping of its indices.
                return EntityDescription(
                    name=name,
                    kind="document",
                    properties=[
                        FieldDescription(name=field, types=[kind])
                        for field, kind in (await self._fields(name)).items()
                    ],
                )
            case [group, index, "mappings", field] if group == _INDICES:
                # The mapped type alone: sampling values would read user data.
                kind = (await self._fields(index)).get(field)
                if kind is None:
                    raise DriverError(
                        f"Field {field!r} is not in the mapping of {index!r}."
                    )
                return FieldDescription(name=field, types=[kind])
            case _:
                return None

    async def _fields(self, index: str) -> dict[str, str]:
        """The queryable fields of `index`, as dotted paths to their types.

        `index` may be a pattern or alias — a Lucene query names its indices
        that way — in which case the mappings of everything it matches are
        merged, in index order, the last word on a path's type winning.
        Every mapping is flattened as a query addresses it: `user.name` for a
        nested property, `message.keyword` for a multi-field.
        """
        log_query(logger, f"indices.get_mapping {index}")
        resp = await self._client.indices.get_mapping(index=index)
        fields: dict[str, str] = {}
        for name in sorted(resp):
            _flatten_fields(resp[name]["mappings"].get("properties", {}), "", fields)
        return fields


def _flatten_fields(props: dict[str, Any], prefix: str, into: dict[str, str]) -> None:
    """Flatten a mapping's `properties` into `into`, as dotted paths to types.

    A property with sub-`properties` and no type of its own is an `object`
    holder and listed as such; a multi-field's `fields` are listed under the
    parent's path like sub-properties are.
    """
    for name, info in props.items():
        path = f"{prefix}{name}"
        into[path] = info.get("type", "object")
        if children := info.get("properties"):
            _flatten_fields(children, f"{path}.", into)
        if multi := info.get("fields"):
            _flatten_fields(multi, f"{path}.", into)


def _resolve_time(value: str) -> datetime:
    """Resolve a session time bound to an absolute UTC datetime.

    Accepts `now`, an offset from now (`-1h`, `now-30m`, `+15s`), an ISO-8601
    timestamp, or a Unix timestamp in seconds. Resolving here rather than
    handing Elasticsearch its own date math keeps one syntax across the Lucene
    and ES|QL modes — ES|QL has no `now-1h` literal.

    Raises:
        DriverError: If the value is in none of those forms.
    """
    text = value.strip()
    now = datetime.now(UTC)
    if text.lower().startswith("now"):
        text = text[3:].strip()
        if not text:
            return now
    if match := _DURATION_RE.match(text):
        amount, unit = match.groups()
        return now + timedelta(seconds=float(amount) * _DURATION_UNITS[unit])
    if _EPOCH_RE.match(text):
        return datetime.fromtimestamp(float(text), tz=UTC)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise DriverError(
            f"Invalid time value {value!r} — expected 'now', an offset such as "
            "'-1h', an ISO-8601 timestamp, or a Unix timestamp"
        ) from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _es_datetime(when: datetime) -> str:
    """Format a datetime as the UTC millisecond form both ES and ES|QL read."""
    utc = when.astimezone(UTC)
    return f"{utc.strftime('%Y-%m-%dT%H:%M:%S')}.{utc.microsecond // 1000:03d}Z"


def _esql_identifier(name: str) -> str:
    """Quote a field name for ES|QL, leaving plain identifiers untouched."""
    if _PLAIN_IDENTIFIER_RE.match(name):
        return name
    return "`" + name.replace("`", "``") + "`"


def _blank_lucene_comments(query: str) -> str:
    """Blank out the `--` comments of a Lucene query.

    Lucene has no comment syntax: `--` is the query file's own (a `-` cannot
    start the term it prohibits, so `--` never starts a valid token), and must
    not reach Elasticsearch.
    """
    return blank_comments(query, line=("--",), quotes='"/', after="!():^<>=[]{}~|")


def _blank_dev_tools_comments(query: str) -> str:
    """Blank out Kibana Console's `#` and `//` line and `/* */` block comments.

    They are Console's, not Elasticsearch's: the request line is parsed here,
    and the body by a JSON parser that has no comments.
    """
    return blank_comments(query, line=("#", "//"), block=True, after=",{}[]")


def _split_commands(query: str) -> list[tuple[int, int]]:
    """Spans of the top-level `|`-separated commands of an ES|QL query.

    Each span excludes surrounding whitespace and comments, so a command's end
    offset is exactly where a ` | NEW COMMAND` can be spliced in — ahead of a
    `//` comment that would otherwise swallow it. Pipes inside string literals
    (including triple-quoted blocks), backquoted identifiers and comments do
    not split. The comments stay in the query: ES|QL reads them itself.
    """
    query = blank_comments(query, line=("//",), block=True, quotes='"`')
    spans: list[tuple[int, int]] = []
    start = 0
    i = 0
    while i < len(query):
        char = query[i]
        if char == '"':
            if query.startswith('"""', i):
                end = query.find('"""', i + 3)
                i = len(query) if end == -1 else end + 3
                continue
            i += 1
            while i < len(query):
                if query[i] == "\\":
                    i += 2
                    continue
                if query[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if char == "`":
            i += 1
            while i < len(query) and query[i] != "`":
                i += 1
            i += 1
            continue
        if char == "|":
            spans.append((start, i))
            start = i + 1
        i += 1
    spans.append((start, len(query)))
    return [
        (s + len(text) - len(text.lstrip()), e - (len(text) - len(text.rstrip())))
        for s, e in spans
        for text in [query[s:e]]
    ]


def _ms(when: datetime) -> int:
    """Unix milliseconds of a datetime."""
    return int(when.timestamp() * 1000)


def _es_datetime_ms(ms: int) -> str:
    """Format Unix milliseconds as the UTC datetime string ES reads."""
    return _es_datetime(datetime.fromtimestamp(ms / 1000, UTC))


def _esql_has_stats(query: str) -> bool:
    """Whether an ES|QL query aggregates — has a top-level `STATS` command."""
    return any(
        _ESQL_STATS_RE.match(query[start:end]) for start, end in _split_commands(query)
    )


def _epoch_ms(value: Any) -> int:
    """Unix milliseconds for a datetime ES|QL returned (ISO string or number)."""
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return int(datetime.fromisoformat(text).timestamp() * 1000)


def _epoch_ms_or_none(value: Any) -> int | None:
    """`_epoch_ms`, passing through the `None` an empty `MIN`/`MAX` yields."""
    return None if value is None else _epoch_ms(value)


def _agg_ms(agg: dict[str, Any] | None) -> int | None:
    """Unix milliseconds from a `min`/`max` aggregation on a date field, or
    `None` when it saw no documents."""
    value = (agg or {}).get("value")
    return None if value is None else int(value)


def _bucket_step(lo: int, hi: int, buckets: int) -> int:
    """The bucket width, in milliseconds, dividing `lo`..`hi` into `buckets`.

    Buckets are aligned to multiples of the width since the epoch — that is
    how both `date_histogram` and `BUCKET` cut them — so a span rarely starts
    on a boundary and can touch one bucket more than its length divides into.
    Dividing by one less absorbs that: the span is never more than `buckets`
    wide, and for any span much longer than `buckets` milliseconds it is at
    least `buckets - 1`.
    """
    return (hi - lo) // max(buckets - 1, 1) + 1


def _fill_span(
    field: str, buckets: list[HistogramBucket], step: int, lo: int, hi: int
) -> HistogramResult:
    """Lay `buckets` out over every `step`-wide bucket from `lo` to `hi`.

    ES|QL emits no bucket for an interval with no rows, so the result is
    rebuilt from the span: one bucket per multiple of `step` the span touches,
    each carrying the count ES|QL reported for it, or zero.
    """
    first = lo - lo % step
    last = hi - hi % step
    counts = {b.time: b.count for b in buckets}
    filled = [
        HistogramBucket(time=t, count=counts.get(t, 0))
        for t in range(first, last + 1, step)
    ]
    return HistogramResult(field=field, interval=_duration(step), buckets=filled)


def _duration(ms: int) -> str:
    """Name a bucket width the way ES spells intervals — `5m`, `1h`, `1d` — or,
    for one that is no round unit, its two largest parts: `9m36s`. A
    millisecond remainder is dropped once the width is a minute or more."""
    parts = []
    for unit, size in (
        ("d", 86_400_000),
        ("h", 3_600_000),
        ("m", 60_000),
        ("s", 1000),
        ("ms", 1),
    ):
        n, ms = divmod(ms, size)
        if n:
            parts.append(f"{n}{unit}")
    if len(parts) > 1 and parts[0][-1] != "s" and parts[-1].endswith("ms"):
        parts.pop()  # a millisecond remainder on a minute-or-longer width is noise
    return "".join(parts[:2]) or "0ms"


def _esql_error(exc: elasticsearch.ApiError) -> DriverError:
    """Turn an ES|QL API error into a DriverError, naming the likely cause.

    A server without the ES|QL endpoint matches `POST /_query` against its
    `/{index}` handlers instead, so the rejection is about the HTTP method
    rather than the query — unreadable unless it is spelled out.
    """
    message = str(exc)
    if "Incorrect HTTP method for uri" in message and "/_query" in message:
        return DriverError(
            "This server does not support ES|QL — it has no /_query endpoint. "
            "ES|QL requires Elasticsearch 8.11 or later; use the Lucene or Dev "
            "Tools query mode instead."
        )
    return DriverError(message)


class _HitsSource(DocRowSource):
    """A Lucene search read a page at a time from a point in time.

    Args:
        driver: The driver that opened the point in time.
        search: The search's query arguments (``q`` or ``query``), no index.
        sort: The session's sort clause; ``_shard_doc`` is appended as the
            tiebreaker ``search_after`` needs.
        pit_id: The point in time's id.
    """

    def __init__(
        self,
        driver: ElasticsearchDriver,
        search: dict[str, Any],
        sort: list[dict[str, Any]],
        pit_id: str,
    ) -> None:
        super().__init__(self._pull_hits, self._close_pit)
        self._driver = driver
        self._search = search
        self._sort = [*sort, {"_shard_doc": "asc"}]
        self._pit_id = pit_id
        self._after: list[Any] | None = None
        self._first = True

    async def _pull_hits(self, n: int) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            **self._search,
            "size": n,
            "sort": self._sort,
            "pit": {"id": self._pit_id, "keep_alive": _PIT_KEEP_ALIVE},
        }
        if self._first:
            # Without it Elasticsearch stops counting at 10,000 hits.
            kwargs["track_total_hits"] = True
        else:
            kwargs["track_total_hits"] = False
        if self._after is not None:
            kwargs["search_after"] = self._after
        try:
            resp = await self._driver._client.search(**kwargs)
        except elasticsearch.ConnectionError as exc:
            raise ConnectionLostError(str(exc)) from exc
        except Exception as exc:
            raise DriverError(str(exc)) from exc
        # A point in time's id may change from one search to the next.
        self._pit_id = resp.get("pit_id", self._pit_id)
        hits = resp["hits"]["hits"]
        if self._first:
            self._first = False
            total = resp["hits"].get("total", len(hits))
            self.rows_total = total["value"] if isinstance(total, dict) else int(total)
        if hits:
            self._after = hits[-1]["sort"]
        return [{"_id": hit["_id"], **hit.get("_source", {})} for hit in hits]

    async def _close_pit(self) -> None:
        try:
            await self._driver._client.close_point_in_time(id=self._pit_id)
        except Exception as exc:
            logger.info(f"Closing point in time failed: {exc}")

    async def messages(self) -> list[ExecuteMessage]:
        # Read after the first page: no columns means no documents, which say
        # nothing about the time field either way.
        if not self.columns:
            return []
        return self._driver._time_field_warnings(self.columns)
