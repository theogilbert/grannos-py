"""Unit tests for ElasticsearchDriver — no live server required."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import elasticsearch
import pytest

from grannos.explore_cache import cache_file
from grannos.explore_find import walk_find
from grannos.drivers.base import (
    ConnectionLostError,
    DriverError,
    DriverSettings,
    read_all,
)
from grannos.drivers.elasticsearch.driver import (
    ElasticsearchDriver,
    _bucket_step,
    _duration,
    _es_datetime,
    _fill_span,
    _resolve_time,
    _split_commands,
)
from grannos.protocol import (
    FieldDescription,
    SearchScope,
    EntityDescription,
    HistogramBucket,
    HistogramResult,
    Language,
    MessageLevel,
    ReadResult,
)


async def _hosts(params: dict) -> list[str]:
    with patch("elasticsearch.AsyncElasticsearch") as mock_cls:
        mock_cls.return_value = _ping_client()
        await ElasticsearchDriver.create(params, DriverSettings())
        return mock_cls.call_args.kwargs["hosts"]


def _ping_client(side_effect: BaseException | None = None) -> MagicMock:
    client = MagicMock()
    client.info = AsyncMock(side_effect=side_effect)
    client.close = AsyncMock()
    return client


def _api_error(
    cls: type[elasticsearch.ApiError], status: int
) -> elasticsearch.ApiError:
    return cls(
        "security_exception",
        SimpleNamespace(status=status),  # ty: ignore[invalid-argument-type]
        None,
    )


def _driver_with_response(response: object) -> ElasticsearchDriver:
    client = MagicMock()
    client.perform_request = AsyncMock(return_value=SimpleNamespace(body=response))
    return ElasticsearchDriver({"query_mode": "dev_tools"}, client, DriverSettings())


class TestOpen:
    async def test_default_protocol_is_https(self) -> None:
        assert await _hosts({"host": "myhost", "port": 9200}) == ["https://myhost:9200"]

    async def test_http_protocol(self) -> None:
        assert await _hosts({"host": "myhost", "port": 9200, "protocol": "http"}) == [
            "http://myhost:9200"
        ]

    async def test_https_protocol_explicit(self) -> None:
        assert await _hosts({"host": "myhost", "port": 9200, "protocol": "https"}) == [
            "https://myhost:9200"
        ]


class TestVerifyOnCreate:
    async def test_create_sends_an_authenticated_request(self) -> None:
        client = _ping_client()
        with patch("elasticsearch.AsyncElasticsearch", return_value=client):
            await ElasticsearchDriver.create({"host": "h"}, DriverSettings())
        client.info.assert_awaited_once()

    async def test_create_fails_and_closes_on_rejected_credentials(self) -> None:
        client = _ping_client(_api_error(elasticsearch.AuthenticationException, 401))
        with patch("elasticsearch.AsyncElasticsearch", return_value=client):
            with pytest.raises(DriverError, match="security_exception"):
                await ElasticsearchDriver.create({"host": "h"}, DriverSettings())
        client.close.assert_awaited_once()

    async def test_create_fails_on_unreachable_server(self) -> None:
        client = _ping_client(elasticsearch.ConnectionError("refused"))
        with patch("elasticsearch.AsyncElasticsearch", return_value=client):
            with pytest.raises(DriverError, match="Connection error"):
                await ElasticsearchDriver.create({"host": "h"}, DriverSettings())
        client.close.assert_awaited_once()

    async def test_forbidden_still_proves_authentication(self) -> None:
        client = _ping_client(_api_error(elasticsearch.AuthorizationException, 403))
        with patch("elasticsearch.AsyncElasticsearch", return_value=client):
            await ElasticsearchDriver.create({"host": "h"}, DriverSettings())
        client.close.assert_not_awaited()


class TestParseBody:
    def test_empty_body(self) -> None:
        assert ElasticsearchDriver._parse_body("") == (None, None)

    def test_single_json_object(self) -> None:
        body, headers = ElasticsearchDriver._parse_body('{"query": {"match_all": {}}}')
        assert body == {"query": {"match_all": {}}}
        assert headers is not None
        assert headers["Content-Type"] == "application/json"

    def test_multiline_single_json_object(self) -> None:
        body, headers = ElasticsearchDriver._parse_body(
            '{\n  "query": {\n    "match_all": {}\n  }\n}'
        )
        assert body == {"query": {"match_all": {}}}
        assert headers is not None
        assert headers["Content-Type"] == "application/json"

    def test_multiple_json_objects_returns_ndjson(self) -> None:
        body, headers = ElasticsearchDriver._parse_body(
            '{"index": {"_id": "1"}}\n{"name": "Widget"}'
        )
        assert body == b'{"index": {"_id": "1"}}\n{"name": "Widget"}\n'
        assert headers is not None
        assert headers["Content-Type"] == "application/x-ndjson"

    def test_msearch_with_multiline_query_doc(self) -> None:
        payload = '{}\n{\n  "query": {"match_all": {}},\n  "size": 5\n}'
        body, headers = ElasticsearchDriver._parse_body(payload)
        assert body == b'{}\n{"query": {"match_all": {}}, "size": 5}\n'
        assert headers is not None
        assert headers["Content-Type"] == "application/x-ndjson"

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(DriverError, match="Invalid request body"):
            ElasticsearchDriver._parse_body("not valid json")


class TestExecuteEsql:
    async def test_returns_columns_and_rows(self) -> None:
        client = MagicMock()
        client.esql.query = AsyncMock(
            return_value={
                "columns": [
                    {"name": "status", "type": "keyword"},
                    {"name": "total", "type": "long"},
                ],
                "values": [["open", 50], ["closed", 30]],
            }
        )
        driver = ElasticsearchDriver({"query_mode": "esql"}, client, DriverSettings())
        result = await read_all(
            await driver.execute('FROM orders | WHERE status == "open"', [])
        )
        assert isinstance(result, ReadResult)
        assert result.columns == ["status", "total"]
        assert result.rows == [["open", 50], ["closed", 30]]
        assert result.rows_total == 2
        client.esql.query.assert_awaited_once_with(
            query='FROM orders | WHERE status == "open"', format="json"
        )

    async def test_empty_result(self) -> None:
        client = MagicMock()
        client.esql.query = AsyncMock(
            return_value={
                "columns": [{"name": "status", "type": "keyword"}],
                "values": [],
            }
        )
        driver = ElasticsearchDriver({"query_mode": "esql"}, client, DriverSettings())
        result = await read_all(await driver.execute("FROM orders | LIMIT 0", []))
        assert isinstance(result, ReadResult)
        assert result.columns == ["status"]
        assert result.rows == []
        assert result.rows_total == 0


class TestExecuteDevToolsErrors:
    async def test_raises_on_error_response(self) -> None:
        driver = _driver_with_response(
            {
                "error": {
                    "type": "security_exception",
                    "reason": "missing credentials",
                },
                "status": 401,
            }
        )
        with pytest.raises(DriverError, match="security_exception"):
            await driver.execute("PUT /products\n{}", [])

    async def test_raises_on_string_error(self) -> None:
        driver = _driver_with_response({"error": "index_not_found", "status": 404})
        with pytest.raises(DriverError, match="index_not_found"):
            await driver.execute("GET /missing/_search", [])


class TestExecuteDevToolsComments:
    async def test_comments_are_blanked(self) -> None:
        driver = _driver_with_response({"acknowledged": True})
        await driver.execute(
            "# search open orders\n"
            "GET /orders/_search?q=url:http://x // all\n"
            '{"query": /* any */ {"match_all": {}}, # c\n "size": 1}',
            [],
        )
        args, kwargs = driver._client.perform_request.call_args  # ty: ignore[unresolved-attribute]
        assert args == ("GET", "/orders/_search?q=url:http://x")
        assert kwargs["body"] == {
            "query": {"match_all": {}},
            "size": 1,
            "track_total_hits": True,
        }


class TestExecuteDevToolsTotalHits:
    async def test_explicit_track_total_hits_is_kept(self) -> None:
        driver = _driver_with_response({"hits": {"hits": [{"_id": "1"}]}})
        result = await read_all(
            await driver.execute('GET /orders/_search\n{"track_total_hits": false}', [])
        )
        _, kwargs = driver._client.perform_request.call_args  # ty: ignore[unresolved-attribute]
        assert kwargs["body"]["track_total_hits"] is False
        # No `total` in the response: fall back to the hits returned.
        assert isinstance(result, ReadResult)
        assert result.rows_total == 1


def _lucene_driver() -> tuple[ElasticsearchDriver, MagicMock]:
    """A Lucene driver whose search answers `client.search.return_value` for
    the first page and no hits past it, as a point in time would."""
    client = MagicMock()
    empty = {"hits": {"total": {"value": 0}, "hits": []}}

    async def search(**kwargs: Any) -> dict:
        return empty if "search_after" in kwargs else client.search.return_value

    client.search = AsyncMock(side_effect=search, return_value=empty)
    client.open_point_in_time = AsyncMock(return_value={"id": "pit1"})
    client.close_point_in_time = AsyncMock()
    return ElasticsearchDriver({}, client, DriverSettings()), client


def _first_search(client: MagicMock) -> dict:
    return client.search.await_args_list[0].kwargs


def _esql_driver() -> ElasticsearchDriver:
    return ElasticsearchDriver({"query_mode": "esql"}, MagicMock(), DriverSettings())


class TestResolveTime:
    def test_now(self) -> None:
        before = datetime.now(UTC)
        assert before <= _resolve_time("now") <= datetime.now(UTC)

    def test_negative_offset(self) -> None:
        delta = datetime.now(UTC) - _resolve_time("-1h")
        assert timedelta(minutes=59) < delta < timedelta(minutes=61)

    def test_now_prefixed_offset(self) -> None:
        delta = datetime.now(UTC) - _resolve_time("now-30m")
        assert timedelta(minutes=29) < delta < timedelta(minutes=31)

    def test_positive_offset(self) -> None:
        assert _resolve_time("+15s") > datetime.now(UTC)

    def test_iso_timestamp(self) -> None:
        assert _resolve_time("2024-01-01T00:00:00Z") == datetime(2024, 1, 1, tzinfo=UTC)

    def test_naive_iso_timestamp_is_utc(self) -> None:
        assert _resolve_time("2024-01-01T00:00:00") == datetime(2024, 1, 1, tzinfo=UTC)

    def test_unix_timestamp(self) -> None:
        assert _resolve_time("1704067200") == datetime(2024, 1, 1, tzinfo=UTC)

    def test_invalid_raises(self) -> None:
        with pytest.raises(DriverError, match="Invalid time value"):
            _resolve_time("last tuesday")

    def test_formats_as_utc_milliseconds(self) -> None:
        when = datetime(2024, 1, 2, 3, 4, 5, 678999, tzinfo=UTC)
        assert _es_datetime(when) == "2024-01-02T03:04:05.678Z"


class TestSessionSettings:
    def test_defaults(self) -> None:
        driver, _ = _lucene_driver()
        assert driver.get_session() == {
            "time_field": "@timestamp",
            "time_from": None,
            "time_to": None,
            "sort_field": None,
            "sort_order": "desc",
        }

    async def test_set_updates_only_given_keys(self) -> None:
        driver, _ = _lucene_driver()
        await driver.set_session({"sort_field": "total"})
        assert driver.get_session()["sort_field"] == "total"
        assert driver.get_session()["sort_order"] == "desc"

    async def test_sort_order_is_normalised(self) -> None:
        driver, _ = _lucene_driver()
        await driver.set_session({"sort_order": "ASC"})
        assert driver.get_session()["sort_order"] == "asc"

    async def test_empty_value_restores_default(self) -> None:
        driver, _ = _lucene_driver()
        await driver.set_session({"time_from": "-1h", "time_field": "created_at"})
        await driver.set_session({"time_from": "", "time_field": ""})
        assert driver.get_session()["time_from"] is None
        assert driver.get_session()["time_field"] == "@timestamp"

    async def test_invalid_time_bound_raises(self) -> None:
        driver, _ = _lucene_driver()
        with pytest.raises(DriverError, match="Invalid time value"):
            await driver.set_session({"time_from": "yesterday"})

    async def test_time_to_before_time_from_raises(self) -> None:
        driver, _ = _lucene_driver()
        with pytest.raises(
            DriverError, match="time_to '-2h' is before time_from '-1h'"
        ):
            await driver.set_session({"time_from": "-1h", "time_to": "-2h"})
        with pytest.raises(DriverError, match="is before time_from"):
            await driver.set_session(
                {"time_from": "2024-01-02T00:00:00Z", "time_to": "2024-01-01T00:00:00Z"}
            )
        assert driver.get_session()["time_from"] is None

    async def test_time_to_before_stored_time_from_raises(self) -> None:
        driver, _ = _lucene_driver()
        await driver.set_session({"time_from": "-1h"})
        with pytest.raises(DriverError, match="is before time_from"):
            await driver.set_session({"time_to": "-2h"})
        assert driver.get_session()["time_to"] is None

    async def test_time_range_in_order_is_accepted(self) -> None:
        driver, _ = _lucene_driver()
        await driver.set_session({"time_from": "-2h", "time_to": "now"})
        assert driver.get_session()["time_to"] == "now"
        await driver.set_session({"time_from": "", "time_to": "-3h"})
        assert driver.get_session()["time_to"] == "-3h"

    async def test_invalid_sort_order_raises(self) -> None:
        driver, _ = _lucene_driver()
        with pytest.raises(DriverError, match="Unknown sort_order"):
            await driver.set_session({"sort_order": "sideways"})

    async def test_unknown_setting_raises(self) -> None:
        driver, _ = _lucene_driver()
        with pytest.raises(DriverError, match="Unknown session setting: nope"):
            await driver.set_session({"nope": "1"})


def _mapping_driver(mappings: dict[str, dict]) -> ElasticsearchDriver:
    """A driver whose `get_mapping` answers with `mappings`, keyed by index."""
    client = MagicMock()
    client.indices.get_mapping = AsyncMock(
        return_value={
            name: {"mappings": {"properties": props}}
            for name, props in mappings.items()
        }
    )
    return ElasticsearchDriver({}, client, DriverSettings())


class TestMappings:
    def test_declares_lucene_and_console(self) -> None:
        assert ElasticsearchDriver.LANGUAGES == [Language.LUCENE, Language.ES_CONSOLE]

    def test_query_modes_name_their_language(self) -> None:
        mode = next(p for p in ElasticsearchDriver.PARAMS if p.key == "query_mode")
        languages = {c.value: c.language for c in mode.choices or []}
        assert languages == {
            "lucene": Language.LUCENE,
            "dev_tools": Language.ES_CONSOLE,
            "esql": None,
        }

    async def test_lists_top_level_fields_with_types(self) -> None:
        driver = _mapping_driver(
            {"orders": {"status": {"type": "keyword"}, "total": {"type": "float"}}}
        )
        items = await driver.explore_list(["indices", "orders", "mappings"])
        assert [(i.name, i.type) for i in items] == [
            ("status", "keyword"),
            ("total", "float"),
        ]

    async def test_flattens_nested_properties_and_multi_fields(self) -> None:
        driver = _mapping_driver(
            {
                "logs": {
                    "message": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "user": {
                        "properties": {
                            "name": {"type": "keyword"},
                            "geo": {"properties": {"city": {"type": "keyword"}}},
                        }
                    },
                }
            }
        )
        items = await driver.explore_list(["indices", "logs", "mappings"])
        assert [(i.name, i.type) for i in items] == [
            ("message", "text"),
            ("message.keyword", "keyword"),
            ("user", "object"),
            ("user.name", "keyword"),
            ("user.geo", "object"),
            ("user.geo.city", "keyword"),
        ]

    async def test_pattern_merges_every_matched_index(self) -> None:
        driver = _mapping_driver(
            {
                "logs-2024.02": {"level": {"type": "keyword"}, "host": {"type": "ip"}},
                "logs-2024.01": {"level": {"type": "text"}, "msg": {"type": "text"}},
            }
        )
        items = await driver.explore_list(["indices", "logs-*", "mappings"])
        driver._client.indices.get_mapping.assert_awaited_once_with(  # ty: ignore[unresolved-attribute]
            index="logs-*"
        )
        assert {i.name: i.type for i in items} == {
            "host": "ip",
            "level": "keyword",
            "msg": "text",
        }

    async def test_describe_lists_the_same_fields(self) -> None:
        driver = _mapping_driver(
            {"logs": {"user": {"properties": {"name": {"type": "keyword"}}}}}
        )
        desc = await driver.explore_describe(["indices", "logs"])
        assert isinstance(desc, EntityDescription)
        assert [(p.name, p.types) for p in desc.properties] == [
            ("user", ["object"]),
            ("user.name", ["keyword"]),
        ]


class TestLuceneSessionSettings:
    async def test_unset_settings_leave_query_untouched(self) -> None:
        driver, client = _lucene_driver()
        await read_all(await driver.execute("orders | status:open", []))
        client.open_point_in_time.assert_awaited_once_with(
            index="orders", keep_alive="6m"
        )
        assert _first_search(client) == {
            "q": "status:open",
            "size": 1001,
            "sort": [{"_shard_doc": "asc"}],
            "pit": {"id": "pit1", "keep_alive": "6m"},
            "track_total_hits": True,
        }

    async def test_total_is_exact_past_ten_thousand(self) -> None:
        driver, client = _lucene_driver()
        client.search.return_value = {
            "hits": {"total": {"value": 25000, "relation": "eq"}, "hits": []}
        }
        result = await read_all(await driver.execute("orders | *", []))
        assert _first_search(client)["track_total_hits"] is True
        assert isinstance(result, ReadResult)
        assert result.rows_total == 25000

    async def test_time_range_becomes_filtered_bool_query(self) -> None:
        driver, client = _lucene_driver()
        await driver.set_session(
            {"time_from": "2024-01-01T00:00:00Z", "time_to": "2024-01-02T00:00:00Z"}
        )
        await read_all(await driver.execute("orders | status:open", []))
        kwargs = _first_search(client)
        assert "q" not in kwargs
        assert kwargs["query"] == {
            "bool": {
                "must": [{"query_string": {"query": "status:open"}}],
                "filter": [
                    {
                        "range": {
                            "@timestamp": {
                                "gte": "2024-01-01T00:00:00.000Z",
                                "lte": "2024-01-02T00:00:00.000Z",
                            }
                        }
                    }
                ],
            }
        }

    async def test_open_ended_range_and_custom_field(self) -> None:
        driver, client = _lucene_driver()
        await driver.set_session(
            {"time_field": "created_at", "time_to": "2024-01-02T00:00:00Z"}
        )
        await read_all(await driver.execute("orders | *", []))
        assert _first_search(client)["query"]["bool"]["filter"] == [
            {"range": {"created_at": {"lte": "2024-01-02T00:00:00.000Z"}}}
        ]

    async def test_sort_field_becomes_sort_clause(self) -> None:
        driver, client = _lucene_driver()
        await driver.set_session({"sort_field": "total", "sort_order": "asc"})
        await read_all(await driver.execute("orders | *", []))
        kwargs = _first_search(client)
        assert kwargs["sort"] == [{"total": {"order": "asc"}}, {"_shard_doc": "asc"}]
        assert kwargs["q"] == "*"

    async def test_comments_are_blanked(self) -> None:
        driver, client = _lucene_driver()
        await read_all(
            await driver.execute("-- open | orders\norders | status:open -- mine\n", [])
        )
        assert client.open_point_in_time.call_args.kwargs["index"] == "orders"
        assert _first_search(client)["q"] == "status:open"

    async def test_double_dash_inside_a_term_is_kept(self) -> None:
        driver, client = _lucene_driver()
        await read_all(await driver.execute("orders | a--b", []))
        assert _first_search(client)["q"] == "a--b"


class TestLucenePaging:
    async def test_later_pages_search_after_the_last_hit(self) -> None:
        driver, client = _lucene_driver()
        client.search.side_effect = None
        client.search.return_value = _hits({"n": 1}, {"n": 2}, {"n": 3})
        result = await driver.execute("orders | *", [])
        assert isinstance(result, ReadResult)
        assert result.source is not None
        rows, more = await result.source.fetch(2)
        assert [r[1] for r in rows] == ["1", "2"]
        assert more
        assert result.source.rows_total == 3
        client.search.return_value = {"hits": {"hits": []}}
        await result.source.fetch(2)
        second = client.search.await_args_list[1].kwargs
        assert second["search_after"] == [2]
        assert second["track_total_hits"] is False

    async def test_closing_the_result_closes_the_point_in_time(self) -> None:
        driver, client = _lucene_driver()
        result = await driver.execute("orders | *", [])
        assert isinstance(result, ReadResult)
        assert result.source is not None
        await result.source.close()
        client.close_point_in_time.assert_awaited_once_with(id="pit1")

    async def test_without_a_point_in_time_the_first_hits_are_returned(
        self,
    ) -> None:
        driver, client = _lucene_driver()
        client.open_point_in_time.side_effect = _api_error(
            elasticsearch.AuthorizationException, 403
        )
        client.search.side_effect = None
        client.search.return_value = _hits({"n": 1})
        result = await driver.execute("orders | *", [])
        assert isinstance(result, ReadResult)
        assert result.source is None
        assert client.search.call_args.kwargs["index"] == "orders"
        assert client.search.call_args.kwargs["size"] == 1000


class TestEsqlSessionSettings:
    async def test_comments_kept_and_do_not_swallow_spliced_settings(self) -> None:
        client = MagicMock()
        client.esql.query = AsyncMock(return_value={"columns": [], "values": []})
        driver = ElasticsearchDriver({"query_mode": "esql"}, client, DriverSettings())
        await driver.set_session({"sort_field": "total"})
        await driver.execute("FROM orders // all | of them\n| LIMIT 10 // ten", [])
        sent = client.esql.query.call_args.kwargs["query"]
        assert (
            sent == "FROM orders | SORT total DESC // all | of them\n| LIMIT 10 // ten"
        )

    async def test_time_range_follows_source_command(self) -> None:
        driver = _esql_driver()
        await driver.set_session({"time_from": "2024-01-01T00:00:00Z"})
        assert driver._apply_esql_settings('FROM orders | WHERE status == "open"') == (
            'FROM orders | WHERE @timestamp >= TO_DATETIME("2024-01-01T00:00:00.000Z")'
            ' | WHERE status == "open"'
        )

    async def test_both_bounds(self) -> None:
        driver = _esql_driver()
        await driver.set_session(
            {"time_from": "2024-01-01T00:00:00Z", "time_to": "2024-01-02T00:00:00Z"}
        )
        assert driver._apply_esql_settings("FROM orders") == (
            'FROM orders | WHERE @timestamp >= TO_DATETIME("2024-01-01T00:00:00.000Z")'
            ' AND @timestamp <= TO_DATETIME("2024-01-02T00:00:00.000Z")'
        )

    async def test_sort_is_appended(self) -> None:
        driver = _esql_driver()
        await driver.set_session({"sort_field": "total", "sort_order": "asc"})
        assert (
            driver._apply_esql_settings("FROM orders | KEEP total")
            == "FROM orders | KEEP total | SORT total ASC"
        )

    async def test_sort_goes_before_a_trailing_limit(self) -> None:
        driver = _esql_driver()
        await driver.set_session({"sort_field": "@timestamp"})
        assert (
            driver._apply_esql_settings("FROM orders | LIMIT 10")
            == "FROM orders | SORT @timestamp DESC | LIMIT 10"
        )

    async def test_explicit_sort_wins(self) -> None:
        driver = _esql_driver()
        await driver.set_session({"sort_field": "total"})
        query = "FROM orders | SORT name ASC | LIMIT 10"
        assert driver._apply_esql_settings(query) == query

    async def test_field_needing_quotes_is_backquoted(self) -> None:
        driver = _esql_driver()
        await driver.set_session({"time_field": "event time", "time_from": "0"})
        assert driver._apply_esql_settings("FROM orders") == (
            'FROM orders | WHERE `event time` >= TO_DATETIME("1970-01-01T00:00:00.000Z")'
        )

    async def test_sourceless_query_is_untouched(self) -> None:
        driver = _esql_driver()
        await driver.set_session({"time_from": "-1h", "sort_field": "total"})
        assert driver._apply_esql_settings("ROW a = 1") == "ROW a = 1"

    async def test_pipe_inside_string_literal_does_not_split(self) -> None:
        driver = _esql_driver()
        await driver.set_session({"sort_field": "total"})
        assert (
            driver._apply_esql_settings('FROM logs | WHERE msg == "a | b"')
            == 'FROM logs | WHERE msg == "a | b" | SORT total DESC'
        )

    async def test_settings_reach_the_client(self) -> None:
        client = MagicMock()
        client.esql.query = AsyncMock(return_value={"columns": [], "values": []})
        driver = ElasticsearchDriver({"query_mode": "esql"}, client, DriverSettings())
        await driver.set_session({"sort_field": "total"})
        await driver.execute("FROM orders", [])
        client.esql.query.assert_awaited_once_with(
            query="FROM orders | SORT total DESC", format="json"
        )


def _hits(*docs: dict) -> dict:
    return {
        "hits": {
            "total": {"value": len(docs)},
            "hits": [
                {"_id": str(i), "_source": doc, "sort": [i]}
                for i, doc in enumerate(docs)
            ],
        }
    }


class TestMissingTimeFieldWarning:
    async def test_lucene_documents_without_the_field_are_flagged(self) -> None:
        driver, client = _lucene_driver()
        client.search.return_value = _hits({"created": "2024-01-01", "n": 1})
        result = await read_all(await driver.execute("orders | *", []))
        assert isinstance(result, ReadResult)
        assert [m.level for m in result.messages] == [MessageLevel.WARNING]
        assert '"@timestamp" is not in this result' in result.messages[0].text
        assert result.columns == ["_id", "created", "n"]  # the result is intact

    async def test_names_the_configured_field(self) -> None:
        driver, client = _lucene_driver()
        await driver.set_session({"time_field": "created_at"})
        client.search.return_value = _hits({"@timestamp": "2024-01-01"})
        result = await read_all(await driver.execute("orders | *", []))
        assert isinstance(result, ReadResult)
        assert '"created_at"' in result.messages[0].text

    async def test_field_present_is_silent(self) -> None:
        driver, client = _lucene_driver()
        client.search.return_value = _hits({"@timestamp": "2024-01-01", "n": 1})
        result = await read_all(await driver.execute("orders | *", []))
        assert isinstance(result, ReadResult)
        assert result.messages == []

    async def test_nested_field_is_found_flattened(self) -> None:
        driver, client = _lucene_driver()
        await driver.set_session({"time_field": "event.created"})
        client.search.return_value = _hits({"event": {"created": "2024-01-01"}})
        result = await read_all(await driver.execute("orders | *", []))
        assert isinstance(result, ReadResult)
        assert result.messages == []

    async def test_empty_result_is_silent(self) -> None:
        driver, _ = _lucene_driver()
        result = await read_all(await driver.execute("orders | *", []))
        assert isinstance(result, ReadResult)
        assert result.messages == []

    async def test_esql_rows_without_the_field_are_flagged(self) -> None:
        client = MagicMock()
        client.esql.query = AsyncMock(
            return_value={"columns": [{"name": "status"}], "values": [["open"]]}
        )
        driver = ElasticsearchDriver({"query_mode": "esql"}, client, DriverSettings())
        result = await read_all(await driver.execute("FROM orders | KEEP status", []))
        assert isinstance(result, ReadResult)
        assert [m.level for m in result.messages] == [MessageLevel.WARNING]

    async def test_esql_aggregates_are_silent(self) -> None:
        client = MagicMock()
        client.esql.query = AsyncMock(
            return_value={"columns": [{"name": "n"}], "values": [[3]]}
        )
        driver = ElasticsearchDriver({"query_mode": "esql"}, client, DriverSettings())
        result = await read_all(
            await driver.execute("FROM orders | STATS n = COUNT(*)", [])
        )
        assert isinstance(result, ReadResult)
        assert result.messages == []

    async def test_dev_tools_is_silent(self) -> None:
        driver = _driver_with_response(
            {
                "hits": {
                    "total": {"value": 1},
                    "hits": [{"_id": "1", "_source": {"n": 1}}],
                }
            }
        )
        result = await read_all(await driver.execute("GET /orders/_search", []))
        assert isinstance(result, ReadResult)
        assert result.messages == []


class TestSplitCommands:
    def test_single_command(self) -> None:
        assert _split_commands("FROM orders") == [(0, 11)]

    def test_spans_exclude_surrounding_whitespace(self) -> None:
        query = "FROM orders\n| LIMIT 5"
        spans = _split_commands(query)
        assert [query[slice(*span)] for span in spans] == ["FROM orders", "LIMIT 5"]

    def test_pipe_in_backquoted_identifier(self) -> None:
        query = "FROM orders | KEEP `a|b`"
        assert [query[slice(*s)] for s in _split_commands(query)] == [
            "FROM orders",
            "KEEP `a|b`",
        ]

    def test_pipe_in_triple_quoted_string(self) -> None:
        query = 'FROM logs | WHERE m == """a | b"""'
        assert [query[slice(*s)] for s in _split_commands(query)] == [
            "FROM logs",
            'WHERE m == """a | b"""',
        ]

    def test_escaped_quote_inside_string(self) -> None:
        query = 'FROM logs | WHERE m == "a \\" | b" | LIMIT 1'
        assert [query[slice(*s)] for s in _split_commands(query)] == [
            "FROM logs",
            'WHERE m == "a \\" | b"',
            "LIMIT 1",
        ]


class TestEsqlErrors:
    async def test_missing_query_endpoint_is_explained(self) -> None:
        client = MagicMock()
        client.esql.query = AsyncMock(
            side_effect=elasticsearch.BadRequestError(
                "Incorrect HTTP method for uri (/_query?format=json) and method "
                "[POST]. allowed: [HEAD, DELETE, GET, PUT]",
                SimpleNamespace(status=400),  # ty: ignore[invalid-argument-type]
                None,
            )
        )
        driver = ElasticsearchDriver({"query_mode": "esql"}, client, DriverSettings())
        with pytest.raises(DriverError, match="does not support ES|QL"):
            await driver.execute("FROM orders", [])


# A session hour, 2024-01-01T00:00Z to 00:59:59.997Z: a span that four
# buckets divide into a round 20m (`_bucket_step` adds a millisecond).
_T0 = 1704067200000
_HOUR_FROM = "2024-01-01T00:00:00Z"
_HOUR_TO = "2024-01-01T00:59:59.997Z"
_HOUR_STEP = 1_200_000


def _hist_driver(mode: str) -> tuple[ElasticsearchDriver, MagicMock]:
    client = MagicMock()
    client.search = AsyncMock(
        return_value={
            "aggregations": {
                "histogram": {
                    "buckets": [
                        {"key": _T0, "doc_count": 4},
                        {"key": _T0 + _HOUR_STEP, "doc_count": 0},
                        {"key": _T0 + 2 * _HOUR_STEP, "doc_count": 7},
                    ],
                }
            }
        }
    )
    client.esql.query = AsyncMock()
    return ElasticsearchDriver({"query_mode": mode}, client, DriverSettings()), client


_HOUR_RESULT = HistogramResult(
    field="@timestamp",
    interval="20m",
    buckets=[
        HistogramBucket(time=_T0, count=4),
        HistogramBucket(time=_T0 + _HOUR_STEP, count=0),
        HistogramBucket(time=_T0 + 2 * _HOUR_STEP, count=7),
    ],
)


class TestHistogramLucene:
    async def test_divides_the_session_range_with_no_hits(self) -> None:
        driver, client = _hist_driver("lucene")
        await driver.set_session({"time_from": _HOUR_FROM, "time_to": _HOUR_TO})
        result = await driver.histogram("logs | level:error", 4)
        client.search.assert_awaited_once()
        kwargs = client.search.call_args.kwargs
        assert kwargs["index"] == "logs"
        assert kwargs["size"] == 0
        assert kwargs["track_total_hits"] is False
        assert kwargs["query"]["bool"]["must"] == [
            {"query_string": {"query": "level:error"}}
        ]
        assert kwargs["aggs"] == {
            "histogram": {
                "date_histogram": {
                    "field": "@timestamp",
                    "fixed_interval": "1200000ms",
                    "min_doc_count": 0,
                    "format": "strict_date_optional_time",
                    "extended_bounds": {
                        "min": "2024-01-01T00:00:00.000Z",
                        "max": "2024-01-01T00:59:59.997Z",
                    },
                }
            }
        }
        assert result == _HOUR_RESULT

    async def test_open_bounds_are_read_off_the_matches(self) -> None:
        driver, client = _hist_driver("lucene")
        histogram = client.search.return_value
        client.search.side_effect = [
            {
                "aggregations": {
                    "lo": {"value": float(_T0)},
                    "hi": {"value": _T0 + 3599997.0},
                }
            },
            histogram,
        ]
        result = await driver.histogram("logs | *", 4)
        extent, chart = [c.kwargs for c in client.search.await_args_list]
        assert extent["q"] == "*"
        assert extent["size"] == 0
        assert extent["aggs"] == {
            "lo": {"min": {"field": "@timestamp"}},
            "hi": {"max": {"field": "@timestamp"}},
        }
        assert (
            chart["aggs"]["histogram"]["date_histogram"]["fixed_interval"]
            == "1200000ms"
        )
        assert result == _HOUR_RESULT

    async def test_one_open_bound_keeps_the_other(self) -> None:
        driver, client = _hist_driver("lucene")
        await driver.set_session({"time_field": "ts", "time_from": _HOUR_FROM})
        client.search.side_effect = [
            {
                "aggregations": {
                    "lo": {"value": _T0 + 600000.0},
                    "hi": {"value": _T0 + 3599997.0},
                }
            },
            client.search.return_value,
        ]
        await driver.histogram("logs | *", 4)
        extent, chart = [c.kwargs for c in client.search.await_args_list]
        assert extent["query"]["bool"]["filter"] == [
            {"range": {"ts": {"gte": "2024-01-01T00:00:00.000Z"}}}
        ]
        assert extent["aggs"]["lo"] == {"min": {"field": "ts"}}
        agg = chart["aggs"]["histogram"]["date_histogram"]
        assert agg["field"] == "ts"
        assert agg["extended_bounds"]["min"] == "2024-01-01T00:00:00.000Z"
        assert "sort" not in chart

    async def test_no_matches_yields_no_buckets(self) -> None:
        driver, client = _hist_driver("lucene")
        client.search.return_value = {
            "aggregations": {"lo": {"value": None}, "hi": {"value": None}}
        }
        result = await driver.histogram("logs | *", 40)
        assert result.buckets == []
        client.search.assert_awaited_once()

    async def test_inverted_range_yields_no_buckets(self) -> None:
        # set_session refuses an inverted range, but a relative `time_from`
        # can still overtake an absolute `time_to` as time passes, so the
        # histogram guards against it independently.
        driver, client = _hist_driver("lucene")
        driver._session_values.update({"time_from": _HOUR_TO, "time_to": _HOUR_FROM})
        result = await driver.histogram("logs | *", 40)
        assert result.buckets == []
        client.search.assert_not_awaited()

    async def test_bad_query_format_raises(self) -> None:
        driver, _ = _hist_driver("lucene")
        with pytest.raises(DriverError, match="<index> | <query>"):
            await driver.histogram("no pipe here", 40)


class TestHistogramEsql:
    async def test_comment_ahead_of_stats_does_not_swallow_the_bucketing(
        self,
    ) -> None:
        driver, client = _hist_driver("esql")
        await driver.set_session({"time_from": _HOUR_FROM, "time_to": _HOUR_TO})
        client.esql.query.return_value = {"columns": [], "values": []}
        await driver.histogram(
            "// errors\nFROM logs /* all */ | WHERE x > 1 // big\n| STATS n = COUNT(*)",
            4,
        )
        sent = client.esql.query.call_args.kwargs["query"]
        assert sent.startswith("// errors\nFROM logs | WHERE @timestamp >= ")
        assert sent.endswith(
            " /* all */ | WHERE x > 1"
            " | STATS count = COUNT(*) BY time = BUCKET(@timestamp, 1200000 milliseconds)"
            " | SORT time | LIMIT 1000"
        )

    async def test_buckets_between_session_bounds(self) -> None:
        driver, client = _hist_driver("esql")
        await driver.set_session({"time_from": _HOUR_FROM, "time_to": _HOUR_TO})
        client.esql.query.return_value = {
            "columns": [{"name": "count"}, {"name": "time"}],
            "values": [
                [3, "2024-01-01T00:00:00.000Z"],
                [5, "2024-01-01T00:40:00.000Z"],
            ],
        }
        result = await driver.histogram(
            'FROM logs | WHERE level == "error" | STATS n = COUNT(*) BY host', 4
        )
        client.esql.query.assert_awaited_once_with(
            query=(
                'FROM logs | WHERE @timestamp >= TO_DATETIME("2024-01-01T00:00:00.000Z")'
                ' AND @timestamp <= TO_DATETIME("2024-01-01T00:59:59.997Z")'
                ' | WHERE level == "error"'
                " | STATS count = COUNT(*) BY time = BUCKET(@timestamp, 1200000 milliseconds)"
                " | SORT time | LIMIT 1000"
            ),
            format="json",
        )
        assert result == HistogramResult(
            field="@timestamp",
            interval="20m",
            buckets=[
                HistogramBucket(time=_T0, count=3),
                HistogramBucket(time=_T0 + _HOUR_STEP, count=0),
                HistogramBucket(time=_T0 + 2 * _HOUR_STEP, count=5),
            ],
        )

    async def test_open_bounds_are_read_off_the_data(self) -> None:
        driver, client = _hist_driver("esql")
        client.esql.query.side_effect = [
            {
                "columns": [{"name": "lo"}, {"name": "hi"}],
                "values": [["2024-01-01T00:00:00.000Z", "2024-01-01T00:59:59.997Z"]],
            },
            {
                "columns": [{"name": "count"}, {"name": "time"}],
                "values": [[1, "2024-01-01T00:00:00.000Z"]],
            },
        ]
        result = await driver.histogram("FROM logs", 4)
        first, second = [c.kwargs["query"] for c in client.esql.query.await_args_list]
        assert (
            first
            == "FROM logs | STATS lo = MIN(@timestamp), hi = MAX(@timestamp) | LIMIT 1"
        )
        assert second == (
            "FROM logs | STATS count = COUNT(*) BY time = BUCKET(@timestamp, 1200000 milliseconds)"
            " | SORT time | LIMIT 1000"
        )
        assert result == HistogramResult(
            field="@timestamp",
            interval="20m",
            buckets=[
                HistogramBucket(time=_T0, count=1),
                HistogramBucket(time=_T0 + _HOUR_STEP, count=0),
                HistogramBucket(time=_T0 + 2 * _HOUR_STEP, count=0),
            ],
        )

    async def test_no_rows_yields_no_buckets(self) -> None:
        driver, client = _hist_driver("esql")
        client.esql.query.return_value = {
            "columns": [{"name": "lo"}, {"name": "hi"}],
            "values": [[None, None]],
        }
        result = await driver.histogram("FROM logs", 10)
        assert result.buckets == []
        client.esql.query.assert_awaited_once()

    async def test_custom_field_is_quoted(self) -> None:
        driver, client = _hist_driver("esql")
        await driver.set_session(
            {"time_field": "event-time", "time_from": _HOUR_FROM, "time_to": _HOUR_TO}
        )
        client.esql.query.return_value = {"columns": [], "values": []}
        await driver.histogram("FROM logs | LIMIT 5", 4)
        query = client.esql.query.call_args.kwargs["query"]
        assert "BUCKET(`event-time`, 1200000 milliseconds)" in query
        assert " | LIMIT 5 | STATS count" in query

    async def test_sourceless_query_raises(self) -> None:
        driver, _ = _hist_driver("esql")
        with pytest.raises(DriverError, match="reads an index"):
            await driver.histogram("ROW a = 1", 10)


class TestHistogramDevTools:
    async def test_is_rejected(self) -> None:
        driver, _ = _hist_driver("dev_tools")
        with pytest.raises(DriverError, match="Dev Tools"):
            await driver.histogram("GET /logs/_search", 10)


class TestBucketStep:
    def test_divides_the_span_by_one_less(self) -> None:
        assert _bucket_step(0, 3_599_997, 4) == 1_200_000
        assert _bucket_step(0, 0, 4) == 1
        assert _bucket_step(0, 100, 1) == 101

    def test_aligned_buckets_never_exceed_the_count(self) -> None:
        for lo, span, n in [
            (1704067200000, 3_600_000, 150),
            (1704067200001, 86_400_000, 97),
            (17, 1000, 10),
            (5, 20, 2),
        ]:
            hi = lo + span
            step = _bucket_step(lo, hi, n)
            count = hi // step - lo // step + 1
            assert n - 1 <= count <= n, (lo, span, n, step, count)

    def test_a_span_shorter_than_the_count_still_fits(self) -> None:
        assert _bucket_step(0, 149, 150) == 2
        assert 149 // 2 - 0 // 2 + 1 <= 150


class TestFillSpan:
    def test_fills_missing_steps_out_to_the_span(self) -> None:
        raw = [HistogramBucket(1000, 1), HistogramBucket(4000, 2)]
        result = _fill_span("@timestamp", raw, 1000, 0, 5500)
        assert [b.time for b in result.buckets] == [0, 1000, 2000, 3000, 4000, 5000]
        assert [b.count for b in result.buckets] == [0, 1, 0, 0, 2, 0]
        assert result.interval == "1s"

    def test_span_edges_snap_to_the_step(self) -> None:
        result = _fill_span("@timestamp", [], 1000, 1500, 4200)
        assert [b.time for b in result.buckets] == [1000, 2000, 3000, 4000]
        assert all(b.count == 0 for b in result.buckets)

    def test_duration_labels(self) -> None:
        assert _duration(500) == "500ms"
        assert _duration(1500) == "1s500ms"
        assert _duration(90_000) == "1m30s"
        assert _duration(576_001) == "9m36s"
        assert _duration(1_200_001) == "20m"
        assert _duration(3_600_000) == "1h"
        assert _duration(172_800_000) == "2d"


class TestExploreErrors:
    """Errors while browsing reach the client as DriverErrors, not internal errors."""

    @staticmethod
    def _driver(**calls: BaseException) -> ElasticsearchDriver:
        client = MagicMock()
        client.indices.get_mapping = AsyncMock(side_effect=calls.get("mapping"))
        client.indices.get_alias = AsyncMock(side_effect=calls.get("alias"))
        client.cat.indices = AsyncMock(side_effect=calls.get("cat"))
        return ElasticsearchDriver({}, client, DriverSettings())

    @pytest.mark.parametrize(
        "path",
        [["indices", "gone", "mappings"], ["indices", "gone", "aliases"]],
        ids=["mappings", "aliases"],
    )
    async def test_deleted_index_is_named_when_listed(self, path: list[str]) -> None:
        missing = _api_error(elasticsearch.NotFoundError, 404)
        driver = self._driver(mapping=missing, alias=missing)
        with pytest.raises(DriverError, match="Index 'gone' no longer exists"):
            await driver.explore_list(path)

    async def test_deleted_index_is_named_when_described(self) -> None:
        driver = self._driver(mapping=_api_error(elasticsearch.NotFoundError, 404))
        with pytest.raises(DriverError, match="Index 'gone' no longer exists"):
            await driver.explore_describe(["indices", "gone"])

    async def test_other_api_errors_are_reported_verbatim(self) -> None:
        driver = self._driver(cat=_api_error(elasticsearch.AuthorizationException, 403))
        with pytest.raises(DriverError, match="security_exception"):
            await driver.explore_list(["indices"])

    async def test_lost_connection_is_retried(self) -> None:
        driver = self._driver(mapping=elasticsearch.ConnectionError("refused"))
        driver._ever_connected = True
        with pytest.raises(ConnectionLostError):
            await driver.explore_list(["indices", "orders", "mappings"])


class TestExploreTree:
    """Aliases and indices each have a top-level group."""

    @staticmethod
    def _driver() -> tuple[ElasticsearchDriver, MagicMock]:
        client = MagicMock()
        client.cat.indices = AsyncMock(
            return_value=[{"index": "orders"}, {"index": ".kibana"}]
        )
        client.cat.aliases = AsyncMock(
            return_value=[
                {"alias": "sales"},
                {"alias": "all"},
                {"alias": "sales"},
                {"alias": ".security"},
            ]
        )
        client.indices.get_alias = AsyncMock(
            return_value={"orders-2": {"aliases": {"sales": {}}}, "orders-1": {}}
        )
        return ElasticsearchDriver({}, client, DriverSettings()), client

    async def test_root_lists_the_two_groups(self) -> None:
        driver, _ = self._driver()
        items = await driver.explore_list([])
        assert [(i.name, i.type, i.expandable) for i in items] == [
            ("aliases", "group", True),
            ("indices", "group", True),
        ]

    @pytest.mark.parametrize("mode", ["lucene", "es_console", "esql"])
    async def test_tree_is_the_same_whatever_the_query_language(
        self, mode: str
    ) -> None:
        # The language only picks the grammar and file type, never the tree.
        _, client = self._driver()
        driver = ElasticsearchDriver({"query_mode": mode}, client, DriverSettings())
        assert [i.name for i in await driver.explore_list([])] == [
            "aliases",
            "indices",
        ]
        assert [i.name for i in await driver.explore_list(["indices", "orders"])] == [
            "mappings",
            "aliases",
        ]

    async def test_indices_group_hides_system_indices(self) -> None:
        driver, _ = self._driver()
        items = await driver.explore_list(["indices"])
        assert [(i.name, i.type) for i in items] == [("orders", "index")]

    async def test_aliases_group_lists_each_alias_once(self) -> None:
        driver, _ = self._driver()
        items = await driver.explore_list(["aliases"])
        assert [(i.name, i.type, i.expandable) for i in items] == [
            ("all", "alias", True),
            ("sales", "alias", True),
        ]

    async def test_alias_lists_its_indices(self) -> None:
        driver, client = self._driver()
        items = await driver.explore_list(["aliases", "sales"])
        client.indices.get_alias.assert_awaited_once_with(name="sales")
        assert [(i.name, i.type, i.expandable) for i in items] == [
            ("orders-1", "index", False),
            ("orders-2", "index", False),
        ]

    async def test_index_lists_its_groups(self) -> None:
        driver, _ = self._driver()
        items = await driver.explore_list(["indices", "orders"])
        assert [i.name for i in items] == ["mappings", "aliases"]

    async def test_old_index_paths_list_nothing(self) -> None:
        driver, _ = self._driver()
        assert await driver.explore_list(["orders"]) == []
        assert await driver.explore_describe(["orders"]) is None

    async def test_alias_is_described_by_its_merged_mapping(self) -> None:
        driver = _mapping_driver({"orders-1": {"total": {"type": "float"}}})
        desc = await driver.explore_describe(["aliases", "sales"])
        assert isinstance(desc, EntityDescription)
        assert desc.name == "sales"
        assert [f.name for f in desc.properties] == ["total"]

    async def test_deleted_alias_is_named(self) -> None:
        driver, client = self._driver()
        client.indices.get_alias.side_effect = _api_error(
            elasticsearch.NotFoundError, 404
        )
        with pytest.raises(DriverError, match="Alias 'gone' no longer exists"):
            await driver.explore_list(["aliases", "gone"])

    def test_tree_version_moves_the_cache_file(self, tmp_path) -> None:
        params = {"driver": "elasticsearch", "host": "h"}
        assert ElasticsearchDriver.TREE_VERSION == 2
        assert cache_file(params, tmp_path, 2) != cache_file(params, tmp_path)
        assert cache_file(params, tmp_path, 1) == cache_file(params, tmp_path)


class TestExploreFind:
    """A query's target resolves under either group; fields under indices."""

    @staticmethod
    def _driver() -> ElasticsearchDriver:
        client = MagicMock()
        client.cat.indices = AsyncMock(return_value=[{"index": "orders"}])
        client.cat.aliases = AsyncMock(return_value=[{"alias": "sales"}])
        client.indices.get_mapping = AsyncMock(
            return_value={
                "orders": {"mappings": {"properties": {"status": {"type": "keyword"}}}}
            }
        )
        return ElasticsearchDriver({}, client, DriverSettings())

    async def _find(self, kind: str, name: str, scope: list[SearchScope]):
        driver = self._driver()
        return await walk_find(
            driver.explore_list, driver.FIND_PATHS, kind, name, scope
        )

    async def test_index_target_resolves_to_an_index(self) -> None:
        assert await self._find("index", "orders", []) == [["indices", "orders"]]

    async def test_index_target_resolves_to_an_alias(self) -> None:
        assert await self._find("index", "sales", []) == [["aliases", "sales"]]

    async def test_field_resolves_within_its_index(self) -> None:
        scope = [SearchScope(name="orders", type="index")]
        assert await self._find("field", "status", scope) == [
            ["indices", "orders", "mappings", "status"]
        ]


class TestDescribeField:
    async def test_field_is_described_by_its_mapped_type(self) -> None:
        driver = _mapping_driver({"orders": {"status": {"type": "keyword"}}})
        desc = await driver.explore_describe(
            ["indices", "orders", "mappings", "status"]
        )
        assert desc == FieldDescription(name="status", types=["keyword"])

    async def test_missing_field_is_named(self) -> None:
        driver = _mapping_driver({"orders": {"status": {"type": "keyword"}}})
        with pytest.raises(DriverError, match="'nope' is not in the mapping"):
            await driver.explore_describe(["indices", "orders", "mappings", "nope"])
