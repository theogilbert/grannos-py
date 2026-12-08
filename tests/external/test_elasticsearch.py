"""
Integration tests for the Elasticsearch driver.

Requires a running Elasticsearch instance. Configure via environment variables:
  ELASTICSEARCH_HOST  (default: localhost)
  ELASTICSEARCH_PORT  (default: 9200)

Tests are skipped automatically when elasticsearch is not installed or the
server is unreachable.
"""

import os
from collections.abc import AsyncGenerator

import pytest

from functools import partial

from grannos.explore_find import walk_find
from grannos.drivers.base import DriverError, DriverSettings, read_all
from grannos.drivers.elasticsearch.driver import ElasticsearchDriver
from grannos.protocol import (
    EntityDescription,
    FieldDescription,
    NodeType,
    ReadResult,
    SearchScope,
)

pytestmark = pytest.mark.external

_INDEX = "grannos_test"


def _params() -> dict:
    return {
        "host": os.environ.get("ELASTICSEARCH_HOST", "localhost"),
        "port": int(os.environ.get("ELASTICSEARCH_PORT", "9200")),
        "protocol": os.environ.get("ELASTICSEARCH_PROTOCOL", "https"),
    }


@pytest.fixture
async def driver() -> AsyncGenerator[ElasticsearchDriver, None]:
    pytest.importorskip("elasticsearch")
    try:
        d = await ElasticsearchDriver.create(_params(), DriverSettings())
    except Exception as exc:
        pytest.skip(f"Elasticsearch not available: {exc}")
    yield d
    await d.disconnect()


@pytest.fixture
async def dev_tools_driver() -> AsyncGenerator[ElasticsearchDriver, None]:
    pytest.importorskip("elasticsearch")
    try:
        d = await ElasticsearchDriver.create(
            {**_params(), "query_mode": "dev_tools"}, DriverSettings()
        )
    except Exception as exc:
        pytest.skip(f"Elasticsearch not available: {exc}")
    yield d
    await d.disconnect()


@pytest.fixture
async def esql_driver() -> AsyncGenerator[ElasticsearchDriver, None]:
    pytest.importorskip("elasticsearch")
    try:
        d = await ElasticsearchDriver.create(
            {**_params(), "query_mode": "esql"}, DriverSettings()
        )
    except Exception as exc:
        pytest.skip(f"Elasticsearch not available: {exc}")
    yield d
    await d.disconnect()


@pytest.fixture(autouse=True)
async def clean_index(driver: ElasticsearchDriver) -> AsyncGenerator[None, None]:
    await driver._client.indices.delete(index=_INDEX, ignore_unavailable=True)
    await driver._client.indices.create(
        index=_INDEX,
        body={
            "mappings": {
                "properties": {
                    "name": {"type": "keyword"},
                    "status": {"type": "keyword"},
                    "total": {"type": "float"},
                    "created_at": {"type": "date"},
                }
            }
        },
    )
    yield
    await driver._client.indices.delete(index=_INDEX, ignore_unavailable=True)


async def _index_docs(driver: ElasticsearchDriver, docs: list[dict]) -> None:
    for doc in docs:
        await driver._client.index(index=_INDEX, document=doc)
    await driver._client.indices.refresh(index=_INDEX)


class TestExecute:
    async def test_returns_columns_and_rows(self, driver: ElasticsearchDriver) -> None:
        await _index_docs(
            driver, [{"name": "Alice", "status": "active", "total": 10.0}]
        )
        result = await read_all(await driver.execute(f"{_INDEX} | *", []))
        assert isinstance(result, ReadResult)
        assert "name" in result.columns
        assert any("Alice" in row for row in result.rows)

    async def test_returns_empty_for_no_matches(
        self, driver: ElasticsearchDriver
    ) -> None:
        result = await read_all(
            await driver.execute(f"{_INDEX} | status:nonexistent", [])
        )
        assert isinstance(result, ReadResult)
        assert result.columns == []
        assert result.rows == []

    async def test_filters_by_field(self, driver: ElasticsearchDriver) -> None:
        await _index_docs(
            driver,
            [
                {"name": "Alice", "status": "active"},
                {"name": "Bob", "status": "inactive"},
            ],
        )
        result = await read_all(await driver.execute(f"{_INDEX} | status:active", []))
        assert isinstance(result, ReadResult)
        names = [row[result.columns.index("name")] for row in result.rows]
        assert names == ["Alice"]

    async def test_raises_for_missing_separator(
        self, driver: ElasticsearchDriver
    ) -> None:
        with pytest.raises(DriverError, match="index.*query"):
            await driver.execute("no separator here", [])

    async def test_ignores_comments(self, driver: ElasticsearchDriver) -> None:
        await _index_docs(
            driver,
            [
                {"name": "Alice", "status": "active"},
                {"name": "Bob", "status": "inactive"},
            ],
        )
        result = await read_all(
            await driver.execute(
                f"-- active | only\n{_INDEX} | status:active -- not Bob\n", []
            )
        )
        assert isinstance(result, ReadResult)
        names = [row[result.columns.index("name")] for row in result.rows]
        assert names == ["Alice"]


class TestExecuteDSL:
    async def test_match_all_returns_rows(
        self, dev_tools_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(dev_tools_driver, [{"name": "Alice", "status": "active"}])
        result = await read_all(
            await dev_tools_driver.execute(
                f"GET /{_INDEX}/_search\n" + '{"query": {"match_all": {}}}', []
            )
        )
        assert isinstance(result, ReadResult)
        assert "name" in result.columns

    async def test_filters_by_field(
        self, dev_tools_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(
            dev_tools_driver,
            [
                {"name": "Alice", "status": "active"},
                {"name": "Bob", "status": "inactive"},
            ],
        )
        result = await read_all(
            await dev_tools_driver.execute(
                f"GET /{_INDEX}/_search\n"
                + '{"query": {"term": {"status": "active"}}}',
                [],
            )
        )
        assert isinstance(result, ReadResult)
        names = [row[result.columns.index("name")] for row in result.rows]
        assert names == ["Alice"]

    async def test_non_search_endpoint_returns_flat_row(
        self, dev_tools_driver: ElasticsearchDriver
    ) -> None:
        result = await read_all(
            await dev_tools_driver.execute(f"GET /{_INDEX}/_count", [])
        )
        assert isinstance(result, ReadResult)
        assert "count" in result.columns

    async def test_raises_for_missing_method_path(
        self, dev_tools_driver: ElasticsearchDriver
    ) -> None:
        with pytest.raises(DriverError, match="Kibana Dev Tools"):
            await dev_tools_driver.execute("just a query with no method", [])

    async def test_ignores_comments(
        self, dev_tools_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(
            dev_tools_driver,
            [
                {"name": "Alice", "status": "active"},
                {"name": "Bob", "status": "inactive"},
            ],
        )
        result = await read_all(
            await dev_tools_driver.execute(
                f"# active only\nGET /{_INDEX}/_search // search\n"
                '{"query": /* exact */ {"term": {"status": "active"}}} # done',
                [],
            )
        )
        assert isinstance(result, ReadResult)
        names = [row[result.columns.index("name")] for row in result.rows]
        assert names == ["Alice"]


class TestExecuteEsql:
    async def test_returns_columns_and_rows(
        self, esql_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(esql_driver, [{"name": "Alice", "status": "active"}])
        result = await read_all(await esql_driver.execute(f"FROM {_INDEX}", []))
        assert isinstance(result, ReadResult)
        assert "name" in result.columns
        names = [row[result.columns.index("name")] for row in result.rows]
        assert names == ["Alice"]

    async def test_filters_by_field(self, esql_driver: ElasticsearchDriver) -> None:
        await _index_docs(
            esql_driver,
            [
                {"name": "Alice", "status": "active"},
                {"name": "Bob", "status": "inactive"},
            ],
        )
        result = await read_all(
            await esql_driver.execute(f'FROM {_INDEX} | WHERE status == "active"', [])
        )
        assert isinstance(result, ReadResult)
        names = [row[result.columns.index("name")] for row in result.rows]
        assert names == ["Alice"]

    async def test_raises_for_invalid_query(
        self, esql_driver: ElasticsearchDriver
    ) -> None:
        with pytest.raises(DriverError):
            await esql_driver.execute("NOT A VALID ESQL QUERY", [])

    async def test_ignores_comments_around_spliced_settings(
        self, esql_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(
            esql_driver,
            [
                {"name": "Alice", "status": "active"},
                {"name": "Bob", "status": "active"},
            ],
        )
        await esql_driver.set_session({"sort_field": "name", "sort_order": "asc"})
        result = await read_all(
            await esql_driver.execute(
                f"// both\nFROM {_INDEX} // source | not a command\n"
                '| WHERE status == "active" /* only */ | KEEP name // name only',
                [],
            )
        )
        assert isinstance(result, ReadResult)
        assert result.rows == [["Alice"], ["Bob"]]


class TestExploreList:
    async def test_root_lists_aliases_and_indices(
        self, driver: ElasticsearchDriver
    ) -> None:
        items = await driver.explore_list([])
        assert [i.name for i in items] == ["aliases", "indices"]

    async def test_indices_lists_indices(self, driver: ElasticsearchDriver) -> None:
        items = await driver.explore_list(["indices"])
        names = [i.name for i in items]
        assert _INDEX in names

    async def test_indices_hides_system_indices(
        self, driver: ElasticsearchDriver
    ) -> None:
        items = await driver.explore_list(["indices"])
        assert all(not i.name.startswith(".") for i in items)

    async def test_index_lists_groups(self, driver: ElasticsearchDriver) -> None:
        items = await driver.explore_list(["indices", _INDEX])
        names = [i.name for i in items]
        assert "mappings" in names
        assert "aliases" in names

    async def test_mappings_lists_fields(self, driver: ElasticsearchDriver) -> None:
        items = await driver.explore_list(["indices", _INDEX, "mappings"])
        names = [i.name for i in items]
        assert "name" in names
        assert "status" in names
        assert "total" in names

    async def test_unknown_path_returns_empty(
        self, driver: ElasticsearchDriver
    ) -> None:
        items = await driver.explore_list(["indices", _INDEX, "mappings", "extra"])
        assert items == []

    async def test_aliases_group_lists_an_alias_and_its_index(
        self, driver: ElasticsearchDriver
    ) -> None:
        await driver._client.indices.put_alias(index=_INDEX, name=f"{_INDEX}_alias")
        aliases = await driver.explore_list(["aliases"])
        assert f"{_INDEX}_alias" in [i.name for i in aliases]
        indices = await driver.explore_list(["aliases", f"{_INDEX}_alias"])
        assert [i.name for i in indices] == [_INDEX]
        on_index = await driver.explore_list(["indices", _INDEX, "aliases"])
        assert [i.name for i in on_index] == [f"{_INDEX}_alias"]

    async def test_deleted_index_is_named(self, driver: ElasticsearchDriver) -> None:
        with pytest.raises(DriverError, match="Index 'gone_index' no longer exists"):
            await driver.explore_list(["indices", "gone_index", "mappings"])


class TestExploreDescribe:
    async def test_returns_entity_description_for_index(
        self, driver: ElasticsearchDriver
    ) -> None:
        result = await driver.explore_describe(["indices", _INDEX])
        assert isinstance(result, EntityDescription)
        assert result.name == _INDEX
        assert result.kind == "document"
        field_names = [f.name for f in result.properties]
        assert "name" in field_names
        assert "status" in field_names

    async def test_describes_a_field_by_its_mapped_type(
        self, driver: ElasticsearchDriver
    ) -> None:
        result = await driver.explore_describe(
            ["indices", _INDEX, "mappings", "status"]
        )
        assert isinstance(result, FieldDescription)
        assert result.name == "status"
        assert len(result.types) == 1

    async def test_finds_a_target_and_a_field(
        self, driver: ElasticsearchDriver
    ) -> None:
        await driver._client.indices.put_alias(index=_INDEX, name=f"{_INDEX}_alias")
        find = partial(walk_find, driver.explore_list, driver.FIND_PATHS)
        assert await find("index", _INDEX, []) == [["indices", _INDEX]]
        assert await find("index", f"{_INDEX}_alias", []) == [
            ["aliases", f"{_INDEX}_alias"]
        ]
        scope = [SearchScope(name=_INDEX, type="index")]
        assert await find("field", "status", scope) == [
            ["indices", _INDEX, "mappings", "status"]
        ]

    async def test_returns_none_for_unknown_path(
        self, driver: ElasticsearchDriver
    ) -> None:
        result = await driver.explore_describe(["indices", _INDEX, "mappings"])
        assert result is None


_DATED_DOCS = [
    {"name": "Old", "status": "active", "created_at": "2024-01-01T00:00:00Z"},
    {"name": "New", "status": "active", "created_at": "2024-06-01T00:00:00Z"},
]


def _names(result: ReadResult) -> list:
    return [row[result.columns.index("name")] for row in result.rows]


class TestSessionTimeRange:
    async def test_lucene_filters_by_time_range(
        self, driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(driver, _DATED_DOCS)
        await driver.set_session(
            {"time_field": "created_at", "time_from": "2024-03-01T00:00:00Z"}
        )
        result = await read_all(await driver.execute(f"{_INDEX} | status:active", []))
        assert isinstance(result, ReadResult)
        assert _names(result) == ["New"]

    async def test_lucene_sorts_by_field(self, driver: ElasticsearchDriver) -> None:
        await _index_docs(driver, _DATED_DOCS)
        await driver.set_session({"sort_field": "created_at", "sort_order": "desc"})
        result = await read_all(await driver.execute(f"{_INDEX} | *", []))
        assert isinstance(result, ReadResult)
        assert _names(result) == ["New", "Old"]

    async def test_esql_filters_and_sorts(
        self, driver: ElasticsearchDriver, esql_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(driver, _DATED_DOCS)
        await esql_driver.set_session(
            {
                "time_field": "created_at",
                "time_to": "2024-03-01T00:00:00Z",
                "sort_field": "created_at",
            }
        )
        result = await read_all(
            await esql_driver.execute(f"FROM {_INDEX} | LIMIT 10", [])
        )
        assert isinstance(result, ReadResult)
        assert _names(result) == ["Old"]


_HOURLY_DOCS = [
    {"name": f"d{i}", "status": "active", "created_at": f"2024-01-01T{h:02d}:00:00Z"}
    for i, h in enumerate([0, 0, 0, 1, 3, 3])
]


class TestHistogram:
    async def test_lucene_buckets_contiguously(
        self, driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(driver, _HOURLY_DOCS)
        await driver.set_session({"time_field": "created_at"})
        result = await driver.histogram(f"{_INDEX} | status:active", 4)
        assert result.field == "created_at"
        assert result.interval == "1h"  # the 3h span cut four ways
        assert sum(b.count for b in result.buckets) == len(_HOURLY_DOCS)
        assert 3 <= len(result.buckets) <= 4  # every column asked for, or one short
        steps = {b.time - a.time for a, b in zip(result.buckets, result.buckets[1:])}
        assert steps == {3_600_001}  # contiguous: the empty 02:00 hour is present

    async def test_lucene_honours_time_range(self, driver: ElasticsearchDriver) -> None:
        await _index_docs(driver, _HOURLY_DOCS)
        await driver.set_session(
            {"time_field": "created_at", "time_from": "2024-01-01T02:30:00Z"}
        )
        result = await driver.histogram(f"{_INDEX} | *", 4)
        assert sum(b.count for b in result.buckets) == 2

    async def test_esql_buckets_between_data_bounds(
        self, driver: ElasticsearchDriver, esql_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(driver, _HOURLY_DOCS)
        await esql_driver.set_session({"time_field": "created_at"})
        result = await esql_driver.histogram(
            f'FROM {_INDEX} | WHERE status == "active" | STATS n = COUNT(*)', 4
        )
        assert sum(b.count for b in result.buckets) == len(_HOURLY_DOCS)
        assert result.interval == "1h"  # the 3h span cut four ways
        # Buckets are aligned to the epoch, so the first starts within one
        # width before the first document.
        first = result.buckets[0].time
        assert 1704067200000 - 3_600_001 < first <= 1704067200000
        assert [b.count for b in result.buckets] == [3, 1, 0, 2]

    async def test_esql_with_session_bounds(
        self, driver: ElasticsearchDriver, esql_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(driver, _HOURLY_DOCS)
        await esql_driver.set_session(
            {
                "time_field": "created_at",
                "time_from": "2024-01-01T00:00:00Z",
                "time_to": "2024-01-01T04:00:00Z",
            }
        )
        result = await esql_driver.histogram(f"FROM {_INDEX}", 4)
        assert sum(b.count for b in result.buckets) == len(_HOURLY_DOCS)
        assert 3 <= len(result.buckets) <= 4  # the range's edges, not the data's

    async def test_esql_no_matches(
        self, driver: ElasticsearchDriver, esql_driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(driver, _HOURLY_DOCS)
        await esql_driver.set_session({"time_field": "created_at"})
        result = await esql_driver.histogram(
            f'FROM {_INDEX} | WHERE status == "nope"', 4
        )
        assert result.buckets == []

    async def test_dev_tools_is_rejected(
        self, dev_tools_driver: ElasticsearchDriver
    ) -> None:
        with pytest.raises(DriverError, match="Dev Tools"):
            await dev_tools_driver.histogram(f"GET /{_INDEX}/_search", 4)


class TestExploreSymbols:
    async def test_lists_indices_and_aliases_before_fields(
        self, driver: ElasticsearchDriver
    ) -> None:
        alias = f"{_INDEX}_alias"
        await driver._client.indices.put_alias(index=_INDEX, name=alias)
        symbols = await driver.explore_symbols()
        mine = [(s.name, s.type) for s in symbols if s.name.startswith(_INDEX)]
        assert mine == [
            (_INDEX, NodeType.INDEX),
            (alias, NodeType.ALIAS),
            (f"{_INDEX}.created_at", NodeType.FIELD),
            (f"{_INDEX}.name", NodeType.FIELD),
            (f"{_INDEX}.status", NodeType.FIELD),
            (f"{_INDEX}.total", NodeType.FIELD),
        ]

    async def test_field_symbol_paths_resolve_in_the_tree(
        self, driver: ElasticsearchDriver
    ) -> None:
        symbols = await driver.explore_symbols()
        field = next(s for s in symbols if s.name == f"{_INDEX}.status")
        assert field.path == ["indices", _INDEX, "mappings", "status"]
        assert await driver.explore_describe(field.path) is not None


class TestLucenePaging:
    async def test_hits_are_read_a_page_at_a_time_in_sort_order(
        self, driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(driver, [{"name": f"n{i}", "total": i} for i in range(5)])
        await driver.set_session({"sort_field": "total", "sort_order": "asc"})
        result = await driver.execute(f"{_INDEX} | *", [])
        assert isinstance(result, ReadResult)
        assert result.source is not None
        first, more = await result.source.fetch(2)
        assert more
        assert result.source.rows_total == 5
        rest, more = await result.source.fetch(10)
        assert not more
        await result.source.close()
        names = [dict(zip(result.source.columns, r))["name"] for r in first + rest]
        assert names == [f"n{i}" for i in range(5)]

    async def test_query_string_filters_the_paged_hits(
        self, driver: ElasticsearchDriver
    ) -> None:
        await _index_docs(
            driver,
            [{"status": "open"}, {"status": "closed"}, {"status": "open"}],
        )
        result = await read_all(await driver.execute(f"{_INDEX} | status:open", []))
        assert isinstance(result, ReadResult)
        assert result.rows_total == 2
        assert len(result.rows) == 2
