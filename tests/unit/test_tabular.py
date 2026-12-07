from grannos.protocol import LobPlaceholder, ReadResult, SpecialFloat
from unittest.mock import AsyncMock

from grannos.tabular import DocColumns, DocRowSource, flatten_docs


def test_empty_rows_preserves_columns() -> None:
    result = flatten_docs(["a", "b"], [])
    assert result == ReadResult(columns=["a", "b"], rows=[], rows_total=0)


def test_scalar_values_stringified() -> None:
    result = flatten_docs(["x", "y"], [[1, "hello"]])
    assert result == ReadResult(columns=["x", "y"], rows=[["1", "hello"]], rows_total=1)


def test_lob_placeholder_survives_unstringified() -> None:
    lob = LobPlaceholder(text="BLOB (3 bytes)", ref="abc123")
    result = flatten_docs(["data"], [[lob]])
    assert result.rows == [[lob]]


def test_lob_placeholder_nested_in_dict_survives_unstringified() -> None:
    lob = LobPlaceholder(text="BSON Binary (2 bytes)")
    result = flatten_docs(["doc"], [[{"blob": lob}]])
    assert result.columns == ["doc.blob"]
    assert result.rows == [[lob]]


def test_special_float_survives_unstringified() -> None:
    nan = SpecialFloat(text="NaN")
    result = flatten_docs(["value"], [[nan]])
    assert result.rows == [[nan]]


def test_top_level_dict_flattened() -> None:
    result = flatten_docs(["doc"], [[{"name": "Alice", "age": 30}]])
    assert result.columns == ["doc.name", "doc.age"]
    assert result.rows == [["Alice", "30"]]


def test_nested_dict_uses_dot_notation() -> None:
    result = flatten_docs(["doc"], [[{"foo": {"bar": 1}}]])
    assert result.columns == ["doc.foo.bar"]
    assert result.rows == [["1"]]


def test_deeply_nested_dict() -> None:
    result = flatten_docs(["d"], [[{"a": {"b": {"c": 42}}}]])
    assert result.columns == ["d.a.b.c"]
    assert result.rows == [["42"]]


def test_missing_key_filled_with_none() -> None:
    rows = [
        [{"name": "Alice", "age": 30}],
        [{"name": "Bob"}],
    ]
    result = flatten_docs(["doc"], rows)
    assert result.columns == ["doc.name", "doc.age"]
    assert result.rows == [["Alice", "30"], ["Bob", None]]


def test_extra_key_in_later_row() -> None:
    rows = [
        [{"name": "Alice"}],
        [{"name": "Bob", "email": "b@b.com"}],
    ]
    result = flatten_docs(["doc"], rows)
    assert result.columns == ["doc.name", "doc.email"]
    assert result.rows == [["Alice", None], ["Bob", "b@b.com"]]


def test_mixed_scalar_and_dict_columns() -> None:
    rows = [[1, {"x": 10, "y": 20}]]
    result = flatten_docs(["id", "pos"], rows)
    assert result.columns == ["id", "pos.x", "pos.y"]
    assert result.rows == [["1", "10", "20"]]


def test_list_value_formatted_as_set_notation() -> None:
    result = flatten_docs(["doc"], [[{"tags": ["a", "b"]}]])
    assert result.columns == ["doc.tags"]
    assert result.rows == [["{a, b}"]]


def test_list_with_single_item() -> None:
    result = flatten_docs(["doc"], [[{"labels": ["Person"]}]])
    assert result.rows == [["{Person}"]]


def test_list_with_multiple_items() -> None:
    result = flatten_docs(["doc"], [[{"labels": ["Person", "Employee"]}]])
    assert result.rows == [["{Person, Employee}"]]


def test_list_of_dicts_flattened_with_index() -> None:
    rows = [
        [{"items": [{"productId": "abc", "qty": 2}, {"productId": "def", "qty": 1}]}]
    ]
    result = flatten_docs(["doc"], rows)
    assert result.columns == [
        "doc.items[0].productId",
        "doc.items[0].qty",
        "doc.items[1].productId",
        "doc.items[1].qty",
    ]
    assert result.rows == [["abc", "2", "def", "1"]]


def test_list_of_dicts_variable_length_filled_with_none() -> None:
    rows = [
        [[{"qty": 2}]],
        [[{"qty": 1}, {"qty": 3}]],
    ]
    result = flatten_docs(["items"], rows)
    assert result.columns == ["items[0].qty", "items[1].qty"]
    assert result.rows == [["2", None], ["1", "3"]]


def test_column_order_follows_first_appearance() -> None:
    rows = [
        [{"b": 2, "a": 1}],
        [{"c": 3, "a": 4}],
    ]
    result = flatten_docs(["doc"], rows)
    assert result.columns == ["doc.b", "doc.a", "doc.c"]
    assert result.rows == [["2", "1", None], [None, "4", "3"]]


def test_multiple_rows_multiple_columns() -> None:
    rows = [
        [1, {"city": "Paris", "country": "FR"}],
        [2, {"city": "Berlin", "country": "DE"}],
    ]
    result = flatten_docs(["id", "loc"], rows)
    assert result.columns == ["id", "loc.city", "loc.country"]
    assert result.rows == [["1", "Paris", "FR"], ["2", "Berlin", "DE"]]


def test_doc_columns_only_ever_append_columns() -> None:
    flattener = DocColumns()
    assert flattener.rows([{"a": 1}]) == [["1"]]
    assert flattener.rows([{"b": {"c": 2}}, {"a": 3}]) == [[None, "2"], ["3", None]]
    assert flattener.columns == ["a", "b.c"]


async def test_doc_row_source_pads_earlier_pages_to_later_columns() -> None:
    pull = AsyncMock(side_effect=[[{"a": 1}], [{"a": 2, "b": 3}], []])
    source = DocRowSource(pull)
    # The lookahead row already brought column b, so the first page has it too.
    assert await source.fetch(1) == ([["1", None]], True)
    assert source.columns == ["a", "b"]
    assert await source.fetch(1) == ([["2", "3"]], False)


async def test_doc_row_source_reports_given_columns_when_empty() -> None:
    source = DocRowSource(AsyncMock(return_value=[]), empty_columns=["n"])
    assert await source.fetch(5) == ([], False)
    assert source.columns == ["n"]
