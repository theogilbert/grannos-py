from unittest.mock import patch

from grannos.explore_find import ListFn
from grannos.explore_symbols import (
    cap_symbols,
    make_symbol,
    symbol_name,
    walk_symbols,
)
from grannos.protocol import ExploreItem, ExploreSymbol, NodeType

PG_PATHS = {
    NodeType.SCHEMA: [["*"]],
    NodeType.TABLE: [["*", "*"]],
    NodeType.VIEW: [["*", "*"]],
    NodeType.COLUMN: [["*", "*", "columns", "*"]],
}

PG_TREE: dict[tuple[str, ...], list[tuple[str, str]]] = {
    (): [("public", "schema"), ("app", "schema")],
    ("public",): [("users", "table"), ("user_stats", "view")],
    ("app",): [("users", "table")],
    ("public", "users"): [("columns", "group"), ("indexes", "group")],
    ("public", "user_stats"): [("columns", "group")],
    ("app", "users"): [("columns", "group")],
    ("public", "users", "columns"): [("id", "int4"), ("name", "text")],
    ("public", "user_stats", "columns"): [("n", "int8")],
    ("app", "users", "columns"): [("token", "text")],
}

NEO4J_PATHS = {
    NodeType.LABEL: [["entities", "*"]],
    NodeType.PROPERTY: [
        ["entities", "*", "properties", "*"],
        ["relationships", "*", "properties", "*"],
    ],
}

NEO4J_TREE: dict[tuple[str, ...], list[tuple[str, str]]] = {
    ("entities",): [("Person", "label")],
    ("entities", "Person"): [("properties", "group")],
    ("entities", "Person", "properties"): [("name", "property")],
    ("relationships",): [("ACTED_IN", "relationship_type")],
    ("relationships", "ACTED_IN"): [("properties", "group")],
    ("relationships", "ACTED_IN", "properties"): [("roles", "property")],
}


def _lister(
    tree: dict[tuple[str, ...], list[tuple[str, str]]],
    calls: list[list[str]] | None = None,
) -> ListFn:
    async def list_fn(path: list[str]) -> list[ExploreItem]:
        if calls is not None:
            calls.append(list(path))
        return [
            ExploreItem(name=name, type=type_, expandable=True)
            for name, type_ in tree.get(tuple(path), [])
        ]

    return list_fn


def names(symbols: list[ExploreSymbol]) -> list[str]:
    return [s.name for s in symbols]


def test_symbol_name_drops_group_segments():
    assert (
        symbol_name(["public", "users", "columns", "id"], ["*", "*", "columns", "*"])
        == "public.users.id"
    )


def test_make_symbol_names_the_path_after_the_matching_template():
    symbol = make_symbol(
        NEO4J_PATHS,
        NodeType.PROPERTY,
        ["relationships", "ACTED_IN", "properties", "roles"],
    )
    assert symbol == ExploreSymbol(
        path=["relationships", "ACTED_IN", "properties", "roles"],
        name="ACTED_IN.roles",
        type=NodeType.PROPERTY,
    )


def test_make_symbol_joins_the_whole_path_when_no_template_matches():
    symbol = make_symbol(PG_PATHS, NodeType.INDEX, ["public", "users", "idx"])
    assert symbol.name == "public.users.idx"


async def test_walk_lists_tables_and_views_with_their_own_types():
    symbols, truncated = await walk_symbols(
        _lister(PG_TREE), PG_PATHS, [NodeType.TABLE]
    )
    assert not truncated
    assert [(s.name, s.type) for s in symbols] == [
        ("public.users", NodeType.TABLE),
        ("public.user_stats", NodeType.VIEW),
        ("app.users", NodeType.TABLE),
    ]


async def test_walk_lists_entities_before_fields_in_type_order():
    symbols, _ = await walk_symbols(
        _lister(PG_TREE), PG_PATHS, [NodeType.TABLE, NodeType.COLUMN]
    )
    assert names(symbols) == [
        "public.users",
        "public.user_stats",
        "app.users",
        "public.users.id",
        "public.users.name",
        "public.user_stats.n",
        "app.users.token",
    ]


async def test_walk_reports_a_field_with_a_data_type_as_its_declared_kind():
    symbols, _ = await walk_symbols(_lister(PG_TREE), PG_PATHS, [NodeType.COLUMN])
    assert {s.type for s in symbols} == {NodeType.COLUMN}


async def test_walk_lists_a_path_once_when_two_types_share_its_template():
    symbols, _ = await walk_symbols(
        _lister(PG_TREE), PG_PATHS, [NodeType.TABLE, NodeType.VIEW]
    )
    assert len(symbols) == 3


async def test_walk_lists_each_parent_once_across_types():
    calls: list[list[str]] = []
    await walk_symbols(
        _lister(PG_TREE, calls), PG_PATHS, [NodeType.TABLE, NodeType.COLUMN]
    )
    assert len(calls) == len({tuple(c) for c in calls})


async def test_walk_follows_every_template_of_a_type():
    symbols, _ = await walk_symbols(
        _lister(NEO4J_TREE), NEO4J_PATHS, [NodeType.LABEL, NodeType.PROPERTY]
    )
    assert names(symbols) == ["Person", "Person.name", "ACTED_IN.roles"]


async def test_walk_stops_at_the_list_cap_and_says_so():
    with patch("grannos.explore_symbols.MAX_SYMBOL_LIST_CALLS", 3):
        symbols, truncated = await walk_symbols(
            _lister(PG_TREE), PG_PATHS, [NodeType.TABLE, NodeType.COLUMN]
        )
    assert truncated
    assert names(symbols) == [
        "public.users",
        "public.user_stats",
        "app.users",
    ]


async def test_walk_of_no_types_lists_nothing():
    calls: list[list[str]] = []
    symbols, truncated = await walk_symbols(_lister(PG_TREE, calls), PG_PATHS, [])
    assert (symbols, truncated, calls) == ([], False, [])


def test_cap_keeps_the_first_symbols_and_says_so():
    symbols = [
        ExploreSymbol(path=[str(i)], name=str(i), type=NodeType.TABLE) for i in range(5)
    ]
    with patch("grannos.explore_symbols.MAX_SYMBOLS", 3):
        assert cap_symbols(symbols) == (symbols[:3], True)


def test_cap_leaves_a_small_index_whole():
    symbols = [ExploreSymbol(path=["t"], name="t", type=NodeType.TABLE)]
    assert cap_symbols(symbols) == (symbols, False)
