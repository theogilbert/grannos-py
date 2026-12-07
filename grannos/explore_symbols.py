"""Listing every searchable symbol of a connection, backing ``explore.symbols``.

A client offering "find by name" wants every symbol up front so it can filter
them as the user types, without one round trip per keystroke. Each symbol
carries its describe-path, to reveal it in the tree, and a dotted name built
from that path (``public.users.email``) to show and match against.

Which kinds of node are symbols is the driver's ``SYMBOL_TYPES``. A driver
whose catalog can list them in one query overrides ``explore_symbols``;
otherwise :func:`walk_symbols` lists them through the driver's ``FIND_PATHS``
templates, one ``explore_list`` per level. Either way the index is cached by
``CachingDriver``, and :func:`cap_symbols` bounds its size.
"""

import logging
from collections.abc import Iterable

from .explore_find import WILDCARD, ListFn
from .protocol import ExploreSymbol, NodeType

logger = logging.getLogger(__name__)

MAX_SYMBOL_LIST_CALLS = 2000
"""Cap on explore_list calls per walk. Higher than a find's cap, since a
listing has no name to stop at and touches every node of the indexed kinds
once; past it the walk stops and returns what it found, marked truncated."""

MAX_SYMBOLS = 100_000
"""Cap on the symbols one index returns, to bound the response for a huge
catalog. Drivers list entities before their fields, so the cut drops fields
first."""

Templates = dict[NodeType, list[list[str]]]


def symbol_name(path: list[str], template: list[str]) -> str:
    """Return the dotted name of the node at *path*, which *template* matches:
    its segments with the template's literal group names (``columns``,
    ``mappings``, …) left out."""
    return ".".join(seg for seg, t in zip(path, template, strict=True) if t == WILDCARD)


def make_symbol(
    templates: Templates, node_type: NodeType, path: list[str]
) -> ExploreSymbol:
    """Build the symbol for the node of *node_type* at *path*, naming it after
    the first of the driver's templates for that type that matches the path.
    For a driver override, which knows its paths but not their names."""
    for template in templates.get(node_type, []):
        if _matches(path, template):
            return ExploreSymbol(
                path=path, name=symbol_name(path, template), type=node_type
            )
    return ExploreSymbol(path=path, name=".".join(path), type=node_type)


def _matches(path: list[str], template: list[str]) -> bool:
    return len(path) == len(template) and all(
        t in (WILDCARD, seg) for seg, t in zip(path, template, strict=True)
    )


class _Truncated(Exception):
    """Raised inside a walk when its list budget runs out."""


async def walk_symbols(
    list_fn: ListFn, templates: Templates, types: Iterable[NodeType]
) -> tuple[list[ExploreSymbol], bool]:
    """List every node of *types* by expanding the driver's templates.

    Args:
        list_fn: Lists a path's children — the driver's own explore_list.
        templates: The driver's ``FIND_PATHS``.
        types: Kinds of node to list, in the order to list them.

    Returns:
        The symbols found, each path once, and whether the walk stopped early
        at :data:`MAX_SYMBOL_LIST_CALLS`.
    """
    symbols: list[ExploreSymbol] = []
    seen: set[tuple[str, ...]] = set()
    left = [MAX_SYMBOL_LIST_CALLS]
    listed: dict[tuple[str, ...], list] = {}

    async def children(path: list[str]):
        key = tuple(path)
        if key not in listed:
            if left[0] <= 0:
                raise _Truncated
            left[0] -= 1
            listed[key] = await list_fn(path)
        return listed[key]

    async def walk(kind: NodeType, template: list[str], prefix: list[str]) -> None:
        i = len(prefix)
        if template[i] != WILDCARD:
            if i == len(template) - 1:
                return  # a template ending in a literal names no node
            await walk(kind, template, [*prefix, template[i]])
            return
        for item in await children(prefix):
            if item.type == NodeType.GROUP:
                continue
            path = [*prefix, item.name]
            if i < len(template) - 1:
                await walk(kind, template, path)
            elif tuple(path) not in seen:
                seen.add(tuple(path))
                symbols.append(
                    ExploreSymbol(
                        path=path,
                        name=symbol_name(path, template),
                        type=_node_type(item.type, kind),
                    )
                )

    try:
        for kind in types:
            for template in templates.get(kind, []):
                await walk(kind, template, [])
    except _Truncated:
        logger.warning(
            f"explore.symbols: stopped after {MAX_SYMBOL_LIST_CALLS} list calls"
            f" with {len(symbols)} symbols"
        )
        return symbols, True
    return symbols, False


def _node_type(listed: str, declared: NodeType) -> NodeType:
    """The kind a listed node reports, where it is a known one, else the kind
    the template declared — field nodes often report their data type instead
    (``int4``), and a table template also yields views."""
    try:
        return NodeType(listed)
    except ValueError:
        return declared


def cap_symbols(symbols: list[ExploreSymbol]) -> tuple[list[ExploreSymbol], bool]:
    """Cut *symbols* to :data:`MAX_SYMBOLS`, saying whether anything was cut."""
    if len(symbols) <= MAX_SYMBOLS:
        return symbols, False
    logger.warning(f"explore.symbols: keeping {MAX_SYMBOLS} of {len(symbols)} symbols")
    return symbols[:MAX_SYMBOLS], True
