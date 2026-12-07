from collections.abc import Awaitable, Callable
from typing import Any

from .drivers.base import RowSource
from .protocol import LobPlaceholder, ReadResult, SpecialFloat


def flatten_docs(
    columns: list[str], rows: list[list[Any]], rows_total: int | None = None
) -> ReadResult:
    """Flatten rows where values may be nested dicts into a flat ReadResult.

    Dict values are recursively expanded with dot-notation column names.
    Columns absent in some rows are filled with None.
    rows_total defaults to len(rows) when omitted; pass it explicitly when the
    driver knows the full result set exceeds what was returned (e.g. ES hits).
    """
    if not rows:
        return ReadResult(
            columns=columns,
            rows=[],
            rows_total=rows_total if rows_total is not None else 0,
        )

    flattener = DocColumns()
    result_rows = flattener.rows([dict(zip(columns, row)) for row in rows])
    return ReadResult(
        columns=flattener.columns,
        rows=result_rows,
        rows_total=rows_total if rows_total is not None else len(result_rows),
    )


class DocColumns:
    """Flattens documents into rows on a column list that only ever grows.

    Nested dict values expand to dot-notation columns (lists of dicts to
    ``name[i]``), in first-seen order. Each call aligns its rows on every
    column seen so far, so rows from an earlier call are only short of the
    columns added since — the shape a paged document result needs.
    """

    def __init__(self) -> None:
        self.columns: list[str] = []
        self._seen: set[str] = set()

    def rows(self, docs: list[dict[str, Any]]) -> list[list[Any]]:
        """Flatten `docs` and return them as rows on :attr:`columns`."""
        flat_docs: list[dict[str, Any]] = []
        for doc in docs:
            flat: dict[str, Any] = {}
            for key, value in doc.items():
                for k, v in _flatten(key, value):
                    flat[k] = v
            for k in flat:
                if k not in self._seen:
                    self._seen.add(k)
                    self.columns.append(k)
            flat_docs.append(flat)
        return [[_to_str(flat.get(c)) for c in self.columns] for flat in flat_docs]


class DocRowSource(RowSource):
    """A document result read a page at a time, flattened as it is read.

    Args:
        pull: Reads up to n more documents, each a dict of top-level fields;
            empty at the end.
        release: Frees the open result; None if there is nothing to free.
        empty_columns: The columns to report if the result has no documents
            at all (e.g. a Cypher result's keys).
        rows_total: See :class:`~grannos.drivers.base.RowSource`.
    """

    def __init__(
        self,
        pull: Callable[[int], Awaitable[list[dict[str, Any]]]],
        release: Callable[[], Awaitable[None]] | None = None,
        *,
        empty_columns: list[str] | None = None,
        rows_total: int | None = None,
    ) -> None:
        self._flat = DocColumns()
        super().__init__(self._flat.columns, rows_total=rows_total)
        self._pull_docs = pull
        self._release_fn = release
        self._empty_columns = empty_columns or []

    async def _pull(self, n: int) -> list[list[Any]]:
        docs = await self._pull_docs(n)
        if not docs and not self.columns:
            self.columns.extend(self._empty_columns)
        return self._flat.rows(docs)

    async def _release(self) -> None:
        if self._release_fn is not None:
            await self._release_fn()


def _to_str(value: Any) -> Any:
    if value is None:
        return None
    # These are structured wire-protocol markers, not display strings — must
    # survive intact rather than being stringified into their Python repr, or
    # a client can no longer distinguish e.g. a LOB cell from a plain string.
    if isinstance(value, (LobPlaceholder, SpecialFloat)):
        return value
    if isinstance(value, list):
        return "{" + ", ".join(str(v) for v in value) + "}"
    return str(value)


def _flatten(prefix: str, value: Any) -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        pairs: list[tuple[str, Any]] = []
        for k, v in value.items():
            pairs.extend(_flatten(f"{prefix}.{k}", v))
        return pairs
    if isinstance(value, list) and any(isinstance(v, dict) for v in value):
        pairs = []
        for i, v in enumerate(value):
            pairs.extend(_flatten(f"{prefix}[{i}]", v))
        return pairs
    return [(prefix, value)]
