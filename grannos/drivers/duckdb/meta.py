"""Capabilities of the DuckDB driver, importable without its client package."""

from ...protocol import DriverParam, Language, ParamType
from ..base import DriverMeta


class DuckDBMeta(DriverMeta):
    """What the DuckDB driver advertises in ``capabilities`` and ``driver.help``."""

    REQUIRES = ("duckdb",)

    LABEL = "DuckDB"

    LANGUAGES = [Language.SQL]

    PARAMS: list[DriverParam] = [
        DriverParam(
            key="database",
            type=ParamType.STRING,
            label="Database file path or :memory:",
            required=False,
            default=":memory:",
        ),
    ]

    HELP: str = """\
## DuckDB

Standard SQL. DuckDB's SQL dialect also reads files directly:

```sql
SELECT * FROM read_parquet('/path/to/file.parquet')
SELECT * FROM read_csv('/path/to/file.csv', header = true)
SELECT * FROM 'glob/**/*.parquet'
```

**Create a table from a CSV file:**

```sql
CREATE TABLE users AS SELECT * FROM read_csv('/path/to/users.csv', header = true)
CREATE TABLE users AS SELECT * FROM '/path/to/users.csv'   -- reader inferred from the extension
COPY users FROM '/path/to/users.csv' (FORMAT csv, HEADER)  -- into an existing table
```

Column names and types are auto-detected. Pass
`columns = {'id': 'INTEGER', 'name': 'VARCHAR'}` to `read_csv` to declare
them yourself, or `delim`/`quote`/`skip` to override the dialect it sniffs.

**Comments:** `--` to the end of the line, and `/* ... */`.

**Query parameters:** grannos.nvim fills in `{{name}}` placeholders when the
query runs, through a form, and sends the values as bind parameters
(`?` here), never spliced into the text, so they need no quoting.

- `{{name}}` — a single value. Every occurrence of the same name gets the
  same value.
- `{{name[]}}` — a list, expanded to one bind per item so it can stand in
  an `IN (...)`. Its field takes one item per line; an empty list binds
  `NULL`, so `IN ({{xs[]}})` matches nothing instead of failing.

A comment line starting with a placeholder declares it: the text after it
describes the field, and a trailing `= a | b | c` lists the values the form
offers.

```sql
-- {{status}}: Order status = active | shipped | cancelled
-- {{customers[]}}: Customer ids
SELECT * FROM orders
WHERE status = {{status}} AND customer_id IN ({{customers[]}})
```

Every value is bound as text and converted to the type of the column it is
compared with. A placeholder inside a string literal, a quoted identifier or
a comment is left as written, and one name cannot be both a value and a list.

**Resources:**

```
(root)
└── <schema>
    └── <table|view>
        ├── columns       → name, type
        ├── indices       → index name
        └── foreign_keys  → "col → ref_table.ref_col"
```
"""
