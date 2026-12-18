"""Capabilities of the SQLite driver, importable without its client package."""

from ...protocol import DriverParam, Language, ParamType
from ..base import DriverMeta


class SQLiteMeta(DriverMeta):
    """What the SQLite driver advertises in ``capabilities`` and ``driver.help``."""

    REQUIRES = ()

    LABEL = "SQLite"

    LANGUAGES = [Language.SQL]

    PARAMS: list[DriverParam] = [
        DriverParam(key="database", type=ParamType.STRING, label="Database file path"),
    ]

    HELP: str = """\
## SQLite

Standard SQL.

```sql
SELECT * FROM users WHERE age > 21
SELECT u.id, o.total FROM users u JOIN orders o ON o.user_id = u.id
INSERT INTO users (name, age) VALUES ('Alice', 30)
```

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
└── <table|view>
    ├── columns       → name, type
    ├── indices       → index name
    └── foreign_keys  → "col → ref_table.ref_col"
```

Describing a table or view returns full column metadata (name, type,
nullability, primary key flag).
"""
