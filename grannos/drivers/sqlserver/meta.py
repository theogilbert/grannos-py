"""Capabilities of the SQL Server driver, importable without its client package."""

from ...protocol import DriverParam, DriverParamChoice, Language, ParamType
from ..base import DriverMeta


class SQLServerMeta(DriverMeta):
    """What the SQL Server driver advertises in ``capabilities`` and ``driver.help``."""

    REQUIRES = ("mssql_python",)

    LABEL = "SQL Server"

    LANGUAGES = [Language.SQL]

    PARAMS: list[DriverParam] = [
        DriverParam(key="host", type=ParamType.STRING, label="Host"),
        DriverParam(key="port", type=ParamType.INTEGER, label="Port", default=1433),
        DriverParam(key="database", type=ParamType.STRING, label="Database"),
        DriverParam(key="user", type=ParamType.STRING, label="User"),
        DriverParam(
            key="applicationIntent",
            type=ParamType.ENUM,
            label="Application Intent",
            choices=[
                DriverParamChoice(value="READ_WRITE", label="READ_WRITE"),
                DriverParamChoice(value="READ_ONLY", label="READ_ONLY"),
            ],
        ),
        DriverParam(
            key="password",
            type=ParamType.STRING,
            label="Password",
            secret=True,
            required=False,
        ),
    ]

    HELP: str = """\
## SQL Server

**Queries:** Standard T-SQL.

```sql
SELECT * FROM dbo.orders WHERE status = 'open'
SELECT o.id, c.name FROM dbo.orders o JOIN dbo.customers c ON c.id = o.customer_id
INSERT INTO dbo.orders (customer_id, status) VALUES (1, 'open')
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
└── <schema>
    └── <table|view>
        ├── columns      → name, data type
        └── indices      → name, type (e.g. CLUSTERED)
```

System schemas (`sys`, `INFORMATION_SCHEMA`, `guest`, `db_*`) are hidden.

Describing a table or view returns full column metadata (name, type,
nullability, default).
"""
