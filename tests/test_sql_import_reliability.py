"""Imports must load the given dataset and must not hide damaged data."""
from __future__ import annotations

import io
import sys
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.exceptions import SqlServerImportError, ValidationError
from src.tools.sql import sql_server_import as ssi
from src.tools.sql._import_common import check_load_files, make_output_safe, rebase_load_paths
from src.tools.sql.dialect import PostgresDialect, SqlServerDialect
from src.tools.sql.schema_model import PrimaryKey, select_sections
from src.tools.sql.view_sql import PASS_THROUGH_VIEWS
from src.utils.static_schemas import STATIC_SCHEMAS

pyodbc = pytest.importorskip("pyodbc")


@pytest.fixture
def dataset(tmp_path):
    run = tmp_path / "Bob's copy"
    for name in ("dimensions/stores.csv", "facts/sales/sales_chunk0001.csv"):
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text("a\n1\n", encoding="utf-8")
    return run


@pytest.mark.parametrize("original", [
    r"D:\old\facts\run", "/home/me/dimensions/run", r"\\server\share\run",
])
@pytest.mark.parametrize("prefix", ["BULK INSERT [Sales]\nFROM N'", 'COPY "public"."Sales" FROM \''])
def test_moved_dataset_loads_its_own_files(dataset, original, prefix):
    sep = "/" if "/" in original else "\\"
    script = f"{prefix}{original}{sep}facts{sep}sales{sep}sales_chunk0001.csv' WITH (x);"
    expected = str((dataset / "facts" / "sales" / "sales_chunk0001.csv").resolve()).replace("'", "''")
    assert rebase_load_paths(script, dataset) == f"{prefix}{expected}' WITH (x);"


@pytest.mark.parametrize("server_dir, expected", [
    ("/data/my run/", "/data/my run/facts/sales/sales_chunk0001.csv"),
    (r"\\pc\Bob's share", r"\\pc\Bob''s share\facts\sales\sales_chunk0001.csv"),
])
def test_server_can_see_the_dataset_under_another_path(dataset, server_dir, expected):
    script = r"BULK INSERT [Sales] FROM N'D:\old\facts\sales\sales_chunk0001.csv' WITH (x);"
    assert rebase_load_paths(script, dataset, server_dir) == f"BULK INSERT [Sales] FROM N'{expected}' WITH (x);"
    with pytest.raises(FileNotFoundError):  # still looked up on this machine
        rebase_load_paths(script.replace("0001", "0002"), dataset, server_dir)


@pytest.mark.parametrize("header, problem", [
    ("UnitPrice,NetPrice", None), ("NetPrice,UnitPrice", "in another order"), ("UnitPrice", "different"),
])
@pytest.mark.parametrize("create, load", [
    ("CREATE TABLE [dbo].[Sales] (\n    [UnitPrice] DECIMAL(8, 2),\n    [NetPrice] DECIMAL(8, 2)\n);",
     "BULK INSERT [Sales]\nFROM N"),
    ('CREATE TABLE "public"."sales" (\n    "unit_price" DECIMAL(8, 2),\n    "net_price" DECIMAL(8, 2)\n);',
     'COPY "public"."sales"\nFROM '),
])
def test_files_with_other_columns_than_their_table_are_refused(dataset, create, load, header, problem):
    (dataset / "facts/sales/sales_chunk0001.csv").write_text(f"{header}\n1,2\n", encoding="utf-8")
    scripts = [f"-- Sales\n{load}'/old/facts/sales/sales_chunk0001.csv' WITH (x);"], [create]
    if problem is None:
        check_load_files(*scripts, dataset)
    else:
        with pytest.raises(ValidationError, match=f"sales_chunk0001.csv are {problem}.*table (S|s)ales"):
            check_load_files(*scripts, dataset)


def test_postgres_names_the_database_when_a_file_goes_missing_mid_import(dataset, monkeypatch):
    """The check before CREATE DATABASE passed, so a partial database exists."""
    from src.exceptions import PostgresImportError
    from src.tools.sql import postgres_import as pgi

    pytest.importorskip("psycopg")
    sql = dataset / "sql" / "postgres"
    for name, text in {
        "schema/01_create_dimensions.sql": 'CREATE TABLE "Stores" (a INT);',
        "load/01_copy_dims.sql": "COPY \"public\".\"Stores\" FROM '/x/dimensions/stores.csv' WITH (FORMAT csv);",
    }.items():
        (sql / name).parent.mkdir(parents=True, exist_ok=True)
        (sql / name).write_text(text, encoding="utf-8")

    def lose_file(*_args, **_kwargs):
        (dataset / "dimensions" / "stores.csv").unlink(missing_ok=True)

    import psycopg
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: MagicMock())
    monkeypatch.setattr(pgi, "_database_exists", lambda *a, **k: False)
    monkeypatch.setattr(pgi, "run_script_phase", lose_file)
    with pytest.raises(PostgresImportError, match=r"stores\.csv.*partially populated"):
        pgi.import_postgres(host="h", port=1, user="u", password="p", database="d", run_dir=dataset)


def test_missing_file_is_reported_not_taken_from_the_old_folder(dataset, tmp_path):
    old = tmp_path / "old" / "dimensions" / "plans.csv"
    old.parent.mkdir(parents=True)
    old.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="plans.csv"):
        rebase_load_paths(f"BULK INSERT [Plans] FROM N'{old}'", dataset)


def test_import_stops_before_creating_a_database_when_a_file_is_missing(dataset, monkeypatch):
    sql = dataset / "sql" / "sqlserver"
    (sql / "schema").mkdir(parents=True)
    (sql / "load").mkdir()
    (sql / "schema" / "01_create_dimensions.sql").write_text("CREATE TABLE [Plans] (a INT);", encoding="utf-8")
    (sql / "load" / "01_bulk_insert_dims.sql").write_text(
        "BULK INSERT [Plans]\nFROM N'C:\\x\\dimensions\\plans.csv'\nWITH (TABLOCK);", encoding="utf-8")
    monkeypatch.setattr(ssi.pyodbc, "connect", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(SqlServerImportError, match="plans.csv"):
        ssi.import_sql_server(server="s", database="d", run_dir=dataset, connection_string="x")


def test_unprintable_text_does_not_stop_an_import(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    make_output_safe()
    print("zł \u2192 ₹")
    sys.stdout.flush()
    assert raw.getvalue().rstrip() == b"z? ? ?"


def test_failed_verification_is_shown_on_an_ansi_pipe(monkeypatch):
    class Cursor:
        description = None

        def execute(self, *_):
            pass

        def fetchone(self):
            return (2, 1, 1, 0, "ISSUES FOUND")

        def fetchall(self):
            return [("Keys", "c", "Orphans", "Sales without a product", "FAIL", "3")]

        def __init__(self):
            self.sets = [True, False]

        def nextset(self):
            return self.sets.pop(0)

    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))  # strict
    ssi._run_verify(Cursor())
    sys.stdout.flush()
    text = raw.getvalue().decode("cp1252")
    assert "Sales without a product" in text and "1 failed" in text


def test_every_untrusted_constraint_is_checked_and_failures_are_named():
    class Cursor:
        description = None
        ran: list[str] = []

        def execute(self, sql):
            self.ran.append(sql)
            if "FK_Bad" in sql:
                raise pyodbc.IntegrityError("23000", "conflicted with FK_Bad")

        def fetchall(self):
            return [("dbo", "Sales", "FK_Bad"), ("dbo", "Odd]name", "CK_Good")]

        def nextset(self):
            return False

    failed = ssi._check_loaded_constraints(Cursor())
    assert failed == ["FK_Bad on Sales: conflicted with FK_Bad"]
    assert Cursor.ran[1:] == [
        "ALTER TABLE [dbo].[Sales] WITH CHECK CHECK CONSTRAINT [FK_Bad]",
        "ALTER TABLE [dbo].[Odd]]name] WITH CHECK CHECK CONSTRAINT [CK_Good]",
    ]


def test_driver_prefixes_and_follow_up_messages_are_left_out():
    error = pyodbc.IntegrityError("23000", (
        "[23000] [Microsoft][ODBC Driver 18 for SQL Server][SQL Server]A duplicate key was found. "
        "The duplicate key value is (1). (1505) (SQLExecDirectW); [23000] [Microsoft][ODBC Driver 18 for "
        "SQL Server][SQL Server]Could not create constraint or index. See previous errors. (1750)"))
    assert ssi._sql_reason(error) == (
        "A duplicate key was found. The duplicate key value is (1). (1505)")


def test_damaged_data_fails_the_import():
    ssi._raise_for_problems("db", [])
    with pytest.raises(SqlServerImportError, match="PK_Sales on Sales"):
        ssi._raise_for_problems("db", ["not restored: PK_Sales on Sales"])


@pytest.mark.parametrize("mode", ["sales", "sales_order", "both"])
def test_returns_keys_exist_in_every_mode(mode):
    items = [c for _, s in select_sections(mode, budget_enabled=True, inventory_enabled=True) for c in s]
    names = [c.name for c in items]
    assert len(names) == len(set(names))
    assert {"PK_Returns", "FK_Returns_Dates_ReturnDate", "FK_Returns_ReturnReason"} <= set(names)
    reason_key = next(c.name for c in items if isinstance(c, PrimaryKey) and c.table == "ReturnReason")
    assert names.index(reason_key) < names.index("FK_Returns_ReturnReason")


def test_every_published_dimension_has_a_view():
    own_views = {"Sales", "OrderHeader", "OrderDetail", "Returns", "Stores", "Employees", "EmployeeStoreAssignments"}
    assert set(STATIC_SCHEMAS) - own_views <= set(PASS_THROUGH_VIEWS)


def test_text_outside_the_code_page_is_stored_as_unicode():
    """Every source list with accents or symbols feeds an NVARCHAR column."""
    from src.defaults import CURRENCY_SYMBOL_MAP
    from src.dimensions.geography import FALLBACK_ROWS

    specs = {(t, c): spec for t, cols in STATIC_SCHEMAS.items() for c, spec in cols}
    catalog = pd.read_parquet("data/contoso_products/products.parquet")
    sources = {("Products", c): catalog[c] for c in catalog if ("Products", c) in specs}
    sources["ProductSubcategory", "Subcategory"] = pd.read_parquet(
        "data/contoso_products/product_subcategory.parquet")["Subcategory"]
    sources["Currency", "CurrencySymbol"] = list(CURRENCY_SYMBOL_MAP.values())
    for i, c in enumerate(("City", "State", "Country")):
        sources["Geography", c] = [row[i] for row in FALLBACK_ROWS]
    accented = {k for k, values in sources.items() if not all(str(v).isascii() for v in values)}
    assert len(accented) >= 7
    for key in accented:
        assert SqlServerDialect().render_type(specs[key]).startswith("NVARCHAR("), key
        assert PostgresDialect().render_type(specs[key]).startswith("VARCHAR("), key
