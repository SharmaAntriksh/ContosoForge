"""The post-import check script and the SQL Server for Linux workflow."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "sql-server-linux-import.yml"


@pytest.fixture(scope="module")
def check():
    path = _REPO_ROOT / "scripts" / "sql" / "check_sql_server_import.py"
    spec = importlib.util.spec_from_file_location("check_sql_server_import", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_run(root: Path) -> Path:
    run = root / "run"
    (run / "dimensions").mkdir(parents=True)
    (run / "facts" / "sales").mkdir(parents=True)
    load = run / "sql" / "sqlserver" / "load"
    load.mkdir(parents=True)
    # A quoted line break stays inside one record.
    (run / "dimensions" / "customers.csv").write_text(
        'CustomerKey,Address,City\n1,"12 Main St\nFlat 3",Zürich\n2,Elm Rd,Zürich\n',
        encoding="utf-8", newline="")
    (run / "facts" / "sales" / "sales_chunk_00000.csv").write_text(
        "SalesKey,Note\n1,₹\n2,\n", encoding="utf-8", newline="")
    (run / "facts" / "sales" / "sales_chunk_00001.csv").write_text(
        "SalesKey\n3\n", encoding="utf-8", newline="")
    old = "C:\\elsewhere\\old run"
    (load / "01_bulk_insert_dims.sql").write_text(
        f"BULK INSERT [Customers]\nFROM N'{old}\\dimensions\\customers.csv'\nWITH (FIRSTROW = 2);\n",
        encoding="utf-8")
    (load / "02_bulk_insert_facts.sql").write_text(
        "".join(
            f"BULK INSERT [Sales]\nFROM N'{old}\\facts\\sales\\{name}'\nWITH (FIRSTROW = 2);\n"
            for name in ("sales_chunk_00000.csv", "sales_chunk_00001.csv")
        ),
        encoding="utf-8")
    return run


def test_expected_counts_add_chunks_and_respect_quoted_line_breaks(check, tmp_path):
    counts = check.expected_row_counts(_write_run(tmp_path))
    assert counts == {"[Customers]": 2, "[Sales]": 3}


def test_special_text_samples_dimension_values_beyond_ascii(check, tmp_path):
    # ASCII text and fact files are left out; a repeated value is sampled once.
    assert check.special_text(_write_run(tmp_path)) == {("[Customers]", "City"): ["Zürich"]}


class _LookupCursor:
    def __init__(self, stored: set[str]):
        self.stored, self.sql, self._hit = stored, [], 0

    def execute(self, sql, value):
        self.sql.append(sql)
        self._hit = int(value in self.stored)
        return self

    def fetchone(self):
        return (self._hit,)


def test_text_differences_report_values_not_loaded_as_written(check):
    samples = {("[Products]", "Brand]x"): ["Nestlé", "L'Oréal"]}
    cursor = _LookupCursor({"Nestlé", "L'OrÃ©al"})
    assert check.text_differences(cursor, samples) == [
        "[Products].Brand]x: \"L'Oréal\" did not load as written"
    ]
    # Column names are bracket-quoted; values are passed as parameters.
    assert cursor.sql[0] == "SELECT COUNT_BIG(*) FROM [Products] WHERE [Brand]]x] = ?"


def test_count_differences_name_each_table_that_differs(check):
    expected = {"[Customers]": 2, "[Sales]": 3}
    assert check.count_differences(expected, {"[Customers]": 2, "[Sales]": 3}) == []
    assert check.count_differences(expected, {"[Customers]": 2, "[Sales]": 2}) == [
        "[Sales]: 2 rows, expected 3"
    ]


def test_failed_checks_ignore_passes_and_information(check):
    rows = [
        ("Sales", "Keys", "Orphans", "d", "PASS", "0"),
        ("Sales", "Keys", "Rows", "d", "INFO", "3"),
        ("Dates", "Range", "Gaps", "d", "FAIL", "2"),
        ("Dates", "Range", "Gaps", "d", "FAIL", "2"),
    ]
    assert check.failed_checks(rows) == ["[Dates] Gaps (2)"]


def _steps():
    doc = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    return doc, "\n".join(step.get("run", "") for step in doc["jobs"]["import"]["steps"])


def test_linux_workflow_loads_through_the_container_folder():
    doc, scripts = _steps()
    triggers = doc[True]  # PyYAML reads the key "on" as True
    assert "workflow_dispatch" in triggers
    assert "scripts/sql/**" in triggers["push"]["paths"]
    assert "mcr.microsoft.com/mssql/server:2025-latest" in scripts  # older Linux versions garble UTF-8
    assert ':/data:ro"' in scripts
    assert '--server-data-path "/data/$RUN_NAME"' in scripts
    assert scripts.count("--trust-server-certificate") == 2
    assert "scripts/sql/check_sql_server_import.py" in scripts


def test_linux_workflow_keeps_its_password_out_of_logs_and_commands():
    _doc, scripts = _steps()
    assert 'echo "::add-mask::$password"' in scripts
    assert "-e MSSQL_SA_PASSWORD " in scripts  # passed on from the environment
    assert "--password-env" in scripts
    assert not re.search(r"--password\s+\S", scripts)
    assert "${{" not in scripts
