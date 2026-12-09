"""Check a finished SQL Server import against the dataset it came from.

Counts the rows of every table the load scripts fill and compares each with the
records in its CSV files, looks up the dimension text with accents or symbols
(such as é or ₹) to see that it loaded unchanged, then runs the ``verify.RunAll``
scorecard. Exits 1 when a count or text differs or a check fails, so automated
runs (CI) can rely on the exit code; the importer itself only warns about
scorecard failures.

Takes the importer's connection options, e.g.::

    python scripts/sql/check_sql_server_import.py --server "localhost,1433" \\
        --database Sales --run-path generated_datasets/<run> \\
        --user sa --password-env --odbc-driver "ODBC Driver 18 for SQL Server" \\
        --trust-server-certificate
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from run_sql_server_import import build_connection_string  # noqa: E402
from src.tools.sql._import_common import (  # noqa: E402
    _LOAD_STATEMENT_RE,
    ordered_load_files,
    rebase_load_paths,
)
from src.tools.sql.sql_helpers import odbc_brace  # noqa: E402


def _csv_records(path: Path) -> int:
    """Data records in a CSV file: quoted line breaks stay inside one record."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return max(sum(1 for _ in csv.reader(handle)) - 1, 0)  # minus the header


def load_files(run_dir: Path) -> list[tuple[str, Path]]:
    """(table, CSV file) for every file the run's SQL Server load scripts load."""
    load_dir = Path(run_dir) / "sql" / "sqlserver" / "load"
    found: list[tuple[str, Path]] = []
    for script in ordered_load_files(load_dir):
        text = rebase_load_paths(script.read_text(encoding="utf-8"), Path(run_dir))
        for statement in _LOAD_STATEMENT_RE.finditer(text):
            found.append((statement["name"], Path(statement["path"].replace("''", "'"))))
    return found


def expected_row_counts(run_dir: Path) -> dict[str, int]:
    """Rows each table should hold, from the run's SQL Server load scripts."""
    counts: dict[str, int] = {}
    for table, path in load_files(run_dir):
        counts[table] = counts.get(table, 0) + _csv_records(path)
    return counts


def special_text(run_dir: Path, per_column: int = 20) -> dict[tuple[str, str], list[str]]:
    """Dimension values with characters beyond ASCII, a few per (table, column).

    These are the values a wrong file encoding garbles; ASCII text loads the
    same under any encoding, so it proves nothing.
    """
    samples: dict[tuple[str, str], list[str]] = {}
    for table, path in load_files(run_dir):
        if path.parent.name.lower() != "dimensions":
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for record in csv.DictReader(handle):
                for column, value in record.items():
                    if not value or value.isascii():
                        continue
                    values = samples.setdefault((table, column), [])
                    if len(values) < per_column and value not in values:
                        values.append(value)
    return samples


def text_differences(cursor, samples: dict[tuple[str, str], list[str]]) -> list[str]:
    """One line per sampled value that is not in its column exactly as in the CSV."""
    missing: list[str] = []
    for (table, column), values in samples.items():
        quoted = "[" + column.replace("]", "]]") + "]"
        for value in values:
            cursor.execute(f"SELECT COUNT_BIG(*) FROM {table} WHERE {quoted} = ?", value)
            if not cursor.fetchone()[0]:
                missing.append(f"{table}.{column}: {value!r} did not load as written")
    return missing


def count_differences(expected: dict[str, int], actual: dict[str, int]) -> list[str]:
    """One line per table whose row count is not the expected one."""
    return [
        f"{table}: {actual.get(table, 0):,} rows, expected {rows:,}"
        for table, rows in expected.items()
        if actual.get(table) != rows
    ]


def failed_checks(rows) -> list[str]:
    """Scorecard checks that neither passed nor are informational."""
    failed: list[str] = []
    for row in rows:
        suite, check, result, actual = row[0], row[2], row[4], row[5]
        line = f"[{suite}] {check} ({actual})"
        if result not in ("PASS", "INFO") and line not in failed:
            failed.append(line)
    return failed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--run-path", required=True, help="Dataset folder the import loaded")
    parser.add_argument("--user")
    parser.add_argument("--password")
    parser.add_argument("--password-env", action="store_true",
                        help="Read the password from SYNDATA_DB_PASSWORD")
    parser.add_argument("--trusted", action="store_true")
    parser.add_argument("--odbc-driver")
    parser.add_argument("--trust-server-certificate", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    import pyodbc

    expected = expected_row_counts(Path(args.run_path))
    samples = special_text(Path(args.run_path))
    conn_str = build_connection_string(args) + f"DATABASE={odbc_brace(args.database)};"
    with pyodbc.connect(conn_str, autocommit=True) as conn:
        cursor = conn.cursor()
        actual = {}
        for table in expected:  # names come from the generated load scripts
            cursor.execute(f"SELECT COUNT_BIG(*) FROM {table}")
            actual[table] = int(cursor.fetchone()[0])
        garbled = text_differences(cursor, samples)
        if cursor.execute("SELECT OBJECT_ID(N'verify.RunAll', N'P')").fetchone()[0] is None:
            failed = ["verify.RunAll is missing: import with --verify"]
        else:
            cursor.execute("EXEC verify.RunAll")
            failed = failed_checks(cursor.fetchall())

    problems = count_differences(expected, actual) + garbled + failed
    print(f"{len(expected)} tables, {sum(actual.values()):,} rows checked against the CSV files.")
    n_text = sum(len(values) for values in samples.values())
    print(f"{n_text} text values with accents or symbols checked in {len(samples)} columns.")
    for problem in problems:
        print(f"FAIL {problem}")
    print("Import check: " + ("FAILED" if problems else "all rows and checks match"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
