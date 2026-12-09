"""Maintenance, verification and release tools (review part 14).

Pins the fixes for tools that run outside generation: the parquet and Delta
optimizers, Delta repartitioning, the relationship and workforce verifiers,
the release workflow and the generator launcher's config summary.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
deltalake = pytest.importorskip("deltalake")

from scripts import (  # noqa: E402
    helper_print_config_summary,
    optimize_delta,
    optimize_parquet,
    repartition_delta,
    verify_employee_store_sales,
    verify_model_relationships,
)

ROOT = Path(__file__).resolve().parents[1]


def _sales_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    days = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    price = np.round(rng.uniform(1, 2000, n), 2)
    discount = np.round(price * 0.1, 2)
    return pd.DataFrame({
        "OrderNumber": np.arange(1, n + 1, dtype=np.int64),
        "OrderDate": days.date,
        "ProductKey": rng.integers(1, 50, n).astype(np.int64),
        "UnitPrice": price,
        "DiscountAmount": discount,
        "NetPrice": np.round(price - discount, 2),
        "Year": days.year.astype(np.int16),
        "Month": days.month.astype(np.int16),
    })


def _write_delta(path: Path, df: pd.DataFrame, partition_by=None, mode="error") -> None:
    deltalake.write_deltalake(str(path), pa.Table.from_pandas(df, preserve_index=False),
                              partition_by=partition_by, mode=mode)


def _canonical(df: pd.DataFrame) -> pd.DataFrame:
    df = df[sorted(df.columns)].copy()
    for col in ("Year", "Month"):
        if col in df:
            df[col] = df[col].astype("int64")
    return df.sort_values(sorted(df.columns), ignore_index=True)


# ── optimize_parquet ────────────────────────────────────────────────


def test_optimize_parquet_skips_delta_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(optimize_parquet, "_MIN_SIZE", 0)
    table = tmp_path / "facts" / "sales"
    _write_delta(table, _sales_frame(), partition_by=["Year", "Month"])
    before = {p: p.read_bytes() for p in table.rglob("*.parquet")}

    skipped = optimize_parquet.optimize_dataset(tmp_path, in_place=True)

    assert skipped == len(before)
    assert {p: p.read_bytes() for p in table.rglob("*.parquet")} == before
    assert deltalake.DeltaTable(str(table)).to_pyarrow_table().num_rows == 400


def test_optimize_parquet_keeps_money_exact(tmp_path):
    src = tmp_path / "sales.parquet"
    df = _sales_frame().drop(columns=["OrderDate"])
    df["CreditScore"] = np.arange(len(df), dtype=np.float64) + 300  # whole numbers
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), src)

    out = tmp_path / "out.parquet"
    optimize_parquet.optimize_file(src, out)
    result = pq.read_table(out)

    types = dict(zip(result.schema.names, result.schema.types))
    for money in ("UnitPrice", "DiscountAmount", "NetPrice"):
        assert types[money] == pa.float64(), money
    assert types["CreditScore"] == pa.float32()  # narrowed only because it is lossless
    got = result.to_pandas().astype(df.dtypes.to_dict())
    pd.testing.assert_frame_equal(_canonical(got), _canonical(df))


def test_optimize_parquet_refuses_a_folder_inside_a_delta_table(tmp_path):
    table = tmp_path / "sales"
    _write_delta(table, _sales_frame(), partition_by=["Year"])
    partition = next(table.glob("Year=*"))
    before = {p: p.stat().st_size for p in partition.glob("*.parquet")}

    skipped = optimize_parquet.optimize_dataset(partition, in_place=True, row_group_size=10)

    assert skipped == len(before) > 0
    assert {p: p.stat().st_size for p in partition.glob("*.parquet")} == before
    assert deltalake.DeltaTable(str(table)).to_pyarrow_table().num_rows == 400


def test_optimize_parquet_output_folder_is_complete(tmp_path):
    for rel in ("dimensions/customers.parquet", "facts/sales.parquet"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"a": [1, 2, 3]}), path)

    optimize_parquet.optimize_dataset(tmp_path)  # every file is under the size limit

    copied = sorted(p.relative_to(tmp_path / "optimized").as_posix()
                    for p in (tmp_path / "optimized").rglob("*.parquet"))
    assert copied == ["dimensions/customers.parquet", "facts/sales.parquet"]


# ── repartition_delta ───────────────────────────────────────────────


def test_repartition_round_trip_through_none(tmp_path, monkeypatch):
    sales = tmp_path / "facts" / "sales"
    dates = tmp_path / "dimensions" / "dates"
    original = _sales_frame()
    _write_delta(sales, original, partition_by=["Year", "Month"])
    _write_delta(dates, pd.DataFrame({"Date": original["OrderDate"], "Year": original["Year"]}))

    for layout in ("none", "year", "year-month", "none", "year-month"):
        monkeypatch.setattr("sys.argv", ["repartition_delta", str(tmp_path), "--partition-by", layout])
        assert repartition_delta.main() == 0

    dt = deltalake.DeltaTable(str(sales))
    assert list(dt.metadata().partition_columns) == ["Year", "Month"]
    pd.testing.assert_frame_equal(_canonical(dt.to_pandas()), _canonical(original))
    # The Dates dimension has a Year column but is never repartitioned.
    assert list(deltalake.DeltaTable(str(dates)).metadata().partition_columns) == []

    # Not even when the folder passed is the dimensions folder itself.
    monkeypatch.setattr("sys.argv", ["repartition_delta", str(tmp_path / "dimensions"),
                                     "--partition-by", "year"])
    assert repartition_delta.main() == 0
    assert list(deltalake.DeltaTable(str(dates)).metadata().partition_columns) == []


def test_repartition_refuses_rows_without_year(tmp_path):
    sales = tmp_path / "facts" / "sales"
    df = _sales_frame(50)
    table = pa.Table.from_pandas(df, preserve_index=False)
    years = table.column("Year").to_pylist()
    years[0] = None
    table = table.set_column(table.schema.get_field_index("Year"), "Year",
                             pa.array(years, type=pa.int16()))
    deltalake.write_deltalake(str(sales), table)

    with pytest.raises(repartition_delta.PackagingError, match="no Year value"):
        repartition_delta.repartition_table(sales, ["Year"])

    dt = deltalake.DeltaTable(str(sales))
    assert list(dt.metadata().partition_columns) == []
    assert dt.to_pyarrow_table().num_rows == 50
    assert sorted(p.name for p in sales.parent.iterdir()) == ["sales"]


# ── optimize_delta ──────────────────────────────────────────────────


def test_optimize_delta_leaves_compact_tables_and_reports_history(tmp_path):
    table = tmp_path / "sales"
    df = _sales_frame()
    _write_delta(table, df, partition_by=["Year"])

    stats = optimize_delta.optimize_table(table, 256 * 1024 * 1024)
    assert not stats["compacted"] and not stats["history_removed"]
    assert deltalake.DeltaTable(str(table)).version() == 0

    _write_delta(table, df.head(10), partition_by=["Year"], mode="append")
    stats = optimize_delta.optimize_table(table, 256 * 1024 * 1024, keep_history=True)
    assert stats["compacted"] and not stats["history_removed"]
    # Kept history: the version before compaction is still readable.
    assert deltalake.DeltaTable(str(table), version=1).to_pyarrow_table().num_rows == 410

    # A later run without --keep-history removes it, although nothing merges.
    stats = optimize_delta.optimize_table(table, 256 * 1024 * 1024)
    assert not stats["compacted"] and stats["history_removed"]
    assert deltalake.DeltaTable(str(table)).to_pyarrow_table().num_rows == 410

    _write_delta(table, df.head(5), partition_by=["Year"], mode="append")
    stats = optimize_delta.optimize_table(table, 256 * 1024 * 1024)
    assert stats["compacted"] and stats["history_removed"]
    assert deltalake.DeltaTable(str(table)).to_pyarrow_table().num_rows == 415


# ── verify_model_relationships ──────────────────────────────────────


def test_relationship_sources_come_from_tmdl(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "OrderHeader.tmdl").write_text(
        'Source = FxReadParquetFile ( "facts\\order_header" )', encoding="utf-8")
    (tables / "Customer.tmdl").write_text(
        'Source = FxReadCSVFile ( "dimensions", "customers" ),', encoding="utf-8")
    (tables / "Budget.tmdl").write_text(
        'Source = FxReadCSVFile ( "facts\\budget_yearly\\", "budget_yearly" ),', encoding="utf-8")
    (tables / "Sales.tmdl").write_text(
        'Source = Folder.Files ( ContosoFolder & "\\facts\\sales" ),', encoding="utf-8")

    assert verify_model_relationships.table_sources(tables) == {
        "OrderHeader": "facts/order_header",
        "Customer": "dimensions/customers",
        "Budget": "facts/budget_yearly/budget_yearly",
        "Sales": "facts/sales",
    }


def test_relationship_date_keys_from_csv_compare_as_dates(tmp_path, monkeypatch):
    definition = tmp_path / "Model.SemanticModel" / "definition"
    (definition / "tables").mkdir(parents=True)
    (definition / "relationships.tmdl").write_text(
        "relationship r1\n\tfromColumn: Subscription.BillingStart\n"
        "\ttoColumn: Dates.Date\n", encoding="utf-8")
    (definition / "tables" / "Subscription.tmdl").write_text(
        'Source = FxReadCSVFile ( "facts", "subscriptions" ),', encoding="utf-8")
    (definition / "tables" / "Dates.tmdl").write_text(
        'Source = FxReadCSVFile ( "dimensions", "dates" ),', encoding="utf-8")
    for rel, frame in (
        ("facts/subscriptions.csv", pd.DataFrame({"BillingStart": ["2024-01-02", "2024-01-03"]})),
        ("dimensions/dates.csv", pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=5)})),
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(tmp_path / rel, index=False)

    monkeypatch.setattr(verify_model_relationships, "fails", [])
    monkeypatch.setattr("sys.argv", ["verify", str(tmp_path)])
    assert verify_model_relationships.main() == 0


def test_relationship_reader_handles_csv_parts(tmp_path):
    folder = tmp_path / "facts" / "sales"
    folder.mkdir(parents=True)
    pd.DataFrame({"K": [1, 2]}).to_csv(folder / "sales_chunk0000.csv", index=False)
    pd.DataFrame({"K": [3]}).to_csv(folder / "sales_chunk0001.csv", index=False)
    (tmp_path / "dimensions").mkdir()
    pd.DataFrame({"K": [9]}).to_csv(tmp_path / "dimensions" / "stores.csv", index=False)

    assert verify_model_relationships.read_table(tmp_path, "facts/sales")["K"].tolist() == [1, 2, 3]
    assert verify_model_relationships.read_table(tmp_path, "dimensions/stores")["K"].tolist() == [9]
    assert verify_model_relationships.read_table(tmp_path, "dimensions/missing") is None


# ── verify_employee_store_sales ─────────────────────────────────────


def test_configured_sales_roles_come_from_packaged_config(tmp_path):
    assert verify_employee_store_sales._configured_sales_roles(tmp_path) == [
        "Sales Associate", "Online Sales Representative",
    ]
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").write_text(
        "employees:\n  store_assignments:\n    primary_sales_role: Cashier\n", encoding="utf-8")
    assert verify_employee_store_sales._configured_sales_roles(tmp_path)[0] == "Cashier"


def test_wrongly_flagged_seller_is_reported():
    employees = pd.DataFrame({
        "EmployeeKey": [1, 2, 3],
        "Title": ["Sales Associate", "Stock Clerk", "Online Sales Representative"],
        # Employee 2 is flagged as a salesperson although the role is not a sales role.
        "IsSalesperson": [True, True, True],
    })
    verify_employee_store_sales.results.clear()

    verify_employee_store_sales._check_sales_roles(
        pd.Series([1, 2, 3, 2]), employees,
        ["Sales Associate", "Online Sales Representative"], "Sales",
    )

    by_name = {r.name: r for r in verify_employee_store_sales.results}
    assert not by_name["Sellers hold a sales role"].passed
    assert "2 sale(s)" in by_name["Sellers hold a sales role"].message
    assert not by_name["IsSalesperson matches the configured sales roles"].passed
    verify_employee_store_sales.results.clear()


# ── release workflow ────────────────────────────────────────────────


def test_release_workflow_skips_non_release_milestones():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/release-from-milestone.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["release"]["steps"]
    for step in steps:
        # Event and step values reach the shell only through env variables.
        assert "${{" not in step.get("run", ""), step["name"]
    vars_index = next(i for i, s in enumerate(steps) if s.get("id") == "vars")
    assert "MILESTONE_TITLE" in steps[vars_index]["env"]
    for step in steps[vars_index + 1:]:
        assert step.get("if") == "steps.vars.outputs.release == 'true'", step["name"]


# ── run_generator.ps1 config summary ────────────────────────────────


def test_config_summary_shows_effective_values(capsys):
    from src.engine.config.config import load_config

    assert helper_print_config_summary.main(["helper", str(ROOT / "config.yaml")]) == 0
    summary = json.loads(capsys.readouterr().out)
    cfg = load_config(ROOT / "config.yaml")
    assert summary["sales"]["total_rows"] == cfg.sales.total_rows is not None
    assert summary["sales"]["chunk_size"] == cfg.sales.chunk_size is not None
    assert summary["dimensions"] == {
        "customers": cfg.customers.total_customers,
        "stores": cfg.stores.num_stores,
        "products": cfg.products.num_products,
    }
    assert None not in summary["dimensions"].values()


def test_launcher_python_minimum_matches_project():
    requires = re.search(r'requires-python\s*=\s*">=(\d+\.\d+)"',
                         (ROOT / "pyproject.toml").read_text(encoding="utf-8")).group(1)
    for script in ("run_generator.ps1", "_common.ps1", "check_python.ps1"):
        text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
        found = set(re.findall(r'\[version\]\s*\$?\w*\s*=?\s*["\'](\d+\.\d+)["\']', text))
        assert found == {requires}, (script, found)


def test_label_workflow_works_for_forks_without_running_their_code():
    text = (ROOT / ".github" / "workflows" / "sync-issue-labels-to-pr.yml").read_text(encoding="utf-8")
    assert re.search(r"^on:\s*\n\s+pull_request_target:", text, re.M)
    # The write token must never meet code from the pull request.
    assert "actions/checkout" not in text
    assert "github.event.pull_request.head" not in text
    assert not re.search(r"\$\{\{[^}]*\}\}", text.split("script: |", 1)[1])
