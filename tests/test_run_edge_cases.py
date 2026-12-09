"""Whole runs at the edges: hardly any sales, no returns, customer tier changes."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest
import yaml

from src.engine.runners.pipeline_runner import run_pipeline
from src.facts.inventory import runner as inventory_runner
from src.facts.sales.sales import _design_order_id_space
from src.tools.sql._import_common import check_load_files
from src.versioning import version_store
from tests import sales_gen


@pytest.fixture
def generate(tmp_path, monkeypatch):
    """Run the pipeline in *tmp_path*; returns the packaged dataset folder."""
    monkeypatch.setattr(version_store, "VERSION_DIR", tmp_path / "versions")
    # A private copy: building rates may extend the shared master file.
    master = tmp_path / "fx_master.parquet"
    shutil.copyfile(sales_gen.REPO_ROOT / "data/exchange_rates_master/fx_master.parquet", master)

    def run(change, **size):
        cfg = sales_gen.small_config(
            dims_dir=tmp_path / "dims", scratch_dir=tmp_path / "scratch", final_dir=tmp_path / "final",
            workers=1, chunk_size=12_000, **size,
        )
        cfg["exchange_rates"]["master_file"] = str(master)
        change(cfg)
        paths = tmp_path / "config.yaml", tmp_path / "models.yaml"
        for path, content in zip(paths, (cfg, sales_gen.models_config())):
            path.write_text(yaml.safe_dump(content), encoding="utf-8")
        run_pipeline(config_path=str(paths[0]), models_config_path=str(paths[1]))
        return next((tmp_path / "final").iterdir())

    return run


@pytest.mark.parametrize("file_format", ["parquet", "csv", "deltaparquet"])
@pytest.mark.parametrize("rows, return_rate", [(1, 0.05), (60, 0)])
def test_tiny_run_with_every_table_finishes(generate, file_format, rows, return_rate):
    def change(cfg):
        cfg["sales"]["file_format"] = file_format
        for section in ("returns", "budget", "inventory", "subscriptions", "wishlists", "complaints"):
            cfg[section]["enabled"] = True
        cfg["returns"]["return_rate"] = return_rate

    facts = generate(change, total_rows=rows, customers=50) / "facts"
    names = {p.stem for p in facts.rglob("*")}
    assert any(n.startswith("returns") for n in names), names
    assert any(n.startswith("inventory_snapshot") for n in names), names
    if file_format == "parquet":
        assert len(pd.read_parquet(facts / "sales.parquet")) == rows
        stock = pd.read_parquet(facts / "inventory_snapshot.parquet")
        assert str(stock["QuantityOnHand"].dtype) == "int32"


@pytest.mark.parametrize("file_format", ["parquet", "csv", "deltaparquet"])
def test_run_too_short_to_stock_anything_has_an_inventory_table(generate, monkeypatch, file_format):
    # The parallel path, with every chunk returning no rows.
    monkeypatch.setattr(inventory_runner, "_PARALLEL_THRESHOLD", 1)
    monkeypatch.setattr(inventory_runner, "cpu_count", lambda: 4)

    def change(cfg):
        cfg["sales"]["file_format"] = file_format
        cfg["sales"]["advanced"]["workers"] = 2
        cfg["inventory"]["enabled"] = True
        # Stock points open only after sales in 12 of 12 months. In the first
        # two months at most two are observed, and the ten or eleven months
        # before the data count as certain sales only when a stock point
        # expects about 20 units a month or more, far above this small run.
        cfg["inventory"].setdefault("stocking", {})["activation_demand_months"] = 12
        cfg["defaults"]["dates"] = {"start": "2023-01-01", "end": "2023-02-28"}

    facts = generate(change, total_rows=200, customers=50) / "facts"
    found = [p for p in facts.rglob("*") if p.stem.startswith("inventory_snapshot")]
    assert found
    if file_format == "parquet":
        assert len(pd.read_parquet(found[0])) == 0


@pytest.mark.parametrize("sales_output", ["sales", "sales_order", "both"])
def test_csv_columns_are_in_the_order_of_the_sql_tables(generate, sales_output):
    def change(cfg):
        cfg["sales"].update(file_format="csv", sales_output=sales_output)
        for section in ("returns", "budget", "inventory", "subscriptions", "wishlists", "complaints"):
            cfg[section]["enabled"] = True
        cfg["subscriptions"]["generate_bridge"] = True
        cfg["products"]["scd2"]["enabled"] = cfg["customers"]["scd2"]["enabled"] = True

    folder = generate(change, total_rows=2_000, customers=200)
    for dialect in ("sqlserver", "postgres"):
        load, create = (
            [p.read_text(encoding="utf-8") for p in (folder / "sql" / dialect).rglob(pattern)]
            for pattern in ("load/*.sql", "0[12]_create_[df]*.sql")
        )
        assert load and len(create) == 2
        check_load_files(load, create, folder)


def test_order_numbers_leave_room_for_a_busy_day():
    days = pd.date_range("2021-01-01", "2025-12-31").to_numpy()
    for rows, chunks in ((1, 1), (60, 1), (2_000, 4), (50_000, 10)):
        per_chunk, stride, wide = _design_order_id_space(days, rows, chunks)
        assert per_chunk >= min(rows, 32)
        assert stride == per_chunk * chunks and not wide


def test_loyalty_promotions_need_a_tier_on_the_order_date(generate):
    def change(cfg):
        cfg["customers"]["scd2"].update(enabled=True, change_rate=0.9)
        cfg["promotions"]["annual_rates"]["loyalty"] = 12

    folder = generate(change, total_rows=12_000, customers=500)
    customers = pd.read_parquet(folder / "dimensions" / "customers.parquet")
    tiers = customers.groupby("CustomerID")["LoyaltyTierKey"]
    assert ((tiers.min() == 0) & (tiers.max() > 0)).any()

    promotions = pd.read_parquet(folder / "dimensions" / "promotions.parquet")
    loyalty = promotions.loc[promotions["PromotionType"] == "Loyalty Exclusive", "PromotionKey"]
    sales = pd.read_parquet(folder / "facts" / "sales.parquet")
    sales = sales[sales["PromotionKey"].isin(loyalty)].merge(customers[["CustomerKey", "LoyaltyTierKey"]])
    assert len(sales) > 100
    assert (sales["LoyaltyTierKey"] > 0).all()


def test_parallel_wishlists_use_the_customer_version_of_their_date(generate, monkeypatch):
    from src.facts.wishlists import runner as wishlist_runner

    monkeypatch.setattr(wishlist_runner, "WISHLIST_PARALLEL_THRESHOLD", 1)
    monkeypatch.setattr(wishlist_runner, "cpu_count", lambda: 4)
    calls = []
    run_parallel = wishlist_runner._run_parallel

    def spy(**kwargs):
        calls.append(1)
        return run_parallel(**kwargs)

    monkeypatch.setattr(wishlist_runner, "_run_parallel", spy)

    def change(cfg):
        cfg["sales"]["advanced"]["workers"] = 2
        cfg["wishlists"]["enabled"] = True
        cfg["customers"]["scd2"]["enabled"] = True

    folder = generate(change, total_rows=4_000, customers=300)
    dims = {p.stem.lower(): p for p in (folder / "dimensions").rglob("*.parquet")}
    customers = pd.read_parquet(dims["customers"])
    assert customers["CustomerID"].duplicated().any(), "no customer history to test"
    wishlists = next(p for p in (folder / "facts").rglob("*.parquet") if "wishlist" in p.stem.lower())
    rows = pd.read_parquet(wishlists).merge(
        customers[["CustomerKey", "CustomerID", "EffectiveStartDate", "EffectiveEndDate"]],
        on="CustomerKey", how="left",
    )
    assert rows["CustomerID"].notna().all()
    added = pd.to_datetime(rows["AddedDate"])
    assert calls, "the parallel path did not run"
    # Each row carries the version valid on its date (the first one before it).
    later = added > pd.to_datetime(rows["EffectiveEndDate"])
    first_start = customers.groupby("CustomerID")["EffectiveStartDate"].min()
    first = rows["EffectiveStartDate"].eq(rows["CustomerID"].map(first_start))
    earlier = (added < pd.to_datetime(rows["EffectiveStartDate"])) & ~first
    assert not later.any(), rows[later].head()
    assert not earlier.any(), rows[earlier].head()
    assert (~first).any(), "no row uses a later customer version"
