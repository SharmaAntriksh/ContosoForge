"""Contracts for the generator realism experiment tooling (scripts/realism).

These tests run no pipeline. They pin the isolation guarantees (no work
directory inside the repository, no deletion of unmarked folders, every
configured output path redirected), the experiment definitions behind the
stored results, and the metric formulas on small hand-built frames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.realism.common import (
    REPO_ROOT,
    RUN_MARKER,
    IsolationError,
    apply_overrides,
    check_work_dir,
    default_work_root,
    isolated_config,
    parse_sets,
    reset_run_dir,
)
from scripts.realism.inventory_ablation import demand_from_snapshot, replay_config
from scripts.realism.metrics import (
    clearance_stock_share,
    days_per_period,
    inventory_metrics,
    sales_metrics,
)
from scripts.realism.promotion_counterfactuals import apply_variant, holiday_midpoints
from scripts.realism.sensitivity_matrix import matrix_specs


# ── isolation ───────────────────────────────────────────────────────


@pytest.mark.parametrize("inside", ["", "data", "generated_datasets", "data/versioning", "scratch/x"])
def test_work_dir_inside_repo_is_refused(inside):
    with pytest.raises(IsolationError):
        check_work_dir(REPO_ROOT / inside)


def test_default_work_root_is_outside_repo():
    assert check_work_dir(default_work_root())


def test_reset_refuses_unmarked_existing_dir(tmp_path):
    target = tmp_path / "user_folder"
    target.mkdir()
    (target / "keep.txt").write_text("x")
    with pytest.raises(IsolationError):
        reset_run_dir(target)
    assert (target / "keep.txt").exists()


def test_reset_recreates_marked_dir(tmp_path):
    target = reset_run_dir(tmp_path / "run")
    (target / "old.txt").write_text("x")
    reset_run_dir(target)
    assert (target / RUN_MARKER).exists()
    assert not (target / "old.txt").exists()


def test_isolated_config_redirects_every_output(tmp_path):
    cfg = isolated_config(tmp_path, {"defaults.seed": 7, "scale.products.catalog": "contoso"})
    paths = [
        cfg["sales"]["parquet_folder"],
        cfg["sales"]["out_folder"],
        cfg["defaults"]["final_output"],
        cfg["exchange_rates"]["master_file"],
    ]
    for p in paths:
        assert str(tmp_path) in p
    assert cfg["sales"]["file_format"] == "parquet"
    assert cfg["sales"]["quality_report"] is False
    assert cfg["defaults"]["seed"] == 7
    assert cfg["scale"]["products"]["rows"] == 2517


def test_explicit_products_rows_override_wins(tmp_path):
    cfg = isolated_config(tmp_path, {"scale.products.rows": 2500})
    assert cfg["scale"]["products"]["rows"] == 2500


def test_parse_sets_types_values_without_json_quoting():
    assert parse_sets(["defaults.seed=42", "scale.products.catalog=contoso", "x.flag=true"]) == {
        "defaults.seed": 42, "scale.products.catalog": "contoso", "x.flag": True}
    with pytest.raises(ValueError):
        parse_sets(["no-equals-sign"])


def test_apply_overrides_dotted_paths():
    cfg = {"a": {"b": 1}}
    apply_overrides(cfg, {"a.b": 2, "a.c.d": 3, "e": 4})
    assert cfg == {"a": {"b": 2, "c": {"d": 3}}, "e": 4}
    with pytest.raises(ValueError):
        apply_overrides(cfg, {"a.b.x": 1})


# ── experiment definitions ──────────────────────────────────────────


def test_matrix_specs_match_stored_results():
    specs = matrix_specs()
    names = [n for n, _, _ in specs]
    assert len(names) == 45 and len(set(names)) == 45
    groups = pd.Series([g for _, g, _ in specs]).value_counts().to_dict()
    assert groups == {"P": 12, "S": 12, "T": 13, "V": 2, "D": 3, "C": 2, "I": 1}
    # One axis at a time: promotions-only specs pin the base seed and vice versa.
    for name, group, ov in specs:
        if group == "P":
            assert ov["defaults.seed"] == 42 and "promotions.seed" in ov
        if group == "S":
            assert ov["promotions.seed"] == 42


def _promotions():
    rows = []
    key = 2
    for year, depth, cat in [(2021, 0.30, "Online"), (2022, 0.50, "Store"), (2023, 0.40, "Region")]:
        rows.append(dict(PromotionKey=key, PromotionName="Diwali", PromotionYear=year, DiscountPct=depth,
                         PromotionCategory=cat, PromotionType="Holiday Discount"))
        key += 1
    rows.append(dict(PromotionKey=key, PromotionName="Flash Sale", PromotionYear=2022, DiscountPct=0.33,
                     PromotionCategory="Online", PromotionType="Flash Sale"))
    return pd.DataFrame(rows)


def test_counterfactual_variants():
    p = _promotions()
    hol = p.PromotionType.eq("Holiday Discount")
    pd.testing.assert_frame_equal(apply_variant(p, "control"), p)

    a = apply_variant(p, "a")
    assert set(a[hol].DiscountPct) == {0.30}
    assert list(a[hol].PromotionCategory) == ["Online", "Store", "Region"]

    b = apply_variant(p, "b")
    assert set(b[hol].DiscountPct) == {0.30} and set(b[hol].PromotionCategory) == {"Online"}

    c = apply_variant(p, "c")
    assert set(c[hol].DiscountPct) == {holiday_midpoints()["Diwali"]}
    assert set(c[hol].PromotionCategory) == {"Region"}

    for variant in ("a", "b", "c"):
        out = apply_variant(p, variant)
        pd.testing.assert_frame_equal(out[~hol], p[~hol])
    with pytest.raises(ValueError):
        apply_variant(p, "z")


def test_replay_config_disables_pair_filters():
    icfg = replay_config({"inventory": {"min_demand_months": 6, "abc_filter": ["A", "B"],
                                        "reorder_compliance": 0.65, "shrinkage": {"rate": 0.03}}})
    assert icfg.min_demand_months == 0 and icfg.abc_filter is None
    assert icfg.reorder_compliance == 0.65 and icfg.shrinkage_rate == 0.03


def test_demand_from_snapshot_keeps_pairs_and_months():
    inv = pd.DataFrame({"ProductKey": [1, 1], "WarehouseKey": [5, 5],
                        "SnapshotDate": ["2024-01-01", "2024-02-01"], "QuantitySold": [3, 0]})
    d = demand_from_snapshot(inv)
    assert list(d.Month) == [1, 2] and list(d.QuantitySold) == [3, 0]


# ── metric formulas ─────────────────────────────────────────────────


def test_sales_metrics_ratios():
    s = pd.DataFrame({
        "OrderDate": ["2024-01-01", "2024-01-02", "2025-01-01"],
        "ProductKey": [1, 1, 1], "PromotionKey": [1, 2, 1], "CurrencyKey": [1, 1, 1],
        "Quantity": [1, 2, 1], "UnitPrice": [100.0, 100.0, 100.0], "UnitCost": [60.0, 60.0, 60.0],
        "NetPrice": [100.0, 80.0, 100.0], "DiscountAmount": [0.0, 20.0, 0.0],
    })
    promotions = pd.DataFrame({
        "PromotionKey": [1, 2], "PromotionType": ["No Discount", "Flash Sale"],
        "StartDate": ["2024-01-01", "2024-01-02"], "EndDate": ["2025-12-31", "2024-01-02"],
    })
    m = sales_metrics(s, promotions)
    assert m["discount_rate"] == pytest.approx(40 / 400)
    assert m["gm"] == pytest.approx(1 - 240 / 360)
    assert m["promoted_line_share"] == pytest.approx(1 / 3)
    assert m["discount_rate_min_year"] == 0 and m["discount_rate_max_year"] == pytest.approx(40 / 300)
    assert m["n_promotions"] == 1


def test_days_per_period_by_grain():
    monthly = pd.Series(pd.date_range("2024-01-01", periods=12, freq="MS"))
    quarterly = pd.Series(pd.date_range("2024-01-01", periods=4, freq="QS"))
    assert days_per_period(monthly) == pytest.approx(365.25 / 12)
    assert days_per_period(quarterly) == pytest.approx(365.25 / 4)


def test_inventory_metrics_aggregate_and_pair_coverage():
    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    inv = pd.DataFrame({
        "ProductKey": np.repeat([1, 2], 12), "WarehouseKey": 9, "SnapshotDate": np.tile(dates, 2),
        "QuantityOnHand": np.r_[np.full(12, 30), np.full(12, 10)],
        "QuantitySold": np.r_[np.full(12, 10), np.full(12, 10)],
        "StockoutFlag": False, "ReorderFlag": True,
    })
    m = inventory_metrics(inv)
    per = 365.25 / 12
    assert m["inv_agg_cov_days"] == pytest.approx(40 / (20 / per))
    assert m["inv_median_pair_cov_days"] == pytest.approx(np.median([3 * per, 1 * per]))
    assert m["inv_reorder_flag_rate"] == 1.0 and m["inv_snapshot_day_values"] == "1"


def test_clearance_stock_share_separates_missing_records_from_stock():
    products = pd.DataFrame({"ProductKey": [10, 20, 30], "ProductID": [1, 2, 3]})
    inv = pd.DataFrame({"ProductKey": [10, 20], "SnapshotDate": ["2025-12-01"] * 2, "QuantityOnHand": [5, 0]})
    flagged = pd.Series([True, True, True], index=[1, 2, 3])
    # ID 1 has stock, ID 2 has a zero-stock record, ID 3 has no inventory record.
    assert clearance_stock_share(flagged, inv, products) == pytest.approx(1 / 3)
