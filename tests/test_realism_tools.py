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
    read_jsonl,
    reset_run_dir,
)
from scripts.realism.evaluate_bands import evaluate, load_bands, summarize, verdict
from scripts.realism.metrics import (
    clearance_stock_share,
    days_per_period,
    inventory_metrics,
    sales_metrics,
)
from scripts.realism.semantics_reference import (
    clearance_inventory_states,
    currency_conversion_metrics,
    inventory_policy_metrics,
    return_maturity_metrics,
    subcategory_coverage,
    taxonomy_attainment_metrics,
)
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
    stored = {row["name"] for row in read_jsonl(REPO_ROOT / "docs/realism/results/sensitivity_matrix.jsonl")}
    assert stored == set(names)
    # One axis at a time: promotions-only specs pin the base seed and vice versa.
    for name, group, ov in specs:
        if group == "P":
            assert ov["defaults.seed"] == 42 and "promotions.seed" in ov
        if group == "S":
            assert ov["promotions.seed"] == 42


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


# ── analytical semantics (Phase 2) ──────────────────────────────────


def _currency_frames():
    currency = pd.DataFrame({"CurrencyKey": [1, 8], "CurrencyCode": ["USD", "JPY"]})
    fx = pd.DataFrame({"Date": ["2025-01-01"], "FromCurrency": ["USD"], "ToCurrencyKey": [8], "AvgRate": [100.0]})
    # Same nominal line in both currencies; USD margin 50%, JPY margin 0%.
    s = pd.DataFrame({
        "OrderDate": ["2025-01-15", "2025-01-20"], "CurrencyKey": [1, 8], "Quantity": [1, 1],
        "UnitPrice": [100.0, 100.0], "NetPrice": [100.0, 100.0], "UnitCost": [50.0, 100.0],
        "DiscountAmount": [0.0, 0.0],
    })
    return s, fx, currency


def test_currency_conversion_divides_by_usd_rate_and_reweights_ratios():
    s, fx, currency = _currency_frames()
    m = currency_conversion_metrics(s, fx, currency)
    assert m["net_sales_nominal"] == pytest.approx(200.0)
    assert m["net_sales_usd"] == pytest.approx(101.0)
    # Nominal margin weights both currencies equally; converted weights USD 100:1.
    assert m["gm_nominal"] == pytest.approx(0.25)
    assert m["gm_usd"] == pytest.approx(1 - 51 / 101)
    assert m["net_share_nominal_JPY"] == pytest.approx(0.5)
    assert m["net_share_usd_JPY"] == pytest.approx(1 / 101)


def test_currency_conversion_refuses_missing_rate():
    s, fx, currency = _currency_frames()
    with pytest.raises(ValueError, match="AvgRate"):
        currency_conversion_metrics(s.assign(OrderDate=["2025-01-15", "2025-02-20"]), fx, currency)


def test_return_maturity_separates_observed_and_eventual():
    s = pd.DataFrame({"OrderNumber": [1, 2, 3], "OrderLineNumber": 1,
                      "OrderDate": ["2025-11-10", "2025-12-20", "2025-12-28"], "Quantity": [10, 10, 10]})
    r = pd.DataFrame({"OrderNumber": [1, 2, 3], "OrderLineNumber": 1,
                      "ReturnDate": ["2025-11-30", "2025-12-30", "2026-02-10"], "ReturnQuantity": [1, 1, 2]})
    m = return_maturity_metrics(s, r, pd.Timestamp("2025-12-31"), cohorts=2)
    assert m["return_lag_days_median"] == 20 and m["return_lag_days_max"] == 44
    assert m["return_events_after_end_share"] == pytest.approx(1 / 3)
    assert m["cohort_2025_12_rate_as_of_end"] == pytest.approx(1 / 20)
    assert m["cohort_2025_12_rate_eventual"] == pytest.approx(3 / 20)
    assert m["cohort_2025_11_rate_as_of_end"] == m["cohort_2025_11_rate_eventual"] == pytest.approx(0.1)


def test_subcategory_coverage_uses_last_balance_and_three_month_flow():
    dates = pd.to_datetime(["2025-10-01", "2025-11-01", "2025-12-01"])
    inv = pd.DataFrame({"ProductKey": 1, "SnapshotDate": dates,
                        "QuantityOnHand": [999, 999, 46], "QuantitySold": [31, 30, 31]})
    cov = subcategory_coverage(inv, pd.Series({1: 7}), pd.Timestamp("2025-12-01"))
    # 92 units over 92 days -> 1 unit/day; end-of-December balance 46 -> 46 days.
    assert cov[7] == pytest.approx(46.0)


def test_clearance_states_partition_flagged_products():
    products = pd.DataFrame({"ProductKey": [10, 20, 30], "ProductID": [1, 2, 3]})
    inv = pd.DataFrame({"ProductKey": [10, 20], "SnapshotDate": ["2025-12-01"] * 2, "QuantityOnHand": [5, 0]})
    m = clearance_inventory_states(pd.Series([True, True, True], index=[1, 2, 3]), inv, products)
    shares = [m[f"clearance_flagged_{k}_share"] for k in ("with_stock", "zero_on_hand", "no_record")]
    assert shares == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_inventory_policy_unit_and_cost_turnover_differ_by_mix():
    dates = pd.date_range("2025-01-01", periods=12, freq="MS")
    inv = pd.DataFrame({
        "ProductKey": np.repeat([1, 2], 12), "WarehouseKey": 5, "SnapshotDate": np.tile(dates, 2),
        "QuantityOnHand": np.r_[np.full(12, 10), np.full(12, 10)],
        "QuantityOnOrder": np.r_[np.full(12, 0), np.full(12, 5)],
        "QuantitySold": np.r_[np.full(12, 10), np.full(12, 0)], "ReorderFlag": [True, False] * 12,
    })
    profile = pd.DataFrame({"ProductKey": [1, 2], "ReorderPointUnits": [10, 10]})
    products = pd.DataFrame({"ProductKey": [1, 2], "UnitCost": [1.0, 9.0]})
    warehouses = pd.DataFrame({"WarehouseKey": [5], "TargetInventoryTurnover": [6.0]})
    m = inventory_policy_metrics(inv, profile, products, warehouses)
    assert m["unit_turnover_median_warehouse"] == pytest.approx(10 * 12 / 20)
    assert m["cost_turnover_median_warehouse"] == pytest.approx(10 * 12 / 100)
    assert m["position_at_or_below_profile_rp_share"] == pytest.approx(0.5)
    assert m["reorder_flag_rate"] == pytest.approx(0.5)


# ── provisional realism bands (Phase 5a) ────────────────────────────


def _stored_verdicts():
    spec = load_bands()
    rows = read_jsonl(REPO_ROOT / "docs/realism/results/sensitivity_matrix.jsonl")
    return evaluate(rows, spec), spec


# Band -> matrix runs recorded outside it, each explained in docs/realism/README.md.
KNOWN_OUTSIDE: dict[str, set[str]] = {
    # Thin demand at 250K rows: whole-unit order-up-to levels hold about a year
    # of stock for pairs selling a few units a year, so stockouts are rare.
    "coverage_target_ratio": {"V1 rows 250K"},
    "stockout_rate_monthly": {"V1 rows 250K"},
}


def test_matrix_runs_are_inside_every_band_except_documented():
    """Every matrix run meets every provisional band, apart from the documented cases."""
    v, spec = _stored_verdicts()
    assert v.name.nunique() == len(matrix_specs())
    assert {b["id"] for b in spec["bands"]} == set(v.band)
    for band in sorted(set(v.band)):
        assert _names(v, band, "outside") == KNOWN_OUTSIDE.get(band, set()), band
    # The reference run is inside every band that applies to it.
    ref = v[v.name == "T42 seed 42"]
    assert set(ref.verdict) == {"inside"}
    # Quarterly grain is out of scope for the monthly-only bands.
    quarterly = v[v.name == "I1 quarterly inventory grain"].set_index("band").verdict
    assert quarterly["stockout_rate_monthly"] == quarterly["reorder_flag_rate"] == "n/a"


def _names(v, band, kind):
    return set(v.loc[(v.band == band) & (v.verdict == kind), "name"])


def test_band_verdict_bounds_are_inclusive_and_blank_is_na():
    band = {"min": 0.03, "max": 0.12}
    assert verdict(0.03, band) == verdict(0.12, band) == "inside"
    assert verdict(0.0299, band) == verdict(0.1201, band) == "outside"
    assert verdict(float("nan"), band) == verdict(None, band) == "n/a"


def test_band_settings_prefer_row_overrides_and_values():
    spec = load_bands()
    row = {"name": "x", "overrides": {"returns.return_rate": 0.10, "inventory.grain": "quarterly"},
           "return_unit_rate": 0.095, "inv_agg_cov_days": 100.0, "target_turnover_median_warehouse": 3.6525,
           "inv_stockout_rate": 0.5}
    v = evaluate([row], spec).set_index("band")
    assert v.loc["return_rate_deviation", "value"] == pytest.approx(0.005)
    assert v.loc["coverage_target_ratio", "value"] == pytest.approx(1.0)
    assert v.loc["stockout_rate_monthly", "verdict"] == "n/a"
    s = summarize(evaluate([row], spec), spec).set_index("band")
    assert s.loc["discount_rate", "n/a"] == 1  # metric absent from the row


def test_taxonomy_attainment_metrics():
    """Cap share per category, sale-cohort return threshold, trailing-12m assortment."""
    category = pd.DataFrame({"CategoryKey": [1, 2], "Category": ["A", "B"], "MaxDiscountPct": [0.10, 0.50]})
    subcategory = pd.DataFrame({"SubcategoryKey": [10, 20], "CategoryKey": [1, 2],
                                "ReturnRateThresholdPct": [0.05, 0.05], "TargetAssortmentSize": [2, 2]})
    products = pd.DataFrame({"ProductKey": [1, 2, 3], "ProductID": [1, 2, 3], "SubcategoryKey": [10, 10, 20]})
    s = pd.DataFrame({
        "OrderNumber": [1, 1, 2, 3], "OrderLineNumber": [1, 2, 1, 1], "ProductKey": [1, 2, 3, 3],
        "OrderDate": pd.to_datetime(["2025-06-01", "2025-06-01", "2024-01-01", "2025-06-01"]),
        "Quantity": [10, 10, 10, 10], "UnitPrice": [100.0] * 4, "DiscountAmount": [20.0, 0.0, 20.0, 0.0],
    })
    r = pd.DataFrame({"OrderNumber": [2, 2], "OrderLineNumber": [1, 1], "ReturnQuantity": [1, 1]})
    m = taxonomy_attainment_metrics(s, r, products, subcategory, category, pd.Timestamp("2025-12-31"))
    # A: one of two lines over its 10% cap; B: 20% is under its 50% cap.
    assert m["over_cap_share_max"] == 0.5 and m["over_cap_share_max_category"] == "A"
    assert m["over_cap_share_min"] == 0.0 and m["over_cap_share_min_category"] == "B"
    # Subcategory 20: 2 of 20 units returned (10% > 5%); by sale year 2024 has 1, 2025 none.
    assert m["return_threshold_exceeded"] == 1
    assert (m["return_threshold_exceeded_year_min"], m["return_threshold_exceeded_year_max"]) == (0, 1)
    # Trailing 12 months: subcategory 10 sells 2 products (meets 2), 20 sells 1.
    assert m["assortment_target_met"] == 1 and m["subcategories"] == 2


# ── taxonomy target attainment (Phase 6) ────────────────────────────


def test_coverage_candidate_cur_is_the_published_derivation():
    """CUR reproduces enrich_subcategory's TargetStockCoverageDays exactly."""
    from src.defaults import PRODUCT_SUBCATEGORY_POLICY
    from src.dimensions.products.taxonomy_policy import enrich_subcategory
    from scripts.realism.taxonomy_attainment import COVERAGE_CANDIDATES, candidate_targets

    keys = sorted(PRODUCT_SUBCATEGORY_POLICY)
    source = pd.DataFrame({"SubcategoryKey": keys, "Subcategory": [str(k) for k in keys]})
    lead = np.linspace(0, 31, len(keys))
    lead[3] = np.nan  # a subcategory without catalog products takes the class base
    inputs = pd.DataFrame({"SubcategoryKey": keys, "CatalogProducts": 10, "MedianLeadTimeDays": lead})
    published = enrich_subcategory(source, inputs)
    sub = pd.DataFrame({"MerchandiseClass": published.MerchandiseClass, "MedianLeadTimeDays": lead})
    got = candidate_targets(sub, *COVERAGE_CANDIDATES["CUR"])
    assert got.tolist() == published.TargetStockCoverageDays.tolist()


def test_evaluate_candidates_counts_stocked_subcategories_over_target():
    from scripts.realism.taxonomy_attainment import evaluate_candidates

    base = {"A": 100}
    rows = []
    for seed in (1, 2, 42):
        for k, cov in enumerate((50.0, 150.0, np.nan, 120.0)):
            rows.append({"name": f"T{seed:02d}", "model": "current", "seed": seed, "SubcategoryKey": k,
                         "MerchandiseClass": "A", "MedianLeadTimeDays": 0.0,
                         "cov_dec_2024": cov, "cov_dec_2025": 50.0 if k else 150.0})
    out = evaluate_candidates(pd.DataFrame(rows), {"X": (base, 1)}).iloc[0]
    # 2024: 2 of 3 stocked over 100; 2025: 1 of 4 over.
    assert out.over_dec_2024_median == pytest.approx(2 / 3)
    assert out.over_dec_2025_median == pytest.approx(1 / 4)
    assert out.over_median == pytest.approx((2 / 3 + 1 / 4) / 2)
    assert out.over_seed42 == pytest.approx((2 / 3 + 1 / 4) / 2)
    assert out.target_median == 100
