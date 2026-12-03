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
from scripts.realism.inventory_ablation import demand_from_snapshot, replay_config
from scripts.realism.inventory_policy_prototype import (
    consolidate_slow_pairs,
    nb_ppf,
    poisson_ppf,
    round_order,
    seasonal_index,
)
from scripts.realism.metrics import (
    clearance_stock_share,
    days_per_period,
    inventory_metrics,
    sales_metrics,
)
from scripts.realism.promotion_counterfactuals import apply_variant, holiday_midpoints
from scripts.realism.promotion_calendar_prototype import (
    NO_DISCOUNT_KEY,
    RECOMMENDED_CAL,
    Lines,
    Rule,
    annual_counts,
    assign,
    planned_calendar,
    realized_discount,
    stratify,
)
from scripts.realism.semantics_reference import (
    clearance_inventory_states,
    currency_conversion_metrics,
    inventory_policy_metrics,
    return_maturity_metrics,
    subcategory_coverage,
    taxonomy_attainment_metrics,
)
from scripts.realism.sensitivity_matrix import MODERN_OVERRIDES, matrix_specs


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
    assert len(names) == 58 and len(set(names)) == 58
    groups = pd.Series([g for _, g, _ in specs]).value_counts().to_dict()
    assert groups == {"P": 12, "S": 12, "T": 13, "V": 2, "D": 3, "C": 2, "I": 1, "M": 13}
    stored = {row["name"] for row in read_jsonl(REPO_ROOT / "docs/realism/results/sensitivity_matrix.jsonl")}
    assert stored == set(names)
    # One axis at a time: promotions-only specs pin the base seed and vice versa.
    for name, group, ov in specs:
        if group == "P":
            assert ov["defaults.seed"] == 42 and "promotions.seed" in ov
        if group == "S":
            assert ov["promotions.seed"] == 42
        if group == "M":
            assert {k: v for k, v in ov.items() if k != "defaults.seed"} == MODERN_OVERRIDES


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


def _stored_verdicts(modern: bool = False):
    spec = load_bands()
    rows = read_jsonl(REPO_ROOT / "docs/realism/results/sensitivity_matrix.jsonl")
    rows = [r for r in rows if (r["group"] == "M") == modern]
    return evaluate(rows, spec), spec


def _names(v, band, kind):
    return set(v.loc[(v.band == band) & (v.verdict == kind), "name"])


def test_bands_reproduce_legacy_verdicts_from_stored_matrix():
    """The roadmap's 'Legacy status' column, recomputed from the stored results."""
    v, spec = _stored_verdicts()
    assert {b["id"] for b in spec["bands"]} == set(v.band)
    # Discount rate: outside only at 2-year horizons.
    assert _names(v, "discount_rate", "outside") == {"D2 2024-2025 rows 400K", "D3 2024-2025 rows 1M"}
    # Year range: outside for the reference run among others; worst 9.6 points.
    assert "T42 seed 42" in _names(v, "discount_rate_year_range", "outside")
    worst = v[v.band == "discount_rate_year_range"].value.max()
    assert worst == pytest.approx(0.0957, abs=5e-4)
    # Coverage: outside at the reference (4.0x); inside at 4M rows, 2-year
    # horizons and catalogs of about 2,500 products.
    assert _names(v, "coverage_target_ratio", "inside") == {
        "V2 rows 4M", "D2 2024-2025 rows 400K", "D3 2024-2025 rows 1M",
        "C1 contoso catalog", "C2 all catalog 2,500 products"}
    ref = v[(v.band == "coverage_target_ratio") & (v.name == "T42 seed 42")].value.item()
    assert ref == pytest.approx(4.0, abs=0.05)
    # Stockouts: every monthly run inside; the quarterly run is out of scope.
    assert _names(v, "stockout_rate_monthly", "outside") == set()
    assert _names(v, "stockout_rate_monthly", "n/a") == {"I1 quarterly inventory grain"}
    # ReorderFlag: every run outside. Returns: every run inside.
    assert _names(v, "reorder_flag_rate", "inside") == set()
    assert _names(v, "return_rate_deviation", "outside") == set()


def test_modern_matrix_runs_are_inside_every_band():
    """Group M (both modern models, seeds 1-12 and 42) meets every provisional band."""
    v, spec = _stored_verdicts(modern=True)
    assert v.name.nunique() == 13
    assert {b["id"] for b in spec["bands"]} == set(v.band)
    assert set(v.verdict) == {"inside"}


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


# ── inventory policy prototype (Phase 3a evidence) ──────────────────


def test_demand_quantiles():
    assert poisson_ppf(np.array([0.95]), np.array([1.0]))[0] == 3
    assert poisson_ppf(np.array([0.5]), np.array([0.0]))[0] == 0
    # Negative binomial with mean 2 and variance 8: P(X <= 7) < 0.95 <= P(X <= 8).
    assert nb_ppf(np.array([0.95]), np.array([2.0]), np.array([4.0]))[0] == 8
    # A dispersion of 1 falls back to Poisson.
    assert nb_ppf(np.array([0.95]), np.array([1.0]), np.array([1.0]))[0] == 3


def test_case_rules():
    qty, case, mu = np.array([5, 5, 0]), np.array([12, 12, 12]), np.array([20.0, 2.0, 20.0])
    assert round_order(qty, case, mu, "always").tolist() == [12, 12, 0]
    assert round_order(qty, case, mu, "never").tolist() == [5, 5, 0]
    # 8 weeks of 20/month is ~37 units >= 12: round to a case; 8 weeks of 2/month is ~3.7 < 12: eaches.
    assert round_order(qty, case, mu, "weeks:8").tolist() == [12, 5, 0]
    # Minimum order of min(case, 8 weeks of demand) in eaches.
    assert round_order(np.array([1, 1]), np.array([12, 12]), np.array([20.0, 2.0]), "moq:8").tolist() == [12, 4]


def test_seasonal_index_is_mean_one_and_peaks_in_december():
    idx = seasonal_index(np.array(["Holiday", "None"]))
    assert idx[1:, 0].mean() == pytest.approx(1.0) and idx[1:, 1].tolist() == [1.0] * 12
    assert idx[1:, 0].argmax() + 1 == 12


def test_consolidation_pools_slow_pairs_per_product():
    D = np.array([[0, 1, 0, 1], [1, 0, 0, 0], [5, 5, 5, 5], [0, 0, 1, 1]], dtype=float)
    first = np.array([0, 0, 0, 2])
    attrs = {"pair_key": np.array([1 * 100_000 + 1, 1 * 100_000 + 2, 1 * 100_000 + 3, 2 * 100_000 + 1]),
             "prior": np.array([0.5, 0.2, 5.0, 0.4]), "country": np.array(["A", "B", "A", "A"])}
    Dp, fp, ap, info = consolidate_slow_pairs(D, first, attrs, threshold=1.0)
    # Product 1's two slow pairs merge at its busier pair. The fast pair stays, and so
    # does product 2's pair: 2 units over its 2 active months is not under 1 a month.
    assert info == {"pairs": 3, "pooled_pairs": 2}
    assert Dp.sum() == D.sum() and sorted(Dp.sum(1).tolist()) == [2.0, 3.0, 20.0]
    merged = int(np.flatnonzero(Dp.sum(1) == 3.0)[0])
    assert ap["pair_key"][merged] == 100_001 and ap["prior"][merged] == pytest.approx(0.7) and fp[merged] == 0
    # Pooling within a country keeps product 1's pairs in countries A and B apart.
    assert consolidate_slow_pairs(D, first, attrs, 1.0, "product_country")[3]["pairs"] == 4


# ── promotion calendar prototype (Phase 4a evidence) ──────────────────

_REF_COUNTS = {"Seasonal": 11, "Clearance": 4, "Limited": 5, "Flash": 6, "Volume": 4, "Loyalty": 3,
               "Bundle": 3, "NewCustomer": 3}
_CATEGORIES = pd.DataFrame({"CategoryKey": np.arange(1, 9, dtype=np.int64), "weight_slow": np.ones(8)})


def _windows(start: str, end: str):
    from src.dimensions.promotions import _build_year_windows
    return _build_year_windows(pd.Timestamp(start), pd.Timestamp(end))


def test_stratify_spreads_a_total_by_largest_remainder():
    counts = stratify(np.full(5, 2.2), seed=42, type_id=2)
    assert counts.sum() == 11 and sorted(counts.tolist()) == [2, 2, 2, 2, 3]
    assert np.array_equal(counts, stratify(np.full(5, 2.2), seed=42, type_id=2))


def test_annual_counts_do_not_depend_on_the_horizon():
    y5, w5 = _windows("2021-01-01", "2025-12-31")
    y2, w2 = _windows("2024-01-01", "2025-12-31")
    for rate in (0.6, 0.8, 1.2, 2.2):
        five = annual_counts(rate, y5, w5, seed=42, type_id=2)
        two = annual_counts(rate, y2, w2, seed=42, type_id=2)
        assert {y: five[y] for y in y2} == two
        assert set(five.values()) <= {int(np.floor(rate)), int(np.ceil(rate))}
        assert abs(sum(five.values()) - 5 * rate) < 1


def _comparable(cal: pd.DataFrame, years) -> pd.DataFrame:
    p = cal[(cal.PromotionKey != NO_DISCOUNT_KEY) & cal.PromotionYear.isin(years)]
    cols = ["TypeGroup", "PromotionName", "PromotionYear", "DiscountPct", "PromotionCategory",
            "StartDate", "EndDate", "Scope"]
    return p[cols].astype(str).sort_values(cols).reset_index(drop=True)


def test_planned_calendar_years_do_not_depend_on_the_horizon():
    y5, w5 = _windows("2021-01-01", "2025-12-31")
    y2, w2 = _windows("2024-01-01", "2025-12-31")
    five = planned_calendar(RECOMMENDED_CAL, y5, w5, _REF_COUNTS, 42, _CATEGORIES)
    two = planned_calendar(RECOMMENDED_CAL, y2, w2, _REF_COUNTS, 42, _CATEGORIES)
    pd.testing.assert_frame_equal(_comparable(five, y2), _comparable(two, y2))
    assert two.PromotionKey.tolist() == list(range(1, len(two) + 1))


def test_planned_holidays_and_programmes_persist_across_years():
    from dataclasses import replace
    years, windows = _windows("2021-01-01", "2025-12-31")
    cal = planned_calendar(replace(RECOMMENDED_CAL, channel_change=0.0), years, windows, _REF_COUNTS, 7,
                           _CATEGORIES)
    hol = cal[cal.TypeGroup == "Holiday"].groupby("PromotionName")
    assert (hol.PromotionCategory.nunique() == 1).all()
    assert (hol.DiscountPct.agg(lambda s: s.max() - s.min()) <= 2 * RECOMMENDED_CAL.depth_jitter + 0.011).all()
    assert (hol.Scope.agg(lambda s: s.map(str).nunique()) == 1).all()
    for prog in ("Volume", "NewCustomer"):
        p = cal[cal.TypeGroup == prog]
        assert sorted(p.PromotionYear) == list(years) and p.PromotionCategory.nunique() == 1
    seasonal = cal[cal.TypeGroup == "Seasonal"]
    assert seasonal.Scope.map(len).eq(RECOMMENDED_CAL.seasonal_scope).all()


def _lines(order, cat, up, uc, units=None) -> Lines:
    n = len(order)
    order = np.asarray(order, dtype=np.int64)
    units = np.asarray(units if units is not None else [1] * n, dtype=np.float64)
    order_units = pd.Series(units).groupby(order).transform("sum").to_numpy()
    order_lines = pd.Series(units).groupby(order).transform("size").to_numpy()
    day = np.full(n, (pd.Timestamp("2024-03-10") - pd.Timestamp("1970-01-01")).days, dtype=np.int64)
    return Lines(order=order, day=day, year=np.full(n, 2024), chan=np.ones(n, dtype=np.int8),
                 loyal=np.zeros(n, dtype=bool), new=np.zeros(n, dtype=bool), cat=np.asarray(cat, dtype=np.int64),
                 order_units=order_units, order_lines=order_lines, qty=units, up=np.asarray(up, dtype=float),
                 uc=np.asarray(uc, dtype=float), pub_key=np.ones(n, dtype=np.int64), pub_disc=np.zeros(n))


def _promo_calendar(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["PromotionKey", "TypeGroup", "DiscountPct", "PromotionCategory", "Scope"])
    df["StartDate"], df["EndDate"] = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-31")
    return df


def test_assign_gives_one_promotion_per_order_and_respects_scope():
    lines = _lines(order=[10, 10, 20], cat=[1, 2, 3], up=[100.0, 100.0, 100.0], uc=[50.0, 50.0, 50.0])
    cal = _promo_calendar([(2, "Seasonal", 0.30, "Region", (1,)), (3, "Volume", 0.10, "Region", None)])
    keys, in_scope, multi = assign(lines, cal, Rule(precedence="tiers"))
    # Order 10 has a line in the seasonal scope: the campaign tier beats the volume offer
    # for the whole order, but only the in-scope line is discounted. Order 20 has no
    # line in scope and falls back to the volume offer.
    assert keys.tolist() == [2, 2, 3] and in_scope.tolist() == [True, False, True]
    assert multi == pytest.approx(0.5)
    assert realized_discount(lines, keys, cal, in_scope).tolist() == [30.0, 0.0, 10.0]
    # An order condition removes the volume offer from small orders.
    keys, _, _ = assign(lines, cal, Rule(precedence="tiers", min_units=(("Volume", 5),)))
    assert keys.tolist() == [2, 2, NO_DISCOUNT_KEY]


def test_assign_precedence_rules():
    lines = _lines(order=[1, 2, 3, 4], cat=[1, 1, 1, 1], up=[100.0] * 4, uc=[10.0] * 4)
    cal = _promo_calendar([(2, "Holiday", 0.15, "Region", None), (3, "Clearance", 0.50, "Region", None)])
    assert assign(lines, cal, Rule(precedence="tiers"))[0].tolist() == [2, 2, 2, 2]
    assert assign(lines, cal, Rule(precedence="deepest"))[0].tolist() == [3, 3, 3, 3]
    # The pick is a hash of the order number: the same order always gets the same promotion.
    a, b = assign(lines, cal, Rule())[0], assign(lines, cal, Rule())[0]
    assert np.array_equal(a, b) and set(a) <= {2, 3}
    # Redemption probability 0 removes a coupon-like offer entirely.
    assert assign(lines, cal, Rule(precedence="deepest", redemption=(("Clearance", 0.0),)))[0].tolist() == [2] * 4


def test_realized_discount_caps_and_snaps():
    lines = _lines(order=[1, 2, 3, 4], cat=[1] * 4, up=[100.0, 100.0, 100.0, 1234.0], uc=[50.0, 50.0, 95.0, 100.0])
    cal = _promo_calendar([(2, "Seasonal", 0.33, "Region", None), (3, "Clearance", 0.60, "Region", None)])
    keys = np.array([2, 3, 2, 2])
    # 33 -> floor to the 5 step = 30; 60% capped at 40% of price; margin cap 4.99 -> 4;
    # 407.22 floors to the 25 step = 400.
    assert realized_discount(lines, keys, cal).tolist() == [30.0, 40.0, 4.0, 400.0]
    assert realized_discount(lines, np.full(4, NO_DISCOUNT_KEY), cal).tolist() == [0.0] * 4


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
            rows.append({"name": f"M{seed:02d}", "model": "modern", "seed": seed, "SubcategoryKey": k,
                         "MerchandiseClass": "A", "MedianLeadTimeDays": 0.0,
                         "cov_dec_2024": cov, "cov_dec_2025": 50.0 if k else 150.0})
    out = evaluate_candidates(pd.DataFrame(rows), {"X": (base, 1)}).iloc[0]
    # 2024: 2 of 3 stocked over 100; 2025: 1 of 4 over.
    assert out.over_dec_2024_median == pytest.approx(2 / 3)
    assert out.over_dec_2025_median == pytest.approx(1 / 4)
    assert out.over_median == pytest.approx((2 / 3 + 1 / 4) / 2)
    assert out.over_seed42 == pytest.approx((2 / 3 + 1 / 4) / 2)
    assert out.target_median == 100
