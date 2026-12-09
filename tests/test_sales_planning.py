"""The monthly sales plan, busy days, basket sizes and existing customers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dimensions.customers.helpers import acquisition_weights, simulate_end_month
from src.dimensions.promotions_planned import black_friday
from src.engine.config.config_schema import AppConfig, ModelsConfig
from src.facts.sales import sales as sales_module
from src.facts.sales.prep.coverage_preflight import analyze_coverage
from src.facts.sales.prep.sales_helpers import build_weighted_date_pool, calendar_day_lifts
from src.facts.sales.sales_logic.core.allocation import macro_month_weights
from src.facts.sales.sales_logic.core.customer_sampling import compute_month_distinct_targets
from src.facts.sales.sales_logic.core.orders import build_orders
from src.facts.sales.sales_logic.globals import State
from src.facts.sales.sales_logic.plan_math import peak_orders_per_day, plan_avg_lines
from src.utils.trend_presets import _TREND_PRESETS, VALID_TRENDS, _resolve_seasonality, get_trend_defaults


def _weights(months, cfg, **kwargs):
    return macro_month_weights(None, months, cfg, **kwargs)


def _macro(trend):
    preset = get_trend_defaults(trend)
    return {**preset, "monthly_seasonality": _resolve_seasonality(preset, {})}


# --- Growth, season and variation -------------------------------------------

@pytest.mark.parametrize("node", [
    {"year_level_factors": {"mode": "once", "values": [1.0, 1.5, 2.0, 1.2, 1.2]}},
    {"yoy_growth_schedule": {"mode": "once", "values": [0.5, 1 / 3, -0.4, 0.0]}},
])
def test_growth_has_no_january_jump_and_keeps_yearly_totals(node):
    years = _weights(60, node).reshape(5, 12)
    totals = years.sum(axis=1)
    np.testing.assert_allclose(totals / totals[0], [1.0, 1.5, 2.0, 1.2, 1.2], rtol=1e-9)
    steps = np.abs(np.diff(np.log(years.ravel())))
    assert steps.max() < 0.12  # before: log(1.5) = 0.41 from December to January
    assert years[0, -1] > years[0, 0] and years[1, -1] > years[1, 0]


def test_extreme_levels_stay_positive():
    levels = {"mode": "repeat", "values": [1.0, 50.0, 0.02, 1.0]}
    assert (_weights(96, {"year_level_factors": levels}) > 1e-6).all()


@pytest.mark.parametrize("cfg", [
    {"monthly_seasonality": [1.0] * 11 + [2.0]},
    {"seasonality_amplitude": 0.3, "seasonality_phase": 1.0},
])
def test_season_follows_the_calendar(cfg):
    from_january = _weights(24, cfg)
    from_july = _weights(18, cfg, start_month=7)
    np.testing.assert_allclose(from_july / from_july.sum(), from_january[6:] / from_january[6:].sum())


@pytest.mark.parametrize("trend", sorted(VALID_TRENDS))
def test_seeds_differ_but_keep_the_shape_of_the_trend(trend):
    cfg = _macro(trend)
    one, two = (_weights(60, cfg, seed=s) for s in (1, 2))
    assert not np.allclose(one, two, rtol=1e-3)
    levels = np.array(cfg["year_level_factors"]["values"][:5])
    levels = 1 + (levels - 1) * cfg["row_share_of_growth"]
    for weights in (one, two):
        totals = weights.reshape(5, 12).sum(axis=1)
        np.testing.assert_allclose(totals / totals[0], levels / levels[0], rtol=0.04)


@pytest.mark.parametrize("trend", sorted(VALID_TRENDS))
def test_longer_range_keeps_earlier_months(trend):
    short, long = (_weights(months, _macro(trend), seed=5) for months in (40, 91))
    np.testing.assert_allclose(short / short[0], long[:40] / long[0])


def test_every_trend_but_stagnation_has_a_year_end_peak():
    for trend in VALID_TRENDS:
        season = np.array(_macro(trend)["monthly_seasonality"])
        assert season.sum() == pytest.approx(12.0, abs=0.01), trend
        if trend == "stagnation":
            assert (season == 1.0).all()
        else:
            assert season[10:].min() > season[:10].max(), trend


# --- Days -------------------------------------------------------------------

def test_busy_and_quiet_days():
    dates = pd.date_range("2000-01-01", "2035-12-31")
    lift = pd.Series(calendar_day_lifts(dates), index=dates)
    for year in range(2000, 2036):
        friday = black_friday(year)
        assert lift[friday] == lift[str(year)].max()
        assert lift[friday + pd.Timedelta(days=3)] >= 2.0
        assert lift[f"{year}-12-23"] > lift[f"{year}-12-04"] > 1.0
        assert lift[f"{year}-12-25"] < 0.3 and lift[f"{year}-01-01"] < 0.3
    assert (lift[lift.index.month.isin(range(2, 11))] == 1.0).all()


@pytest.mark.parametrize("seed", range(5))
def test_no_day_without_sales(seed):
    days, prob = build_weighted_date_pool("2021-01-01", "2025-12-31", seed)
    assert prob.sum() == pytest.approx(1.0)
    assert prob.min() > 0.1 * np.median(prob)


def test_order_numbers_have_room_for_the_busiest_day():
    days, prob = build_weighted_date_pool("2021-01-31", "2021-12-31", 1)
    # 31 January is the only day of its month and gets all of its orders.
    orders = np.array([9_000] + [1_000] * 11)
    assert peak_orders_per_day(days, prob, orders) == pytest.approx(9_000)
    per_chunk, _, _ = sales_module._design_order_id_space(days, 40_000, 2, 9_000)
    assert per_chunk > 4_500 * 1.5


# --- Baskets and buyers -----------------------------------------------------

@pytest.mark.parametrize("max_lines", [1, 2, 5, 8, 20])
@pytest.mark.parametrize("month", [6, 12])
def test_planned_lines_per_order_match_the_drawn_baskets(max_lines, month):
    average = float(plan_avg_lines(max_lines, month))
    orders = 40_000
    State.reset()
    State.max_lines_per_order = max_lines
    try:
        days = np.arange(f"2021-{month:02d}-01", f"2021-{month:02d}-29", dtype="datetime64[D]")
        out = build_orders(
            np.random.default_rng(1), int(round(orders * average)), days, None,
            np.ones(orders, dtype=np.int32), len(days), orders, order_id_start=0)
    finally:
        State.reset()
    sizes = np.bincount(out["order_ids_int"])[1:]
    assert sizes.min() == 1 and sizes.max() <= max_lines
    if max_lines >= 5:
        # The shares of the basket table survive: hardly any correction was needed.
        assert (sizes == 1).mean() == pytest.approx({6: 0.55, 12: 0.50}[month], abs=0.03)


def test_holiday_baskets_are_fuller():
    averages = plan_avg_lines(8, np.arange(1, 13))
    assert (averages[10:] > 1.05 * averages[0]).all()
    assert (averages[:10] == averages[0]).all()


def _buyers(orders, customers, **kwargs):
    n = len(orders)
    settings = dict(
        seed=1, distinct_ratio=0.5, cycle_amplitude=0.0, participation_noise=0.0,
        seasonal_spike_map={}, max_distinct_ratio=0.7, min_distinct_customers=1)
    return compute_month_distinct_targets(
        T=n, eligible_counts=np.full(n, customers), orders_per_month=np.array(orders),
        month_cal_index=np.arange(n) % 12 + 1, **{**settings, **kwargs})


def test_buyers_follow_the_orders_and_some_order_again():
    orders = np.array([100, 2_000, 4_000, 8_000, 40_000])
    buyers = _buyers(orders, 10_000)
    assert (np.diff(buyers) > 0).all() and (buyers <= 5_000).all()
    per_buyer = orders / buyers
    assert per_buyer[0] < 1.05 and (per_buyer[1:] > 1.1).all()
    assert (np.diff(per_buyer) > 0).all()


def test_longer_range_keeps_earlier_buyers():
    short, long = (
        _buyers([3_000] * n, 10_000, participation_noise=0.1, cycle_amplitude=0.1) for n in (12, 30))
    np.testing.assert_array_equal(short, long[:12])


@pytest.mark.parametrize("trend", sorted(VALID_TRENDS))
def test_buyer_limit_leaves_room_for_the_busiest_month(trend):
    preset = get_trend_defaults(trend)
    buyers = _TREND_PRESETS[trend]["customers"]
    boost = max((spike["boost"] for spike in buyers["seasonal_spikes"]), default=0.0)
    peak = buyers["distinct_ratio"] * (1 + buyers["cycle_amplitude"]) * (1 + boost)
    assert peak <= preset["max_distinct_ratio"] <= 0.9


# --- Customers --------------------------------------------------------------

def test_first_month_gets_no_backlog_of_new_customers():
    weights = acquisition_weights(60, "logistic", {"midpoint": 0.45, "steepness": 5.0})
    assert weights.sum() == pytest.approx(1.0)
    assert weights[0] < weights[1] < weights[26]


def test_existing_customers_are_still_there_when_the_data_begins():
    start = np.repeat([-60, -3, 0, 20], 5_000)
    end = pd.to_numeric(pd.Series(simulate_end_month(
        np.random.default_rng(1), start, np.ones(start.size), 60, True, 0.05, 12)))
    earliest = end.groupby(start).min()
    assert earliest.to_dict() == {-60: 0, -3: 9, 0: 12, 20: 32}


# --- Staffing check and settings --------------------------------------------

def test_staffing_check_covers_an_incomplete_first_month():
    stores = pd.DataFrame({
        "StoreKey": [1], "OpeningDate": pd.to_datetime(["2020-01-01"]), "ClosingDate": [pd.NaT]})
    staff = pd.DataFrame({
        "StoreKey": [1], "EmployeeKey": [1], "RoleAtStore": ["Sales Associate"],
        "StartDate": pd.to_datetime(["2021-02-01"]), "EndDate": pd.to_datetime(["2021-12-31"])})
    report = analyze_coverage(
        stores, staff, pd.Timestamp("2021-01-15"), pd.Timestamp("2021-04-30"), ["Sales Associate"])
    assert report.n_months == 4
    assert report.uncovered_months == [pd.Timestamp("2021-01-01")]


def test_settings_of_older_files_are_accepted_with_a_warning(monkeypatch):
    messages = []
    monkeypatch.setattr(sales_module, "warn", messages.append)
    models = ModelsConfig.from_raw_dict({"models": {
        "macro_demand": {"trend": "decline", "bootstrap_months": 3},
        "customers": {"new_customer_share": 0.0, "discovery_shape": 0.3},
    }}).models
    cfg = AppConfig.model_validate({"sales": {"order_id_run_id": 7}})
    sales_module._warn_ignored_settings(cfg.sales, models)
    text = " ".join(messages)
    for name in ("order_id_run_id", "bootstrap_months", "new_customer_share", "discovery_shape"):
        assert name in text
    assert "max_new_fraction_per_month" not in text

    messages.clear()
    models = ModelsConfig.from_raw_dict({"models": {"macro_demand": {"trend": "decline"}}}).models
    sales_module._warn_ignored_settings(AppConfig.model_validate({}).sales, models)
    assert messages == []
