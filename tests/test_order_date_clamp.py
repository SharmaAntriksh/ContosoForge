"""The OrderDate clamp pushes each order forward to its customer's first start
date, so no order predates the customer's (day-granular) start date — and it is a
no-op for unknown keys or when the lookup table is unbound.

Eligibility is month-granular (CustomerStartMonth) but the start date carries a
0-27 day offset within that month, so an order sampled in the start month can land
a few days before the customer actually joined; the clamp corrects that. The
end-to-end wiring (init binding the lookup onto State) is guarded by the sales
golden snapshot — it would revert if the key were ever left unbound again.
"""
from __future__ import annotations

import numpy as np


def _d(s: str) -> np.datetime64:
    return np.datetime64(s, "D")


def test_clamp_pushes_orders_forward_to_customer_start(monkeypatch):
    from src.facts.sales.sales_logic import chunk_builder as cb
    from src.facts.sales.sales_logic.globals import State

    int64_min = np.iinfo(np.int64).min
    # CustomerKey -> first start date (epoch days); INT64_MIN marks unknown keys
    # so np.maximum against them is a no-op.
    lut = np.full(11, int64_min, dtype=np.int64)
    lut[5] = _d("2023-06-15").astype(np.int64)
    lut[10] = _d("2023-01-01").astype(np.int64)
    monkeypatch.setattr(State, "customer_first_eff_start_by_key", lut)

    order_dates = np.array(
        [_d("2023-06-10"),   # key 5, before start -> clamp forward to 06-15
         _d("2023-06-20"),   # key 5, after start  -> unchanged
         _d("2023-03-01"),   # key 10, after start -> unchanged
         _d("2020-01-01")],  # key 7 unknown       -> unchanged (INT64_MIN slot)
        dtype="datetime64[D]",
    )
    customer_keys = np.array([5, 5, 10, 7], dtype=np.int32)

    out = cb._clamp_order_dates_to_customer_start(order_dates, customer_keys)

    expected = np.array(
        [_d("2023-06-15"), _d("2023-06-20"), _d("2023-03-01"), _d("2020-01-01")],
        dtype="datetime64[D]",
    )
    assert out.dtype == np.dtype("datetime64[D]")
    assert np.array_equal(out, expected)
    # The known-key order that predated its start was actually moved forward.
    assert out[0] == _d("2023-06-15")


def test_clamp_is_noop_when_lut_unbound(monkeypatch):
    from src.facts.sales.sales_logic import chunk_builder as cb
    from src.facts.sales.sales_logic.globals import State

    # A fresh/unbound State (lut is None) must leave order dates untouched.
    monkeypatch.setattr(State, "customer_first_eff_start_by_key", None)
    order_dates = np.array([_d("2020-01-01"), _d("2019-05-05")], dtype="datetime64[D]")
    keys = np.array([1, 2], dtype=np.int32)

    out = cb._clamp_order_dates_to_customer_start(order_dates, keys)

    assert np.array_equal(out, order_dates)


def test_lifecycle_clamp_pulls_orders_back_to_customer_end(monkeypatch):
    from src.facts.sales.sales_logic import chunk_builder as cb
    from src.facts.sales.sales_logic.globals import State

    int64_min = np.iinfo(np.int64).min
    int64_max = np.iinfo(np.int64).max
    start_lut = np.full(8, int64_min, dtype=np.int64)
    end_lut = np.full(8, int64_max, dtype=np.int64)
    start_lut[7] = _d("2024-06-01").astype(np.int64)
    end_lut[7] = _d("2024-06-15").astype(np.int64)
    monkeypatch.setattr(State, "customer_first_eff_start_by_key", start_lut)
    monkeypatch.setattr(State, "customer_last_eff_end_by_key", end_lut)

    order_dates = np.array(
        [_d("2024-06-05"), _d("2024-06-30")], dtype="datetime64[D]")
    keys = np.array([7, 7], dtype=np.int32)

    out = cb._clamp_order_dates_to_customer_lifecycle(order_dates, keys)

    assert np.array_equal(
        out,
        np.array([_d("2024-06-05"), _d("2024-06-15")], dtype="datetime64[D]"),
    )


def test_calendar_month_deadline_clamps_month_end() -> None:
    from src.facts.sales.sales_logic.globals import _add_calendar_months_epoch_days

    starts = np.array([
        _d("2024-01-31").astype(np.int64),
        _d("2023-11-30").astype(np.int64),
        np.iinfo(np.int64).min,
    ])

    result = _add_calendar_months_epoch_days(starts, 3).view("datetime64[D]")

    assert result[0] == _d("2024-04-30")
    assert result[1] == _d("2024-02-29")
    assert result.astype(np.int64)[2] == np.iinfo(np.int64).min


def test_new_customer_promo_uses_exact_calendar_deadline() -> None:
    from src.facts.sales.sales_logic.core.promotions import assign_planned_promotions

    int64_min = np.iinfo(np.int64).min
    starts = np.full(8, int64_min, dtype=np.int64)
    deadlines = np.full(8, int64_min, dtype=np.int64)
    starts[7] = _d("2024-01-15").astype(np.int64)
    deadlines[7] = _d("2024-04-15").astype(np.int64)

    # Two single-line orders from customer 7: on the deadline and a day after.
    keys, _ = assign_planned_promotions(
        order_starts=np.array([True, True]),
        order_numbers=np.array([101, 102], dtype=np.int64),
        order_dates=np.array([_d("2024-04-15"), _d("2024-04-16")], dtype="datetime64[D]"),
        channel_keys=None,
        customer_keys=np.array([7, 7], dtype=np.int32),
        line_category=None,
        qty=np.array([1, 1]),
        promo_keys_all=np.array([1, 2], dtype=np.int32),
        promo_start_all=np.array([_d("2024-01-01"), _d("2024-01-01")], dtype="datetime64[D]"),
        promo_end_all=np.array([_d("2024-12-31"), _d("2024-12-31")], dtype="datetime64[D]"),
        promo_discount_pct_all=np.array([0.0, 0.1]),
        promo_tier=np.array([0, 1], dtype=np.int16),
        promo_redeem_prob=np.array([1.0, 1.0]),
        promo_min_units=np.array([0.0, 0.0]),
        promo_min_lines=np.array([0, 0]),
        promo_audience_group=np.array([0, 2], dtype=np.int8),  # 2 = new customers
        customer_start_day_by_key=starts,
        customer_new_promo_end_by_key=deadlines,
        no_discount_key=1,
    )

    assert np.array_equal(keys, np.array([2, 1], dtype=np.int32))
