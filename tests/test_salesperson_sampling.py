"""The table-based salesperson sampler draws exactly as the original per-store loop."""
import numpy as np
import pytest

from src.facts.sales.sales_logic import chunk_builder as cb

_DAY0 = np.datetime64("2023-01-01", "D")


def _store(rng, n_emp, *, managers=0, zero_weights=False, open_ended=False):
    emp = rng.choice(np.arange(1_000, 9_000), n_emp, replace=False).astype(np.int32)
    if managers:
        emp[:managers] = 30_000_000 + np.arange(managers)
    start = _DAY0 + rng.integers(-200, 500, n_emp).astype("timedelta64[D]")
    end = start + rng.integers(0, 400, n_emp).astype("timedelta64[D]")
    if open_ended:
        start[rng.random(n_emp) < 0.3] = np.datetime64("NaT")
        end[rng.random(n_emp) < 0.3] = np.datetime64("NaT")
    weights = np.zeros(n_emp) if zero_weights else rng.random(n_emp) * (rng.random(n_emp) > 0.1)
    return emp, start, end, weights


def _bridge(rng, wide=False):
    eff = {
        1: _store(rng, 5),
        2: _store(rng, 12, managers=2, open_ended=True),
        3: _store(rng, 4, zero_weights=True),
        5: _store(rng, 3, managers=3),            # only managers: never drawn
        7: _store(rng, 40, open_ended=True),
        11: _store(rng, 1),
    }
    if wide:
        eff[13] = _store(rng, 70)
    return eff


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("wide", [False, True])
def test_same_picks_and_draws_as_the_loop(seed, wide):
    rng = np.random.default_rng(seed)
    eff = _bridge(rng, wide)
    stores = np.array(list(eff) + [4, 99])         # 4 and 99 have no bridge
    n = 3_000
    store_ids = rng.choice(stores, n).astype(np.int32)
    dates = _DAY0 + rng.integers(-400, 1_100, n).astype("timedelta64[D]")
    cb._CACHES.reset()
    for call in range(3):                            # the table is reused across calls
        r1 = np.random.default_rng([seed, call])
        r2 = np.random.default_rng([seed, call])
        old = cb._sample_salesperson_vectorized(store_ids, dates, eff, r1)
        new = cb._sample_salesperson(store_ids, dates, eff, r2)
        assert new.dtype == old.dtype == np.int32
        assert np.array_equal(new, old)
        assert r1.bit_generator.state == r2.bit_generator.state
        assert not ((new >= 30_000_000) & (new < 40_000_000)).any()
        dates = dates + np.timedelta64(30, "D")


def test_no_bridge_or_no_rows():
    rng = np.random.default_rng(0)
    cb._CACHES.reset()
    dates = np.array([_DAY0], dtype="datetime64[D]")
    assert np.array_equal(cb._sample_salesperson(np.array([1]), dates, {}, rng), [-1])
    eff = _bridge(rng)
    empty = cb._sample_salesperson(np.empty(0, np.int32), dates[:0], eff, rng)
    assert empty.size == 0 and empty.dtype == np.int32


def test_new_bridge_rebuilds_the_table():
    rng = np.random.default_rng(3)
    cb._CACHES.reset()
    store_ids = np.full(50, 1, dtype=np.int32)
    dates = np.full(50, _DAY0, dtype="datetime64[D]")
    a = {1: (np.array([10], np.int32), dates[:1], dates[:1], np.ones(1))}
    b = {1: (np.array([20], np.int32), dates[:1], dates[:1], np.ones(1))}
    assert set(cb._sample_salesperson(store_ids, dates, a, rng)) == {10}
    assert set(cb._sample_salesperson(store_ids, dates, b, rng)) == {20}


@pytest.mark.parametrize("seed", range(4))
def test_stores_at_and_past_63_employees(seed):
    # 63 still packs a store's sets into one number; past that the loop draws
    # one day at a time, and so must the table.
    rng = np.random.default_rng(100 + seed)
    eff = {
        1: _store(rng, 63),
        2: _store(rng, 64, managers=3),
        3: _store(rng, 90, zero_weights=True),
        4: _store(rng, 120, open_ended=True),
    }
    store_ids = rng.choice(np.array([1, 2, 3, 4, 8]), 4_000).astype(np.int32)
    dates = _DAY0 + rng.integers(-400, 1_100, store_ids.size).astype("timedelta64[D]")
    cb._CACHES.reset()
    r1 = np.random.default_rng(seed)
    r2 = np.random.default_rng(seed)
    old = cb._sample_salesperson_vectorized(store_ids, dates, eff, r1)
    new = cb._sample_salesperson(store_ids, dates, eff, r2)
    assert np.array_equal(new, old)
    assert r1.bit_generator.state == r2.bit_generator.state
    assert cb._CACHES.salesperson[1].segment_wide.any()
