"""Streamed facts hold only what they can use, and do not depend on chunk order.

Wishlists keep the purchases of their participants only, complaints keep the
order lines of the customers who could be chosen, and stock keeps its keys as
int32. Complainers are chosen by a fixed hash of the person, so the complaints
are the same whatever order the sales chunks arrive in.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.facts.complaints.accumulator import ComplaintsAccumulator
from src.facts.complaints.runner import (
    _candidate_threshold,
    _choose_complainers,
    _complainer_draw,
    _ComplaintsCfg,
    complainer_keep_mask,
)
from src.facts.inventory.accumulator import InventoryAccumulator
from src.facts.shared.base_accumulator import narrow_int, rows_to_keep
from src.facts.wishlists.accumulator import WishlistAccumulator
from src.facts.wishlists.runner import (
    _build_purchased_map,
    _calibrate_conversion_probability,
    _compute_customer_windows,
    _select_participant_indices,
    participant_keep_mask,
)
from src.facts.wishlists.selection import purchase_anchors


def _complaint_part(keys, start_order=1):
    keys = np.asarray(keys, dtype=np.int64)
    n = len(keys)
    days = np.arange(n, dtype=np.int64) * 86_400_000_000_000
    return {
        "customer_key": keys,
        "sales_order_number": np.arange(start_order, start_order + n, dtype=np.int64),
        "line_number": np.ones(n, dtype=np.int64),
        "order_date_ns": days,
        "delivery_date_ns": days,
        "due_date_ns": days,
        "channel_key": np.ones(n, dtype=np.int64),
    }


def _write_customers(folder, n, start="2020-01-01"):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "CustomerKey": np.arange(1, n + 1, dtype=np.int64),
        "CustomerStartDate": pd.Timestamp(start),
        "CustomerEndDate": pd.NaT,
    }).to_parquet(folder / "customers.parquet")


def _cfg(**sections):
    dates = {"start": "2021-01-01", "end": "2023-12-31"}
    return SimpleNamespace(defaults=SimpleNamespace(dates=dates), **sections)


class TestSharedHelpers:
    def test_rows_to_keep_none_mask_keeps_all(self):
        assert rows_to_keep(np.array([1, 2]), None) is None

    def test_rows_to_keep_keeps_keys_outside_the_mask(self):
        mask = np.array([False, True, False])
        keep = rows_to_keep(np.array([0, 1, 2, 7, -1]), mask)
        assert keep.tolist() == [False, True, False, True, True]

    def test_narrow_int(self):
        assert narrow_int(np.array([1, 2], dtype=np.int64)).dtype == np.int32
        big = np.array([2**40], dtype=np.int64)
        assert narrow_int(big).dtype == np.int64
        floats = np.array([1.5])
        assert narrow_int(floats).dtype == np.float64


class TestComplaintsAccumulatorKeep:
    def test_keeps_only_candidates_but_records_every_customer(self):
        mask = np.zeros(10, dtype=bool)
        mask[[2, 5]] = True
        acc = ComplaintsAccumulator(keep_customers=mask)
        acc.add(_complaint_part([1, 2, 3, 5, 5]))
        df = acc.finalize()
        assert sorted(df["CustomerKey"].tolist()) == [2, 5, 5]
        assert acc.customer_keys().tolist() == [1, 2, 3, 5]

    def test_has_data_when_no_line_is_kept(self):
        acc = ComplaintsAccumulator(keep_customers=np.zeros(10, dtype=bool))
        acc.add(_complaint_part([1, 3]))
        assert acc.has_data
        assert len(acc.finalize()) == 0
        assert acc.customer_keys().tolist() == [1, 3]

    def test_finalize_is_in_key_order_whatever_the_chunk_order(self):
        first = _complaint_part([4, 1], start_order=100)
        second = _complaint_part([1, 4], start_order=1)
        a, b = ComplaintsAccumulator(), ComplaintsAccumulator()
        a.add(first)
        a.add(second)
        b.add(second)
        b.add(first)
        pd.testing.assert_frame_equal(a.finalize(), b.finalize())
        df = a.finalize()
        assert df["CustomerKey"].is_monotonic_increasing

    def test_customer_keys_merge_keeps_every_key(self, monkeypatch):
        monkeypatch.setattr(ComplaintsAccumulator, "_MERGE_KEYS_AT", 3)
        acc = ComplaintsAccumulator()
        for start in range(0, 40, 4):
            acc.add(_complaint_part(np.arange(start, start + 4) % 25))
        assert acc.customer_keys().tolist() == list(range(25))


class TestComplainerChoice:
    def test_count_and_order_independence(self):
        c = _ComplaintsCfg(complaint_rate=0.03, seed=600)
        keys = np.arange(1, 10_001, dtype=np.int64)
        chosen = _choose_complainers(keys, c)
        shuffled = _choose_complainers(np.random.default_rng(1).permutation(keys), c)
        assert len(chosen) == 300
        assert chosen.tolist() == shuffled.tolist()
        assert np.all(np.diff(chosen) > 0)

    def test_duplicates_count_once_and_at_least_one(self):
        c = _ComplaintsCfg(complaint_rate=0.0001, seed=1)
        chosen = _choose_complainers(np.array([5, 5, 7]), c)
        assert len(chosen) == 1

    def test_empty(self):
        assert len(_choose_complainers(np.empty(0, dtype=np.int64), _ComplaintsCfg())) == 0

    def test_lowest_draws_complain(self):
        c = _ComplaintsCfg(complaint_rate=0.1, seed=600)
        keys = np.arange(1, 1001, dtype=np.int64)
        chosen = _choose_complainers(keys, c)
        draws = _complainer_draw(keys, c.seed)
        cutoff = np.sort(draws)[len(chosen) - 1]
        assert set(chosen.tolist()) == set(keys[draws <= cutoff].tolist())

    def test_threshold(self):
        assert _candidate_threshold(0.03, 48_000) == pytest.approx(0.09 + 200 / 48_000)
        assert _candidate_threshold(0.03, 100) == 1.0
        assert _candidate_threshold(0.5, 1_000_000) == 1.0


class TestComplainerKeepMask:
    def _cfg(self, rate=0.03, enabled=True):
        section = SimpleNamespace(enabled=enabled, complaint_rate=rate, seed=600)
        return _cfg(complaints=section)

    def test_covers_every_possible_complainer(self, tmp_path):
        _write_customers(tmp_path, 20_000)
        cfg = self._cfg()
        mask = complainer_keep_mask(tmp_path, cfg)
        assert mask is not None
        keys = np.arange(1, 20_001, dtype=np.int64)
        assert 0.05 < mask[keys].mean() < 0.15
        c = _ComplaintsCfg(complaint_rate=0.03, seed=600)
        # Whichever half of the customers buy, their complainers are kept.
        for buyers in (keys, keys[::2], keys[1::2]):
            chosen = _choose_complainers(buyers, c)
            assert mask[chosen].all()

    def test_none_when_off_or_keeping_everything(self, tmp_path):
        _write_customers(tmp_path, 100)
        assert complainer_keep_mask(tmp_path, self._cfg(enabled=False)) is None
        assert complainer_keep_mask(tmp_path, self._cfg()) is None

    def test_none_without_customers(self, tmp_path):
        assert complainer_keep_mask(tmp_path, self._cfg()) is None


class TestWishlistKeep:
    def test_accumulator_keeps_only_participants(self):
        mask = np.zeros(10, dtype=bool)
        mask[[3]] = True
        acc = WishlistAccumulator(keep_customers=mask)
        acc.add({
            "customer_key": np.array([1, 3, 3], dtype=np.int64),
            "product_key": np.array([7, 7, 8], dtype=np.int64),
            "first_purchase_ns": np.array([5, 6, 7], dtype=np.int64),
        })
        assert acc._parts[0]["customer_key"].dtype == np.int32
        df = acc.finalize()
        assert df["CustomerKey"].tolist() == [3, 3]
        assert df["CustomerKey"].dtype == np.int64
        assert df["ProductKey"].dtype == np.int64

    def test_mask_matches_the_writers_participants(self, tmp_path):
        _write_customers(tmp_path, 2_000)
        section = SimpleNamespace(enabled=True, participation_rate=0.35, seed=500)
        cfg = _cfg(wishlists=section)
        mask = participant_keep_mask(tmp_path, cfg)

        customers = pd.read_parquet(tmp_path / "customers.parquet")
        cust_keys, *_ = _compute_customer_windows(
            customers, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"),
        )
        rng = np.random.default_rng(500)
        n_participants = int(round(len(cust_keys) * 0.35))
        expected = cust_keys[_select_participant_indices(rng, cust_keys, n_participants)]
        assert sorted(np.flatnonzero(mask).tolist()) == sorted(expected.tolist())

    def test_mask_none_when_off(self, tmp_path):
        _write_customers(tmp_path, 10)
        cfg = _cfg(wishlists=SimpleNamespace(enabled=False))
        assert participant_keep_mask(tmp_path, cfg) is None


class TestPurchasedMapArrays:
    def _pairs(self):
        return pd.DataFrame({
            "CustomerKey": [2, 1, 1, 2],
            "ProductKey": [11, 12, 10, 10],
            "FirstPurchaseDate": pd.to_datetime(
                ["2021-01-04", "2021-01-03", "2021-01-02", "2021-01-01"],
            ),
        })

    def test_arrays_sorted_by_product_then_date(self):
        idx = pd.Series([0, 1, 2], index=[10, 11, 12])
        m = _build_purchased_map(self._pairs(), idx)
        assert set(m) == {1, 2}
        assert m[1].shape == (2, 2)
        assert m[1][:, 0].tolist() == [0, 2]
        assert purchase_anchors(m[2], 0)[0] == (0, int(pd.Timestamp("2021-01-01").value))

    def test_limited_to_customers(self):
        idx = pd.Series([0, 1, 2], index=[10, 11, 12])
        m = _build_purchased_map(self._pairs(), idx, customers=np.array([2]))
        assert set(m) == {2}

    def test_anchor_shapes_agree(self):
        arr = np.array([[3, 100], [4, 200]], dtype=np.int64)
        assert purchase_anchors(arr, 0) == [(3, 100), (4, 200)]
        assert purchase_anchors([(3, 100), (4, 200)], 0) == [(3, 100), (4, 200)]
        assert purchase_anchors([3], 9) == [(3, 9)]
        assert purchase_anchors(None, 0) == []

    def test_calibration_same_for_arrays_and_lists(self):
        keys = np.array([1, 2], dtype=np.int64)
        items = np.array([3, 2])
        arrays = {1: np.array([[0, 1], [1, 2]], dtype=np.int64), 2: np.array([[5, 1]], dtype=np.int64)}
        lists = {k: [tuple(r) for r in v.tolist()] for k, v in arrays.items()}
        assert _calibrate_conversion_probability(keys, items, arrays, 0.5) == pytest.approx(
            _calibrate_conversion_probability(keys, items, lists, 0.5)
        )


class TestInventoryKeys:
    def test_keys_held_as_int32(self):
        acc = InventoryAccumulator()
        acc.add({
            "product_key": np.array([1, 2], dtype=np.int64),
            "location_key": np.array([3, 4], dtype=np.int64),
            "year": np.array([2021, 2021], dtype=np.int16),
            "month": np.array([1, 2], dtype=np.int8),
            "quantity_sold": np.array([5, 6], dtype=np.int32),
            "grain": "warehouse",
        })
        part = acc._parts[0]
        assert part["product_key"].dtype == np.int32
        assert part["location_key"].dtype == np.int32
        assert part["grain"] == "warehouse"
        df = acc.finalize()
        assert df["QuantitySold"].sum() == 11
