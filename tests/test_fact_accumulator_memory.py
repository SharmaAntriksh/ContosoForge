"""Streamed facts hold only what they can use, and do not depend on chunk order.

Wishlists keep the purchases of their participants only, complaints keep the
order lines of the customers who could be chosen, stock keeps its keys as
int32, and budget keeps one exact total per key. Complainers are chosen by a fixed hash of the person, so the complaints
are the same whatever order the sales chunks arrive in.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.facts.complaints.accumulator import ComplaintsAccumulator
from src.facts.complaints.runner import (
    _choose_complainers,
    _complainer_count,
    _complainer_draw,
    _ComplaintsCfg,
    complainer_keep,
)
from src.facts.inventory.accumulator import InventoryAccumulator
from src.defaults import NS_PER_DAY
from src.exceptions import SalesError
from src.facts.budget.accumulator import BudgetAccumulator
from src.facts.shared.base_accumulator import (
    days_to_ns,
    narrow_int,
    ns_to_days,
    rows_to_keep,
    smallest_int,
)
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


class TestCompactTypes:
    def test_smallest_int(self):
        assert smallest_int(np.array([1, 100])).dtype == np.int8
        assert smallest_int(np.array([-1, 300])).dtype == np.int16
        assert smallest_int(np.array([70_000])).dtype == np.int32
        assert smallest_int(np.array([2**40])).dtype == np.int64
        assert smallest_int(np.array([1.5])).dtype == np.float64

    def test_whole_days_round_trip(self):
        ns = pd.to_datetime(["1999-12-31", "2021-03-01", "2040-01-01"]).values.astype("datetime64[ns]").view(np.int64)
        days = ns_to_days(ns)
        assert days.dtype == np.int32
        assert days_to_ns(days).tolist() == ns.tolist()

    def test_part_days_and_nat_stay_nanoseconds(self):
        for ns in (np.array([NS_PER_DAY + 1]), np.array([np.iinfo(np.int64).min])):
            kept = ns_to_days(ns)
            assert kept.dtype == np.int64
            assert days_to_ns(kept).tolist() == ns.tolist()


_DRAWS = np.array([np.inf, 0.9, 0.1, 0.8, 0.7, 0.2, 0.6, 0.5, 0.4, 0.3])


class TestComplaintsAccumulatorKeep:
    def test_keeps_only_the_lowest_but_records_every_customer(self):
        acc = ComplaintsAccumulator(_DRAWS, keep_lowest=2)
        acc.add(_complaint_part([1, 2, 3, 5, 5]))
        df = acc.finalize()
        assert sorted(df["CustomerKey"].tolist()) == [2, 5, 5]
        assert acc.customer_keys().tolist() == [1, 2, 3, 5]

    def test_has_data_when_a_chunk_keeps_no_line(self):
        acc = ComplaintsAccumulator(_DRAWS, keep_lowest=1)
        acc.add(_complaint_part([2]))
        acc.add(_complaint_part([1, 3], start_order=10))
        assert acc.has_data
        assert acc.finalize()["CustomerKey"].tolist() == [2]
        assert acc.customer_keys().tolist() == [1, 2, 3]

    def test_keeps_everyone_until_enough_are_seen(self):
        acc = ComplaintsAccumulator(_DRAWS, keep_lowest=3)
        acc.add(_complaint_part([1, 3]))
        assert sorted(acc.finalize()["CustomerKey"].tolist()) == [1, 3]

    def test_held_lines_are_dropped_once_out_of_the_lowest(self):
        acc = ComplaintsAccumulator(_DRAWS, keep_lowest=1)
        acc.add(_complaint_part([1, 1]))
        acc.add(_complaint_part([2], start_order=10))
        held = np.concatenate([p["customer_key"] for p in acc._parts])
        assert held.tolist() == [2]

    def test_keys_outside_the_draws_are_kept(self):
        acc = ComplaintsAccumulator(_DRAWS, keep_lowest=1)
        acc.add(_complaint_part([2, 50]))
        assert sorted(acc.finalize()["CustomerKey"].tolist()) == [2, 50]

    def test_draws_and_count_go_together(self):
        with pytest.raises(SalesError):
            ComplaintsAccumulator(_DRAWS)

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

    def test_finalize_for_some_customers_matches_filtering_after(self):
        acc = ComplaintsAccumulator()
        acc.add(_complaint_part([4, 1, 2, 4], start_order=10))
        acc.add(_complaint_part([2, 9, 1], start_order=1))
        whole = acc.finalize()
        some = acc.finalize(customers=np.array([1, 4]))
        expected = whole[whole["CustomerKey"].isin([1, 4])].reset_index(drop=True)
        pd.testing.assert_frame_equal(some, expected)
        assert len(acc.finalize(customers=np.array([77]))) == 0
        assert len(acc.finalize()) == 7

    def test_lines_are_held_compactly_and_given_back_exactly(self):
        part = _complaint_part([3, 1, 2], start_order=5)
        part["order_date_ns"] = part["order_date_ns"] + 7 * NS_PER_DAY
        part["due_date_ns"] = part["due_date_ns"] + 1  # not a whole day
        acc = ComplaintsAccumulator()
        acc.add(dict(part))
        held = acc._parts[0]
        assert held["customer_key"].dtype == np.int8
        assert held["order_date_ns"].dtype == np.int32
        assert held["due_date_ns"].dtype == np.int64
        df = acc.finalize()
        assert df["CustomerKey"].dtype == np.int64
        assert df["OrderNumber"].dtype == np.int64
        assert df["ChannelKey"].dtype == np.int64
        order = np.argsort(part["customer_key"], kind="stable")
        assert df["OrderDate"].values.view(np.int64).tolist() == part["order_date_ns"][order].tolist()
        assert df["DueDate"].values.view(np.int64).tolist() == part["due_date_ns"][order].tolist()

    def test_release_drops_lines_and_keys(self):
        acc = ComplaintsAccumulator()
        acc.add(_complaint_part([1, 2]))
        acc.release()
        assert acc._parts == [] and not acc.has_data
        assert len(acc.customer_keys()) == 0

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

    def test_count(self):
        assert _complainer_count(48_000, 0.03) == 1_440
        assert _complainer_count(10, 0.01) == 1
        assert _complainer_count(0, 0.5) == 1


class TestComplainerKeep:
    def _cfg(self, rate=0.03, enabled=True):
        section = SimpleNamespace(enabled=enabled, complaint_rate=rate, seed=600)
        return _cfg(complaints=section)

    def test_draws_and_most_complainers(self, tmp_path):
        _write_customers(tmp_path, 20_000)
        keep = complainer_keep(tmp_path, self._cfg())
        assert keep is not None
        draws, most = keep
        assert most == 600
        assert np.isinf(draws[0])  # key 0 is no customer
        keys = np.arange(1, 20_001, dtype=np.int64)
        assert draws[keys].tolist() == _complainer_draw(keys, 600).tolist()

    def test_none_when_off_or_keeping_everything(self, tmp_path):
        _write_customers(tmp_path, 100)
        assert complainer_keep(tmp_path, self._cfg(enabled=False)) is None
        assert complainer_keep(tmp_path, self._cfg(rate=1.0)) is None

    def test_none_without_customers(self, tmp_path):
        assert complainer_keep(tmp_path, self._cfg()) is None

    def _held_complainers(self, keep, buyer_chunks, c):
        acc = ComplaintsAccumulator(*keep)
        order = 1
        for chunk in buyer_chunks:
            acc.add(_complaint_part(chunk, start_order=order))
            order += len(chunk)
        chosen = _choose_complainers(acc.customer_keys(), c)
        held = set(acc.finalize(customers=chosen)["CustomerKey"].tolist())
        return chosen, held

    def test_few_buyers_still_keep_their_complainers(self, tmp_path):
        # 1,000 customers, 10 buy, 1% complain: the one complainer's draw is
        # often high, but it is among the lowest seen.
        _write_customers(tmp_path, 1_000)
        keep = complainer_keep(tmp_path, self._cfg(rate=0.01))
        c = _ComplaintsCfg(complaint_rate=0.01, seed=600)
        rng = np.random.default_rng(1)
        for _ in range(200):
            buyers = rng.choice(np.arange(1, 1_001), size=10, replace=False)
            chosen, held = self._held_complainers(keep, [buyers[:4], buyers[4:]], c)
            assert set(chosen.tolist()) <= held

    @pytest.mark.parametrize("rate", [0.0001, 0.03])
    def test_complainers_kept_whatever_the_chunk_order(self, tmp_path, rate):
        _write_customers(tmp_path, 20_000)
        keep = complainer_keep(tmp_path, self._cfg(rate=rate))
        c = _ComplaintsCfg(complaint_rate=rate, seed=600)
        rng = np.random.default_rng(2)
        buyers = rng.choice(np.arange(1, 20_001), size=10_000, replace=False)
        # Each buyer buys in two chunks, so held lines get dropped later.
        chunks = np.array_split(np.concatenate([buyers, rng.permutation(buyers)]), 8)
        for perm in (range(8), range(7, -1, -1), rng.permutation(8)):
            chosen, held = self._held_complainers(keep, [chunks[i] for i in perm], c)
            assert len(chosen) == round(10_000 * rate) or len(chosen) == 1
            assert set(chosen.tolist()) <= held

    def test_held_lines_are_few(self, tmp_path):
        _write_customers(tmp_path, 20_000)
        keep = complainer_keep(tmp_path, self._cfg())
        acc = ComplaintsAccumulator(*keep)
        keys = np.arange(1, 20_001, dtype=np.int64)
        for chunk in np.array_split(keys, 10):
            acc.add(_complaint_part(chunk))
        held = sum(len(p["customer_key"]) for p in acc._parts)
        # 600 can complain; lines checked against a slightly higher earlier
        # cutoff may stay, but far fewer than a tenth of the customers.
        assert 600 <= held < 800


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


class TestWishlistMerge:
    @staticmethod
    def _parts(seed, n_parts=60, rows=40):
        rng = np.random.default_rng(seed)
        return [{
            "customer_key": rng.integers(1, 20, rows).astype(np.int64),
            "product_key": rng.integers(1, 15, rows).astype(np.int64),
            "first_purchase_ns": rng.integers(0, 10**15, rows).astype(np.int64),
        } for _ in range(n_parts)]

    def test_merging_early_gives_the_same_pairs_and_dates(self, monkeypatch):
        parts = self._parts(11)
        monkeypatch.setattr(WishlistAccumulator, "_MERGE_ROWS_AT", 10**12)
        whole = WishlistAccumulator()
        for part in parts:
            whole.add(part)
        monkeypatch.setattr(WishlistAccumulator, "_MERGE_ROWS_AT", 50)
        merged = WishlistAccumulator()
        for part in parts:
            merged.add(part)
        assert len(merged._parts) < len(parts)
        held = sum(len(p["customer_key"]) for p in merged._parts)
        assert held <= 2 * 19 * 14 + 50
        pd.testing.assert_frame_equal(whole.finalize(), merged.finalize())

    def test_keeps_the_earliest_date(self, monkeypatch):
        monkeypatch.setattr(WishlistAccumulator, "_MERGE_ROWS_AT", 1)
        acc = WishlistAccumulator()
        for ns in (30, 10, 20):
            acc.add({
                "customer_key": np.array([1]), "product_key": np.array([2]),
                "first_purchase_ns": np.array([ns], dtype=np.int64),
            })
        acc._merge_parts()
        assert acc._parts[0]["first_purchase_ns"].tolist() == [10]
        assert acc._parts[0]["customer_key"].dtype == np.int32

    def test_parts_with_no_participant_are_skipped(self):
        acc = WishlistAccumulator(keep_customers=np.zeros(5, dtype=bool))
        acc.add({
            "customer_key": np.array([1]), "product_key": np.array([2]),
            "first_purchase_ns": np.array([3], dtype=np.int64),
        })
        assert acc._parts == []
        # Wishlists still run: they need sales, not participant purchases.
        assert acc.has_data
        assert len(acc.finalize()) == 0

    def test_no_data_before_any_sales(self):
        acc = WishlistAccumulator(keep_customers=np.zeros(5, dtype=bool))
        acc.add(None)
        acc.add({
            "customer_key": np.array([], dtype=np.int64),
            "product_key": np.array([], dtype=np.int64),
            "first_purchase_ns": np.array([], dtype=np.int64),
        })
        assert not acc.has_data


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


class TestInventoryMerge:
    @staticmethod
    def _random_parts(seed, n_parts=40, rows=50):
        rng = np.random.default_rng(seed)
        parts = []
        for _ in range(n_parts):
            parts.append({
                "product_key": rng.integers(1, 30, rows).astype(np.int32),
                "location_key": rng.integers(1, 4, rows).astype(np.int32),
                "year": rng.integers(2021, 2023, rows).astype(np.int16),
                "month": rng.integers(1, 13, rows).astype(np.int8),
                "quantity_sold": rng.integers(1, 9, rows).astype(np.int32),
                "grain": "warehouse",
            })
        return parts

    def test_merging_early_gives_the_same_totals(self, monkeypatch):
        parts = self._random_parts(7)
        whole = InventoryAccumulator()
        monkeypatch.setattr(InventoryAccumulator, "_MERGE_ROWS_AT", 10**12)
        for part in parts:
            whole.add(part)
        assert len(whole._parts) == len(parts)

        monkeypatch.setattr(InventoryAccumulator, "_MERGE_ROWS_AT", 100)
        merged = InventoryAccumulator()
        for part in parts:
            merged.add(part)
        assert len(merged._parts) < len(parts)
        assert merged._parts[0]["grain"] == "warehouse"

        pd.testing.assert_frame_equal(whole.finalize(), merged.finalize())
        assert list(merged.finalize().columns) == [
            "ProductKey", "WarehouseKey", "Year", "Month", "QuantitySold",
        ]

    def test_held_rows_stay_near_the_distinct_keys(self, monkeypatch):
        monkeypatch.setattr(InventoryAccumulator, "_MERGE_ROWS_AT", 100)
        acc = InventoryAccumulator()
        for part in self._random_parts(3, n_parts=400):
            acc.add(part)
        held = sum(len(p["quantity_sold"]) for p in acc._parts)
        distinct = 29 * 3 * 2 * 12
        assert held <= 2 * distinct + 100

    def test_merged_part_is_sorted_and_summed(self, monkeypatch):
        monkeypatch.setattr(InventoryAccumulator, "_MERGE_ROWS_AT", 2)
        acc = InventoryAccumulator()
        for pk, qty in ((5, 1), (2, 3), (5, 4)):
            acc.add({
                "product_key": np.array([pk]), "location_key": np.array([1]),
                "year": np.array([2021], dtype=np.int16), "month": np.array([1], dtype=np.int8),
                "quantity_sold": np.array([qty], dtype=np.int32), "grain": "store",
            })
        assert len(acc._parts) == 2  # the third waits for more rows
        acc._merge_parts()
        part = acc._parts[0]
        assert len(acc._parts) == 1
        assert part["product_key"].tolist() == [2, 5]
        assert part["quantity_sold"].tolist() == [3, 5]
        assert part["grain"] == "store"
        assert acc.finalize()["StoreKey"].tolist() == [1, 1]

    def test_mixed_formats_are_left_for_finalize(self, monkeypatch):
        monkeypatch.setattr(InventoryAccumulator, "_MERGE_ROWS_AT", 1)
        acc = InventoryAccumulator()
        acc.add({
            "product_key": np.array([1]), "store_key": np.array([1]),
            "year": np.array([2021]), "month": np.array([1]),
            "quantity_sold": np.array([2]),
        })
        acc.add({
            "product_key": np.array([1]), "location_key": np.array([1]),
            "year": np.array([2021]), "month": np.array([1]),
            "quantity_sold": np.array([2]), "grain": "warehouse",
        })
        assert len(acc._parts) == 2


class TestRelease:
    def test_every_collector_can_drop_its_parts(self):
        stock = InventoryAccumulator()
        stock.add({
            "product_key": np.array([1]), "location_key": np.array([1]),
            "year": np.array([2021], dtype=np.int16), "month": np.array([1], dtype=np.int8),
            "quantity_sold": np.array([2], dtype=np.int32), "grain": "store",
        })
        wish = WishlistAccumulator()
        wish.add({
            "customer_key": np.array([1]), "product_key": np.array([2]),
            "first_purchase_ns": np.array([3], dtype=np.int64),
        })
        budget = BudgetAccumulator(np.array(["US"]), np.array(["Audio"]))
        budget.add_sales({
            "country_id": np.array([0]), "category_id": np.array([0]),
            "year": np.array([2021]), "month": np.array([1]), "channel_key": np.array([1]),
            "sales_cents": np.array([1000.0]), "sales_qty": np.array([1.0]),
        })
        for acc in (stock, wish, budget):
            assert acc.has_data
            acc.release()
            assert not acc.has_data

    def test_wishlist_finalize_single_unsorted_part(self):
        acc = WishlistAccumulator()
        acc.add({
            "customer_key": np.array([2, 1, 2]), "product_key": np.array([5, 7, 5]),
            "first_purchase_ns": np.array([9, 4, 3], dtype=np.int64),
        })
        df = acc.finalize()
        assert df["CustomerKey"].tolist() == [1, 2]
        assert df["FirstPurchaseDate"].values.view(np.int64).tolist() == [4, 3]
        assert df["CustomerKey"].dtype == np.int64


def _budget_part(rng, n=200):
    return {
        "country_id": rng.integers(0, 3, n).astype(np.int32),
        "category_id": rng.integers(0, 4, n).astype(np.int32),
        "year": rng.integers(2021, 2024, n).astype(np.int16),
        "month": rng.integers(1, 13, n).astype(np.int8),
        "channel_key": rng.integers(1, 4, n).astype(np.int32),
        "sales_cents": rng.integers(1, 10**9, n).astype(np.float64),
        "sales_qty": rng.integers(1, 1000, n).astype(np.float64),
    }


class TestBudgetTotals:
    _LABELS = (np.array(["US", "UK", "DE"]), np.array(["A", "B", "C", "D"]))

    def _run(self, parts):
        acc = BudgetAccumulator(*self._LABELS)
        for part in parts:
            acc.add_sales(part)
        return acc, acc.finalize_sales()

    def test_same_totals_whatever_the_chunk_order(self, monkeypatch):
        monkeypatch.setattr(BudgetAccumulator, "_MERGE_ROWS_AT", 300)
        rng = np.random.default_rng(5)
        parts = [_budget_part(rng) for _ in range(12)]
        _, forward = self._run(parts)
        _, backward = self._run(parts[::-1])
        pd.testing.assert_frame_equal(forward, backward)
        # Matches adding everything up at once, to the cent.
        everything = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
        expected = everything.groupby(
            ["country_id", "category_id", "year", "month", "channel_key"],
        )["sales_cents"].sum()
        assert (forward["SalesAmount"] * 100).round().astype(np.int64).tolist() == expected.astype(np.int64).tolist()
        assert forward["SalesQuantity"].dtype == np.float64

    def test_held_rows_stay_near_one_per_key(self, monkeypatch):
        monkeypatch.setattr(BudgetAccumulator, "_MERGE_ROWS_AT", 300)
        rng = np.random.default_rng(6)
        acc, _ = self._run([])
        for _ in range(50):
            acc.add_sales(_budget_part(rng))
        held = sum(len(p["sales_cents"]) for p in acc._sales_parts)
        assert held <= 3 * 4 * 3 * 12 * 3 + 2 * 300

    def test_sorted_by_key(self):
        rng = np.random.default_rng(7)
        _, df = self._run([_budget_part(rng), _budget_part(rng)])
        keys = df[["Country", "Category", "Year", "Month", "ChannelKey"]]
        assert not keys.duplicated().any()
        assert df["Year"].dtype == np.int16 and df["Month"].dtype == np.int8
