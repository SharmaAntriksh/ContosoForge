"""Realistic returns and delivery status (review part 9).

Covers: return rates by channel, downloads, gift returns after Christmas, one
reason per returned line, no returns after the customer left or the store
closed, lines still in transit on the last day, and leftover chunk files.
"""
from __future__ import annotations

import os

import numpy as np
import pyarrow as pa
import pytest

from src.defaults import (
    RETURN_GIFT_SHARE,
    RETURN_HOLIDAY_RATE_FACTOR,
    RETURN_RATE_BY_CHANNEL,
    RETURN_RATE_DOWNLOAD_FACTOR,
)
from src.exceptions import SalesError
from src.facts.sales.output_paths import TABLE_SALES, TABLE_SALES_RETURN, OutputPaths
from src.facts.sales.prep.worker_cfg_builder import build_returns_policy
from src.facts.sales.sales_logic.core.delivery import compute_dates
from src.facts.sales.sales_worker.returns_builder import (
    ReturnsConfig,
    build_sales_returns_from_detail,
)
from tests.returns_fixtures import dim_keys

_DAY = np.timedelta64(1, "D")


def _detail(n, *, order_day="2024-03-12", ship_days=3, qty=1, channel=None, order_days=None):
    od = (
        np.asarray(order_days, dtype="datetime64[D]") if order_days is not None
        else np.full(n, np.datetime64(order_day, "D"))
    )
    cols = {
        "OrderNumber": pa.array(np.arange(1, n + 1, dtype=np.int32)),
        "OrderLineNumber": pa.array(np.ones(n, dtype=np.int32)),
        "OrderDate": pa.array(od, type=pa.date32()),
        "DueDate": pa.array(od + ship_days * _DAY, type=pa.date32()),
        "DeliveryDate": pa.array(od + ship_days * _DAY, type=pa.date32()),
        "Quantity": pa.array(np.full(n, qty, dtype=np.int32)),
        "NetPrice": pa.array(np.full(n, 25.0)),
        **dim_keys(n),
    }
    if channel is not None:
        cols["ChannelKey"] = pa.array(np.asarray(channel, dtype=np.int16))
    return pa.table(cols)


def _returned_share(result, mask_by_order: np.ndarray) -> float:
    returned = np.zeros(mask_by_order.size, dtype=bool)
    returned[np.unique(result["OrderNumber"].to_numpy()) - 1] = True
    return float(returned[mask_by_order].mean())


class TestReturnRateByLine:
    def test_online_lines_come_back_about_twice_as_often_as_store_lines(self):
        n = 60_000
        channel = np.where(np.arange(n) % 2 == 0, 1, 2)   # Store, Online
        cfg = ReturnsConfig(
            enabled=True, return_rate=0.1, channel_rate_factors=RETURN_RATE_BY_CHANNEL,
        )
        result = build_sales_returns_from_detail(_detail(n, channel=channel), chunk_seed=3, cfg=cfg)
        store = _returned_share(result, channel == 1)
        online = _returned_share(result, channel == 2)
        assert 1.7 < online / store < 2.3
        assert abs((store + online) / 2 - 0.1) < 0.006

    def test_a_high_return_rate_is_kept_when_chances_reach_one(self):
        n = 60_000
        channel = np.where(np.arange(n) % 2 == 0, 1, 8)   # Store, SocialCommerce
        cfg = ReturnsConfig(
            enabled=True, return_rate=0.6, channel_rate_factors=RETURN_RATE_BY_CHANNEL,
        )
        result = build_sales_returns_from_detail(_detail(n, channel=channel), chunk_seed=12, cfg=cfg)
        overall = _returned_share(result, np.ones(n, dtype=bool))
        assert abs(overall - 0.6) < 0.01
        assert _returned_share(result, channel == 8) > 1.8 * _returned_share(result, channel == 1)

    def test_downloads_are_rarely_returned(self):
        n = 60_000
        download_by_key = np.zeros(501, dtype=np.int8)
        download_by_key[1::2] = 1                      # odd ProductKeys are downloads
        cfg = ReturnsConfig(
            enabled=True, return_rate=0.1, download_rate_factor=RETURN_RATE_DOWNLOAD_FACTOR,
        )
        detail = _detail(n)
        result = build_sales_returns_from_detail(
            detail, chunk_seed=4, cfg=cfg, product_is_download_by_key=download_by_key,
        )
        is_download = download_by_key[detail["ProductKey"].to_numpy()] == 1
        ratio = _returned_share(result, is_download) / _returned_share(result, ~is_download)
        assert 0.08 < ratio < 0.25

    def test_orders_before_christmas_come_back_more_often(self):
        n = 60_000
        days = np.where(np.arange(n) % 2 == 0, np.datetime64("2024-10-10"), np.datetime64("2024-12-10"))
        cfg = ReturnsConfig(
            enabled=True, return_rate=0.1, holiday_rate_factor=RETURN_HOLIDAY_RATE_FACTOR,
        )
        result = build_sales_returns_from_detail(_detail(n, order_days=days), chunk_seed=5, cfg=cfg)
        october = _returned_share(result, np.arange(n) % 2 == 0)
        december = _returned_share(result, np.arange(n) % 2 == 1)
        assert 1.15 < december / october < 1.45


class TestGiftReturns:
    def test_gift_returns_wait_until_after_christmas(self):
        n = 4_000
        days = np.where(np.arange(n) % 2 == 0, np.datetime64("2024-10-10"), np.datetime64("2024-12-10"))
        cfg = ReturnsConfig(enabled=True, return_rate=1.0, max_lag_days=30, gift_share=1.0)
        result = build_sales_returns_from_detail(_detail(n, order_days=days), chunk_seed=6, cfg=cfg)
        order = result["OrderNumber"].to_numpy()
        ret = result["ReturnDate"].to_numpy().astype("datetime64[D]")
        gifts = order % 2 == 0                         # OrderNumber is row + 1
        assert (ret[gifts] >= np.datetime64("2024-12-26")).all()
        assert (ret[~gifts] < np.datetime64("2024-12-01")).all()

    def test_part_of_the_holiday_returns_stay_before_christmas(self):
        detail = _detail(6_000, order_day="2024-11-20")

        def after_christmas(share):
            cfg = ReturnsConfig(enabled=True, return_rate=1.0, max_lag_days=60, gift_share=share)
            ret = build_sales_returns_from_detail(detail, chunk_seed=7, cfg=cfg)["ReturnDate"]
            return float(np.mean(ret.to_numpy().astype("datetime64[D]") >= np.datetime64("2024-12-26")))

        natural = after_christmas(0.0)                # late returns without any gift
        expected = RETURN_GIFT_SHARE + (1.0 - RETURN_GIFT_SHARE) * natural
        assert abs(after_christmas(RETURN_GIFT_SHARE) - expected) < 0.03

    def test_gift_returns_keep_the_return_limit(self):
        n = 3_000
        cfg = ReturnsConfig(enabled=True, return_rate=1.0, max_lag_days=14, gift_share=1.0)
        detail = _detail(n, order_day="2024-11-20")
        result = build_sales_returns_from_detail(detail, chunk_seed=11, cfg=cfg)
        ret = result["ReturnDate"].to_numpy().astype("datetime64[D]")
        delivered = np.datetime64("2024-11-23", "D")
        assert (ret <= delivered + 14 * _DAY).all()
        assert (ret == delivered + 14 * _DAY).mean() > 0.9   # moved as far as allowed


def test_a_line_returned_on_several_days_keeps_one_reason():
    cfg = ReturnsConfig(
        enabled=True, return_rate=1.0, full_line_probability=1.0,
        split_return_rate=1.0, max_splits=3,
    )
    result = build_sales_returns_from_detail(_detail(3_000, qty=6), chunk_seed=8, cfg=cfg)
    df = result.to_pandas()
    assert (df.groupby("OrderNumber").ReturnSequence.max() > 1).all()
    assert (df.groupby("OrderNumber").ReturnReasonKey.nunique() == 1).all()


class TestNoReturnsAfterTheEnd:
    def _split_cfg(self):
        return ReturnsConfig(
            enabled=True, return_rate=1.0, full_line_probability=1.0,
            split_return_rate=1.0, max_splits=3, max_lag_days=40,
        )

    @staticmethod
    def _sequences_are_contiguous(df):
        return all(
            sorted(seq) == list(range(1, len(seq) + 1))
            for seq in df.groupby("OrderNumber").ReturnSequence.apply(list)
        )

    def test_no_returns_after_the_customer_left(self):
        detail = _detail(4_000, qty=6)
        delivered = np.datetime64("2024-03-15", "D")
        end_by_key = np.full(1001, np.iinfo(np.int64).max, dtype=np.int64)
        end_by_key[0::2] = (delivered + 12 * _DAY).astype(np.int64)   # even keys left
        result = build_sales_returns_from_detail(
            detail, chunk_seed=9, cfg=self._split_cfg(), customer_end_day_by_key=end_by_key,
        )
        df = result.to_pandas()
        days = df.ReturnDate.to_numpy().astype("datetime64[D]").astype(np.int64)
        assert (days <= end_by_key[df.CustomerKey.to_numpy()]).all()
        stayed = df.CustomerKey.to_numpy() % 2 == 1
        assert (days[stayed] > end_by_key[0]).any()
        assert self._sequences_are_contiguous(df)

    def test_no_returns_after_the_store_closed(self):
        detail = _detail(4_000, qty=6)
        close = np.full(51, np.datetime64("2262-04-11", "D"))
        close[1:26] = np.datetime64("2024-03-25", "D")                # stores 1-25 closed
        result = build_sales_returns_from_detail(
            detail, chunk_seed=10, cfg=self._split_cfg(), store_close_day_by_key=close,
        )
        df = result.to_pandas()
        ret = df.ReturnDate.to_numpy().astype("datetime64[D]")
        assert (ret < close[df.StoreKey.to_numpy()]).all()
        assert (ret[df.StoreKey.to_numpy() > 25] >= np.datetime64("2024-03-25")).any()
        assert self._sequences_are_contiguous(df)


def test_pipeline_returns_policy_uses_the_realistic_defaults():
    policy = build_returns_policy(
        returns_enabled_effective=True, returns_rate=0.08, returns_min_lag_days=1,
        returns_max_lag_days=60, returns_reason_keys=[1], returns_reason_probs=[1.0],
        returns_full_line_prob=0.85, returns_split_rate=0.2, returns_max_splits=3,
        returns_split_min_gap=3, returns_split_max_gap=20,
        returns_lag_distribution="triangular", returns_lag_mode=7, models_cfg=None,
    )
    assert tuple(policy.channel_rate_factors) == RETURN_RATE_BY_CHANNEL
    assert policy.download_rate_factor == RETURN_RATE_DOWNLOAD_FACTOR
    assert policy.gift_share == RETURN_GIFT_SHARE


class TestInTransit:
    def test_lines_arriving_after_the_last_day_are_in_transit(self):
        end = np.datetime64("2025-12-31", "D")
        order_dates = np.array([end - 30 * _DAY, end - _DAY, end, end], dtype="datetime64[D]")
        handed_over = np.array([False, False, False, True])
        out = compute_dates(
            4, np.arange(4), None, order_dates, handed_over=handed_over, data_end=end,
        )
        status = out["delivery_status"].tolist()
        assert status[0] != "In Transit"
        assert status[1] == "In Transit" and status[2] == "In Transit"
        assert status[3] == "On Time"                  # taken home on the last day
        assert (out["delivery_date"][1:3] > end).all()

    def test_a_line_not_yet_due_is_not_delayed(self):
        end = np.datetime64("2025-12-31", "D")
        cfg = {"enabled": True, "p_early": 0.0, "p_delayed": 1.0}
        out = compute_dates(
            200, np.arange(200), None, np.full(200, end), fulfillment_cfg=cfg, data_end=end,
        )
        assert set(out["delivery_status"].tolist()) == {"In Transit"}
        assert not out["is_order_delayed"].any()


    def test_a_line_overdue_on_the_last_day_stays_delayed(self):
        end = np.datetime64("2025-12-31", "D")
        n = 4_000
        order_dates = end - (np.arange(n) % 40).astype("timedelta64[D]")
        cfg = {
            "enabled": True, "p_early": 0.0, "p_delayed": 1.0,
            "delay_min": 1, "delay_max": 30, "delay_mode": 10,
        }
        out = compute_dates(
            n, np.arange(n), np.arange(n), order_dates, fulfillment_cfg=cfg, data_end=end,
        )
        status = np.asarray(out["delivery_status"])
        due, arrive = out["due_date"], out["delivery_date"]
        overdue = (due <= end) & (arrive > due)
        assert (status[overdue] == "Delayed").all()
        assert (status[(arrive > end) & (due > end)] == "In Transit").all()
        assert ((arrive > end) & (due <= end)).any() and (status == "In Transit").any()
        assert (np.asarray(out["is_order_delayed"]) == overdue).all()


class TestLeftoverChunks:
    def test_chunks_of_an_earlier_run_are_removed(self, tmp_path):
        paths = OutputPaths(file_format="parquet", out_folder=str(tmp_path))
        for t in (TABLE_SALES, TABLE_SALES_RETURN):
            paths.ensure_dirs(t)
        old = [
            paths.chunk_path(TABLE_SALES, 7, "parquet"),
            paths.chunk_path(TABLE_SALES, 9, "csv"),
            paths.merged_path(TABLE_SALES),
            paths.chunk_path(TABLE_SALES_RETURN, 3, "parquet"),
        ]
        keep = tmp_path / "sales" / "notes.txt"
        for p in old + [str(keep)]:
            open(p, "wb").close()
        for t in (TABLE_SALES, TABLE_SALES_RETURN):
            paths.remove_stale_outputs(t)
        assert not any(os.path.exists(p) for p in old)
        assert keep.exists()

    def test_delta_parts_of_an_earlier_run_are_removed(self, tmp_path):
        paths = OutputPaths(
            file_format="deltaparquet", out_folder=str(tmp_path),
            delta_output_folder=str(tmp_path / "delta"),
        )
        paths.ensure_dirs(TABLE_SALES)
        part = paths.delta_part_path(TABLE_SALES, 4)
        open(part, "wb").close()
        paths.remove_stale_outputs(TABLE_SALES)
        assert not os.path.exists(part)

    def test_a_chunk_that_cannot_be_removed_stops_the_run(self, tmp_path, monkeypatch):
        import src.facts.sales.output_paths as op

        paths = OutputPaths(file_format="csv", out_folder=str(tmp_path))
        paths.ensure_dirs(TABLE_SALES)
        open(paths.chunk_path(TABLE_SALES, 1, "csv"), "wb").close()

        def _locked(path):
            raise PermissionError("in use")

        monkeypatch.setattr(op.os, "remove", _locked)
        with pytest.raises(SalesError, match="earlier run"):
            paths.remove_stale_outputs(TABLE_SALES)
