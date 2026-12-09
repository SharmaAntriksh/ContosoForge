"""Counter-based ChannelKey / TimeKey: order-level draws hashed on the order
entity key (OrderNumber), not the chunk RNG.

ChannelKey and TimeKey are constant within an order, so each is a pure function
of the order's OrderNumber -- independent of chunk_size, worker count, and the
order in which lines/orders are processed. These tests pin that property plus
the channel-aware hour weighting.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.facts.sales.sales_logic.columns import _CHANNEL_SALT, _timekey_by_channel_counter
from src.facts.sales.sales_logic.core.store_choice import choose_channels
from src.utils.hashing import hash_u01


# ---------------------------------------------------------------------------
# _timekey_by_channel_counter
# ---------------------------------------------------------------------------
def _restricted_lut():
    """channel_hour_lut where channel 1 opens 9-12h and channel 2 opens 18-22h."""
    lut = np.zeros((3, 24), dtype=np.float64)
    lut[1, 9:12] = 1.0 / 3
    lut[2, 18:22] = 1.0 / 4
    return lut


def test_timekey_is_pure_function_of_order_key():
    n = 400
    keys = (7000 + np.arange(n)).astype(np.int64)
    channels = np.where(np.arange(n) % 2 == 0, 1, 2).astype(np.int32)
    lut = _restricted_lut()

    t1 = _timekey_by_channel_counter(keys, channels, lut)
    t1b = _timekey_by_channel_counter(keys, channels, lut)
    assert np.array_equal(t1, t1b)              # deterministic

    perm = np.random.default_rng(0).permutation(n)
    t2 = _timekey_by_channel_counter(keys[perm], channels[perm], lut)
    assert np.array_equal(t1[perm], t2)         # pure function of (key, channel)

    assert t1.min() >= 0 and t1.max() < 1440


def test_timekey_respects_channel_operating_hours():
    n = 2000
    keys = (np.arange(n) + 1).astype(np.int64)
    channels = np.where(np.arange(n) % 2 == 0, 1, 2).astype(np.int32)
    lut = _restricted_lut()

    t = _timekey_by_channel_counter(keys, channels, lut)
    hours = t // 60
    assert set(np.unique(hours[channels == 1]).tolist()) <= {9, 10, 11}
    assert set(np.unique(hours[channels == 2]).tolist()) <= {18, 19, 20, 21}


def test_timekey_digital_fallback_when_no_lut():
    n = 1000
    keys = (np.arange(n) + 1).astype(np.int64)
    # No LUT and no channels -> digital hour profile, all 24 hours reachable.
    t = _timekey_by_channel_counter(keys, None, None)
    assert t.min() >= 0 and t.max() < 1440
    assert len(np.unique(t // 60)) > 12   # digital profile spreads across the day


def test_timekey_empty():
    assert _timekey_by_channel_counter(np.empty(0, dtype=np.int64), None, None).shape == (0,)


# ---------------------------------------------------------------------------
# choose_channels
# ---------------------------------------------------------------------------
def test_channel_is_pure_function_of_order_and_store():
    state = SimpleNamespace(
        store_channel_keys=[None, np.array([1, 2]), np.array([3, 4, 5])],
        channel_prob_by_store=[None, np.array([0.5, 0.5]), np.array([0.3, 0.3, 0.4])],
        customer_digital_access_by_key=None,
    )
    orders = np.arange(500, 1500)
    stores = orders % 2 + 1

    def channels(index):
        return choose_channels(
            state, stores[index], np.zeros(index.size, int), np.zeros(index.size, bool),
            hash_u01(_CHANNEL_SALT, orders[index]),
        )

    index = np.arange(orders.size)
    first = channels(index)
    shuffled = np.random.default_rng(0).permutation(index)
    assert np.array_equal(channels(shuffled), first[shuffled])
    for store in (1, 2):
        assert set(first[stores == store]) == set(state.store_channel_keys[store])
