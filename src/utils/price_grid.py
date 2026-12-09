"""Price points shared by the product catalog and sales-time pricing.

Both stages must land on the same grid. Otherwise a cheap product is sold well
above its list price (a $1.99 item on a "$1 steps plus .99" grid costs $2.99).
"""
from __future__ import annotations

import numpy as np

# Rounding a cost may move the margin by at most this share of the price.
MAX_COST_ROUNDING = 0.05
# Rounding price and cost must leave at least this share of the margin.
MIN_MARGIN_KEPT = 0.5


def ending_offset(step, ending) -> np.ndarray:
    """Amount below a multiple of *step* at which a price point sits.

    $5 steps with a .99 ending give 4.99, 9.99, ...; 10-cent steps give 0.09,
    0.19, ... An ending of 0 puts points on the multiples themselves.
    """
    step = np.asarray(step, dtype=np.float64)
    ending = np.asarray(ending, dtype=np.float64)
    offset = np.where(ending <= 0.0, 0.0, 1.0 - ending)
    within = np.round(np.fmod(offset, step), 4)
    within = np.where(within >= step - 1e-6, 0.0, within)
    return np.where(step < 1.0, within, offset)


def price_point(price, units, step, offset) -> np.ndarray:
    """Price point number *units*, or *price* to the cent below the first one."""
    cents = np.maximum(np.round(price, 2), 0.01)
    return np.where(units < 1.0, cents, np.round(units * step - offset, 4))


def _cents(x) -> np.ndarray:
    return np.maximum(np.round(x, 2), 0.01)


def close_cost(raw, rounded, price, raw_price=None) -> np.ndarray:
    """*rounded* cost, or a cost to the cent where rounding distorts the margin.

    *price* is the final price and *raw_price* the one before rounding, if that
    differs. A product with a margin before rounding always keeps one.
    """
    raw = np.asarray(raw, dtype=np.float64)
    rounded = np.asarray(rounded, dtype=np.float64)
    price = np.asarray(price, dtype=np.float64)
    raw_price = price if raw_price is None else np.asarray(raw_price, dtype=np.float64)

    cost = np.where(np.abs(rounded - raw) > MAX_COST_ROUNDING * price, _cents(raw), rounded)
    cost_share = np.divide(raw, raw_price, out=np.ones_like(price), where=raw_price > 0)
    margin = 1.0 - cost_share
    thin = price - cost < MIN_MARGIN_KEPT * margin * price
    cost = np.where((margin > 0) & thin, _cents(price * cost_share), cost)
    return np.where(margin > 0, np.minimum(cost, np.maximum(price - 0.01, 0.01)), cost)
