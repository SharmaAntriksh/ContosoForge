from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pyarrow as pa

from src.defaults import (
    RETURN_GIFT_SPREAD_DAYS,
    RETURN_HOLIDAY_ORDER_WINDOW,
    RETURN_REASON_KEYS,
    RETURN_REASON_DEFAULT_WEIGHTS,
    RETURN_REASON_LATE_DELIVERY_KEY,
    RETURN_REASON_OTHER_KEY,
    RETURN_REASON_QUALITY_KEYS,
    RETURN_REASON_SHIPPING_DAMAGE_KEY,
)
from src.exceptions import SalesError
from src.facts.sales.sales_logic.core.delivery import line_friction
from src.utils.hashing import hash_i64

# ReturnEventKey is a counter-based hash of the event's globally-unique identity
# (OrderNumber, OrderLineNumber, ReturnSequence) — no per-chunk offset/capacity
# coordination needed.
_RETURN_EVENT_SALT = np.uint64(0x8E7040DE00000001)


# Columns required from OrderDetail to produce a returns fact table.
#
# The first block is consumed by the returns *logic* (dates, quantities, reasons,
# friction). The dimension keys that follow are pure carry-through: they are
# snapshotted from the sold line onto each return event so Returns is a first-class
# star fact (direct Customer/Product/Store/Employee relationships) rather than one
# that can only be sliced by routing filter context through Sales.
RETURNS_REQUIRED_DETAIL_COLS: tuple[str, ...] = (
    "OrderNumber",
    "OrderLineNumber",
    "OrderDate",
    "DueDate",
    "DeliveryDate",
    "Quantity",
    "NetPrice",
    # Snapshot-at-sale dimension keys (carry-through)
    "CustomerKey",
    "ProductKey",
    "StoreKey",
    "EmployeeKey",
)

# Output schema for the Returns fact table.
#
# Notes on semantics:
# - CustomerKey/ProductKey/StoreKey/EmployeeKey are snapshotted from the sold line
#   (value-at-transaction), so under SCD2 the ProductKey is the exact product
#   *version* that was sold. They enable direct star relationships to those dims.
# - ReturnNetPrice is the PER-UNIT net price of the sold line (= Sales.NetPrice);
#   the return amount is ReturnQuantity * ReturnNetPrice, as in Sales.
RETURNS_SCHEMA = pa.schema(
    [
        ("OrderNumber", pa.int32()),
        ("OrderLineNumber", pa.int32()),
        ("CustomerKey", pa.int32()),
        ("ProductKey", pa.int32()),
        ("StoreKey", pa.int32()),
        ("EmployeeKey", pa.int32()),
        ("ReturnDate", pa.date32()),
        ("ReturnReasonKey", pa.int32()),
        ("ReturnQuantity", pa.int32()),
        ("ReturnNetPrice", pa.float64()),
        ("ReturnSequence", pa.int32()),
        ("ReturnEventKey", pa.int64()),
    ]
)

@dataclass(frozen=True)
class ReturnsConfig:
    enabled: bool = False
    return_rate: float = 0.0
    min_lag_days: int = 0
    max_lag_days: int = 60
    # Lag shape between delivery and return. Source: models.yaml ->
    # returns.lag_days.{distribution,mode}. Default "uniform" preserves the
    # historical behavior for direct construction (e.g. tests); the pipeline
    # passes the configured value (models.yaml ships "triangular").
    lag_distribution: str = "uniform"
    lag_mode: int = 7
    reason_keys: Sequence[int] = RETURN_REASON_KEYS
    reason_probs: Sequence[float] = tuple(RETURN_REASON_DEFAULT_WEIGHTS[k] for k in RETURN_REASON_KEYS)
    full_line_probability: float = 0.85
    split_return_rate: float = 0.0
    max_splits: int = 3
    split_min_gap: int = 3
    split_max_gap: int = 20
    # Fulfillment-friction coupling (recomputed per line from
    # OrderNumber+OrderLineNumber). Defaults 0.0 => no effect (byte-identical to
    # the pre-3.4 behavior for direct/unit construction).
    friction_return_boost: float = 0.0   # p_return_i = rate * (1 + boost*friction_i)
    friction_lag_shorten: float = 0.0    # lag_i *= (1 - shorten*friction_i)
    product_return_risk_strength: float = 0.0
    product_defect_reason_strength: float = 0.0
    quality_keys: frozenset = RETURN_REASON_QUALITY_KEYS
    # Relative return chance per line, rescaled so return_rate stays the overall
    # share. Defaults leave every line alike; the pipeline passes the values
    # from defaults.py (RETURN_RATE_BY_CHANNEL and the factors after it).
    channel_rate_factors: tuple = ()      # index = ChannelKey
    download_rate_factor: float = 1.0
    holiday_rate_factor: float = 1.0
    gift_share: float = 0.0               # holiday returns that wait until after Christmas
    gift_spread_days: int = RETURN_GIFT_SPREAD_DAYS
    holiday_order_window: tuple = RETURN_HOLIDAY_ORDER_WINDOW


def _returns_schema_for(so_type: pa.DataType) -> pa.Schema:
    """RETURNS_SCHEMA with OrderNumber set to *so_type*.

    Returns mirror the dtype the detail table carries for OrderNumber, so a
    large run with int64 order numbers produces int64 here too (rather than
    silently truncating to the int32 default).
    """
    if so_type == pa.int32():
        return RETURNS_SCHEMA
    return pa.schema([
        pa.field(f.name, so_type) if f.name == "OrderNumber" else f
        for f in RETURNS_SCHEMA
    ])


def _empty_returns_table(so_type: pa.DataType = pa.int32()) -> pa.Table:
    schema = _returns_schema_for(so_type)
    arrays = [pa.array([], type=f.type) for f in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def _reason_cdf(weights: np.ndarray) -> np.ndarray:
    """Normalize cumulative weights while preserving zero-weight intervals."""
    cdf = np.cumsum(weights, axis=-1)
    total = cdf[..., -1:].copy()
    np.divide(cdf, total, out=cdf, where=total > 0)
    return cdf


def _sample_return_reasons(
    rng: np.random.Generator,
    reason_keys: np.ndarray,
    reason_probs: np.ndarray,
    delivered_late: np.ndarray,
    shipped: np.ndarray,
    quality_mask: np.ndarray,
    quality_multiplier: np.ndarray | None,
) -> np.ndarray:
    # Only a late line can be returned for its late delivery, and only one that
    # was shipped for shipping damage.
    eligible = np.tile(reason_probs, (delivered_late.size, 1))
    eligible[np.ix_(~delivered_late, reason_keys == RETURN_REASON_LATE_DELIVERY_KEY)] = 0.0
    eligible[np.ix_(~shipped, reason_keys == RETURN_REASON_SHIPPING_DAMAGE_KEY)] = 0.0

    weights = eligible
    if quality_multiplier is not None:
        weights = eligible.copy()
        weights[:, quality_mask] *= quality_multiplier[:, None]
        # If risk weighting erases all eligible reasons, keep the eligible base
        # distribution. This must not restore a reason forbidden for the line.
        zero_weight = ~weights.any(axis=1)
        weights[zero_weight] = eligible[zero_weight]

    # A row with no eligible positive weights has a zero CDF and selects Other.
    # This can occur when the configuration gives all weight to Late delivery.
    keys = np.append(reason_keys, np.int32(RETURN_REASON_OTHER_KEY))
    draw = rng.random(delivered_late.size)
    return keys[(draw[:, None] >= _reason_cdf(weights)).sum(axis=1)]


def _in_holiday_window(order_days: np.ndarray, window) -> np.ndarray:
    """Bool per line: ordered inside the (month, day) window of the same year."""
    (m0, d0), (m1, d1) = window
    months = order_days.astype("datetime64[M]")
    month = months.astype(np.int64) % 12 + 1
    day = (order_days - months.astype("datetime64[D]")).astype(np.int64) + 1
    key = month * 100 + day
    return (key >= m0 * 100 + d0) & (key <= m1 * 100 + d1)


def _line_rate_factor(
    detail: pa.Table,
    product_keys: np.ndarray,
    in_season: np.ndarray,
    cfg: "ReturnsConfig",
    product_is_download_by_key,
) -> np.ndarray | float:
    """Relative return chance per line from channel, downloads and gift season.

    Not rescaled here: ``_calibrate_to_share`` rescales the final chances so the
    share of lines returned stays as it was without these factors. Returns 1.0
    when no factor applies.
    """
    factor = np.ones(product_keys.size, dtype=np.float64)
    changed = False
    if cfg.channel_rate_factors and "ChannelKey" in detail.column_names:
        lut = np.asarray(cfg.channel_rate_factors, dtype=np.float64)
        ch = _as_np_i64(_col_np(detail, "ChannelKey"))
        known = (ch >= 0) & (ch < lut.size)
        factor[known] *= lut[ch[known]]
        changed = True
    if product_is_download_by_key is not None and cfg.download_rate_factor != 1.0:
        lut = np.asarray(product_is_download_by_key)
        keys = np.asarray(product_keys, dtype=np.int64)
        known = (keys >= 0) & (keys < lut.size)
        download = np.zeros(keys.size, dtype=bool)
        download[known] = lut[keys[known]] != 0
        factor[download] *= float(cfg.download_rate_factor)
        changed = True
    if cfg.holiday_rate_factor != 1.0:
        factor[in_season] *= float(cfg.holiday_rate_factor)
        changed = True
    return factor if changed else 1.0


def _calibrate_to_share(p: np.ndarray, target: float, iterations: int = 40) -> np.ndarray:
    """Scale chances *p* so that their mean after clipping to [0, 1] is *target*.

    Plain rescaling before the clip would lose the part cut off above 1, so a
    high return rate would come out lower than configured. The mean after the
    clip grows with the scale, so a few fixed-point steps settle it; a target
    that clipping cannot reach ends at the closest scale.
    """
    p = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    if p.size == 0 or target <= 0.0:
        return np.zeros_like(p)
    scale = 1.0
    for _ in range(iterations):
        current = float(np.minimum(scale * p, 1.0).mean())
        if current <= 0.0 or abs(current - target) <= 1e-12:
            break
        scale *= target / current
    return np.minimum(scale * p, 1.0)


def _days_by_key(lut, keys: np.ndarray) -> np.ndarray:
    """Epoch day per key from a dense lookup; keys outside it get no limit."""
    days = np.asarray(lut)
    if np.issubdtype(days.dtype, np.datetime64):
        days = days.astype("datetime64[D]").astype(np.int64)
    out = np.full(keys.size, np.iinfo(np.int64).max, dtype=np.int64)
    k = np.asarray(keys, dtype=np.int64)
    known = (k >= 0) & (k < days.size)
    out[known] = days[k[known]]
    return out


def _as_np_i64(x) -> np.ndarray:
    arr = np.asarray(x)
    return arr if arr.dtype == np.int64 else arr.astype(np.int64, copy=False)


def _as_np_i32(x) -> np.ndarray:
    arr = np.asarray(x)
    return arr if arr.dtype == np.int32 else arr.astype(np.int32, copy=False)


def _as_np_f64(x) -> np.ndarray:
    arr = np.asarray(x)
    return arr if arr.dtype == np.float64 else arr.astype(np.float64, copy=False)


def _ensure_required_columns(detail: pa.Table) -> None:
    missing = [c for c in RETURNS_REQUIRED_DETAIL_COLS if c not in detail.column_names]
    if missing:
        raise SalesError(f"Returns builder: missing required column(s): {missing!r}")


def _col_np(table: pa.Table, name: str) -> np.ndarray:
    """
    Convert a table column to a NumPy array (materializing if required).
    """
    if name not in table.column_names:
        raise SalesError(f"Returns builder: missing required column {name!r}")

    col = table[name]
    # table[name] is typically a ChunkedArray.
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
        # combine_chunks() returns an Array (or a ChunkedArray with 1 chunk depending on version).
        if isinstance(col, pa.ChunkedArray):
            col = col.chunk(0)

    return col.to_numpy(zero_copy_only=False)


def _to_np_date_days(x: np.ndarray) -> np.ndarray:
    """
    Normalize input to numpy datetime64[D].

    Handles:
    - numpy datetime64 (any unit)
    - object arrays of python date/datetime
    - strings parsable by numpy
    """
    if np.issubdtype(x.dtype, np.datetime64):
        return x.astype("datetime64[D]", copy=False)

    # object/strings -> let numpy parse; this may raise if unparseable.
    return np.asarray(x, dtype="datetime64[D]")


def _validate_cfg(cfg: ReturnsConfig) -> tuple[float, int, int, np.ndarray, np.ndarray]:
    """
    Returns:
      (return_rate, min_lag_days, max_lag_days, reason_keys_i64, reason_probs_f64_normalized)
    """
    if not isinstance(cfg.enabled, bool):
        raise SalesError("ReturnsConfig.enabled must be a bool.")

    # return_rate validation
    rr = float(cfg.return_rate)
    if not np.isfinite(rr):
        raise SalesError("ReturnsConfig.return_rate must be finite.")
    if rr < 0.0 or rr > 1.0:
        raise SalesError("ReturnsConfig.return_rate must be in [0, 1].")

    # min_lag_days validation (allow 0)
    min_lag = int(getattr(cfg, 'min_lag_days', 0))
    if min_lag < 0:
        raise SalesError('ReturnsConfig.min_lag_days must be >= 0.')

    # max_lag_days validation (allow 0)
    max_lag = int(cfg.max_lag_days)
    if max_lag < 0:
        raise SalesError("ReturnsConfig.max_lag_days must be >= 0.")

    if min_lag > max_lag:
        raise SalesError('ReturnsConfig.min_lag_days must be <= max_lag_days.')

    # reasons
    rk = _as_np_i32(list(cfg.reason_keys))
    rp = _as_np_f64(list(cfg.reason_probs))

    if rk.size == 0:
        rk = np.array([1], dtype=np.int32)
        rp = np.array([1.0], dtype=np.float64)

    if rp.size != rk.size:
        raise SalesError("ReturnsConfig.reason_probs must match reason_keys length.")

    if not np.all(np.isfinite(rp)):
        raise SalesError("ReturnsConfig.reason_probs must be finite.")
    if np.any(rp < 0):
        raise SalesError("ReturnsConfig.reason_probs must be >= 0.")

    s = float(rp.sum())
    if s > 0.0:
        rp = rp / s

    return rr, min_lag, max_lag, rk, rp


def _draw_base_lag(
    rng: np.random.Generator,
    m: int,
    lo: int,
    hi: int,
    distribution: str,
    mode: int,
) -> np.ndarray:
    """Draw ``m`` integer return lags (days), each in ``[lo, hi]``.

    The shape is set by ``distribution`` (from models.yaml ->
    returns.lag_days.distribution):

      - "uniform"     : flat over [lo, hi] (historical behavior)
      - "triangular"  : peaked at ``mode`` (clamped into [lo, hi])
      - "normal"      : centered at ``mode``, sigma ≈ (hi-lo)/6 so ~99.7% of
                        mass falls within [lo, hi] before clamping

    Unknown names fall back to uniform. For a degenerate range (hi <= lo) every
    lag is ``lo`` and no RNG is consumed. Note: the pre-refactor code only
    skipped the draw when ``hi == 0``; for ``min_lag == max_lag > 0`` it still
    drew a (constant) value from ``rng``, so the return-RNG stream for that edge
    config differs from older versions (the lags themselves are unchanged).
    """
    if hi <= lo:
        return np.full(m, lo, dtype=np.int32)

    dist = str(distribution or "uniform").strip().lower()
    if dist in ("triangular", "normal"):
        peak = float(min(max(int(mode), lo), hi))  # clamp mode into [lo, hi]
        if dist == "triangular":
            vals = rng.triangular(lo, peak, hi, size=m)
        else:  # normal
            vals = rng.normal(peak, max(1.0, (hi - lo) / 6.0), size=m)
        return np.clip(np.rint(vals), lo, hi).astype(np.int32)

    # uniform (default / unrecognized) — identical RNG draw to the legacy path
    return rng.integers(lo, hi + 1, size=m, dtype=np.int32)


def build_sales_returns_from_detail(
    detail: pa.Table,
    *,
    chunk_seed: int,
    cfg: ReturnsConfig,
    product_return_risk_by_key=None,
    product_defect_risk_by_key=None,
    product_is_download_by_key=None,
    customer_end_day_by_key=None,
    store_close_day_by_key=None,
) -> pa.Table:
    """
    Build Returns event rows from OrderDetail lines.

    Supports multi-event returns: a single line item can produce multiple
    return events on different dates (e.g., return 5 of 10 on day 3, then
    2 more on day 8, keeping 3).

    Returns stop when the customer leaves (``customer_end_day_by_key``, epoch
    days by CustomerKey) and when the store of the sale closes
    (``store_close_day_by_key``, dates by StoreKey): later events are dropped,
    and as their dates follow ReturnSequence, the sequence stays 1, 2, ...

    Determinism: seeded from chunk_seed.
    """
    # Mirror the detail table's OrderNumber dtype (int32 or, for large runs,
    # int64) so returns never truncate the order number.
    _so_type = (
        detail.schema.field("OrderNumber").type
        if "OrderNumber" in detail.schema.names
        else pa.int32()
    )

    if not cfg.enabled:
        return _empty_returns_table(_so_type)

    rr, min_lag, max_lag, reason_keys, reason_probs = _validate_cfg(cfg)
    if rr <= 0.0:
        return _empty_returns_table(_so_type)

    n = int(detail.num_rows)
    if n <= 0:
        return _empty_returns_table(_so_type)

    _ensure_required_columns(detail)
    detail_cc = detail.combine_chunks()

    rng = np.random.default_rng(int(chunk_seed) ^ 0xA5A5_F00D)

    qty_all = _as_np_i32(_col_np(detail_cc, "Quantity"))
    if qty_all.size != n:
        raise SalesError("Returns builder: unexpected Quantity length mismatch.")

    # OrderNumber/line for all rows — the friction latent keys on them, and the
    # masked subset feeds the returns output. Read as int64 so large order
    # numbers aren't truncated; the output is built back to _so_type below.
    so_all = _as_np_i64(_col_np(detail_cc, "OrderNumber"))
    line_all = _as_np_i32(_col_np(detail_cc, "OrderLineNumber"))
    prod_all = _as_np_i32(_col_np(detail_cc, "ProductKey"))

    def _risk_for_keys(lookup, keys):
        if lookup is None:
            return np.ones(len(keys), dtype=np.float64)
        _lut = np.asarray(lookup, dtype=np.float64)
        _keys = np.asarray(keys, dtype=np.int64)
        _out = np.ones(len(_keys), dtype=np.float64)
        _valid = (_keys >= 0) & (_keys < len(_lut))
        _out[_valid] = _lut[_keys[_valid]]
        return np.where(np.isfinite(_out) & (_out > 0.0), _out, 1.0)

    # Shared fulfillment friction couples returns to delivery — the
    # SAME per-line friction the delivery pass used (recomputed here from
    # OrderNumber+line) makes late-delivered lines both more likely to be
    # returned and returned sooner.
    # Lines handed over in a store (due on the order date) had no delivery: they
    # get the average friction.
    order_all = _to_np_date_days(_col_np(detail_cc, "OrderDate"))
    shipped_all = _to_np_date_days(_col_np(detail_cc, "DueDate")) > order_all
    in_season = _in_holiday_window(order_all, cfg.holiday_order_window)
    use_friction = (cfg.friction_return_boost > 0.0) or (cfg.friction_lag_shorten > 0.0)
    friction_all = (
        np.where(shipped_all, line_friction(so_all, line_all), 0.5) if use_friction else None
    )

    # Select candidate return lines (only positive-quantity lines can be returned).
    _return_mult = _risk_for_keys(product_return_risk_by_key, prod_all)
    _risk_strength = max(0.0, float(cfg.product_return_risk_strength))
    _return_mult = np.maximum(0.0, 1.0 + _risk_strength * (_return_mult - 1.0))
    if cfg.friction_return_boost > 0.0 and friction_all is not None:
        # line_friction is uniform on [0,1]. Divide by its analytical mean
        # factor so friction changes *which* lines return without moving the
        # configured portfolio return-rate anchor.
        _boost = float(cfg.friction_return_boost)
        _friction_mult = (1.0 + _boost * friction_all) / (1.0 + 0.5 * _boost)
    else:
        _friction_mult = 1.0
    _line_factor = _line_rate_factor(
        detail_cc, prod_all, in_season, cfg, product_is_download_by_key,
    )
    _base_p = rr * _return_mult * _friction_mult
    if isinstance(_line_factor, np.ndarray):
        # Channel, download and season move returns between lines; the share
        # of lines returned stays what the other factors give.
        _target = float(np.clip(np.broadcast_to(_base_p, (n,)), 0.0, 1.0).mean()) if n else 0.0
        p_return = _calibrate_to_share(_base_p * _line_factor, _target)
    else:
        p_return = np.clip(_base_p, 0.0, 1.0)
    mask = (rng.random(n) < p_return) & (qty_all > 0)
    if not bool(mask.any()):
        return _empty_returns_table(_so_type)

    so = so_all[mask]
    line = line_all[mask]
    delivery_raw = _col_np(detail_cc, "DeliveryDate")[mask]
    delivery = _to_np_date_days(delivery_raw)
    qty = qty_all[mask]
    net_price = _as_np_f64(_col_np(detail_cc, "NetPrice"))[mask]
    due = _to_np_date_days(_col_np(detail_cc, "DueDate")[mask])
    friction = friction_all[mask] if friction_all is not None else None

    # Snapshot-at-sale dimension keys — pure carry-through (no RNG consumed), so
    # the rest of the returns table stays byte-identical; only these columns are
    # added. Masked to the returned lines here, expanded per event below.
    cust = _as_np_i32(_col_np(detail_cc, "CustomerKey"))[mask]
    prod = prod_all[mask]
    defect_risk = _risk_for_keys(product_defect_risk_by_key, prod)
    store = _as_np_i32(_col_np(detail_cc, "StoreKey"))[mask]
    emp = _as_np_i32(_col_np(detail_cc, "EmployeeKey"))[mask]

    m = int(qty.size)
    if m == 0:
        return _empty_returns_table(_so_type)

    # --- Determine return quantity per line ---
    full_line = rng.random(m) < cfg.full_line_probability
    u = rng.random(m)
    ret_qty = np.where(
        full_line,
        qty,
        (np.floor(u * qty).astype(np.int32) + 1).clip(1, qty),
    ).astype(np.int32)

    # --- Determine number of events per line (vectorized) ---
    max_splits = max(1, cfg.max_splits)
    num_events = np.ones(m, dtype=np.int32)
    if cfg.split_return_rate > 0:
        is_split = rng.random(m) < cfg.split_return_rate
        can_split = is_split & (ret_qty >= 2)
        n_can = int(can_split.sum())
        if n_can > 0:
            k_max = np.minimum(ret_qty[can_split], max_splits)
            # Draw uniform in [2, k_max] for each splittable line
            u = rng.random(n_can)
            num_events[can_split] = np.where(
                k_max >= 2,
                (2 + np.floor(u * (k_max - 1))).astype(np.int32),
                1,
            )

    total_events = int(num_events.sum())

    # --- Expand parent arrays by num_events ---
    so_exp = np.repeat(so, num_events)
    line_exp = np.repeat(line, num_events)
    delivery_exp = np.repeat(delivery, num_events)
    net_price_exp = np.repeat(net_price, num_events)
    cust_exp = np.repeat(cust, num_events)
    prod_exp = np.repeat(prod, num_events)
    store_exp = np.repeat(store, num_events)
    emp_exp = np.repeat(emp, num_events)

    # --- ReturnSequence: 1, 2, 3... per group ---
    if total_events == m:
        seq = np.ones(total_events, dtype=np.int32)
    else:
        seq = np.ones(total_events, dtype=np.int32)
        group_starts = np.cumsum(num_events)[:-1]
        seq[group_starts] -= num_events[:-1]
        np.cumsum(seq, out=seq)

    # --- Partition return quantities across events ---
    # Single-event lines: event_qty = ret_qty (vectorized assignment)
    # Multi-event lines: random partition via cut points (loop only over splits)
    event_qty = np.zeros(total_events, dtype=np.int32)
    offsets = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(num_events, out=offsets[1:])

    single_mask = num_events == 1
    if single_mask.any():
        event_qty[offsets[:-1][single_mask]] = ret_qty[single_mask]

    multi_idx = np.flatnonzero(~single_mask)
    for i in multi_idx:
        k = int(num_events[i])
        rq = int(ret_qty[i])
        p = int(offsets[i])
        cuts = np.sort(rng.choice(np.arange(1, rq), size=k - 1, replace=False))
        parts = np.diff(np.concatenate([[0], cuts, [rq]]))
        event_qty[p:p + k] = parts.astype(np.int32)

    # --- Compute dates ---
    lo = max(0, int(min_lag))
    hi = max(lo, int(max_lag))
    # RETURNS-1: one base lag per PARENT LINE, broadcast to its events — not an
    # independent draw per event. Sharing the base means the cumulative split
    # gaps below make ReturnDate non-decreasing by ReturnSequence; a fresh base
    # per event could let a later event land earlier than an earlier one. The lag
    # shape (uniform/triangular/normal) + peak come from models.yaml ->
    # returns.lag_days.{distribution,mode}.
    per_line_lag = _draw_base_lag(rng, m, lo, hi, cfg.lag_distribution, cfg.lag_mode)
    # Shorten the lag for high-friction (late-delivered) lines so they
    # are returned sooner. Deterministic scale, no extra RNG draw.
    if cfg.friction_lag_shorten > 0.0 and friction is not None:
        _scale = 1.0 - cfg.friction_lag_shorten * friction
        per_line_lag = np.clip(np.rint(per_line_lag * _scale), lo, hi).astype(np.int32)
    base_lag = np.repeat(per_line_lag, num_events)

    # For split events (seq > 1), add cumulative incremental gaps
    # Each subsequent event adds an independent gap, accumulated via cumsum
    # within each group to guarantee non-decreasing dates.
    if total_events > m:
        per_event_gap = np.where(
            seq > 1,
            rng.integers(
                max(1, cfg.split_min_gap), max(2, cfg.split_max_gap + 1),
                size=total_events, dtype=np.int32,
            ),
            0,
        ).astype(np.int32)
        # Segmented cumsum within groups (vectorized reset trick)
        # Full cumsum minus the cumsum value at each group start gives within-group cumsum
        extra_lag = np.cumsum(per_event_gap)
        group_starts = offsets[:-1]  # reuse offsets from partition step
        correction = np.repeat(
            np.concatenate([[0], extra_lag[group_starts[1:] - 1]]),
            num_events,
        )
        extra_lag = (extra_lag - correction).astype(np.int32)
    else:
        extra_lag = np.zeros(total_events, dtype=np.int32)

    lag = (base_lag + extra_lag).astype("timedelta64[D]")
    ret_date = (delivery_exp + lag).astype("datetime64[D]", copy=False)

    # Gifts bought before Christmas come back after it: move the line's events
    # together so that its first return lands from 26 December on, but never
    # later than max_lag_days after delivery, the limit for every first return.
    if cfg.gift_share > 0.0:
        gift = in_season[mask] & (rng.random(m) < float(cfg.gift_share))
        spread = np.floor(rng.random(m) ** 2 * int(cfg.gift_spread_days)).astype(np.int64)
        if gift.any():
            years = order_all[mask].astype("datetime64[Y]").astype("datetime64[M]")
            boxing_day = (years + 11).astype("datetime64[D]") + np.timedelta64(25, "D")
            target = boxing_day + spread.astype("timedelta64[D]")
            first = ret_date[offsets[:-1]]
            latest = delivery + np.timedelta64(hi, "D")
            wanted = np.minimum((target - first).astype(np.int64), (latest - first).astype(np.int64))
            shift = np.where(gift, np.maximum(wanted, 0), 0)
            ret_date = ret_date + np.repeat(shift, num_events).astype("timedelta64[D]")

    # Reason eligibility uses the sold line's dates. A late sibling line does
    # not make this line late, and shipping damage does not depend on lateness,
    # only on being shipped.
    quality_mask = np.array([key in cfg.quality_keys for key in reason_keys], dtype=bool)
    defect_strength = max(0.0, float(cfg.product_defect_reason_strength))
    # One reason per returned line: the items of a line that come back on later
    # days come back for the same reason.
    quality_multiplier = None
    if product_defect_risk_by_key is not None and defect_strength > 0.0 and quality_mask.any():
        quality_multiplier = np.maximum(0.0, 1.0 + defect_strength * (defect_risk - 1.0))
    reason = np.repeat(_sample_return_reasons(
        rng, reason_keys, reason_probs, delivery > due,
        shipped_all[mask], quality_mask, quality_multiplier,
    ), num_events)

    # --- ReturnNetPrice: per-unit net price of the returned item ---
    # Mirrors Sales.NetPrice (also per unit), so the return amount is
    # ReturnQuantity * ReturnNetPrice, the same SUMX pattern as Sales. Every
    # event of a split return carries the sold line's unit price unchanged.
    return_net_price = np.round(net_price_exp.astype(np.float64), 2)

    # --- ReturnEventKey: counter-based hash of the event's globally-unique
    # identity (OrderNumber, OrderLineNumber, ReturnSequence). Unique across
    # chunks without any per-chunk offset because the triple itself is unique.
    return_event_key = hash_i64(_RETURN_EVENT_SALT, so_exp, line_exp, seq)

    # No returns after the customer left or the store of the sale closed.
    ret_days = ret_date.astype(np.int64)
    keep = np.ones(total_events, dtype=bool)
    if customer_end_day_by_key is not None:
        keep &= ret_days <= _days_by_key(customer_end_day_by_key, cust_exp)
    if store_close_day_by_key is not None:
        keep &= ret_days < _days_by_key(store_close_day_by_key, store_exp)
    if not keep.all():
        so_exp, line_exp, cust_exp, prod_exp = so_exp[keep], line_exp[keep], cust_exp[keep], prod_exp[keep]
        store_exp, emp_exp, ret_date, reason = store_exp[keep], emp_exp[keep], ret_date[keep], reason[keep]
        event_qty, return_net_price, seq = event_qty[keep], return_net_price[keep], seq[keep]
        return_event_key = return_event_key[keep]

    return pa.table(
        {
            "OrderNumber": pa.array(so_exp, type=_so_type),
            "OrderLineNumber": pa.array(line_exp, type=pa.int32()),
            "CustomerKey": pa.array(cust_exp, type=pa.int32()),
            "ProductKey": pa.array(prod_exp, type=pa.int32()),
            "StoreKey": pa.array(store_exp, type=pa.int32()),
            "EmployeeKey": pa.array(emp_exp, type=pa.int32()),
            "ReturnDate": pa.array(ret_date, type=pa.date32()),
            "ReturnReasonKey": pa.array(reason, type=pa.int32()),
            "ReturnQuantity": pa.array(event_qty, type=pa.int32()),
            "ReturnNetPrice": pa.array(return_net_price, type=pa.float64()),
            "ReturnSequence": pa.array(seq, type=pa.int32()),
            "ReturnEventKey": pa.array(return_event_key, type=pa.int64()),
        },
        schema=_returns_schema_for(_so_type),
    )
