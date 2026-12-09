"""Date logic: formatting, hashing, and delivery-date computation."""

from __future__ import annotations

import numpy as np

# ``fmt`` (datetime64 -> YYYYMMDD string) is defined once in ``..globals`` and
# re-exported here so existing import paths keep working; it was previously
# duplicated in this module.
from ..globals import fmt  # noqa: F401  (re-export for core + tests)
from src.defaults import TAKE_AWAY_CHANNELS
from src.utils.hashing import GOLDEN, MIX_A, hash_u01, splitmix64


# ----------------------------------------------------------------
# Date formatting
# ----------------------------------------------------------------

def _yyyymmdd_from_days(days: np.ndarray) -> np.ndarray:
    """
    Convert days-since-epoch (int64) to YYYYMMDD (int64) WITHOUT string ops.
    Uses numpy datetime64 conversions (fast, vectorized).
    """
    d = days.astype("datetime64[D]")
    y = d.astype("datetime64[Y]").astype(np.int64) + 1970  # years since 1970
    m = (d.astype("datetime64[M]").astype(np.int64) % 12) + 1
    day = (d - d.astype("datetime64[M]")).astype(np.int64) + 1
    return (y * 10000 + m * 100 + day).astype(np.int64, copy=False)


# ----------------------------------------------------------------
# Row hashing (SplitMix64 finalizer imported from src.utils.hashing)
# ----------------------------------------------------------------

_MASK63 = np.uint64(0x7FFFFFFFFFFFFFFF)


def _stable_row_hash(order_dates: np.ndarray, product_keys: np.ndarray) -> np.ndarray:
    """
    Deterministic row hash used when no order ids are supplied (order_ids_int is None).
    IMPORTANT: uses uint64 ops to avoid numpy float/object promotion and overflows.
    """
    d = np.asarray(order_dates).astype("datetime64[D]").astype("int64", copy=False).astype(np.uint64, copy=False)
    p = np.asarray(product_keys).astype(np.uint64, copy=False)

    x = d * GOLDEN
    x ^= (p + MIX_A)
    x = splitmix64(x)

    # Return signed int64 in [0, 2^63-1]
    return (x & _MASK63).astype(np.int64, copy=False)


# ----------------------------------------------------------------
# Fulfillment friction latent
# ----------------------------------------------------------------

_FRICTION_C = np.uint64(0xD1B54A32D192ED03)


def line_friction(order_numbers: np.ndarray, line_numbers: np.ndarray) -> np.ndarray:
    """Per-line fulfillment-friction latent in [0, 1).

    A pure, stateless SplitMix64 hash of the globally-unique
    ``(OrderNumber, OrderLineNumber)`` pair, so the *same* line gets the *same*
    friction whether it is computed in the delivery pass (chunk builder) or
    recomputed later in the separate returns pass — independent of chunk_size,
    worker count, or RNG state. High friction => late delivery + more/faster
    returns.
    """
    return hash_u01(_FRICTION_C, order_numbers, line_numbers)


def _delay_from_quantile(t: np.ndarray, dmin: int, dmax: int, mode: int,
                         distribution: str) -> np.ndarray:
    """Map a per-line quantile ``t`` in [0,1) to an integer delay in [dmin, dmax].

    ``distribution`` is the inverse-CDF shape (``"uniform"`` or ``"triangular"``
    peaked at ``mode``), so the delay magnitude is a deterministic function of the
    friction latent — no RNG consumed.
    """
    dmin = int(dmin)
    dmax = int(dmax)
    if dmax <= dmin:
        return np.full(t.shape, dmin, dtype=np.int64)
    if str(distribution).strip().lower() == "triangular":
        c = float(min(max(int(mode), dmin), dmax))
        span = float(dmax - dmin)
        fc = (c - dmin) / span if span > 0 else 0.0
        left = t < fc
        val = np.empty(t.shape, dtype=np.float64)
        # inverse CDF of the triangular distribution
        if fc > 0:
            val[left] = dmin + np.sqrt(t[left] * span * (c - dmin))
        else:
            val[left] = dmin
        if fc < 1:
            val[~left] = dmax - np.sqrt((1.0 - t[~left]) * span * (dmax - c))
        else:
            val[~left] = dmax
        return np.clip(np.rint(val), dmin, dmax).astype(np.int64)
    # uniform
    return np.clip(dmin + np.floor(t * (dmax - dmin + 1)), dmin, dmax).astype(np.int64)


_TWO_POW_63 = np.float64(9223372036854775808.0)  # 2**63


def handed_over_at_once(channel_keys, delivery_kind) -> np.ndarray:
    """Bool per line: the customer has the product on the order date.

    ``delivery_kind`` per line is 0 normal, 1 too large to take along, 2 download
    (None = all normal). Purchases in a store or at a kiosk are taken along unless
    they are too large. Downloads arrive at once through every channel.
    """
    at_counter = np.isin(np.asarray(channel_keys), TAKE_AWAY_CHANNELS)
    if delivery_kind is None:
        return at_counter
    kind = np.asarray(delivery_kind)
    return (kind == 2) | (at_counter & (kind != 1))


def _friction_delivery_offset(n, has_orders, order_ids_int, line_numbers,
                              hash_vals, cfg):
    """Friction-driven delivery offset, relative to the due date.

    Deterministic (no RNG): the per-line friction latent buckets a line into
    early (offset < 0), on-time (0), or delayed (offset > 0) via (p_early,
    p_delayed), and the delay magnitude is the inverse-CDF of the configured
    distribution at the friction sub-quantile.
    """
    if has_orders and line_numbers is not None:
        friction = line_friction(order_ids_int, np.asarray(line_numbers))
    else:
        # No OrderNumber/line supplied (direct callers): reuse the per-row
        # stable hash. The pipeline always passes order ids.
        friction = np.asarray(hash_vals, dtype=np.float64) / _TWO_POW_63

    p_early = min(max(float(cfg.get("p_early", 0.10)), 0.0), 1.0)
    p_delayed = min(max(float(cfg.get("p_delayed", 0.08)), 0.0), 1.0 - p_early)
    dmin = int(cfg.get("delay_min", 1))
    dmax = int(cfg.get("delay_max", 10))
    mode = int(cfg.get("delay_mode", 3))
    dist = str(cfg.get("delay_distribution", "triangular"))

    offset = np.zeros(n, dtype=np.int64)
    if p_early > 0.0:
        early = friction < p_early
        te = np.clip(friction / p_early, 0.0, 1.0)
        early_days = np.where(te < 0.5, 1, 2).astype(np.int64)
        offset[early] = -early_days[early]
    if p_delayed > 0.0:
        delayed = friction >= (1.0 - p_delayed)
        td = np.clip((friction - (1.0 - p_delayed)) / p_delayed, 0.0, 1.0)
        delay_days = _delay_from_quantile(td, dmin, dmax, mode, dist)
        offset[delayed] = delay_days[delayed]
    return offset


# ----------------------------------------------------------------
# compute_dates
# ----------------------------------------------------------------

def compute_dates(n, product_keys, order_ids_int, order_dates,
                   *, channel_keys=None, channel_fulfillment_days=None,
                   unique_orders=None, inv_idx=None,
                   line_numbers=None, fulfillment_cfg=None, handed_over=None,
                   data_end=None):
    """
    Compute due dates, delivery dates, delivery status, and order delay flag.

    Fully deterministic — no RNG. Delivery timing is driven by the per-line
    fulfillment-friction latent (a hash of the order/line keys), so a line gets
    the same delivery outcome regardless of chunk_size, worker count, or RNG
    state.

    Supports:
    - order_ids_int present  → order-level coherent behavior
    - order_ids_int is None → row-level fallback (direct callers)
    - channel_keys + channel_fulfillment_days → channel-aware due date offsets
    - handed_over (bool per line) → due and delivered on the order date. Every
      other line is due and delivered at least one day later, so DueDate =
      OrderDate and DeliveryDate = OrderDate both mark exactly the lines that
      were handed over.
    - fulfillment_cfg enabled → friction-driven early/on-time/delayed bucketing
      with an explicit named delay-magnitude distribution. When absent/disabled,
      deliveries arrive on the due date (no early/late variation).
    - data_end (last day of the data) → lines that arrive after it and are not
      yet due on that day are "In Transit" and not delayed; lines already past
      their due date stay "Delayed". DeliveryDate keeps the planned arrival.

    Returns dict of numpy arrays:
      due_date: datetime64[D]
      delivery_date: datetime64[D]
      delivery_status: fixed-width unicode (U15)
      is_order_delayed: bool
    """
    n = int(n)
    if n <= 0:
        return {
            "due_date": np.empty(0, dtype="datetime64[D]"),
            "delivery_date": np.empty(0, dtype="datetime64[D]"),
            "delivery_status": np.empty(0, dtype="U15"),
            "is_order_delayed": np.empty(0, dtype=bool),
        }

    # Normalize inputs once
    product_keys = np.asarray(product_keys, dtype=np.int32)
    order_dates = np.asarray(order_dates).astype("datetime64[D]", copy=False)

    has_orders = order_ids_int is not None

    if has_orders:
        order_ids_int = np.asarray(order_ids_int, dtype=np.int64)

        # Map rows → order index (order-level coherence).  The caller can pass
        # the precomputed grouping (the chunk builder already derives it from
        # the line-number cumsum), avoiding a redundant O(n log n) np.unique
        # sort.  order_ids_int is np.repeat(sequential_ids, repeats) — already
        # sorted/grouped — so the derived outputs equal np.unique's.
        if inv_idx is None:
            unique_orders, inv_idx = np.unique(order_ids_int, return_inverse=True)
        else:
            inv_idx = np.asarray(inv_idx, dtype=np.int64)

        # Mix sequential order IDs to break visible due-date patterns
        mixed = splitmix64(unique_orders.astype(np.uint64).copy())
        hash_vals = (mixed & _MASK63).astype(np.int64)[inv_idx]
    else:
        # Deterministic per-row hash without consuming RNG
        hash_vals = _stable_row_hash(order_dates, product_keys)

    # ------------------------------------------------------------
    # Due dates: channel-aware fulfillment + jitter
    # CORRELATION #3: ChannelKey → DeliveryDate
    # Digital channels → 2-5 days base
    # B2B → 5-10 days base
    # Store and Kiosk (0 days base) → 3..7 days for what is delivered to the home
    # Fallback (no channel data): 3..7 days (original behavior)
    # ------------------------------------------------------------
    due_offset = (hash_vals % 5) + 3
    if channel_keys is not None and channel_fulfillment_days is not None:
        _ch = np.asarray(channel_keys, dtype=np.int32)
        _ch_clipped = np.clip(_ch, 0, len(channel_fulfillment_days) - 1)
        _base_days = channel_fulfillment_days[_ch_clipped].astype(np.int64)
        # Add hash-based jitter: -1 to +2 days around the base
        _jitter = (hash_vals % 4) - 1  # -1, 0, 1, 2
        due_offset = np.where(_base_days > 0, np.maximum(_base_days + _jitter, 1), due_offset)
    if handed_over is not None:
        handed_over = np.asarray(handed_over, dtype=bool)
        due_offset = np.where(handed_over, 0, due_offset)
    due_date = order_dates + due_offset.astype("timedelta64[D]")

    # ------------------------------------------------------------
    # Delivery offset (relative to due date)
    # ------------------------------------------------------------
    _ff_on = bool(fulfillment_cfg) and bool(fulfillment_cfg.get("enabled", False))

    if _ff_on:
        # Friction-driven bucketing (deterministic, no RNG).
        delivery_offset = _friction_delivery_offset(
            n, has_orders, order_ids_int, line_numbers, hash_vals, fulfillment_cfg
        )
    else:
        # Fulfillment friction disabled/absent: deliveries arrive on the due
        # date, no early/late variation. Deterministic, no RNG.
        delivery_offset = np.zeros(n, dtype=np.int64)
    if handed_over is not None:
        delivery_offset[handed_over] = 0

    # Shipping takes at least a day; only what is handed over arrives at once.
    delivery_date = due_date + delivery_offset.astype("timedelta64[D]")
    earliest = np.ones(n, dtype=np.int64)
    if handed_over is not None:
        earliest[handed_over] = 0
    delivery_date = np.maximum(delivery_date, order_dates + earliest.astype("timedelta64[D]"))

    # Recompute effective offset after clamping so status labels match
    effective_offset = (delivery_date - due_date).astype(np.int64)

    # ------------------------------------------------------------
    # Delivery status (use effective offset after clamping)
    # ------------------------------------------------------------
    # 0 = On Time, 1 = Early, 2 = Delayed
    codes = np.zeros(n, dtype=np.int32)
    codes[effective_offset < 0] = 1
    codes[effective_offset > 0] = 2
    delayed_line = effective_offset > 0
    if data_end is not None:
        end_day = np.datetime64(data_end, "D")
        # A line due after the last day is under way, not late. One already
        # overdue on that day stays Delayed, as IsOrderDelayed says.
        not_yet_due = due_date > end_day
        codes[(delivery_date > end_day) & not_yet_due] = 3
        delayed_line &= ~not_yet_due
    labels = np.array(["On Time", "Early Delivery", "Delayed", "In Transit"], dtype="U15")
    delivery_status = labels[codes]

    # ------------------------------------------------------------
    # Order delayed flag (order-level coherence when has order ids)
    # ------------------------------------------------------------

    if has_orders:
        # Any delayed line → order delayed
        delayed_any = (
            np.bincount(inv_idx, weights=delayed_line.astype(np.float64), minlength=len(unique_orders)) > 0
        )
        is_order_delayed = delayed_any[inv_idx].astype(bool, copy=False)
    else:
        is_order_delayed = delayed_line.astype(bool, copy=False)

    return {
        "due_date": due_date,
        "delivery_date": delivery_date,
        "delivery_status": delivery_status,
        "is_order_delayed": is_order_delayed,
    }
