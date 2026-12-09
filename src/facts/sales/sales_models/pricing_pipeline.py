"""
Sales pricing pipeline (single-pass).

The sole pricing transform for Sales rows:
  base price → last price change → appearance snap → discount → round

Config source: models.yaml -> models.pricing
Runtime state:  State.models_cfg  (the inner "models" dict)
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.defaults import PRICE_CHANGE_INTERVALS
from src.exceptions import SalesError
from src.facts.sales.sales_logic import State
from src.facts.sales.sales_logic.weights import cdf_from_probs, normalize_cdf, pick_from_cdf
from src.utils.logging_utils import warn
from src.utils.hashing import hash_u01
from src.utils.price_grid import close_cost, ending_offset, price_point


# ===============================================================
# Helpers
# ===============================================================

def _as_f64(x):
    """Coerce to float64, replacing non-finite values with 0."""
    a = np.asarray(x, dtype=np.float64)
    return np.where(np.isfinite(a), a, 0.0)


def _safe_prob(w: np.ndarray) -> np.ndarray:
    """Normalize non-negative weights to a valid probability vector."""
    w = np.asarray(w, dtype=np.float64)
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.clip(w, 0.0, None)
    s = float(w.sum())
    if s <= 0.0:
        return np.full(w.shape[0], 1.0 / max(1, w.shape[0]), dtype=np.float64)
    return w / s


# ===============================================================
# Band / ending parsers
# ===============================================================

def _parse_bands(bands, default):
    """
    Parse a list of {max, step} dicts into sorted (max_arr, step_arr).

    Falls back to *default* (list of tuples) when bands is empty/invalid.
    """
    out = []
    if isinstance(bands, list):
        for b in bands:
            if not isinstance(b, Mapping):
                continue
            try:
                mx, st = float(b["max"]), float(b["step"])
            except (KeyError, TypeError, ValueError):
                warn(f"Skipping invalid pricing band: {b}")
                continue
            if mx > 0 and st > 0:
                out.append((mx, st))

    if not out:
        out = list(default)

    out.sort(key=lambda t: t[0])
    maxs = np.asarray([m for m, _ in out], dtype=np.float64)
    steps = np.asarray([s for _, s in out], dtype=np.float64)
    if maxs.size == 0:
        maxs = np.asarray([1e18], dtype=np.float64)
        steps = np.asarray([0.01], dtype=np.float64)
    return maxs, steps


def _parse_endings(endings, *, default_if_missing: bool):
    """
    Parse a list of {value, weight} dicts into (values_arr, probs_arr).

    Returns (None, None) if no valid endings and default_if_missing=False.
    """
    if not isinstance(endings, list) or len(endings) == 0:
        if not default_if_missing:
            return None, None
        endings = [{"value": 0.99, "weight": 0.70},
                   {"value": 0.50, "weight": 0.25},
                   {"value": 0.00, "weight": 0.05}]

    vals, wts = [], []
    for e in endings:
        if not isinstance(e, Mapping):
            continue
        try:
            v = float(e.get("value", 0.0))
            w = float(e.get("weight", 0.0))
        except (TypeError, ValueError):
            continue
        if w <= 0:
            continue
        vals.append(float(np.clip(v, 0.0, 0.99)))
        wts.append(w)

    if not vals:
        if not default_if_missing:
            return None, None
        vals, wts = [0.99], [1.0]

    return np.asarray(vals, dtype=np.float64), _safe_prob(np.asarray(wts))


# ===============================================================
# Quantization helpers
# ===============================================================

def _choose_step(x: np.ndarray, band_max: np.ndarray, band_step: np.ndarray) -> np.ndarray:
    """Pick the step size for each value based on magnitude bands."""
    idx = np.searchsorted(band_max, np.asarray(x, dtype=np.float64), side="left")
    idx = np.minimum(idx, band_step.size - 1)
    step = band_step[idx]
    return np.where(step > 0.0, step, 0.01)


def _quantize(x: np.ndarray, step: np.ndarray, rounding: str) -> np.ndarray:
    """Quantize values to the nearest step boundary."""
    if rounding == "floor":
        return np.floor(x / step + 1e-9) * step
    return np.round(x / step) * step


# ===============================================================
# Markdown ladder
# ===============================================================
_MD_CFG_VERSION: int = -1
_MD_CFG_CACHE = None


def _to_dict(obj):
    """Convert Pydantic model or dict to plain dict for hashing."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def _md_cfg_hash(models) -> int:
    """Content-based, process-stable hash of the pricing config subset.

    Stable SHA-256 digest (not builtin ``hash()``, which is PYTHONHASHSEED-salted
    per process) so the version is comparable across processes. Handles nested
    structures.
    """
    import json
    import hashlib
    raw = _to_dict(models.get("pricing", {}) or {})
    try:
        blob = json.dumps(raw, sort_keys=True, default=str).encode("utf-8")
    except (TypeError, ValueError):
        return id(raw)
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], "big")


def _load_markdown_cfg():
    """
    Load markdown ladder config from models.pricing.markdown.

    Parses the full ladder (none/pct/amt kinds with weights) for
    direct discount drawing. This is the single source of truth
    for all markdown/discount logic.

    Returns
    -------
    tuple: (enabled, kind_codes, values, probs, max_pct, min_net, allow_neg,
            nz_kind_codes, nz_values, nz_probs)
      kind_codes : int8 array (0=none, 1=pct, 2=amt)
      values     : float64 array (pct in [0,1], amt >= 0)
      probs      : float64 array (normalized weights)
      nz_*       : the ladder restricted to the nonzero kinds (pct/amt) with
                   probs renormalized, or (None, None, None) when the ladder has
                   no nonzero entry. Used when reconciling with promotions so a
                   promoted line always draws a real (nonzero) discount.
    """
    global _MD_CFG_VERSION, _MD_CFG_CACHE

    models = getattr(State, "models_cfg", None) or {}
    version = _md_cfg_hash(models)
    if version == _MD_CFG_VERSION and _MD_CFG_CACHE is not None:
        return _MD_CFG_CACHE

    p = models.get("pricing", {}) or {}
    md = p.get("markdown", {}) or {}

    enabled = bool(md.get("enabled", False))

    max_pct = float(md.get("max_pct_of_price", 0.50))
    if not np.isfinite(max_pct) or max_pct <= 0.0:
        max_pct = 0.50

    min_net = float(md.get("min_net_price", 0.01))
    if not np.isfinite(min_net) or min_net < 0.0:
        min_net = 0.01

    allow_neg = bool(md.get("allow_negative_margin", False))

    # Parse full ladder: kind/value/weight triples
    ladder = md.get("ladder", []) or []
    kind_codes: list[int] = []
    values: list[float] = []
    weights: list[float] = []

    for item in ladder:
        if not isinstance(item, Mapping):
            continue
        k = str(item.get("kind", "none")).strip().lower()
        w = float(item.get("weight", 0.0) or 0.0)
        if w <= 0:
            continue
        v = float(item.get("value", 0.0) or 0.0)

        if k == "none":
            kind_codes.append(0)
            values.append(0.0)
            weights.append(w)
        elif k == "pct":
            kind_codes.append(1)
            values.append(float(np.clip(v, 0.0, 1.0)))
            weights.append(w)
        elif k == "amt":
            kind_codes.append(2)
            values.append(max(0.0, v))
            weights.append(w)
        else:
            warn(
                f"Unknown markdown ladder kind {k!r} (expected 'none', 'pct', or 'amt'); "
                "entry ignored. Check models.yaml -> models.pricing.markdown.ladder."
            )

    if not kind_codes:
        kind_codes = [0]
        values = [0.0]
        weights = [1.0]

    probs = np.asarray(weights, dtype=np.float64)
    s = float(probs.sum())
    probs = probs / s if s > 0 else np.ones(1, dtype=np.float64)

    kind_codes_arr = np.asarray(kind_codes, dtype=np.int8)
    values_arr = np.asarray(values, dtype=np.float64)

    # Nonzero (pct/amt) subset of the ladder for promotion reconciliation, so a
    # promoted line always draws a real discount. Renormalize the weights.
    nz_mask = kind_codes_arr != 0
    if nz_mask.any():
        nz_probs = probs[nz_mask]
        nz_sum = float(nz_probs.sum())
        nz_probs = nz_probs / nz_sum if nz_sum > 0 else None
        if nz_probs is None:
            nz_kind_codes = nz_values = None
        else:
            nz_kind_codes = kind_codes_arr[nz_mask]
            nz_values = values_arr[nz_mask]
    else:
        nz_kind_codes = nz_values = nz_probs = None

    result = (
        enabled,
        kind_codes_arr,
        values_arr,
        probs,
        max_pct,
        min_net,
        allow_neg,
        nz_kind_codes,
        nz_values,
        nz_probs,
    )
    _MD_CFG_VERSION = version
    _MD_CFG_CACHE = result
    return result



# ===============================================================
# Appearance config
# ===============================================================
_APPEAR_CFG_VERSION: int = -1
_APPEAR_CFG_CACHE: dict | None = None


def _load_appearance_cfg() -> dict:
    """Load and cache appearance snapping config."""
    global _APPEAR_CFG_VERSION, _APPEAR_CFG_CACHE

    models = getattr(State, "models_cfg", None) or {}
    version = _md_cfg_hash(models)
    if version == _APPEAR_CFG_VERSION and _APPEAR_CFG_CACHE is not None:
        return _APPEAR_CFG_CACHE

    p = models.get("pricing", {}) or {}
    appearance = p.get("appearance", {}) or {}
    enabled = bool(appearance.get("enabled", False))

    # --- Unit price ---
    up_cfg = appearance.get("unit_price", {}) or {}
    up_round = str(up_cfg.get("rounding", "floor")).strip().lower()
    if up_round not in ("nearest", "floor"):
        up_round = "floor"
    up_max, up_step = _parse_bands(
        up_cfg.get("bands", None),
        default=[(10.0, 0.10), (100.0, 1.0), (500.0, 5.0),
                 (2000.0, 10.0), (5000.0, 25.0), (1e18, 50.0)],
    )
    up_end_vals, up_end_w = _parse_endings(
        up_cfg.get("endings", None), default_if_missing=True)

    # --- Unit cost ---
    uc_cfg = appearance.get("unit_cost", {}) or {}
    uc_round = str(uc_cfg.get("rounding", "nearest")).strip().lower()
    if uc_round not in ("nearest", "floor"):
        uc_round = "nearest"
    uc_max, uc_step = _parse_bands(
        uc_cfg.get("bands", None),
        default=[(10.0, 0.05), (25.0, 0.25), (100.0, 1.0), (500.0, 2.0), (2000.0, 5.0),
                 (10000.0, 25.0), (1e18, 50.0)],
    )
    uc_end_vals, uc_end_w = _parse_endings(
        uc_cfg.get("endings", None), default_if_missing=False)

    # --- Discount ---
    d_cfg = appearance.get("discount", {}) or {}
    d_round = str(d_cfg.get("rounding", "floor")).strip().lower()
    if d_round not in ("nearest", "floor"):
        d_round = "floor"
    d_max, d_step = _parse_bands(
        d_cfg.get("bands", None),
        default=[(1.0, 0.05), (10.0, 0.5), (100.0, 1.0), (1000.0, 5.0),
                 (10000.0, 25.0), (1e18, 50.0)],
    )

    out = {
        "enabled": enabled,
        # unit price
        "up_round": up_round,
        "up_band_max": up_max, "up_band_step": up_step,
        "up_end_vals": up_end_vals, "up_end_w": up_end_w,
        # unit cost
        "uc_round": uc_round,
        "uc_band_max": uc_max, "uc_band_step": uc_step,
        "uc_end_vals": uc_end_vals, "uc_end_w": uc_end_w,
        # discount
        "d_round": d_round,
        "d_band_max": d_max, "d_band_step": d_step,
    }

    _APPEAR_CFG_VERSION = version
    _APPEAR_CFG_CACHE = out
    return out


# ===============================================================
# Deterministic posted-price hashing
# ===============================================================
# SplitMix64 keyed by product_id: a product keeps its rounding threshold and its
# endings, so a price only moves to another price point when it really changes,
# and a rising price never moves to a lower one. Distinct salts give independent
# draws.
_UP_ROUND_SALT = np.uint64(0x50A1C0DE00000001)
_UP_END_SALT = np.uint64(0x50A1C0DE00000002)
_UC_END_SALT = np.uint64(0x50A1C0DE00000003)

# When a product changes its price, and by how much more or less than inflation.
# Spaced far apart because the volatility seed is the second key.
_CHANGE_INTERVAL_SALT = np.uint64(0x50A1C0DF00000000)
_CHANGE_PHASE_SALT = np.uint64(0x50A1C0E000000000)
_CHANGE_SIZE_SALT = np.uint64(0x50A1C0E100000000)

# Markdown discount draw, keyed on the per-line entity (OrderNumber, line) — a
# distinct salt so it is independent of the posted-price snap on the same line.
_MARKDOWN_SALT = np.uint64(0x5A1EC0DE00000010)


def _price_change_factor(
    product_ids, months_since_start, annual_rate, sigma, clip_lo, clip_hi, seed,
) -> np.ndarray:
    """Price relative to the list price after each product's last price change.

    Every product has its own rhythm (``PRICE_CHANGE_INTERVALS``) and its own
    months. It starts at the list price and stays there until its first change.
    Each change catches up with inflation, give or take ``sigma``. Depends only
    on the product and the months since the start of the data.
    """
    pid = np.asarray(product_ids, dtype=np.int64)
    month = np.asarray(months_since_start, dtype=np.int64)
    intervals = np.array(list(PRICE_CHANGE_INTERVALS), dtype=np.int64)
    cdf = normalize_cdf(np.array(list(PRICE_CHANGE_INTERVALS.values()), dtype=np.float64))
    pick = np.searchsorted(cdf, hash_u01(_CHANGE_INTERVAL_SALT, pid, seed), side="right")
    interval = intervals[np.minimum(pick, intervals.size - 1)]
    phase = (hash_u01(_CHANGE_PHASE_SALT, pid, seed) * interval).astype(np.int64)
    change = (month + phase) // interval          # 0 = still the list price
    changed_at = np.maximum(change * interval - phase, 0)

    factor = (1.0 + annual_rate) ** (changed_at / 12.0)
    if sigma > 0.0:
        # A uniform spread with standard deviation sigma has no extreme changes.
        u = hash_u01(_CHANGE_SIZE_SALT, pid, int(seed) * 100_003 + change)
        factor = np.where(change > 0, factor * (1.0 + sigma * np.sqrt(3.0) * (2.0 * u - 1.0)), factor)
    factor = np.where(np.isfinite(factor), factor, 1.0)
    return np.clip(factor, clip_lo, clip_hi)


def _pick_ending(end_vals: np.ndarray, end_w: np.ndarray, hash_u: np.ndarray) -> np.ndarray:
    """Choose a per-row price ending by a deterministic inverse-CDF pick keyed
    on ``hash_u`` (uniform [0,1) per product)."""
    cdf = normalize_cdf(np.asarray(end_w, dtype=np.float64))
    if cdf.size == 0 or cdf[-1] <= 0.0:
        return end_vals[np.zeros(hash_u.shape[0], dtype=np.int64)]
    idx = np.minimum(np.searchsorted(cdf, hash_u, side="right"), end_vals.size - 1)
    return end_vals[idx]


# ===============================================================
# Snapping functions
# ===============================================================

def _snap_unit_price(up: np.ndarray, acfg: dict, *,
                     hash_round: np.ndarray, hash_end: np.ndarray) -> np.ndarray:
    """Snap unit prices to banded increments with configurable endings.

    When mode is 'floor', each product rounds up from its own threshold within
    the step. The share of products that round up equals the position within
    the step, so prices transition gradually as inflation pushes them through a
    band rather than all at once after a multi-year plateau.

    The points are the catalog's (see ``src.utils.price_grid``), so a price that
    has not drifted is posted at its ListPrice, and on average the snap neither
    raises nor lowers prices.

    ``hash_round`` is that threshold and ``hash_end`` picks the ending, both
    uniforms keyed by product.
    """
    if not acfg.get("enabled", False):
        return up

    up = np.maximum(_as_f64(up), 0.0)
    step = _choose_step(up, acfg["up_band_max"], acfg["up_band_step"])
    ending = _pick_ending(acfg["up_end_vals"], acfg["up_end_w"], hash_end)
    offset = ending_offset(step, ending)
    ratio = (up + offset) / step

    if acfg["up_round"] == "floor":
        # Round up when the position within the step passes the threshold
        units = np.floor(ratio + 1e-9)
        units = units + (hash_round < ratio - units)
    else:
        units = np.round(ratio)

    return price_point(up, units, step, offset)


def _snap_cost(uc: np.ndarray, acfg: dict, *, hash_end: np.ndarray) -> np.ndarray:
    """Snap unit costs to banded increments.

    ``hash_end`` (a uniform per product) picks the optional ending.
    """
    if not acfg.get("enabled", False):
        return uc

    uc = np.maximum(_as_f64(uc), 0.0)
    step = _choose_step(uc, acfg["uc_band_max"], acfg["uc_band_step"])
    anchor = _quantize(uc, step, acfg["uc_round"])

    end_vals = acfg.get("uc_end_vals")
    end_w = acfg.get("uc_end_w")

    if end_vals is not None and end_w is not None and end_vals.size > 0:
        ending = _pick_ending(end_vals, end_w, hash_end)
        snapped = anchor.copy()
        mask = step >= 1.0
        if mask.any():
            snapped[mask] = np.floor(anchor[mask]) + ending[mask]
    else:
        snapped = anchor

    # Prevent zero-cost items from snapping: floor at the smallest step
    snapped = np.maximum(snapped, step)
    return snapped


def _snap_down_to_cents(snapped: np.ndarray, disc: np.ndarray) -> np.ndarray:
    """*snapped*, or *disc* in whole cents where the step is too coarse for it."""
    return np.where(snapped > 0.0, snapped, np.floor(disc * 100.0 + 1e-6) / 100.0)


def _snap_discount(disc: np.ndarray, up: np.ndarray, acfg: dict) -> np.ndarray:
    """Snap discounts drawn from the markdown ladder to banded increments.

    The snap step is chosen from the discount *magnitude* (the value being
    snapped), not from UnitPrice. Keying it to price floored a small markdown on
    a high-priced item down to a price-scaled step and zeroed it, silently
    breaking the reconcile guarantee that a promoted line carries a real
    markdown. For the same reason, a discount smaller than the first step stays
    as it is, in cents. ``up`` is only used to cap the discount at the price.
    """
    if not acfg.get("enabled", False):
        return disc

    disc = np.maximum(_as_f64(disc), 0.0)
    up = np.maximum(_as_f64(up), 0.0)

    step = _choose_step(disc, acfg["d_band_max"], acfg["d_band_step"])
    snapped = _snap_down_to_cents(_quantize(disc, step, acfg["d_round"]), disc)
    return np.clip(snapped, 0.0, up)


# ===============================================================
# Inflation config
# ===============================================================

def _load_inflation_cfg():
    """Load inflation drift parameters."""
    models = getattr(State, "models_cfg", None) or {}
    p = models.get("pricing", {}) or {}
    infl = p.get("inflation", {}) or {}

    annual_rate = float(np.clip(float(infl.get("annual_rate", 0.03)), -0.50, 2.0))
    month_sigma = float(np.clip(float(infl.get("month_volatility_sigma", 0.0)), 0.0, 0.25))

    clip = infl.get("factor_clip", None)
    if not (isinstance(clip, (list, tuple)) and len(clip) == 2):
        # Allow deflation down to 0.50× if annual_rate < 0, otherwise floor at
        # 1.0 (no price below the list price).
        clip = [0.50 if annual_rate < 0 else 1.00, 3.00]
    lo, hi = float(clip[0]), float(clip[1])
    if hi < lo:
        lo, hi = hi, lo
    lo = max(lo, 0.0)
    hi = max(hi, lo)

    vol_seed = int(infl.get("volatility_seed", 123))
    apply_with_scd2 = bool(infl.get("apply_with_scd2", True))

    return annual_rate, month_sigma, lo, hi, vol_seed, apply_with_scd2


def _reset_caches() -> None:
    """Reset all module-level caches.  Called from init_sales_worker() and tests."""
    global _MD_CFG_VERSION, _MD_CFG_CACHE
    global _APPEAR_CFG_VERSION, _APPEAR_CFG_CACHE
    _MD_CFG_VERSION = -1
    _MD_CFG_CACHE = None
    _APPEAR_CFG_VERSION = -1
    _APPEAR_CFG_CACHE = None
    _START_MONTH_CACHE.clear()


# ===============================================================
# Global start month
# ===============================================================

_START_MONTH_CACHE: dict = {}


def _global_start_month_int() -> int:
    """First month of the *configured* dataset — the single inflation anchor.

    Resolved once from the run-wide ``State.date_pool`` (which starts at the
    configured dataset start), so the inflation factor for any (product, month)
    is provably identical across every chunk and worker. There is deliberately
    NO per-chunk ``min(order_dates)`` fallback: that made the anchor depend on
    which order dates a chunk happened to contain, so an early-month-sparse chunk
    would anchor inflation differently than a full one. Memoized per worker
    (``date_pool`` is bound once at worker init and never reassigned).
    """
    dp = getattr(State, "date_pool", None)
    if dp is None or len(dp) == 0:
        raise SalesError(
            "Inflation anchor requires State.date_pool (the configured dataset "
            "start) to be bound before pricing; it was missing or empty."
        )
    key = id(dp)
    cached = _START_MONTH_CACHE.get(key)
    if cached is not None:
        return cached
    d0 = np.min(np.asarray(dp).astype("datetime64[D]"))
    start_m = int(d0.astype("datetime64[M]").astype("int64"))
    _START_MONTH_CACHE[key] = start_m
    return start_m


# ===============================================================
# Public API
# ===============================================================

def build_prices(order_dates, qty, price, *, promo_keys=None,
                 promo_discount_pct=None, no_discount_key=1,
                 product_ids=None, order_numbers=None, line_numbers=None):
    """
    Single-pass sales pricing pipeline.

    Fully deterministic — no RNG. All draws are counter-based: the posted
    UnitPrice/UnitCost is a function of the product and the month, and the
    markdown discount is hashed on the per-line entity key
    (OrderNumber, OrderLineNumber). A line's price and discount are therefore a
    pure function of its identity, independent of chunk_size, worker count, or
    any other stage's draws.

    Takes base product prices and applies:
      1. Price changes: a product changes its price once or twice a year and
         then catches up with inflation (compound annual rate)
      2. UnitPrice appearance snapping (retail grid)
      3. UnitCost: the same change + snapping
      4. Discount: the promotion's percentage, to the cent. Without promotions,
         a markdown drawn from the ladder (none/pct/amt)
      5. Discount constraint enforcement
      6. Round to cents

    Parameters
    ----------
    order_dates : array-like of datetime64
    qty : array-like of int (reserved for future basket-size pricing)
    price : dict with keys:
        final_unit_price, final_unit_cost, discount_amt, final_net_price
    promo_keys : array-like of int or None
        The per-row assigned PromotionKey. When supplied, the
        markdown is reconciled with the promotion: only promoted lines
        (``PromotionKey != no_discount_key``) receive a discount. When aligned
        ``promo_discount_pct`` is supplied, the dimension's nominal depth is the
        target; otherwise direct/legacy calls fall back to the nonzero ladder.
        When None, the independent markdown lottery is used.
    promo_discount_pct : array-like of float or None
        Nominal Promotion.DiscountPct aligned to each row. Constraints can cap
        the realized depth for margin safety, but unrelated ladder draws cannot
        replace the promotion's business meaning.
    no_discount_key : int
        The "no promotion" sentinel PromotionKey (default 1).
    product_ids : array-like of int
        Per-line product identity (ProductKey, == ProductID under non-SCD2).
        Required in the non-SCD2 path when prices change or are snapped: every
        line for a product-month shares one UnitPrice.
    order_numbers, line_numbers : array-like of int or None
        Per-line entity key for the markdown draw. When present the discount is
        hashed on (OrderNumber, OrderLineNumber) so it varies per line; when
        absent (direct calls) it falls back to (product_id, month), then to
        month alone.

    Returns
    -------
    dict — same structure, values updated.
    """
    _ = qty

    annual_rate, month_sigma, clip_lo, clip_hi, vol_seed, apply_with_scd2 = (
        _load_inflation_cfg())

    order_dates = np.asarray(order_dates)
    n = order_dates.shape[0]
    if n <= 0:
        return price

    _product_scd2_active = bool(getattr(State, "product_scd2_active", False))
    _skip_inflation = _product_scd2_active or (not apply_with_scd2)

    # ---- 2–3. Resolve UnitPrice and UnitCost ----
    base_up = _as_f64(price["final_unit_price"])
    base_uc = _as_f64(price["final_unit_cost"])
    appearance = _load_appearance_cfg()

    if _product_scd2_active:
        # SCD2 active: preserve catalog prices from the product dimension
        # so star-schema joins stay consistent.  Only discounts vary.
        up = np.maximum(base_up, 0.0)
        uc = np.clip(base_uc, 0.0, up)
    else:
        # No SCD2: price changes + appearance snapping, the same for every line
        # of a product and month.
        snaps = bool(appearance.get("enabled", False))
        changes = not _skip_inflation and (annual_rate != 0.0 or month_sigma > 0.0)
        if (snaps or changes) and product_ids is None:
            raise SalesError(
                "build_prices requires product_ids: the posted price depends on "
                "the product and the month"
            )
        if changes:
            order_month_i = order_dates.astype("datetime64[M]").astype("int64")
            factor = _price_change_factor(
                product_ids, order_month_i - _global_start_month_int(),
                annual_rate, month_sigma, clip_lo, clip_hi, vol_seed,
            )
        else:
            factor = np.ones(n, dtype=np.float64)

        if snaps:
            _h_up_round = hash_u01(_UP_ROUND_SALT, product_ids)
            _h_up_end = hash_u01(_UP_END_SALT, product_ids)
            _h_uc_end = hash_u01(_UC_END_SALT, product_ids)
        else:
            _h_up_round = _h_up_end = _h_uc_end = None

        raw_up = np.maximum(base_up * factor, 0.0)
        up = _snap_unit_price(raw_up, appearance,
                              hash_round=_h_up_round, hash_end=_h_up_end)
        raw_uc = np.maximum(base_uc * factor, 0.0)
        uc = _snap_cost(raw_uc, appearance, hash_end=_h_uc_end)
        if snaps:
            uc = close_cost(raw_uc, uc, up, raw_up)
        uc = np.minimum(uc, up)

    up = np.round(np.where(np.isfinite(up), up, 0.0), 2)
    uc = np.minimum(np.round(np.where(np.isfinite(uc), uc, 0.0), 2), up)

    # ---- 4. Discount: the promotion's percentage, or a draw from the ladder ----
    (md_enabled, kind_codes, values, probs,
     max_pct, min_net, allow_neg,
     nz_kind_codes, nz_values, nz_probs) = _load_markdown_cfg()

    disc = np.zeros(n, dtype=np.float64)

    # Per-line uniform for the markdown draw — counter-based off the line entity
    # key, so a line's discount is a pure function of its identity and
    # independent of every other stage's draws. Per line when order ids exist;
    # direct calls without them fall back to (product, month), then to month
    # alone.
    if order_numbers is not None and line_numbers is not None:
        u_md = hash_u01(_MARKDOWN_SALT, order_numbers, line_numbers)
    elif product_ids is not None:
        _md_month = order_dates.astype("datetime64[M]").astype("int64")
        u_md = hash_u01(_MARKDOWN_SALT, np.asarray(product_ids), _md_month)
    else:
        _md_month = order_dates.astype("datetime64[M]").astype("int64")
        u_md = hash_u01(_MARKDOWN_SALT, _md_month)

    # With promotion keys, a discount is a consequence of a promotion: only
    # promoted lines carry one. It is the promotion's percentage, or without
    # percentages a draw from the *nonzero* ladder.
    _reconcile_target = (
        md_enabled and promo_keys is not None
        and promo_discount_pct is not None
    )
    _reconcile = (
        md_enabled and promo_keys is not None
        and nz_kind_codes is not None and nz_kind_codes.size > 0
    )
    if _reconcile_target:
        promo_mask = np.asarray(promo_keys, dtype=np.int64) != int(no_discount_key)
        target_pct = np.asarray(promo_discount_pct, dtype=np.float64)
        if target_pct.shape[0] != n:
            raise SalesError("promo_discount_pct length must match order_dates")
        target_pct = np.clip(
            np.where(np.isfinite(target_pct), target_pct, 0.0), 0.0, 1.0,
        )
        disc = np.where(promo_mask, up * target_pct, 0.0)
    elif _reconcile:
        promo_mask = np.asarray(promo_keys, dtype=np.int64) != int(no_discount_key)
        idx = pick_from_cdf(cdf_from_probs(nz_probs), u_md)
        kc = nz_kind_codes[idx]
        v = nz_values[idx]
        disc = np.where(kc == 1, up * v, 0.0)    # pct of snapped price
        disc = np.where(kc == 2, v,      disc)   # flat amt
        disc = np.where(promo_mask, disc, 0.0)   # no promotion -> no discount
    elif md_enabled and kind_codes.size > 0:
        idx = pick_from_cdf(cdf_from_probs(probs), u_md)
        kc = kind_codes[idx]
        v = values[idx]

        disc = np.where(kc == 1, up * v, disc)   # pct of snapped price
        disc = np.where(kc == 2, v,      disc)   # flat amt

    # ---- 5. Constraint enforcement ----
    disc = np.maximum(disc, 0.0)
    disc = np.minimum(disc, up * max_pct)
    if min_net > 0.0:
        disc = np.minimum(disc, np.maximum(up - min_net, 0.0))
    if not allow_neg:
        disc = np.minimum(disc, np.maximum(up - (uc + 0.01), 0.0))
    disc = np.minimum(disc, up)

    # A markdown from the ladder lands on the appearance grid. The percentage of a
    # promotion stays exact: 19% off 289.99 is 55.10.
    if not _reconcile_target:
        disc = _snap_discount(disc, up, appearance)

    # ---- 6. Round to cents ----
    disc = np.round(np.clip(np.where(np.isfinite(disc), disc, 0.0), 0.0, up), 2)
    net = np.round(np.maximum(up - disc, 0.0), 2)

    if not allow_neg:
        # Protect positive margin by reducing discount (not distorting cost)
        margin_violated = net < uc + 0.005
        if margin_violated.any():
            mv = margin_violated
            # Largest discount that still preserves a +0.01 margin.
            safe = np.maximum(up[mv] - uc[mv] - 0.01, 0.0)
            # SM-1: re-snap a re-fixed ladder discount onto the appearance grid so
            # it lands on a configured step instead of an arbitrary `up-uc-0.01`
            # value. Floor (not the configured round mode) so the snapped
            # discount never rises above the margin-safe ceiling and re-violates.
            if appearance.get("enabled", False) and not _reconcile_target:
                step = _choose_step(safe, appearance["d_band_max"], appearance["d_band_step"])
                safe = _snap_down_to_cents(_quantize(safe, step, "floor"), safe)
            disc[mv] = np.round(np.maximum(safe, 0.0), 2)
            net[mv] = np.round(np.maximum(up[mv] - disc[mv], 0.0), 2)

    price["final_unit_price"] = up
    price["final_unit_cost"] = uc
    price["discount_amt"] = disc
    price["final_net_price"] = net
    return price
