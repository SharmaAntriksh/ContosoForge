from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.exceptions import DimensionError
from src.utils.config_helpers import bool_or, float_or
from src.utils.price_grid import close_cost, ending_offset, price_point

from .families import key_uniform


def _opt_float(x):
    """Optional float coercion: returns the float value, or ``None`` when *x*
    is missing/None or non-numeric. The ``None`` result is a meaningful
    "value absent" sentinel used to gate optional pricing knobs (min/max
    price, margins, band max/step). For a real fallback default, use
    ``config_helpers.float_or`` instead — this is not a variant of it.
    """
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# Bands for SCD2 drift snapping. Year-over-year repricing uses $2 steps for
# retail prices (giving $29.99, $31.99, $33.99) and $2.50 steps for wholesale
# costs (giving $20, $22.50, $25) — matching real supplier contract
# renegotiations. Cheap items need much finer steps.
DEFAULT_PRICE_BANDS = [(10.0, 0.10), (100.0, 2.0), (500.0, 5.0), (2000.0, 10.0), (5000.0, 25.0), (1e18, 50.0)]
DEFAULT_COST_BANDS = [(10.0, 0.05), (25.0, 0.25), (100.0, 2.50), (500.0, 5.0), (2000.0, 10.0), (10000.0, 25.0), (1e18, 50.0)]
DEFAULT_PRICE_ENDING = 0.99


def _rescale_to_range(series: pd.Series, target_min: float, target_max: float) -> pd.Series:
    """
    Proportional min-max rescale: map [base_min, base_max] → [target_min, target_max].
    Preserves relative ordering and spacing between products.
    """
    arr = series.to_numpy(dtype="float64", copy=True)
    finite = np.isfinite(arr)
    if not finite.any():
        return series

    x = arr[finite]
    base_min = float(x.min())
    base_max = float(x.max())

    if base_max <= base_min + 1e-12:
        arr[finite] = (target_min + target_max) / 2.0
        return pd.Series(arr, index=series.index)

    arr[finite] = target_min + (x - base_min) / (base_max - base_min) * (target_max - target_min)
    return pd.Series(arr, index=series.index)


def _parse_bands(bands, default_bands):
    """
    bands: list of dicts with keys: max, step
    """
    if not isinstance(bands, list) or len(bands) == 0:
        return default_bands

    out = []
    for b in bands:
        if not isinstance(b, Mapping):
            continue
        mx = _opt_float(b.get("max"))
        st = _opt_float(b.get("step"))
        if mx is None or st is None or mx <= 0 or st <= 0:
            continue
        out.append((float(mx), float(st)))

    if not out:
        return default_bands

    out.sort(key=lambda t: t[0])
    return out


def _step_for_value(x: np.ndarray, bands):
    """
    Correct vectorized step assignment by bands.

    For each value x:
      pick the step for the first band where x <= band.max
      else use the last band's step.
    """
    a = np.asarray(x, dtype=np.float64)
    a2 = np.where(np.isfinite(a), a, np.inf)

    mx = np.asarray([b[0] for b in bands], dtype=np.float64)
    st = np.asarray([b[1] for b in bands], dtype=np.float64)
    if mx.size == 0:
        return np.ones_like(a2, dtype=np.float64)

    idx = np.searchsorted(mx, a2, side="left")
    idx = np.clip(idx, 0, mx.size - 1)
    return st[idx]


def _snap_unit_price_to_points(unit_price: np.ndarray, bands, ending: float) -> np.ndarray:
    """
    Snap prices to magnitude-based steps with a psychological ending (e.g., .99).
    """
    p = np.asarray(unit_price, dtype=np.float64)
    p = np.where(np.isfinite(p), p, np.nan)
    p = np.maximum(p, 0.0)

    ending = float(np.clip(float(ending), 0.0, 0.99))
    step = _step_for_value(p, bands)

    offset = ending_offset(step, ending)
    units = np.round((p + offset) / step)
    return np.where(p == 0.0, 0.0, price_point(p, units, step, offset))


def _limit_point(limit: float, bands, ending: float, *, up: bool) -> float:
    """First price point at or above (*up*), or at or below, a price limit."""
    point = float(limit)
    # Moving into the next band changes the step, so repeat until it settles.
    for _ in range(len(bands) + 1):
        step = float(_step_for_value(point, bands))
        offset = float(ending_offset(step, ending))
        units = (point + offset) / step
        units = np.ceil(units - 1e-6) if up else np.floor(units + 1e-6)
        if units < 1:
            return float(limit)
        moved = round(float(units * step - offset), 4)
        if abs(moved - point) < 1e-6:
            break
        point = moved
    return point


def _snap_within(price: np.ndarray, bands, ending: float, lo: float | None, hi: float | None) -> np.ndarray:
    """Snap to the price points inside [lo, hi]; None means no limit.

    Limits are rarely price points themselves. A product listed at exactly
    $20.00 would be sold at $19.99, so it moves to $20.99 instead.
    """
    lo = 0.0 if lo is None else lo
    hi = np.inf if hi is None else hi
    snapped = _snap_unit_price_to_points(np.clip(price, lo, hi), bands, ending)
    if (snapped < lo).any():
        snapped = np.where(snapped < lo, _limit_point(lo, bands, ending, up=True), snapped)
    if (snapped > hi).any():
        snapped = np.where(snapped > hi, _limit_point(hi, bands, ending, up=False), snapped)
    return np.clip(snapped, lo, hi)


def _round_to_step(x: np.ndarray, bands) -> np.ndarray:
    """
    Round values to clean increments (no psychological endings).
    Keeps NaNs as NaNs (caller must sanitize upstream).
    """
    a = np.asarray(x, dtype=np.float64)
    a = np.where(np.isfinite(a), a, np.nan)
    a = np.maximum(a, 0.0)

    step = _step_for_value(a, bands)
    rounded = np.round(a / step) * step
    # Penny floor — keeps sub-step positives positive without snapping them up
    # to a full step (a $0.50 snack would otherwise become $2.50). np.maximum
    # propagates NaN so missing inputs stay missing.
    return np.maximum(rounded, 0.01)


def snap_drifted_prices(
    list_prices: np.ndarray,
    unit_costs: np.ndarray,
    pricing_cfg=None,
) -> tuple:
    """Snap drifted ListPrice/UnitCost to a fine-grained appearance grid.

    Uses fine-grained DEFAULT bands rather than the catalog-level bands,
    because coarser steps erase small year-over-year drift.  Reads
    ``pricing_cfg["appearance"]["price_ending"]`` if available.

    A drifted price stays inside the configured price range, and the cost moves
    with it.

    Note: SCD2 drift itself is margin-preserving (it scales list price and
    cost by the same factor), but snapping list price (to .99 points) and cost
    (to clean steps) *independently* nudges each version's margin off its launch
    value. So ``products.margin_range`` is a launch (V1) guarantee, not a
    per-version lifetime bound — drifted versions can fall modestly outside it,
    most visibly on low-priced items where the cost step is coarse relative to
    value. This is intentional; forcing lifetime bounds would require deriving
    cost from the snapped list price and abandoning clean cost steps.

    Returns (snapped_list_prices, snapped_unit_costs).
    """
    pcfg = pricing_cfg if isinstance(pricing_cfg, Mapping) else {}
    app = pcfg.get("appearance", None)
    app = app if isinstance(app, Mapping) else {}
    price_ending = float_or(app.get("price_ending"), DEFAULT_PRICE_ENDING)

    base = pcfg.get("base", None)
    base = base if isinstance(base, Mapping) else {}
    lo = _opt_float(base.get("min_unit_price")) or 0.0
    hi = _opt_float(base.get("max_unit_price")) or np.inf

    drifted = np.asarray(list_prices, dtype=np.float64)
    raw_lp = np.clip(drifted, lo, hi)
    raw_uc = np.asarray(unit_costs, dtype=np.float64) * np.divide(
        raw_lp, drifted, out=np.ones_like(drifted), where=drifted > 0)
    lp = _snap_within(raw_lp, DEFAULT_PRICE_BANDS, price_ending, lo, hi)
    return lp, close_cost(raw_uc, _round_to_step(raw_uc, DEFAULT_COST_BANDS), lp, raw_lp)


def _sanitize_unit_price(out: pd.DataFrame, min_price: float | None, max_price: float | None) -> None:
    """
    Ensure ListPrice is finite and > 0 (or >= min_price when provided).
    Replace bad values with min_price (preferred) or median of valid prices.
    """
    up = out["ListPrice"].to_numpy(dtype=np.float64, copy=False)
    bad = ~np.isfinite(up) | (up <= 0.0)
    if bad.any():
        if min_price is not None and np.isfinite(min_price) and min_price > 0:
            fallback = float(min_price)
        else:
            good = up[np.isfinite(up) & (up > 0.0)]
            fallback = float(np.nanmedian(good)) if good.size else 1.0

        up2 = up.copy()
        up2[bad] = fallback
        out["ListPrice"] = up2

    if min_price is not None:
        out["ListPrice"] = out["ListPrice"].clip(lower=float(min_price))
    if max_price is not None:
        out["ListPrice"] = out["ListPrice"].clip(upper=float(max_price))


def _sample_margin(rng: np.random.Generator, n: int, min_margin: float, max_margin: float) -> np.ndarray:
    lo = float(np.clip(min_margin, 0.01, 0.95))
    hi = float(np.clip(max_margin, lo + 0.01, 0.99))
    return rng.uniform(lo, hi, size=n).astype(np.float64)


def _sample_margin_per_base(
    rng: np.random.Generator,
    base_keys: np.ndarray | None,
    n_rows: int,
    min_margin: float,
    max_margin: float,
) -> np.ndarray:
    """Sample one margin per unique base key, broadcast back to per-row.

    When ``base_keys`` is None, falls back to per-row sampling (used for
    callers that don't carry BaseProductID, e.g., direct unit tests).
    All variants of the same base get the same margin, so per-variant
    UnitCost is consistent at catalog generation time — divergence only
    happens later via SCD2 price drift.
    """
    if base_keys is None or n_rows == 0:
        return _sample_margin(rng, n_rows, min_margin, max_margin)
    uniq, inv = np.unique(base_keys, return_inverse=True)
    base_margins = _sample_margin(rng, len(uniq), min_margin, max_margin)
    return base_margins[inv]


def _keyed_margin(keys: np.ndarray, seed: int, min_margin: float, max_margin: float) -> np.ndarray:
    """One margin per key, the same whatever other products are in the catalog."""
    u = key_uniform(keys, seed, 0x3C3C3C3C)
    return min_margin + u * (max_margin - min_margin)


def _resolve_base_keys(out: pd.DataFrame) -> np.ndarray | None:
    """Key shared by products that must cost the same, or None if missing.

    ``FamilyKey`` groups the colors of one product; frames without it fall back
    to BaseProductID, which groups generated variants.
    """
    col = next((c for c in ("FamilyKey", "BaseProductID") if c in out.columns), None)
    if col is None:
        return None
    arr = pd.to_numeric(out[col], errors="coerce")
    if arr.isna().any():
        return None
    return arr.to_numpy(dtype=np.int64, copy=False)


def _sanitize_unit_cost_from_price(
    out: pd.DataFrame,
    rng: np.random.Generator,
    min_margin: float | None,
    max_margin: float | None,
    base_keys: np.ndarray | None = None,
) -> None:
    """
    If UnitCost has NaN/inf/negative values, fill using ListPrice and a margin band.
    Margin is sampled per BaseProductID (when supplied) so variants of
    the same base get identical fills.
    """
    up = out["ListPrice"].to_numpy(dtype=np.float64, copy=False)
    uc = out["UnitCost"].to_numpy(dtype=np.float64, copy=False)

    bad = ~np.isfinite(uc) | (uc < 0.0)
    if not bad.any():
        return

    # fallbacks if margin bounds missing
    mm_lo = 0.20 if min_margin is None else float(min_margin)
    mm_hi = 0.35 if max_margin is None else float(max_margin)
    if not (np.isfinite(mm_lo) and np.isfinite(mm_hi) and 0.0 < mm_lo < mm_hi < 1.0):
        mm_lo, mm_hi = 0.20, 0.35

    if base_keys is None:
        base_keys = _resolve_base_keys(out)
    bad_bases = base_keys[bad] if base_keys is not None else None
    m = _sample_margin_per_base(rng, bad_bases, int(bad.sum()), mm_lo, mm_hi)
    fill = up[bad] * (1.0 - m)

    uc2 = uc.copy()
    uc2[bad] = fill
    out["UnitCost"] = uc2


def _apply_brand_price_normalization(
    out: pd.DataFrame,
    brand_cfg: dict,
    rng: np.random.Generator,
    min_price: float | None,
    max_price: float | None,
) -> None:
    """
    Brand-level price normalization in log space; low-count brands are left unchanged.
    """
    if not isinstance(brand_cfg, Mapping) or not bool_or(brand_cfg.get("enabled"), False):
        return

    brand_col = brand_cfg.get("brand_col")
    if not brand_col:
        if "Brand" in out.columns:
            brand_col = "Brand"
        elif "BrandName" in out.columns:
            brand_col = "BrandName"
        else:
            return
    if brand_col not in out.columns:
        return

    alpha = float(np.clip(float_or(brand_cfg.get("alpha"), 0.7), 0.0, 1.0))

    min_factor = float_or(brand_cfg.get("min_factor"), 0.6)
    max_factor = float_or(brand_cfg.get("max_factor"), 1.6)
    if max_factor <= 0 or min_factor <= 0 or max_factor < min_factor:
        return

    try:
        min_count = int(brand_cfg.get("min_count", 10))
    except (TypeError, ValueError):
        min_count = 10
    min_count = max(1, min_count)

    noise_sd = float(max(0.0, float_or(brand_cfg.get("noise_sd"), 0.0)))

    up = out["ListPrice"].to_numpy(dtype=np.float64, copy=False)
    finite = np.isfinite(up) & (up > 0.0)
    if not finite.any():
        return

    logp = np.full(up.shape[0], np.nan, dtype=np.float64)
    logp[finite] = np.log(up[finite])

    global_med = float(np.nanmedian(logp))
    if not np.isfinite(global_med):
        return

    tmp = pd.DataFrame({"_brand": out[brand_col].astype("string"), "_logp": logp})
    grp = tmp.groupby("_brand")["_logp"]
    brand_med = grp.median()
    brand_cnt = grp.count()

    delta = (global_med - brand_med).astype("float64")
    factor = np.exp(alpha * delta.to_numpy(dtype=np.float64))
    factor = pd.Series(factor, index=brand_med.index, dtype="float64")

    if noise_sd > 0.0 and len(factor) > 0:
        eps = rng.normal(loc=0.0, scale=noise_sd, size=len(factor))
        factor = factor * np.exp(eps)

    factor = factor.clip(lower=float(min_factor), upper=float(max_factor))
    factor[brand_cnt < min_count] = 1.0

    f_row = tmp["_brand"].map(factor).to_numpy(dtype=np.float64, copy=False)
    f_row = np.where(np.isfinite(f_row), f_row, 1.0)

    out["ListPrice"] = up * f_row

    if min_price is not None:
        out["ListPrice"] = out["ListPrice"].clip(lower=float(min_price))
    if max_price is not None:
        out["ListPrice"] = out["ListPrice"].clip(upper=float(max_price))


def _scale_unit_cost_keep_mode(
    rng: np.random.Generator,
    orig_up: np.ndarray,
    orig_uc: np.ndarray,
    new_up: np.ndarray,
    min_margin: float | None,
    max_margin: float | None,
    base_keys: np.ndarray | None = None,
) -> np.ndarray:
    """
    KEEP mode, but sane:
      - scale UnitCost by (new_up / orig_up) so costs track ListPrice transformations
      - fill missing/invalid with margin-derived cost (per-base when keys provided)
      - optionally clip into configured margin band if provided
    """
    oup = np.asarray(orig_up, dtype=np.float64)
    ouc = np.asarray(orig_uc, dtype=np.float64)
    nup = np.asarray(new_up, dtype=np.float64)

    # scale factor (safe)
    good_price = np.isfinite(oup) & (oup > 0.0)
    factor = np.full_like(nup, np.nan, dtype=np.float64)
    factor[good_price] = nup[good_price] / oup[good_price]

    # scaled cost
    uc = ouc * factor

    # mark invalid
    bad = ~np.isfinite(uc) | (uc < 0.0)

    # fill bad via margin
    mm_lo = 0.20 if min_margin is None else float(min_margin)
    mm_hi = 0.35 if max_margin is None else float(max_margin)
    if not (np.isfinite(mm_lo) and np.isfinite(mm_hi) and 0.0 < mm_lo < mm_hi < 1.0):
        mm_lo, mm_hi = 0.20, 0.35

    if bad.any():
        bad_bases = base_keys[bad] if base_keys is not None else None
        m = _sample_margin_per_base(rng, bad_bases, int(bad.sum()), mm_lo, mm_hi)
        uc = uc.copy()
        uc[bad] = nup[bad] * (1.0 - m)

    # clip to plausible margin band if margins configured
    if min_margin is not None and max_margin is not None:
        lo = float(min_margin)
        hi = float(max_margin)
        if np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi < 1.0:
            # margin in [lo, hi] => cost in [price*(1-hi), price*(1-lo)]
            c_min = nup * (1.0 - hi)
            c_max = nup * (1.0 - lo)
            uc = np.clip(uc, np.maximum(0.0, c_min), np.maximum(0.0, c_max))

    # always enforce <= price
    uc = np.minimum(np.maximum(uc, 0.0), nup)
    return uc


def apply_product_pricing(df: pd.DataFrame, pricing_cfg: dict, seed: int | None = None) -> pd.DataFrame:
    """Finalize Products.ListPrice and Products.UnitCost based on config."""
    if not pricing_cfg:
        return df

    rng = np.random.default_rng(seed)
    out = df.copy()

    if "ListPrice" not in out.columns:
        raise DimensionError("Products dataframe must contain a ListPrice column before pricing is applied")

    out["ListPrice"] = pd.to_numeric(out["ListPrice"], errors="coerce").astype("float64")

    if "UnitCost" in out.columns:
        out["UnitCost"] = pd.to_numeric(out["UnitCost"], errors="coerce").astype("float64")
    else:
        out["UnitCost"] = np.nan

    # snapshot originals for keep-mode scaling
    orig_up = out["ListPrice"].to_numpy(dtype=np.float64, copy=True)
    orig_uc = out["UnitCost"].to_numpy(dtype=np.float64, copy=True)

    base_cfg = pricing_cfg.get("base", {}) or {}
    cost_cfg = pricing_cfg.get("cost", {}) or {}

    appearance_cfg = pricing_cfg.get("appearance", None)
    if not isinstance(appearance_cfg, Mapping):
        appearance_cfg = base_cfg.get("appearance", {}) or {}

    # ----------------------------
    # Base price: scale / (optional) rescale / clamp
    # ----------------------------
    value_scale = float_or(base_cfg.get("value_scale"), 1.0)
    if value_scale <= 0:
        raise DimensionError("products.pricing.base.value_scale must be a number > 0")

    min_price = _opt_float(base_cfg.get("min_unit_price"))
    max_price = _opt_float(base_cfg.get("max_unit_price"))

    rescale = bool_or(base_cfg.get("rescale_to_range"), False)

    out["ListPrice"] = out["ListPrice"] * float(value_scale)

    if rescale and (min_price is not None) and (max_price is not None):
        if float(max_price) <= float(min_price):
            raise DimensionError("products.pricing.base.max_unit_price must be > min_unit_price when rescaling")
        out["ListPrice"] = _rescale_to_range(out["ListPrice"], float(min_price), float(max_price))

    if min_price is not None:
        out["ListPrice"] = out["ListPrice"].clip(lower=float(min_price))
    if max_price is not None:
        out["ListPrice"] = out["ListPrice"].clip(upper=float(max_price))

    _sanitize_unit_price(out, min_price, max_price)

    # ----------------------------
    # Brand normalization
    # ----------------------------
    _apply_brand_price_normalization(
        out=out,
        brand_cfg=pricing_cfg.get("brand_normalization", {}) or {},
        rng=rng,
        min_price=min_price,
        max_price=max_price,
    )
    _sanitize_unit_price(out, min_price, max_price)

    # ----------------------------
    # Appearance: snap ListPrice
    # ----------------------------
    snap_unit_price = bool_or(appearance_cfg.get("snap_unit_price"), False)
    round_unit_cost = bool_or(appearance_cfg.get("round_unit_cost"), False)

    price_bands = _parse_bands(appearance_cfg.get("price_bands"), DEFAULT_PRICE_BANDS)
    cost_bands = _parse_bands(appearance_cfg.get("cost_bands"), DEFAULT_COST_BANDS)

    price_ending = float_or(appearance_cfg.get("price_ending"), DEFAULT_PRICE_ENDING)

    if snap_unit_price:
        up = out["ListPrice"].to_numpy(dtype=np.float64, copy=False)
        out["ListPrice"] = _snap_within(up, price_bands, price_ending, min_price, max_price)
        _sanitize_unit_price(out, min_price, max_price)

    # ----------------------------
    # Cost model
    # ----------------------------
    mode = (cost_cfg.get("mode") or "").strip().lower()
    if mode not in ("", "keep", "margin"):
        raise DimensionError('products.pricing.cost.mode must be one of: "keep", "margin"')

    min_margin = _opt_float(cost_cfg.get("min_margin_pct"))
    max_margin = _opt_float(cost_cfg.get("max_margin_pct"))

    # Default behavior: if margin bounds exist, prefer margin mode even if UnitCost exists.
    if mode == "":
        if (min_margin is not None) and (max_margin is not None):
            mode = "margin"
        else:
            mode = "keep" if out["UnitCost"].notna().any() else "margin"

    base_keys = _resolve_base_keys(out)

    if mode == "margin":
        if min_margin is None or max_margin is None:
            raise DimensionError("products.pricing.cost: min_margin_pct and max_margin_pct must be provided for mode=margin")
        if not (0.0 < float(min_margin) < float(max_margin) < 1.0):
            raise DimensionError("products.pricing.cost: require 0 < min_margin_pct < max_margin_pct < 1")
        if base_keys is None:
            m = _sample_margin(rng, len(out), float(min_margin), float(max_margin))
        else:
            m = _keyed_margin(base_keys, int(seed or 0), float(min_margin), float(max_margin))
        out["UnitCost"] = out["ListPrice"].to_numpy(dtype=np.float64, copy=False) * (1.0 - m)
    else:
        # Keep-but-scale: cost tracks ListPrice changes (scale/rescale/brand/snap)
        new_up = out["ListPrice"].to_numpy(dtype=np.float64, copy=False)
        out["UnitCost"] = _scale_unit_cost_keep_mode(
            rng=rng,
            orig_up=orig_up,
            orig_uc=orig_uc,
            new_up=new_up,
            min_margin=min_margin,
            max_margin=max_margin,
            base_keys=base_keys,
        )

    # Never round NaNs -> 0; fill first
    _sanitize_unit_cost_from_price(out, rng=rng, min_margin=min_margin, max_margin=max_margin, base_keys=base_keys)

    # ----------------------------
    # Round UnitCost to bands (no pennies)
    # ----------------------------
    if round_unit_cost:
        uc = out["UnitCost"].to_numpy(dtype=np.float64, copy=False)
        out["UnitCost"] = close_cost(uc, _round_to_step(uc, cost_bands), out["ListPrice"].to_numpy(dtype=np.float64))

    # ----------------------------
    # Final invariants
    # ----------------------------
    out["ListPrice"] = pd.to_numeric(out["ListPrice"], errors="coerce").astype("float64")
    out["UnitCost"] = pd.to_numeric(out["UnitCost"], errors="coerce").astype("float64")

    _sanitize_unit_price(out, min_price, max_price)
    _sanitize_unit_cost_from_price(out, rng=rng, min_margin=min_margin, max_margin=max_margin, base_keys=base_keys)

    out["ListPrice"] = out["ListPrice"].clip(lower=0.0)
    out["UnitCost"] = out["UnitCost"].clip(lower=0.0)

    up_arr = out["ListPrice"].to_numpy(dtype="float64", copy=False)
    uc_arr = out["UnitCost"].to_numpy(dtype="float64", copy=False)
    out["UnitCost"] = np.minimum(uc_arr, up_arr)

    out["ListPrice"] = out["ListPrice"].round(2)
    out["UnitCost"] = out["UnitCost"].round(2)

    return out