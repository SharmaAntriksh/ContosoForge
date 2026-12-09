"""
Quantity model: units on each order line.

Every line has one unit plus a Poisson number of extra ones. How many depends
first on the kind of product (several cans of drink, one refrigerator), then on
its price and popularity, the month, and for companies on their size.

Config source: models.yaml -> models.quantity
Runtime state:  State.models_cfg  (ModelsInnerConfig Pydantic model)
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.defaults import EVERYDAY_EXTRA_UNITS
from src.exceptions import SalesError
from src.facts.sales.sales_logic import State
from src.facts.sales.sales_logic.weights import normal_ppf
from src.utils.hashing import hash_u01

# Counter-based quantity salts. Both stochastic draws are hashed on the line
# entity key (OrderNumber, OrderLineNumber) instead of the chunk RNG, so a
# line's quantity is a pure function of its identity — independent of
# chunk_size, worker count, or any other stage's draw count. Distinct salts keep
# the Poisson draw and the lognormal noise draw independent.
_QTY_POISSON_SALT = np.uint64(0x2B0AC0DE00000001)
_QTY_LOGNORMAL_SALT = np.uint64(0x2B0AC0DE00000002)


# ---------------------------------------------------------------
# Defaults (aligned exactly with models.yaml)
# ---------------------------------------------------------------

_DEFAULTS = {
    "base_poisson_lambda": 1.6,
    "monthly_factors": [0.99, 0.98, 1.00, 1.00, 1.01, 1.02,
                        1.02, 1.01, 1.00, 1.03, 1.06, 1.05],
    "noise_sigma": 0.12,
    "min_qty": 1,
    "max_qty": 8,
    "truncate_at_max": True,
}

# A company buys several of things that a person buys one of.
_COMPANY_MIN_KIND = 0.35
# Spread of company orders on top of the Poisson draw (sigma of a lognormal).
_COMPANY_SIGMA = 0.5


# ---------------------------------------------------------------
# Config loading (process-local cache)
# ---------------------------------------------------------------
_CFG_VERSION: int = -1
_CFG_CACHE: dict | None = None
# Usual list price per product for the elasticity term, cached per product pool.
_REF_PRICE_CACHE: dict = {}


def _poisson_up_to(mean: np.ndarray, most: np.ndarray, u: np.ndarray, truncate: bool) -> np.ndarray:
    """Poisson draw per element by inverse CDF, never above ``most``.

    With ``truncate`` the draw is conditional on staying within ``most``, so the
    values above it are spread over the whole range. Otherwise they pile up there.
    """
    most = np.asarray(most, dtype=np.int64)

    def walk(stop_at):
        """Per element the first k with CDF(k) > stop_at, and CDF(min(k, most))."""
        k = np.zeros(mean.size, dtype=np.int64)
        pmf = np.exp(-mean)
        cdf = pmf.copy()
        active = np.flatnonzero((cdf <= stop_at) & (most > 0))
        while active.size:
            k[active] += 1
            pmf[active] *= mean[active] / k[active]
            cdf[active] += pmf[active]
            active = active[(cdf[active] <= stop_at[active]) & (k[active] < most[active])]
        return k, cdf

    if truncate:
        _, within = walk(np.full(mean.size, np.inf))
        u = u * within
    return walk(u)[0]


def mean_units(extra: np.ndarray, min_qty: int, max_qty: int, truncate: bool = True) -> np.ndarray:
    """Mean units of a line with ``extra`` expected units after the first one.

    The mean of what :func:`_poisson_up_to` draws, with the floor of ``min_qty``.
    """
    extra = np.maximum(np.asarray(extra, dtype=np.float64), 0.0)
    pmf = np.exp(-extra)
    mass, total = np.zeros_like(pmf), np.zeros_like(pmf)
    for units in range(1, max(int(max_qty), 1) + 1):
        mass += pmf
        total += pmf * max(units, int(min_qty))
        pmf = pmf * extra / units
    if truncate:
        return total / mass
    return total + (1.0 - mass) * max(int(max_qty), int(min_qty))


def _to_dict(obj):
    """Convert a Pydantic model or dict to a plain dict (for hashing)."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def _cfg_hash(models) -> int:
    """Content-based, process-stable hash of the quantity-relevant config subset.

    Uses a JSON dump so nested structures (the ``elasticity`` sub-model) hash
    cleanly — a plain ``hash(tuple(items))`` chokes on nested dicts/models. A
    stable SHA-256 digest (not builtin ``hash()``, which is PYTHONHASHSEED-salted
    per process) keeps the version comparable across processes.
    """
    import json
    import hashlib
    raw = _to_dict(models.get("quantity", {}) or {})
    try:
        blob = json.dumps(raw, sort_keys=True, default=str).encode("utf-8")
    except (TypeError, ValueError):
        return id(raw)
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], "big")


def _load_cfg() -> dict:
    """
    Load, validate, and cache the quantity config.

    Supports both the current simplified keys and legacy nested keys
    for backward compatibility.
    """
    global _CFG_VERSION, _CFG_CACHE

    models = getattr(State, "models_cfg", None) or {}
    version = _cfg_hash(models)
    if version == _CFG_VERSION and _CFG_CACHE is not None:
        return _CFG_CACHE

    raw = models.get("quantity", {}) or {}
    if not isinstance(raw, Mapping):
        raise SalesError("models.quantity must be a mapping")

    # --- scalar parameters ---
    lam = float(raw.get("base_poisson_lambda", _DEFAULTS["base_poisson_lambda"]))
    if lam < 0:
        raise SalesError("models.quantity.base_poisson_lambda must be >= 0")

    # Support both "noise_sigma" (current) and "noise_sd" (legacy)
    noise = max(0.0, float(raw.get("noise_sigma", raw.get("noise_sd", _DEFAULTS["noise_sigma"]))))

    min_qty = max(1, int(raw.get("min_qty", _DEFAULTS["min_qty"])))
    max_qty = int(raw.get("max_qty", _DEFAULTS["max_qty"]))
    if max_qty < min_qty:
        min_qty, max_qty = max_qty, min_qty
    if min_qty < 1:
        min_qty = 1

    # --- monthly factors (must be 12 floats) ---
    factors = raw.get("monthly_factors")
    if factors is None:
        factors = list(_DEFAULTS["monthly_factors"])
    if len(factors) != 12:
        raise SalesError("models.quantity.monthly_factors must be a list of 12 floats")
    factors_arr = np.asarray(factors, dtype=np.float64)
    factors_arr = np.where(np.isfinite(factors_arr), factors_arr, 1.0)
    factors_arr = np.clip(factors_arr, 0.01, None)  # Prevent zero-factor months

    out = {
        "base_poisson_lambda": lam,
        "monthly_factors": factors_arr,
        "noise_sigma": noise,
        "min_qty": min_qty,
        "max_qty": max_qty,
        "truncate_at_max": bool(raw.get(
            "truncate_at_max", _DEFAULTS["truncate_at_max"],
        )),
        "elasticity": _parse_elasticity(raw.get("elasticity", None)),
    }

    _CFG_VERSION = version
    _CFG_CACHE = out
    return out


def _clip_pair(val, default):
    """Coerce a [lo, hi] config pair to a sorted (lo, hi) float tuple."""
    if not (isinstance(val, (list, tuple)) and len(val) == 2):
        val = default
    lo, hi = float(val[0]), float(val[1])
    if hi < lo:
        lo, hi = hi, lo
    return lo, hi


def _parse_elasticity(el) -> dict:
    """Parse the elasticity sub-config into a plain dict.

    Absent (``None``) => disabled, so unit-test configs that only set the
    scalar quantity keys keep the legacy product-agnostic behavior.
    """
    if el is None:
        return {"enabled": False}
    enabled = bool(el.get("enabled", False))
    if not enabled:
        return {"enabled": False}
    price_eps = float(el.get("price_elasticity", 0.5))
    ref_cfg = el.get("reference_price", None)
    ref_cfg = float(ref_cfg) if (ref_cfg is not None and float(ref_cfg) > 0.0) else None
    f_lo, f_hi = _clip_pair(el.get("factor_clip", None), [0.4, 2.5])
    prop_strength = float(el.get("propensity_strength", 0.4))
    p_lo, p_hi = _clip_pair(el.get("propensity_clip", None), [0.6, 1.6])
    return {
        "enabled": True,
        "price_elasticity": price_eps,
        "reference_price": ref_cfg,
        "factor_lo": f_lo,
        "factor_hi": f_hi,
        "propensity_strength": prop_strength,
        "prop_lo": p_lo,
        "prop_hi": p_hi,
    }


def _reference_price(ref_cfg, product_row_idx) -> np.ndarray | float:
    """Price that the elasticity compares each line's price with.

    The configured value, or else the median ListPrice of the product's
    subcategory: a cheap shirt is compared with other shirts, not with a fridge.
    Without subcategories it is the median of the catalog. 0 means unknown.
    """
    if ref_cfg is not None:
        return float(ref_cfg)
    pnp = getattr(State, "product_np", None)
    if pnp is None or len(pnp) == 0:
        return 0.0
    subcat = getattr(State, "product_subcat_pos", None)
    key = (id(pnp), id(subcat))
    by_product = _REF_PRICE_CACHE.get(key)
    if by_product is None:
        prices = np.asarray(pnp[:, 1], dtype=np.float64)
        known = np.isfinite(prices) & (prices > 0.0)
        group = np.zeros(prices.size, dtype=np.int64) if subcat is None else np.asarray(subcat)
        by_product = np.zeros(prices.size, dtype=np.float64)
        for g in np.unique(group[known]):
            by_product[group == g] = np.median(prices[known & (group == g)])
        _REF_PRICE_CACHE[key] = by_product
    if product_row_idx is None:
        return float(np.median(by_product))
    return by_product[np.asarray(product_row_idx, dtype=np.int64)]


def _propensity_factor(product_row_idx, el: dict) -> np.ndarray | float:
    """Per-line multiplier of the extra units from PopularityScore. Returns 1.0 when no
    popularity signal / product index is available (e.g. product_profile
    missing), so the term is a no-op rather than an error.
    """
    strength = el.get("propensity_strength", 0.0)
    if product_row_idx is None or strength == 0.0:
        return 1.0
    pop = getattr(State, "product_popularity", None)
    if pop is None:
        return 1.0
    return _popularity_factor(
        np.asarray(pop, dtype=np.float64)[np.asarray(product_row_idx, dtype=np.int64)], el,
    )


def _popularity_factor(popularity, el: dict) -> np.ndarray:
    popularity = np.asarray(popularity, dtype=np.float64)
    known = np.where(np.isfinite(popularity) & (popularity > 0.0), popularity, 50.0)
    factor = np.power(known / 50.0, el.get("propensity_strength", 0.0))
    return np.clip(factor, el.get("prop_lo", 0.6), el.get("prop_hi", 1.6))


def _price_factor(price, reference, el: dict) -> np.ndarray:
    """Multiplier of the extra units: more of what is cheap for its kind."""
    price = np.maximum(np.asarray(price, dtype=np.float64), 0.01)
    reference = np.broadcast_to(np.asarray(reference, dtype=np.float64), price.shape)
    relative = np.divide(price, reference, out=np.ones_like(price), where=reference > 0.0)
    factor = np.power(relative, -el.get("price_elasticity", 0.0))
    factor = np.where(np.isfinite(factor), factor, 1.0)
    return np.clip(factor, el.get("factor_lo", 0.4), el.get("factor_hi", 2.5))


def organization_times(scale, procurement, organization_cfg) -> np.ndarray:
    """How many times the units of a person a company takes, growing with its size.

    A company that orders once a year takes more at a time than one that orders weekly.
    """
    times = float(organization_cfg.get("quantity_multiplier", 1.0)) * np.exp(
        float(organization_cfg.get("company_scale_strength", 0.0)) * (np.asarray(scale) - 0.5)
        - float(organization_cfg.get("procurement_strength", 0.0)) * (np.asarray(procurement) - 0.5)
    )
    return np.maximum(times, 1.0)


def expected_units(extra_units, price, subcat_pos, popularity, company_share, company_times) -> np.ndarray:
    """Mean units per line of each product under the bound quantity settings.

    ``company_share`` of the lines belong to companies, which take
    ``company_times`` the units of a person on average. Follows the steps of
    :func:`build_quantity` without drawing anything.
    """
    cfg = _load_cfg()
    el = cfg["elasticity"]
    kind = np.asarray(extra_units, dtype=np.float64) / EVERYDAY_EXTRA_UNITS
    scale = np.full(kind.size, cfg["base_poisson_lambda"] * cfg["monthly_factors"].mean())
    if el.get("enabled"):
        if el.get("price_elasticity", 0.0) != 0.0 and price is not None:
            price = pd.Series(np.asarray(price, dtype=np.float64))
            reference = el.get("reference_price")
            if reference is None:
                reference = price.where(price > 0).groupby(np.asarray(subcat_pos)).transform("median")
                reference = reference.fillna(0.0).to_numpy()
            scale *= _price_factor(price.fillna(0.0).to_numpy(), reference, el)
        if popularity is not None:
            scale *= _popularity_factor(popularity, el)

    sigma = cfg["noise_sigma"]
    person = mean_units(
        scale * kind * np.exp(0.5 * sigma ** 2),
        cfg["min_qty"], cfg["max_qty"], cfg["truncate_at_max"],
    )
    if company_share <= 0.0:
        return person
    sigma = max(sigma, _COMPANY_SIGMA)
    company = scale * np.maximum(kind, _COMPANY_MIN_KIND) * np.exp(0.5 * sigma ** 2)
    company = np.maximum((1.0 + company) * float(company_times), cfg["min_qty"])
    return (1.0 - company_share) * person + company_share * company


def _reset_cache() -> None:
    """Reset module cache.  Called from init_sales_worker() and tests."""
    global _CFG_VERSION, _CFG_CACHE
    _CFG_VERSION = -1
    _CFG_CACHE = None
    _REF_PRICE_CACHE.clear()


# ---------------------------------------------------------------
# Public API
# ---------------------------------------------------------------

def build_quantity(rng, order_dates, *, product_row_idx=None, unit_price=None,
                   order_numbers=None, line_numbers=None,
                   segment_multiplier=None):
    """
    Units per order line: ``1 + Poisson(extra)``, at most ``max_qty``.

    ``extra`` starts at ``base_poisson_lambda``, the mean for everyday goods, and
    is scaled by the kind of product (``State.product_extra_units``), the month,
    the price relative to similar products, the popularity and lognormal noise.

    Companies (``segment_multiplier`` above 1) buy that many times the units of a
    person, also of products a person buys one of, and up to that many times
    ``max_qty``.

    Both draws are keyed on ``(order_numbers, line_numbers)``, so a quantity does
    not depend on the chunk or the worker. Direct callers without a line key use
    ``rng`` instead.

    Parameters
    ----------
    rng : numpy.random.Generator
    order_dates : array-like of datetime64
    product_row_idx : array-like of int or None
        Per-line row index into the product pool; None treats every line as
        everyday goods of average popularity.
    unit_price : array-like of float or None
        Per-line base list price; used for the price-elasticity term.
    order_numbers, line_numbers : array-like of int or None
    segment_multiplier : array-like of float or None
        How many times the units of a person this buyer takes.

    Returns
    -------
    np.ndarray[int32] of shape (n,)
    """
    cfg = _load_cfg()
    n = int(len(order_dates))
    if n <= 0:
        return np.zeros(0, dtype=np.int32)

    times = np.ones(n, dtype=np.float64)
    if segment_multiplier is not None:
        times = np.asarray(segment_multiplier, dtype=np.float64)
        if times.shape != (n,):
            raise SalesError(f"segment_multiplier must have shape ({n},), got {times.shape}")
        times = np.maximum(np.where(np.isfinite(times), times, 1.0), 1.0)
    company = times > 1.0

    calendar_month = np.asarray(order_dates).astype("datetime64[M]").astype(np.int64) % 12
    extra = cfg["base_poisson_lambda"] * cfg["monthly_factors"][calendar_month]

    units = getattr(State, "product_extra_units", None)
    if product_row_idx is not None and units is not None:
        kind = np.asarray(units, dtype=np.float64)[np.asarray(product_row_idx, dtype=np.int64)]
        kind = kind / EVERYDAY_EXTRA_UNITS
        extra *= np.where(company, np.maximum(kind, _COMPANY_MIN_KIND), kind)

    # Elasticity + propensity: deterministic, no draws.
    el = cfg["elasticity"]
    if el.get("enabled") and unit_price is not None:
        if el.get("price_elasticity", 0.0) != 0.0:
            extra *= _price_factor(
                unit_price, _reference_price(el.get("reference_price"), product_row_idx), el,
            )
        extra *= _propensity_factor(product_row_idx, el)

    if order_numbers is not None and line_numbers is not None:
        u_noise = hash_u01(_QTY_LOGNORMAL_SALT, np.asarray(order_numbers), np.asarray(line_numbers))
        u_units = hash_u01(_QTY_POISSON_SALT, np.asarray(order_numbers), np.asarray(line_numbers))
    else:
        u_noise, u_units = rng.random(n), rng.random(n)
    sigma = np.where(company, np.maximum(cfg["noise_sigma"], _COMPANY_SIGMA), cfg["noise_sigma"])
    if (sigma > 0.0).any():
        extra *= np.exp(sigma * normal_ppf(u_noise))

    extra = (1.0 + extra) * times - 1.0
    most = np.maximum(np.rint(cfg["max_qty"] * times), 1).astype(np.int64)
    # exp(-mean) has to stay a normal number.
    extra = np.minimum(extra, 600.0)
    qty = 1 + _poisson_up_to(extra, most - 1, u_units, cfg["truncate_at_max"])
    return np.maximum(qty, cfg["min_qty"]).astype(np.int32)
