"""Coordinator-side tables for what people buy and where they shop.

``build_product_shopping`` turns the curated behavior per subcategory
(``src/defaults.py``) into product- and subcategory-aligned arrays.
``build_store_ranges`` decides which subcategories each store carries, and
``build_store_choice`` how likely each store is for someone who lives in a city.
Pure functions of the dimensions and the seed; the workers read the results.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.defaults import (
    BASKET_GROUPS,
    POPULARITY_SALES_EXPONENT,
    SHOPPING_KIND_DEFAULT,
    SHOPPING_KINDS,
    SUBCATEGORY_SHOPPING,
)
from src.utils.hashing import hash_u01

_RANGE_SALT = np.uint64(0x5704E5A4E0000001)
# Share of lines (percent) for a subcategory that is not in the curated table.
_DEFAULT_DEMAND = 1.0
# A subcategory needs this many products to reach its full share of lines.
_FULL_DEMAND_PRODUCTS = 4


@dataclass(frozen=True)
class ProductShopping:
    """How products are bought. Subcategory arrays follow ``subcat_keys``."""

    subcat_keys: np.ndarray            # int32 [K], ascending SubcategoryKey
    product_subcat_pos: np.ndarray     # int32 [P], position in subcat_keys
    product_base_weight: np.ndarray    # float64 [P], sales weight in a normal month
    product_extra_units: np.ndarray    # float64 [P], mean units beyond the first
    product_price_rank: np.ndarray     # float64 [P], price rank in its subcategory [-1, 1]
    subcat_kind: np.ndarray            # object [K], name in SHOPPING_KINDS
    subcat_cycle_months: np.ndarray    # int64 [K], months until replaced, 0 = any time
    subcat_repeat: np.ndarray          # float64 [K], share of repeat purchases
    subcat_price_level: np.ndarray     # float64 [K], mean price score [-1, 1]
    subcat_category: np.ndarray        # int64 [K], CategoryKey (0 = unknown)
    subcat_companions: np.ndarray      # bool [K, K], bought together


def popularity_weight(score) -> np.ndarray:
    """Relative sales of a product within its subcategory from its PopularityScore."""
    score = np.asarray(score, dtype=np.float64)
    score = np.where(np.isfinite(score), score, 50.0)
    return (np.maximum(score, 1.0) / 50.0) ** POPULARITY_SALES_EXPONENT


def _companions(names: list, category: np.ndarray) -> np.ndarray:
    """Which subcategories go together; one outside every group uses its category."""
    k = len(names)
    pos = {name: i for i, name in enumerate(names)}
    out = np.zeros((k, k), dtype=bool)
    for members in BASKET_GROUPS.values():
        idx = [pos[m] for m in members if m in pos]
        out[np.ix_(idx, idx)] = True
    for i in np.flatnonzero(~out.any(axis=1)):
        out[i] = category == category[i]
    return out


def build_product_shopping(
    product_subcat_key: Optional[np.ndarray],
    product_category_key: Optional[np.ndarray],
    subcat_names: dict,
    popularity: Optional[np.ndarray],
    price: np.ndarray,
    price_score: np.ndarray,
) -> ProductShopping:
    """Combine the curated subcategory behavior with each product's popularity."""
    price = np.asarray(price, dtype=np.float64)
    n = price.size
    keys = (
        np.zeros(n, dtype=np.int32) if product_subcat_key is None
        else np.asarray(product_subcat_key, dtype=np.int32)
    )
    subcat_keys, pos = np.unique(keys, return_inverse=True)
    pos = pos.astype(np.int32)
    k = subcat_keys.size

    names = [str(subcat_names.get(int(key), "")) for key in subcat_keys]
    default = (SHOPPING_KIND_DEFAULT, _DEFAULT_DEMAND, 0)
    rules = [SUBCATEGORY_SHOPPING.get(name, default) for name in names]
    kinds = np.array([r[0] for r in rules], dtype=object)
    demand = np.array([r[1] for r in rules], dtype=np.float64)

    category = np.zeros(k, dtype=np.int64)
    if product_category_key is not None:
        category[pos] = np.asarray(product_category_key, dtype=np.int64)

    within = popularity_weight(popularity) if popularity is not None else np.ones(n)
    mass = np.bincount(pos, weights=within, minlength=k)
    count = np.bincount(pos, minlength=k)
    demand = demand * np.minimum(1.0, count / _FULL_DEMAND_PRODUCTS)
    base_weight = within * (demand / mass)[pos]

    rank = pd.Series(price).groupby(pos).rank(method="average", pct=True).to_numpy()
    price_level = np.bincount(
        pos, weights=np.asarray(price_score, dtype=np.float64), minlength=k,
    ) / np.maximum(count, 1)

    return ProductShopping(
        subcat_keys=subcat_keys.astype(np.int32),
        product_subcat_pos=pos,
        product_base_weight=base_weight,
        product_extra_units=np.array(
            [SHOPPING_KINDS[kind]["extra_units"] for kind in kinds], dtype=np.float64,
        )[pos],
        product_price_rank=np.where(count[pos] > 1, rank * 2.0 - 1.0, 0.0),
        subcat_kind=kinds,
        subcat_cycle_months=np.array([r[2] for r in rules], dtype=np.int64),
        subcat_repeat=np.array(
            [SHOPPING_KINDS[kind]["repeat"] for kind in kinds], dtype=np.float64,
        ),
        subcat_price_level=price_level,
        subcat_category=category,
        subcat_companions=_companions(names, category),
    )


def build_store_ranges(
    store_keys: np.ndarray,
    store_types: np.ndarray,
    shopping: ProductShopping,
    coverage: dict,
    seed: int,
) -> np.ndarray:
    """Bool [StoreKey, K]: the subcategories each store carries.

    A store lists the kinds its type is known for first (a convenience store:
    food and care products) until ``coverage`` of all subcategories is reached.
    A draw per store and subcategory makes two stores of one type differ.
    """
    store_keys = np.asarray(store_keys, dtype=np.int64)
    k = shopping.subcat_keys.size
    out = np.zeros((int(store_keys.max()) + 1, k), dtype=bool)
    salt = np.uint64((int(_RANGE_SALT) + int(seed)) & 0xFFFFFFFFFFFFFFFF)
    for key, store_type in zip(store_keys, store_types):
        share = float(coverage.get(str(store_type), coverage.get("default", 0.50)))
        count = min(k, max(1, int(round(share * k))))
        if count == k:
            out[key] = True
            continue
        priority = np.array(
            [SHOPPING_KINDS[kind]["range"].get(str(store_type), 0.5) for kind in shopping.subcat_kind],
            dtype=np.float64,
        )
        draw = hash_u01(salt, np.full(k, key), shopping.subcat_keys)
        order = np.argsort(-(priority + 0.5 * draw), kind="stable")
        out[key, order[:count]] = True
    return out


def _distance_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance between every point of one list and every point of the other."""
    a1, o1 = np.radians(lat1)[:, None], np.radians(lon1)[:, None]
    a2, o2 = np.radians(lat2)[None, :], np.radians(lon2)[None, :]
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


# Distance at which a store is about a third as attractive as the nearest one.
_DISTANCE_SCALE_KM = 60.0


def build_store_choice(
    geography: pd.DataFrame,
    store_keys: np.ndarray,
    store_to_geo: dict,
    store_types: Optional[dict],
    demand_weight: Optional[np.ndarray],
) -> dict:
    """How likely each store is for someone who lives in each city.

    ``store_home_weight`` [GeographyKey, store position] covers the stores of the
    same country, nearer and larger ones first, plus the online stores.
    ``store_backup_weight`` is for when none of those is open: the online stores,
    then the nearest store anywhere. Also returns which cities lie south of the
    equator and which stores are online.
    """
    store_keys = np.asarray(store_keys, dtype=np.int64)
    geo_keys = geography["GeographyKey"].to_numpy(dtype=np.int64)
    n_geo = int(geo_keys.max()) + 1
    country = np.full(n_geo, "", dtype=object)
    country[geo_keys] = geography["Country"].fillna("Unknown").astype(str).to_numpy()
    has_place = {"Latitude", "Longitude"} <= set(geography.columns)
    lat, lon = np.zeros(n_geo), np.zeros(n_geo)
    if has_place:
        lat[geo_keys] = geography["Latitude"].fillna(0.0).to_numpy(dtype=np.float64)
        lon[geo_keys] = geography["Longitude"].fillna(0.0).to_numpy(dtype=np.float64)

    store_geo = np.array([int(store_to_geo[int(s)]) for s in store_keys], dtype=np.int64)
    online = np.array(
        [bool(store_types) and store_types.get(int(s)) == "Online" for s in store_keys], dtype=bool,
    )
    size = (
        np.ones(store_keys.size) if demand_weight is None
        else np.asarray(demand_weight, dtype=np.float64)
    )

    km = _distance_km(lat, lon, lat[store_geo], lon[store_geo])
    same_country = country[:, None] == country[store_geo][None, :]

    def nearness(allowed: np.ndarray) -> np.ndarray:
        """Attraction by distance beyond the nearest allowed store."""
        nearest = np.where(allowed, km, np.inf).min(axis=1, initial=np.inf)
        nearest = np.where(np.isfinite(nearest), nearest, 0.0)[:, None]
        scale = _DISTANCE_SCALE_KM + 0.3 * nearest
        return np.where(allowed, np.exp(-(km - nearest) / scale), 0.0)

    physical = ~online
    home = nearness(same_country & physical) * size
    # Online stores take the same share everywhere: their weight among all
    # stores. One in the own country comes before one abroad.
    if online.any():
        web = np.where(online, size, 0.0)[None, :] * np.where(same_country, 1.0, 1e-3)
        web = web / web.sum(axis=1, keepdims=True)
        share = size[online].sum() / size.sum()
        total = home.sum(axis=1, keepdims=True)
        home = np.where(total > 0, home / np.maximum(total, 1e-300) * (1.0 - share), 0.0)
        home = home + web * np.where(total > 0, share, 1.0)
        backup = nearness(np.broadcast_to(physical, km.shape)) * size * 1e-9 + web
    else:
        backup = nearness(np.broadcast_to(physical, km.shape)) * size
    # A country without any store and no online store: the nearest one anywhere.
    nowhere = home.sum(axis=1) <= 0
    home[nowhere] = backup[nowhere]

    store_south = np.zeros(int(store_keys.max()) + 1, dtype=bool)
    store_south[store_keys] = lat[store_geo] < 0
    store_online = np.zeros(int(store_keys.max()) + 1, dtype=bool)
    store_online[store_keys] = online
    return {
        "store_home_weight": home,
        "store_backup_weight": backup,
        "geo_is_south": lat < 0,
        "store_is_south": store_south,
        "store_is_online": store_online,
    }
