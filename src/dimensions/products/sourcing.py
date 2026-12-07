"""Which kind of supplier makes a product, and how it is certified."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.defaults import (
    DEFAULT_CERTIFICATION_ODDS, PRODUCT_CERTIFICATIONS, SUPPLIER_SECTORS,
)
from src.exceptions import DimensionError

from .families import family_keys, key_uniform

_HOUSE_BRAND = "Contoso"
_MAX_SUPPLIERS_PER_BRAND = 4

SUBCATEGORY_SECTOR = {name: sector for sector, (_, names) in SUPPLIER_SECTORS.items() for name in names}


def _row_sectors(subcategories: np.ndarray) -> np.ndarray:
    return pd.Series(subcategories, dtype=object).map(SUBCATEGORY_SECTOR).fillna("").to_numpy(dtype=object)


def certification(subcategories: np.ndarray, u: np.ndarray) -> np.ndarray:
    """CertificationType per row, from a uniform *u* per row."""
    labels = np.array([*PRODUCT_CERTIFICATIONS, "None"], dtype=object)
    sectors = _row_sectors(subcategories)
    out = np.full(len(u), "None", dtype=object)
    for sector in set(sectors):
        mask = sectors == sector
        odds = SUPPLIER_SECTORS[sector][0] if sector else DEFAULT_CERTIFICATION_ODDS
        out[mask] = labels[np.searchsorted(np.cumsum(odds), u[mask], side="right")]
    return out


def supplier_sectors(names: pd.Series) -> np.ndarray:
    """Sector named in each SupplierName, or "" when there is none."""
    text = " " + names.astype(str) + " "
    out = np.full(len(names), "", dtype=object)
    for sector in SUPPLIER_SECTORS:
        out[text.str.contains(f" {sector} ", regex=False).to_numpy(dtype=bool)] = sector
    return out


def assign_suppliers_by_brand(
    df: pd.DataFrame, suppliers: pd.DataFrame, subcategories: np.ndarray, seed: int,
) -> np.ndarray:
    """One SupplierKey per product: a few suppliers per brand, in the right trade.

    Every brand buys each kind of product from up to four suppliers of that
    sector, and all colors and variants of a product share one. Private-label
    suppliers work for the house brand only. A sector without suppliers falls
    back to the whole list.
    """
    if suppliers.empty:
        raise DimensionError("suppliers.parquet has zero valid SupplierKey values")
    suppliers = suppliers.sort_values("SupplierKey")
    n = len(suppliers)
    keys = suppliers["SupplierKey"].to_numpy(dtype=np.int64)
    sectors = np.full(n, "", dtype=object)
    if "SupplierName" in suppliers:
        sectors = supplier_sectors(suppliers["SupplierName"])
    private = np.zeros(n, dtype=bool)
    if "SupplierType" in suppliers:
        private = (suppliers["SupplierType"] == "PrivateLabel").to_numpy(dtype=bool)
    # Deal suppliers out in a seeded order, so that low keys are not favored.
    order = np.argsort(key_uniform(keys, seed, 0x51515151), kind="stable")
    keys, sectors, private = keys[order], sectors[order], private[order]

    def pool(sector: str, house: bool) -> np.ndarray:
        in_sector = sectors == sector
        for mask in (in_sector & (private == house), in_sector & ~private, ~private):
            if mask.any():
                return keys[mask]
        return keys

    u = key_uniform(family_keys(df), seed, 0x52525252)
    rows = pd.DataFrame({
        "sector": _row_sectors(subcategories),
        "brand": df["Brand"].fillna("").astype(str).to_numpy() if "Brand" in df else "",
    }, index=np.arange(len(df)))
    rows["house"] = rows["brand"] == _HOUSE_BRAND

    out = np.empty(len(df), dtype=np.int64)
    for (sector, house), group in rows.groupby(["sector", "house"], sort=True):
        choices = pool(sector, house)
        brands = [g.index.to_numpy() for _, g in group.groupby("brand", sort=True)]
        per_brand = int(np.clip(np.ceil(choices.size / len(brands)), 2, _MAX_SUPPLIERS_PER_BRAND))
        per_brand = min(per_brand, choices.size)
        for i, at in enumerate(brands):
            mine = choices[(i * per_brand + np.arange(per_brand)) % choices.size]
            out[at] = mine[(u[at] * per_brand).astype(np.int64)]
    return out
