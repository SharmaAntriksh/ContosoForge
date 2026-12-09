"""Which products share generated attributes, and the hash those draws use."""
from __future__ import annotations

import numpy as np
import pandas as pd

_U64 = np.uint64
_MASK64 = _U64(0xFFFFFFFFFFFFFFFF)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Vectorized splitmix64 hash; returns uint64 array."""
    z = (x + _U64(0x9E3779B97F4A7C15)) & _MASK64
    z = (z ^ (z >> _U64(30))) * _U64(0xBF58476D1CE4E5B9) & _MASK64
    z = (z ^ (z >> _U64(27))) * _U64(0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> _U64(31))) & _MASK64


def _u01(u: np.ndarray) -> np.ndarray:
    """Map uint64 -> float64 in [0,1)."""
    return ((u >> _U64(11)).astype(np.float64)) * (1.0 / (1 << 53))


def key_uniform(keys: np.ndarray, seed: int, salt: int) -> np.ndarray:
    """Uniform [0, 1) per key; does not depend on row order or other rows."""
    s = _U64(int(seed) ^ int(salt))
    return _u01(_splitmix64(np.asarray(keys).astype(np.uint64) ^ s))


def add_family_key(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``FamilyKey``: the lowest catalog ProductKey among a product's colors.

    Colors of one product have the same subcategory, brand and name apart from
    the color at the end of the name. Set this before the catalog is trimmed, so
    a product keeps its family in every catalog size. Internal, not published.
    """
    if not {"ProductName", "Brand", "Color"} <= set(df.columns):
        return df.assign(FamilyKey=df["ProductKey"])
    stems = [
        name[: -len(color) - 1] if color and name.lower().endswith(" " + color.lower()) else name
        for name, color in zip(df["ProductName"].fillna("").astype(str), df["Color"].fillna("").astype(str))
    ]
    brand = df["Brand"].fillna("").astype(str)
    return df.assign(FamilyKey=df["ProductKey"].groupby(
        [df["SubcategoryKey"], brand, pd.Series(stems, index=df.index)]
    ).transform("min"))


def family_keys(df: pd.DataFrame) -> np.ndarray:
    """Key shared by all colors and variants of a product (int64, one per row)."""
    col = next(c for c in ("FamilyKey", "BaseProductID", "ProductKey") if c in df.columns)
    return pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64").to_numpy()
