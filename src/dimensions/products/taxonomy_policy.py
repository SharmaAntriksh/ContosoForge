"""Descriptive policy attributes for ProductCategory and ProductSubcategory.

The source taxonomy files under ``data/contoso_products/`` are never modified.
This module appends planning attributes (targets, thresholds, weights) to copies
of them. Curated values live in :mod:`src.defaults`; two subcategory columns are
derived from the generated product catalog:

* ``TargetAssortmentSize`` — catalog SKU count (distinct ``ProductID`` of current
  product rows) scaled by a strategic-priority factor.
* ``TargetStockCoverageDays`` — merchandise-class base plus a multiple of the
  median ``LeadTimeDays`` of the subcategory's catalog products.

No fact generator reads these columns, so sales/budget/inventory output is
unchanged. Everything here is deterministic (no RNG, no ``hash()``).
"""
from __future__ import annotations

import hashlib
import json
from typing import Tuple

import numpy as np
import pandas as pd

from src.defaults import (
    PRODUCT_CATEGORY_POLICY,
    PRODUCT_SUBCATEGORY_POLICY,
    TAXONOMY_ASSORTMENT_FACTOR_BASE,
    TAXONOMY_ASSORTMENT_FACTOR_PER_SCORE,
    TAXONOMY_COVERAGE_BASE_DAYS,
    TAXONOMY_COVERAGE_LEAD_TIME_MULTIPLIER,
    TAXONOMY_COVERAGE_ROUND_DAYS,
)
from src.exceptions import DimensionError

# Bump when the derivation logic (not the curated values) changes.
TAXONOMY_POLICY_VERSION = 2  # v2: names without stray spaces

CATEGORY_POLICY_COLUMNS: Tuple[str, ...] = (
    "CategoryRole",
    "TargetGrossMarginPct",
    "MaxDiscountPct",
    "InvestmentPoints",
    "ReviewCycleDays",
)
SUBCATEGORY_POLICY_COLUMNS: Tuple[str, ...] = (
    "MerchandiseClass",
    "StrategicPriorityScore",
    "TargetAssortmentSize",
    "ReturnRateThresholdPct",
    "TargetStockCoverageDays",
    "NoSaleClearanceDays",
)


def policy_fingerprint() -> str:
    """Stable digest of every constant that feeds the policy columns."""
    payload = json.dumps(
        {
            "version": TAXONOMY_POLICY_VERSION,
            "category": {str(k): list(v) for k, v in sorted(PRODUCT_CATEGORY_POLICY.items())},
            "subcategory": {str(k): list(v) for k, v in sorted(PRODUCT_SUBCATEGORY_POLICY.items())},
            "coverage_base": dict(sorted(TAXONOMY_COVERAGE_BASE_DAYS.items())),
            "coverage_multiplier": TAXONOMY_COVERAGE_LEAD_TIME_MULTIPLIER,
            "coverage_round": TAXONOMY_COVERAGE_ROUND_DAYS,
            "assortment": [TAXONOMY_ASSORTMENT_FACTOR_BASE, TAXONOMY_ASSORTMENT_FACTOR_PER_SCORE],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_keys(df: pd.DataFrame, key_col: str, expected: set, table: str) -> None:
    keys = set(pd.to_numeric(df[key_col], errors="raise").astype("int64").tolist())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise DimensionError(
            f"{table} keys do not match the taxonomy policy "
            f"(missing from source: {missing}, not in policy: {extra}). "
            "Update src/defaults.py when the source taxonomy changes."
        )
    if df[key_col].duplicated().any():
        raise DimensionError(f"{table} source has duplicate {key_col} values")


def catalog_inputs(products_df: pd.DataFrame, profile_df: pd.DataFrame) -> pd.DataFrame:
    """Per-subcategory catalog facts used by the derived columns.

    Uses current product rows only (``IsCurrent == 1`` when the column exists),
    so SCD2 versions are not double-counted: ``CatalogProducts`` is the distinct
    ``ProductID`` count and ``MedianLeadTimeDays`` the median over those rows.
    """
    prod = products_df
    if "IsCurrent" in prod.columns:
        prod = prod[prod["IsCurrent"].astype(bool)]
    id_col = "ProductID" if "ProductID" in prod.columns else "ProductKey"
    prod = prod[["ProductKey", id_col, "SubcategoryKey"]]
    lead = profile_df[["ProductKey", "LeadTimeDays"]] if "LeadTimeDays" in profile_df.columns else None
    if lead is not None:
        prod = prod.merge(lead, on="ProductKey", how="left")
    grouped = prod.groupby("SubcategoryKey", sort=True)
    out = pd.DataFrame({"CatalogProducts": grouped[id_col].nunique()})
    if lead is not None:
        out["MedianLeadTimeDays"] = grouped["LeadTimeDays"].median()
    else:
        out["MedianLeadTimeDays"] = np.nan
    out.index = out.index.astype("int64")
    return out.rename_axis("SubcategoryKey").reset_index()


def enrich_category(source: pd.DataFrame) -> pd.DataFrame:
    """Append category policy columns to an unmodified copy of the source."""
    _require_keys(source, "CategoryKey", set(PRODUCT_CATEGORY_POLICY), "ProductCategory")
    df = source.copy()
    policy = df["CategoryKey"].astype("int64").map(PRODUCT_CATEGORY_POLICY)
    df["CategoryRole"] = policy.map(lambda v: v[0]).astype(str)
    df["TargetGrossMarginPct"] = policy.map(lambda v: v[1]).astype("float64").round(4)
    df["MaxDiscountPct"] = policy.map(lambda v: v[2]).astype("float64").round(4)
    df["InvestmentPoints"] = policy.map(lambda v: v[3]).astype("int64")
    df["ReviewCycleDays"] = policy.map(lambda v: v[4]).astype("int64")
    return df


def _round_to_step(values: np.ndarray, step: int) -> np.ndarray:
    # Half-up rounding to a step; avoids banker's rounding ambiguity at .5.
    return (np.floor(values / step + 0.5) * step).astype("int64")


def enrich_subcategory(source: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Append subcategory policy columns to an unmodified copy of the source.

    ``inputs`` comes from :func:`catalog_inputs`. Subcategories without catalog
    products get ``TargetAssortmentSize = 0`` and the class-base coverage target.
    """
    _require_keys(source, "SubcategoryKey", set(PRODUCT_SUBCATEGORY_POLICY), "ProductSubcategory")
    df = source.copy()
    keys = df["SubcategoryKey"].astype("int64")
    policy = keys.map(PRODUCT_SUBCATEGORY_POLICY)
    cls = policy.map(lambda v: v[0]).astype(str)
    score = policy.map(lambda v: v[1]).astype("float64").round(1)

    by_key = inputs.set_index("SubcategoryKey")
    catalog = keys.map(by_key["CatalogProducts"]).fillna(0).astype("int64").to_numpy()
    lead = keys.map(by_key["MedianLeadTimeDays"]).astype("float64").to_numpy()

    factor = TAXONOMY_ASSORTMENT_FACTOR_BASE + TAXONOMY_ASSORTMENT_FACTOR_PER_SCORE * score.to_numpy()
    assortment = np.floor(catalog * factor + 0.5).astype("int64")

    base = cls.map(TAXONOMY_COVERAGE_BASE_DAYS).astype("float64").to_numpy()
    lead_term = np.where(np.isnan(lead), 0.0, TAXONOMY_COVERAGE_LEAD_TIME_MULTIPLIER * lead)
    coverage = _round_to_step(base + lead_term, TAXONOMY_COVERAGE_ROUND_DAYS)

    df["MerchandiseClass"] = cls
    df["StrategicPriorityScore"] = score
    df["TargetAssortmentSize"] = assortment
    df["ReturnRateThresholdPct"] = policy.map(lambda v: v[2]).astype("float64").round(4)
    df["TargetStockCoverageDays"] = coverage
    df["NoSaleClearanceDays"] = policy.map(lambda v: v[3]).astype("int64")
    return df
