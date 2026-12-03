"""Contracts for the ProductCategory / ProductSubcategory policy attributes.

The attributes are descriptive: they are appended to unmodified copies of the
static taxonomy sources, never read by fact generators, and published through
the SQL roster and all six PBIP templates.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.defaults import (
    PRODUCT_CATEGORY_INVESTMENT_POINTS_TOTAL,
    PRODUCT_CATEGORY_POLICY,
    PRODUCT_CATEGORY_ROLES,
    PRODUCT_MERCHANDISE_CLASSES,
    PRODUCT_SUBCATEGORY_POLICY,
)
from src.dimensions.products import products as products_mod
from src.dimensions.products import taxonomy_policy as tp
from src.tools.sql.constraint_sql import render_constraints_sql
from src.tools.sql.dialect import REGISTRY
from src.tools.sql.generate_create_table_scripts import create_table_from_schema
from src.tools.sql.schema_model import Enum, iter_all_constraints
from src.utils.static_schemas import STATIC_SCHEMAS

REPO = Path(__file__).resolve().parents[1]
CAT_SRC = REPO / "data/contoso_products/product_category.parquet"
SUB_SRC = REPO / "data/contoso_products/product_subcategory.parquet"
TEMPLATES = REPO / "samples/powerbi/templates"

NEW_CAT = list(tp.CATEGORY_POLICY_COLUMNS)
NEW_SUB = list(tp.SUBCATEGORY_POLICY_COLUMNS)
DECIMAL_COLS = {"TargetGrossMarginPct", "MaxDiscountPct", "StrategicPriorityScore", "ReturnRateThresholdPct"}
SUM_COLS = {"InvestmentPoints", "TargetAssortmentSize"}


def _schema_cols(table: str) -> list[str]:
    return [name for name, _ in STATIC_SCHEMAS[table]]


def _catalog(rows) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (products, profile) frames from (ProductKey, ProductID, SubcategoryKey, IsCurrent, LeadTimeDays)."""
    df = pd.DataFrame(rows, columns=["ProductKey", "ProductID", "SubcategoryKey", "IsCurrent", "LeadTimeDays"])
    return df.drop(columns=["LeadTimeDays"]), df[["ProductKey", "LeadTimeDays"]]


# ---------------------------------------------------------------------------
# Policy tables
# ---------------------------------------------------------------------------

def test_policy_keys_match_source_taxonomy():
    assert set(pd.read_parquet(CAT_SRC).CategoryKey) == set(PRODUCT_CATEGORY_POLICY)
    assert set(pd.read_parquet(SUB_SRC).SubcategoryKey) == set(PRODUCT_SUBCATEGORY_POLICY)


def test_investment_points_total_and_value_mix():
    points = [v[3] for v in PRODUCT_CATEGORY_POLICY.values()]
    assert sum(points) == PRODUCT_CATEGORY_INVESTMENT_POINTS_TOTAL == 1000
    # Ties are intentional (ranking lessons) but values must still vary.
    assert len(set(points)) < len(points) and len(set(points)) >= 8


def test_numeric_columns_are_not_determined_by_one_category_attribute():
    by_role: dict[str, set] = {}
    for role, gm, cap, pts, review in PRODUCT_CATEGORY_POLICY.values():
        by_role.setdefault(role, set()).add((gm, cap, pts, review))
    # Every role holds several distinct numeric profiles.
    assert all(len(v) >= 3 for v in by_role.values())
    by_class: dict[str, set] = {}
    for cls, score, threshold, clearance in PRODUCT_SUBCATEGORY_POLICY.values():
        by_class.setdefault(cls, set()).add((score, threshold))
    assert all(len(v) >= 3 for v in by_class.values())
    scores = [v[1] for v in PRODUCT_SUBCATEGORY_POLICY.values()]
    assert len(set(scores)) < len(scores)  # intentional ties
    assert min(scores) >= 1.0 and max(scores) <= 10.0


def test_sql_enum_checks_match_policy_vocabularies():
    enums = {c.column: set(c.expr.values) for c in iter_all_constraints()
             if getattr(c, "expr", None) is not None and isinstance(c.expr, Enum)}
    assert enums["CategoryRole"] == set(PRODUCT_CATEGORY_ROLES)
    assert enums["MerchandiseClass"] == set(PRODUCT_MERCHANDISE_CLASSES)


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------

def test_category_enrichment_appends_columns_and_preserves_source():
    src = pd.read_parquet(CAT_SRC)
    out = tp.enrich_category(src)
    assert list(out.columns) == list(src.columns) + NEW_CAT == _schema_cols("ProductCategory")
    pd.testing.assert_frame_equal(out[list(src.columns)], src)
    assert out.InvestmentPoints.sum() == 1000
    assert out.TargetGrossMarginPct.dtype == np.float64
    assert out.InvestmentPoints.dtype == np.int64
    row = out.set_index("CategoryKey").loc[12]
    assert (row.CategoryRole, row.InvestmentPoints, row.ReviewCycleDays) == ("Destination", 150, 364)


def test_subcategory_enrichment_derivations():
    src = pd.read_parquet(SUB_SRC)
    # Subcategory 15 (Laptops): 3 products, one with two SCD2 versions.
    # Subcategory 41 (Washers & Dryers): 2 products. Everything else: none.
    prods, prof = _catalog([
        (1, 1, 15, 1, 6), (2, 2, 15, 1, 6), (3, 3, 15, 0, 6), (4, 3, 15, 1, 6),
        (5, 5, 41, 1, 30), (6, 6, 41, 1, 27),
    ])
    inputs = tp.catalog_inputs(prods, prof)
    assert inputs.set_index("SubcategoryKey").CatalogProducts.to_dict() == {15: 3, 41: 2}
    out = tp.enrich_subcategory(src, inputs).set_index("SubcategoryKey")
    assert list(out.reset_index().columns) == list(src.columns) + NEW_SUB == _schema_cols("ProductSubcategory")
    pd.testing.assert_frame_equal(out.reset_index()[list(src.columns)], src)

    # TargetAssortmentSize = round(catalog x (0.75 + 0.04 x score)); 0 without products.
    assert out.loc[15, "TargetAssortmentSize"] == int(np.floor(3 * (0.75 + 0.04 * 8.8) + 0.5))
    assert out.loc[41, "TargetAssortmentSize"] == int(np.floor(2 * (0.75 + 0.04 * 6.0) + 0.5))
    assert out.drop(index=[15, 41]).TargetAssortmentSize.eq(0).all()

    # Coverage = round5(class base + 1 x median lead time); class base alone without products.
    assert out.loc[15, "TargetStockCoverageDays"] == 135   # Electronics 130 + 6 = 136 -> 135
    assert out.loc[41, "TargetStockCoverageDays"] == 175   # Home Durables 145 + 28.5 = 173.5 -> 175
    assert out.loc[60, "TargetStockCoverageDays"] == 105   # Consumables, no products
    assert set(out.MerchandiseClass) == set(PRODUCT_MERCHANDISE_CLASSES)
    assert out.TargetAssortmentSize.dtype == np.int64


def test_unknown_source_key_is_rejected():
    src = pd.read_parquet(CAT_SRC)
    extra = pd.concat([src, src.tail(1).assign(CategoryKey=99)], ignore_index=True)
    with pytest.raises(Exception, match="taxonomy policy"):
        tp.enrich_category(extra)


# ---------------------------------------------------------------------------
# Build + cache invalidation
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_versions(tmp_path, monkeypatch):
    import src.versioning.version_store as versions
    vdir = tmp_path / "versions"
    vdir.mkdir()
    monkeypatch.setattr(versions, "VERSION_DIR", vdir)
    monkeypatch.chdir(REPO)  # static sources are repo-relative
    return tmp_path


def test_build_writes_once_and_invalidates_on_inputs(isolated_versions):
    out_dir = isolated_versions / "dims"
    out_dir.mkdir()
    prods, prof = _catalog([(1, 1, 15, 1, 6), (2, 2, 41, 1, 28)])

    _, _, regen = products_mod.build_taxonomy_dimensions(out_dir, prods, prof)
    assert regen
    cat_path, sub_path = out_dir / "product_category.parquet", out_dir / "product_subcategory.parquet"
    stamps = (cat_path.stat().st_mtime_ns, sub_path.stat().st_mtime_ns)

    _, _, regen = products_mod.build_taxonomy_dimensions(out_dir, prods, prof)
    assert not regen
    assert (cat_path.stat().st_mtime_ns, sub_path.stat().st_mtime_ns) == stamps

    # A catalog change rebuilds only the product-dependent subcategory file.
    prods2, prof2 = _catalog([(1, 1, 15, 1, 6), (2, 2, 41, 1, 28), (3, 3, 41, 1, 28)])
    _, df_sub, regen = products_mod.build_taxonomy_dimensions(out_dir, prods2, prof2)
    assert regen
    assert cat_path.stat().st_mtime_ns == stamps[0]
    assert df_sub.set_index("SubcategoryKey").loc[41, "TargetAssortmentSize"] == 2

    # A lead-time change (same SKU count) also rebuilds the subcategory file.
    prof3 = prof2.assign(LeadTimeDays=[6, 28, 40])
    _, df_sub, regen = products_mod.build_taxonomy_dimensions(out_dir, prods2, prof3)
    assert regen and df_sub.set_index("SubcategoryKey").loc[41, "TargetStockCoverageDays"] == 180

    # A policy change rebuilds both; force rebuilds even when nothing changed.
    before = cat_path.stat().st_mtime_ns
    _, _, regen = products_mod.build_taxonomy_dimensions(out_dir, prods2, prof3, force=True)
    assert regen and cat_path.stat().st_mtime_ns >= before


def test_stale_file_without_policy_columns_is_rebuilt(isolated_versions):
    """A matching version stamp must not keep an older copy that lacks the
    appended columns (e.g. a dims cache built before this enrichment)."""
    out_dir = isolated_versions / "dims"
    out_dir.mkdir()
    prods, prof = _catalog([(1, 1, 15, 1, 6)])
    products_mod.build_taxonomy_dimensions(out_dir, prods, prof)
    pd.read_parquet(CAT_SRC).to_parquet(out_dir / "product_category.parquet", index=False)
    pd.read_parquet(SUB_SRC).to_parquet(out_dir / "product_subcategory.parquet", index=False)

    df_cat, df_sub, regen = products_mod.build_taxonomy_dimensions(out_dir, prods, prof)
    assert regen
    assert list(pd.read_parquet(out_dir / "product_category.parquet").columns)[-len(NEW_CAT):] == NEW_CAT
    assert list(pd.read_parquet(out_dir / "product_subcategory.parquet").columns)[-len(NEW_SUB):] == NEW_SUB


def test_policy_edit_changes_fingerprint(monkeypatch):
    base = tp.policy_fingerprint()
    edited = dict(PRODUCT_SUBCATEGORY_POLICY)
    edited[15] = ("Electronics", 8.7, 0.08, 30)
    monkeypatch.setattr(tp, "PRODUCT_SUBCATEGORY_POLICY", edited)
    assert tp.policy_fingerprint() != base


def test_products_cache_ignores_policy_columns_in_subcategory_file(tmp_path):
    """The products version key must not change when the subcategory file gains
    policy columns derived from the products build (no feedback loop)."""
    from src.dimensions.products.generator import _subcategory_names_fingerprint

    src = pd.read_parquet(SUB_SRC)
    plain, enriched = tmp_path / "plain.parquet", tmp_path / "enriched.parquet"
    src.to_parquet(plain, index=False)
    prods, prof = _catalog([(1, 1, 15, 1, 6)])
    tp.enrich_subcategory(src, tp.catalog_inputs(prods, prof)).to_parquet(enriched, index=False)
    assert _subcategory_names_fingerprint(plain) == _subcategory_names_fingerprint(enriched)
    assert _subcategory_names_fingerprint(plain) == _subcategory_names_fingerprint(SUB_SRC)


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dialect_name", ["sqlserver", "postgres"])
def test_create_table_and_checks_include_policy_columns(dialect_name):
    dialect = REGISTRY[dialect_name]
    for table, cols in (("ProductCategory", NEW_CAT), ("ProductSubcategory", NEW_SUB)):
        ddl = create_table_from_schema(table, STATIC_SCHEMAS[table], dialect=dialect)
        positions = [ddl.index(c) for c in cols]
        assert positions == sorted(positions)
        assert ddl.index(cols[0]) > ddl.index("CategoryKey")
    rendered = render_constraints_sql(dialect, mode="sales", budget_enabled=True, inventory_enabled=True)
    for name in ("CK_ProductCategory_CategoryRole", "CK_ProductCategory_TargetGrossMarginPct",
                 "CK_ProductSubcategory_MerchandiseClass", "CK_ProductSubcategory_NoSaleClearanceDays"):
        assert name in rendered


def test_sqlserver_verification_checks_policy_totals():
    text = (REPO / "scripts/sql/bootstrap/verification/20_products.sql").read_text(encoding="utf-8")
    assert "InvestmentPoints total" in text and "@points = 1000" in text
    assert "TargetAssortmentSize matches catalog" in text


# ---------------------------------------------------------------------------
# Power BI templates
# ---------------------------------------------------------------------------

def _column_blocks(text: str) -> dict[str, str]:
    parts = re.split(r"^\tcolumn ", text, flags=re.M)[1:]
    return {p.split("\n", 1)[0].strip(): p for p in parts}


@pytest.mark.parametrize("table", ["ProductCategory", "ProductSubcategory"])
def test_all_six_templates_publish_policy_columns(table):
    files = sorted(TEMPLATES.rglob(f"definition/tables/{table}.tmdl"))
    assert len(files) == 6
    new_cols = NEW_CAT if table == "ProductCategory" else NEW_SUB
    for path in files:
        text = path.read_text(encoding="utf-8")
        blocks = _column_blocks(text)
        # Existing column order differs between templates (CSV columns bind by
        # header name); the policy columns are appended in schema order.
        assert set(blocks) == set(_schema_cols(table)), path
        assert list(blocks)[-len(new_cols):] == new_cols, path
        for col in new_cols:
            block = blocks[col]
            expected_type = "decimal" if col in DECIMAL_COLS else ("string" if col in ("CategoryRole", "MerchandiseClass") else "int64")
            assert f"dataType: {expected_type}" in block, (path, col)
            expected_sum = "sum" if col in SUM_COLS else "none"
            assert f"summarizeBy: {expected_sum}" in block, (path, col)
            assert "displayFolder:" in block
        partition = text.split("\tpartition ", 1)[1]
        for col in new_cols:
            if col in DECIMAL_COLS:
                assert re.search(rf'"{col}",\s*Currency\.Type', partition), (path, col)
            elif "FxReadCSVFile" in partition:
                assert f'"{col}"' in partition, (path, col)


def test_templates_add_no_measures_on_policy_columns():
    for path in TEMPLATES.rglob("definition/tables/*.tmdl"):
        text = path.read_text(encoding="utf-8")
        for measure in re.findall(r"^\tmeasure .*?(?=^\t(?:measure|column|partition|annotation) |\Z)", text, re.M | re.S):
            assert not any(col in measure for col in NEW_CAT + NEW_SUB), path
