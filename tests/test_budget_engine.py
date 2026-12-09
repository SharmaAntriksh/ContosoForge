"""Budget: every product version counts under its own category, and the first
budget year misses its sales by about as much as a real budget does."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.defaults import BUDGET_FIRST_YEAR_MISS_RANGE
from src.facts.budget.engine import (
    BudgetConfig,
    _compute_yearly_budget,
    compute_budget,
)
from src.facts.budget.lookups import build_budget_lookups


def _write_dims(path):
    pd.DataFrame({"StoreKey": [1, 2], "GeographyKey": [10, 20]}).to_parquet(path / "stores.parquet")
    pd.DataFrame({
        "GeographyKey": [10, 20], "Country": ["Germany", "Japan"], "ISOCode": ["EUR", "JPY"],
    }).to_parquet(path / "geography.parquet")
    # Product 7 is a version of product 1 in another subcategory; product 3
    # is the only product of its category (an old version with SCD2 on).
    pd.DataFrame({
        "ProductKey": [1, 2, 3, 7], "SubcategoryKey": [100, 200, 300, 200],
    }).to_parquet(path / "products.parquet")
    pd.DataFrame({
        "SubcategoryKey": [100, 200, 300], "CategoryKey": [1, 2, 3],
    }).to_parquet(path / "product_subcategory.parquet")
    pd.DataFrame({
        "CategoryKey": [1, 2, 3], "Category": ["Audio", "Computers", "Cameras"],
    }).to_parquet(path / "product_category.parquet")


def test_every_product_version_has_its_own_category(tmp_path):
    _write_dims(tmp_path)
    lookups = build_budget_lookups(tmp_path)
    labels = lookups["budget_category_labels"]
    to_cat = lookups["budget_product_to_cat"]
    assert labels[to_cat[7]] == "Computers"
    assert labels[to_cat[3]] == "Cameras"
    assert labels[to_cat[1]] == "Audio"


def _annual(years=(2021, 2022, 2023, 2024)):
    rows = []
    for country, base in (("Germany", 1_000_000.0), ("Japan", 700_000.0)):
        for category, scale in (("Audio", 1.0), ("Computers", 2.5), ("Cameras", 0.6)):
            for i, year in enumerate(years):
                growth = 1.0 + 0.12 * ((i * 7 + len(category) + len(country)) % 5 - 2) / 2
                amount = base * scale * growth
                rows.append((country, category, year, amount, amount / 50.0))
    return pd.DataFrame(rows, columns=["Country", "Category", "Year", "SalesAmount", "SalesQuantity"])


def test_first_budget_year_misses_its_sales():
    annual = _annual()
    budget = _compute_yearly_budget(annual, BudgetConfig(enabled=True))
    first = budget[(budget.BudgetYear == 2021) & (budget.Scenario == "Medium")]
    actual = annual[annual.Year == 2021].set_index(["Country", "Category"]).SalesAmount
    ratio = actual / first.set_index(["Country", "Category"]).BudgetAmount
    miss = (ratio - 1.0).abs()
    # Not a copy of its own sales: a real first budget misses by a few percent.
    assert miss.median() > 0.02
    low, high = BUDGET_FIRST_YEAR_MISS_RANGE
    assert ratio.between(low * 0.9, high * 1.1).all()


def test_one_year_of_data_still_misses_a_little():
    annual = _annual(years=(2021,))
    budget = _compute_yearly_budget(annual, BudgetConfig(enabled=True))
    first = budget[(budget.BudgetYear == 2021) & (budget.Scenario == "Medium")]
    actual = annual.set_index(["Country", "Category"]).SalesAmount
    ratio = actual / first.set_index(["Country", "Category"]).BudgetAmount
    assert np.isfinite(ratio).all()
    assert (ratio - 1.0).abs().max() > 0.0
    assert (ratio - 1.0).abs().max() <= 0.25


def _monthly(first_month=1, last_month=12, years=(2021, 2022)):
    """Monthly actuals: the first year from first_month, the last to last_month."""
    rows = []
    for country, base in (("Germany", 100_000.0), ("Japan", 70_000.0)):
        for category, scale in (("Audio", 1.0), ("Computers", 2.5)):
            for year in years:
                lo = first_month if year == years[0] else 1
                hi = last_month if year == years[-1] else 12
                for month in range(lo, hi + 1):
                    amount = base * scale * (1.1 if year > years[0] else 1.0)
                    rows.append((country, category, year, month, amount, amount / 50.0))
    return pd.DataFrame(
        rows, columns=["Country", "Category", "Year", "Month", "SalesAmount", "SalesQuantity"],
    )


def _first_year_ratio(monthly):
    yearly, _ = compute_budget(monthly, BudgetConfig(enabled=True))
    year = int(monthly.Year.min())
    first = yearly[(yearly.BudgetYear == year) & (yearly.Scenario == "Medium")]
    actual = monthly[monthly.Year == year].groupby(["Country", "Category"]).SalesAmount.sum()
    return actual / first.set_index(["Country", "Category"]).BudgetAmount


def test_partial_years_do_not_inflate_the_first_year_miss():
    # A second year of three months, or a first year from July: the sales of
    # part of a year are not compared with the budget for all of it.
    for monthly in (_monthly(last_month=3), _monthly(first_month=7)):
        ratio = _first_year_ratio(monthly)
        assert ((ratio - 1.0).abs() <= 0.11).all(), ratio


def test_whole_years_still_use_the_next_budget_miss():
    ratio = _first_year_ratio(_monthly())
    assert ((ratio - 1.0).abs() > 0.02).any(), ratio
