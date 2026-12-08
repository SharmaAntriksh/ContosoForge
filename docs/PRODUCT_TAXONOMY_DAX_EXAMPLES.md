# Product taxonomy policy attributes — DAX examples

Teaching examples for the policy columns appended to `ProductCategory` and
`ProductSubcategory`. These measures are **not** part of the PBIP templates;
add them to a copy of a generated model when teaching. Column definitions and
calibration notes live in
[Analytical semantics](ANALYTICAL_SEMANTICS.md#product-taxonomy-policy-attributes).

> **Validation status.** The generator's test suite checks that the templates
> publish these columns with the intended types and aggregation. It does not
> execute DAX. Run each example in Power BI Desktop or DAX Studio against your
> dataset before using it in class, and compare results with the SQL or Python
> definitions in the semantics document.

## Conventions

- Table names follow the **Sales** PBIP (`Sales`, `Products`,
  `ProductSubcategory`, `ProductCategory`, `Returns`, `Inventory`, `Dates`,
  `Store`). In the Orders templates, sold lines live in `OrderDetail` and order
  dates in `OrderHeader`; adapt the examples accordingly.
- `[Sales Amount]` (`SUMX(Sales, Sales[Quantity] * Sales[NetPrice])`) and
  `[Cost Amount]` are the templates' existing measures. Helper measures:

  ```DAX
  Units Sold = SUM ( Sales[Quantity] )
  Gross Margin % = DIVIDE ( [Sales Amount] - [Cost Amount], [Sales Amount] )
  ```

- Monetary measures are in each store's local currency and are not converted.
  A ratio (margin %, discount rate, shares) is correct within one currency.
  With several currencies in context it becomes an average of the
  per-currency ratios weighted by **nominal** amounts, which differs from the
  same ratio on converted amounts unless every currency has the same ratio.
  Filter or group by `Currency`, or use the converted measures below, before
  comparing ratios with targets. See
  [Totals and ratios across currencies](ANALYTICAL_SEMANTICS.md#totals-and-ratios-across-currencies).

  ```DAX
  -- ExchangeRateMonthly holds USD -> X rates and relates to Currency on
  -- FromCurrencyKey (always USD), so the rate is looked up by ToCurrency with
  -- the Currency and Dates filters removed.
  Sales Amount (USD) =
  SUMX (
      SUMMARIZE ( Sales, Currency[CurrencyCode], Dates[MonthStartDate] ),
      VAR Code = Currency[CurrencyCode]
      VAR MonthStart = Dates[MonthStartDate]
      VAR Rate =
          IF (
              Code = "USD",
              1,
              CALCULATE (
                  MAX ( ExchangeRateMonthly[AvgRate] ),
                  REMOVEFILTERS ( ExchangeRateMonthly ),
                  REMOVEFILTERS ( Currency ),
                  REMOVEFILTERS ( Dates ),
                  ExchangeRateMonthly[FromCurrency] = "USD",
                  ExchangeRateMonthly[ToCurrency] = Code,
                  ExchangeRateMonthly[Date] = MonthStart
              )
          )
      RETURN DIVIDE ( [Sales Amount], Rate )
  )

  -- Cost Amount (USD): the same expression with [Cost Amount].
  Gross Margin % (USD) =
  DIVIDE ( [Sales Amount (USD)] - [Cost Amount (USD)], [Sales Amount (USD)] )
  ```

  The rate policy is the order month's average rate. State the policy
  wherever a converted figure is shown; another policy (month-end rate, a
  fixed budget rate) gives different totals.
- Relationships filter one way: a filter on `ProductSubcategory` reaches
  `Products` and the facts, but **not** `ProductCategory`. Several examples
  below exist precisely because of this.

## Aggregation behaviour

| Column | Behaviour | Template `summarizeBy` |
|---|---|---|
| `InvestmentPoints`, `TargetAssortmentSize` | Additive across their own table's rows | sum |
| `TargetGrossMarginPct`, `MaxDiscountPct`, `ReturnRateThresholdPct` | Rates: weight, never sum | none |
| `StrategicPriorityScore` | Ordinal score: rank or band, never sum | none |
| `ReviewCycleDays`, `TargetStockCoverageDays`, `NoSaleClearanceDays` | Per-row thresholds/durations | none |
| `CategoryRole`, `MerchandiseClass` | Grouping attributes | none |

---

## 1. Weighted targets (context transition)

```DAX
Target GM % =
DIVIDE (
    SUMX ( ProductCategory, [Sales Amount] * ProductCategory[TargetGrossMarginPct] ),
    [Sales Amount]
)

GM vs Target (pts) = [Gross Margin %] - [Target GM %]
```

`[Sales Amount]` inside the iterator triggers context transition, so each
category's target is weighted by its own sales. Under a subcategory filter the
iterator still visits all 16 categories (the filter does not reach
`ProductCategory`), but only the parent category has sales, so the result is
correct. Summing the column directly would show 4.16 (416%) on a total row.

**Currency caveat.** `[Gross Margin %]` and `[Target GM %]` both mix currencies
at nominal weights when several currencies are in context (see Conventions).
Compare a category with its target within one currency, or swap in
`[Sales Amount (USD)]` and `[Gross Margin % (USD)]` for a converted view. At
seed 42 the overall margin is 24.66% nominal and 24.67% converted, because the
per-currency margins happen to be close (24.4%–25.6%); do not rely on that for
other seeds or filters.

## 2. Discount policy — naive and optimized versions

```DAX
Lines Over Cap (naive) =
COUNTROWS (
    FILTER (
        Sales,
        DIVIDE ( Sales[DiscountAmount], Sales[UnitPrice] )
            > RELATED ( ProductCategory[MaxDiscountPct] )
    )
)

Lines Over Cap =
SUMX (
    VALUES ( ProductCategory[MaxDiscountPct] ),
    VAR Cap = ProductCategory[MaxDiscountPct]
    RETURN
        CALCULATE (
            COUNTROWS ( Sales ),
            KEEPFILTERS (
                FILTER (
                    ALL ( Sales[DiscountAmount], Sales[UnitPrice] ),
                    DIVIDE ( Sales[DiscountAmount], Sales[UnitPrice] ) > Cap
                )
            )
        )
)
```

The naive version follows three relationships (`Sales → Products →
ProductSubcategory → ProductCategory`) for every sales line. The second iterates
the five distinct cap values, and each inner filter scans distinct
`(DiscountAmount, UnitPrice)` pairs instead of rows. Measure the difference with
DAX Studio server timings on your own dataset; do not assume it.

Why the two return the same result under any existing filter:

- **Same predicate.** Both use `DIVIDE ( DiscountAmount, UnitPrice ) > cap`, so
  zero or negative prices, BLANK, and floating-point boundaries behave
  identically. (Rewriting the predicate as `DiscountAmount > Cap * UnitPrice`
  would not be equivalent when `UnitPrice` is zero or negative.)
- **`KEEPFILTERS`.** Without it, the filter over
  `ALL ( Sales[DiscountAmount], Sales[UnitPrice] )` would replace any existing
  filter on those two columns (for example a slicer on discount amount). With
  it, the pairs are intersected with the existing filter.
- **Grouping by cap.** Context transition filters `ProductCategory` to the
  categories with that cap; the existing filters on products, categories,
  stores, dates and so on remain and intersect. Categories sharing a cap are
  counted together, and every sales line belongs to exactly one cap value, so
  the groups partition the lines.
- **Unmatched rows.** If referential integrity were broken, both versions would
  compare against a BLANK cap (the blank row); the generator guarantees
  integrity, so this does not occur in generated data.

Check equivalence on your dataset with a query:

```DAX
EVALUATE
SUMMARIZECOLUMNS (
    ProductCategory[Category],
    "Naive", [Lines Over Cap (naive)],
    "Optimized", [Lines Over Cap],
    "Equal", [Lines Over Cap (naive)] = [Lines Over Cap]
)
```

## 3. Investment points — shares, a one-way snowflake, and allocation

```DAX
Investment Points = SUM ( ProductCategory[InvestmentPoints] )

Investment Share (selected) =
DIVIDE (
    [Investment Points],
    CALCULATE ( [Investment Points], ALLSELECTED ( ProductCategory ) )
)
```

On a subcategory row, `[Investment Points]` shows 1,000: the subcategory filter
does not reach `ProductCategory`. Two fixes teach two different ideas.

**Parent points via a virtual relationship:**

```DAX
Parent Category Points =
CALCULATE (
    [Investment Points],
    TREATAS ( VALUES ( ProductSubcategory[CategoryKey] ), ProductCategory[CategoryKey] )
)
```

This repeats the parent's full allocation on every child row, so it must not be
summed across subcategories.

**Allocation from categories to subcategories by sales share:**

```DAX
Allocated Investment Points =
SUMX (
    ProductSubcategory,
    VAR CategoryPoints = RELATED ( ProductCategory[InvestmentPoints] )
    VAR ParentKey = ProductSubcategory[CategoryKey]
    VAR SubcategorySales = CALCULATE ( [Sales Amount] )
    VAR CategorySales =
        CALCULATE (
            [Sales Amount],
            REMOVEFILTERS ( ProductSubcategory ),
            ProductSubcategory[CategoryKey] = ParentKey
        )
    RETURN
        CategoryPoints * DIVIDE ( SubcategorySales, CategorySales )
)

Unallocated Investment Points =
[Investment Points] - [Allocated Investment Points]
```

- `RELATED` works because the iterator has a row context on the many side.
- `CALCULATE ( [Sales Amount] )` transitions the subcategory row into a filter;
  `REMOVEFILTERS ( ProductSubcategory )` then widens to the whole parent
  category while keeping every other filter (dates, stores, brands).
- **Reconciliation:** with all subcategories of a category visible, allocated
  points add up to the category's points, so `[Allocated Investment Points]`
  equals `[Investment Points]` at category and grand-total level. Points of a
  category with no sales in the current filter context stay unallocated, which
  `[Unallocated Investment Points]` exposes. Read the unallocated measure at
  category or total level; on a subcategory row `[Investment Points]` is the
  unfiltered 1,000.
- The allocation key is sales *in the current filter context*: filtering a
  year or a store re-allocates by that year's or store's mix. That is a
  modelling choice worth discussing.

A filter-independent alternative allocates by planned assortment instead of
sales (no currency mixing, no dependency on the date filter):

```DAX
Allocated Points by Assortment =
SUMX (
    ProductSubcategory,
    VAR ParentKey = ProductSubcategory[CategoryKey]
    VAR ParentTarget =
        CALCULATE (
            SUM ( ProductSubcategory[TargetAssortmentSize] ),
            REMOVEFILTERS ( ProductSubcategory ),
            ProductSubcategory[CategoryKey] = ParentKey
        )
    RETURN
        RELATED ( ProductCategory[InvestmentPoints] )
            * DIVIDE ( ProductSubcategory[TargetAssortmentSize], ParentTarget )
)
```

## 4. Ranking, ties and dynamic segmentation

```DAX
Priority Rank =
IF (
    ISINSCOPE ( ProductSubcategory[Subcategory] ),
    RANKX (
        ALLSELECTED ( ProductSubcategory[Subcategory] ),
        CALCULATE ( MAX ( ProductSubcategory[StrategicPriorityScore] ) ),
        , DESC, DENSE
    )
)

Revenue Rank =
IF (
    ISINSCOPE ( ProductSubcategory[Subcategory] ),
    RANKX ( ALLSELECTED ( ProductSubcategory[Subcategory] ), [Sales Amount], , DESC, DENSE )
)
```

Scores are deliberately tied (40 distinct values across 85 subcategories):
compare `DENSE` with `SKIP`, and note that `TOPN ( 10, … )` returns more than
ten rows when the tenth value is tied.

Dynamic segmentation uses a disconnected band table (create it as a calculated
table or enter data):

```DAX
Priority Bands =
DATATABLE (
    "Band", STRING, "MinScore", DOUBLE, "MaxScore", DOUBLE,
    { { "Low", 1.0, 4.0 }, { "Medium", 4.0, 7.0 }, { "High", 7.0, 10.1 } }
)

Sales by Priority Band =
CALCULATE (
    [Sales Amount],
    KEEPFILTERS (
        FILTER (
            VALUES ( ProductSubcategory[StrategicPriorityScore] ),
            ProductSubcategory[StrategicPriorityScore] >= MIN ( 'Priority Bands'[MinScore] )
                && ProductSubcategory[StrategicPriorityScore] < MAX ( 'Priority Bands'[MaxScore] )
        )
    )
)
```

Multi-column OR predicates need a filter over a column combination, because two
separate boolean filters would be combined with AND:

```DAX
Focus Sales =
CALCULATE (
    [Sales Amount],
    KEEPFILTERS (
        FILTER (
            ALL ( ProductSubcategory[StrategicPriorityScore], ProductSubcategory[MerchandiseClass] ),
            ProductSubcategory[StrategicPriorityScore] >= 7
                || ProductSubcategory[MerchandiseClass] = "Accessories"
        )
    )
)
```

## 5. Per-category time windows

```DAX
Sales in Review Cycle =
VAR AsOf = MAX ( Dates[Date] )
RETURN
    SUMX (
        ProductCategory,
        CALCULATE (
            [Sales Amount],
            DATESINPERIOD ( Dates[Date], AsOf, -ProductCategory[ReviewCycleDays], DAY )
        )
    )
```

Each category is evaluated over its own trailing window (91, 182 or 364 days)
ending on the last visible date.

## 6. Assortment — three product populations

Keep these populations distinct:

| Population | Meaning | Measurable in the model? |
|---|---|---|
| **Catalog products** | Distinct `ProductID` in the product dimension (current rows) | Yes |
| **Active (sales-eligible) products** | The subset the generator may sell (`products.active_ratio`, 96% by default), chosen at sales time | **No** — not published as a column; do not approximate it with the catalog |
| **Products with recorded sales** | Distinct `ProductID` with at least one sales line in a window | Yes |

`TargetAssortmentSize` is defined against the third population over a trailing
12 months; it is derived from the catalog count (see the semantics document).
At seed 42 with the full catalog: 7,930 catalog products, 7,612 that ever sold
(96.0%, close to `active_ratio` 0.96 but not the same set), and the same 7,612
in the last 12 months. Products do not stop selling during the horizon, so the
trailing window does not yet show any product lifecycle.

```DAX
-- IsCurrent is boolean in the Parquet templates and 0/1 in the CSV templates;
-- INT() makes the comparison work in both.
Catalog Products =
CALCULATE (
    DISTINCTCOUNT ( Products[ProductID] ),
    FILTER ( ALL ( Products[IsCurrent] ), INT ( Products[IsCurrent] ) = 1 )
)

Products With Sales =
CALCULATE ( DISTINCTCOUNT ( Products[ProductID] ), Sales )

Products With Sales (12m) =
VAR AsOf = MAX ( Dates[Date] )
RETURN
    CALCULATE (
        [Products With Sales],
        DATESINPERIOD ( Dates[Date], AsOf, -12, MONTH )
    )

Assortment Gap =
IF (
    NOT ISFILTERED ( Store ),
    [Products With Sales (12m)] - SUM ( ProductSubcategory[TargetAssortmentSize] )
)
```

- `CALCULATE ( …, Sales )` filters products through the expanded `Sales` table
  (products that have sales rows in the current context).
- `DISTINCTCOUNT ( Sales[ProductKey] )` would count SCD2 *versions* when product
  history is enabled; `ProductID` counts products.
- The target is chain-wide. Stores carry 25–100% of subcategories by store type,
  so the gap is blanked when a store filter is present (grain mismatch).

## 7. Clearance aging — SCD2-safe

Last sale is determined per `ProductID` across **all** versions, and the
threshold is read from any version (a product's subcategory never changes
between versions; the SQL verification procedure checks this).

```DAX
Products Past Clearance =
VAR AsOf = MAX ( Dates[Date] )
RETURN
    SUMX (
        VALUES ( Products[ProductID] ),
        VAR LastSale =
            CALCULATE (
                MAX ( Sales[OrderDate] ),
                ALLEXCEPT ( Products, Products[ProductID] ),
                REMOVEFILTERS ( Dates ),
                Dates[Date] <= AsOf
            )
        VAR Threshold =
            MAXX (
                CALCULATETABLE ( Products, ALLEXCEPT ( Products, Products[ProductID] ) ),
                RELATED ( ProductSubcategory[NoSaleClearanceDays] )
            )
        RETURN
            IF ( NOT ISBLANK ( LastSale ) && DATEDIFF ( LastSale, AsOf, DAY ) > Threshold, 1 )
    )

Products Never Sold (as of) =
VAR AsOf = MAX ( Dates[Date] )
RETURN
    SUMX (
        VALUES ( Products[ProductID] ),
        VAR LastSale =
            CALCULATE (
                MAX ( Sales[OrderDate] ),
                ALLEXCEPT ( Products, Products[ProductID] ),
                REMOVEFILTERS ( Dates ),
                Dates[Date] <= AsOf
            )
        RETURN IF ( ISBLANK ( LastSale ), 1 )
    )
```

- Iterating `VALUES ( Products[ProductID] )` (not `Products` rows) counts each
  product once, however many versions it has.
- `ALLEXCEPT ( Products, Products[ProductID] )` keeps the product from the
  context transition but removes filters on version-specific attributes (for
  example `IsCurrent = 1` or a price band), so a sale recorded against an older
  version still counts as the product's last sale.
- `REMOVEFILTERS ( Dates )` plus `Dates[Date] <= AsOf` turns the visual's date
  into an as-of date; without removing the `Dates` filter, a Year column in the
  visual would cap the search window.
- Never-sold products are reported separately rather than being treated as
  infinitely old.
- Store and channel filters still apply, so "last sale" means last sale in the
  selected stores.

**Is there anything to clear?** A product past its threshold has three
possible inventory states at the as-of snapshot: stock on hand, an Inventory
record with zero on hand, or no Inventory record at all (C-class or short
history, never stocked). At seed 42 on 2025-12-31 only 31% of flagged products
have stock; the other 69% have no Inventory record. A clearance *candidate*
needs stock:

```DAX
Clearance Candidates (with stock) =
VAR AsOf = MAX ( Dates[Date] )
RETURN
    SUMX (
        VALUES ( Products[ProductID] ),
        VAR LastSale =
            CALCULATE (
                MAX ( Sales[OrderDate] ),
                ALLEXCEPT ( Products, Products[ProductID] ),
                REMOVEFILTERS ( Dates ),
                Dates[Date] <= AsOf
            )
        VAR Threshold =
            MAXX (
                CALCULATETABLE ( Products, ALLEXCEPT ( Products, Products[ProductID] ) ),
                RELATED ( ProductSubcategory[NoSaleClearanceDays] )
            )
        VAR OnHand =
            CALCULATE ( [On Hand (as of)], ALLEXCEPT ( Products, Products[ProductID] ) )
        RETURN
            IF (
                NOT ISBLANK ( LastSale )
                    && DATEDIFF ( LastSale, AsOf, DAY ) > Threshold
                    && OnHand > 0,
                1
            )
    )
```

`[On Hand (as of)]` is defined in the next section. Subtracting this measure
from `[Products Past Clearance]` gives the flagged products with nothing to
clear. Stock never limits sales in this dataset, so a missing sale always means
missing demand, never an out-of-stock product.

## 8. Stock coverage — compatible populations

Coverage compares stock on hand with the rate it sells. Both sides must describe
the **same products, locations and period**:

- **Products:** Inventory covers stocked products only (classes A and B by
  default, after a minimum demand history). Sales also contains C-class and
  never-stocked products.
- **Locations:** Inventory is at warehouse grain; Sales is at store grain
  (including online stores).
- **Period:** `SnapshotDate` is the first day of the period and labels it; it
  is not an as-of date. `QuantityOnHand` is the balance at the **end** of that
  month, and `QuantitySold` is that month's demand for the same product and
  warehouse.

**Semi-additivity.** Flows (`QuantitySold`, `QuantityReceived`,
`ShrinkageQuantity`) sum over time; balances (`QuantityOnHand`, and
`QuantityOnOrder` at monthly grain) take the last period in the filter. For an
arbitrary as-of date, use the last snapshot whose period has **ended** by then:

```DAX
On Hand (as of) =
VAR AsOf = MAX ( Dates[Date] )
-- A monthly snapshot's balance is at its month end, so it is known on AsOf
-- only if that month ended on or before AsOf.
VAR Snapshot =
    CALCULATE (
        MAX ( Inventory[SnapshotDate] ),
        REMOVEFILTERS ( Dates ),
        Inventory[SnapshotDate] <= EOMONTH ( AsOf + 1, -1 )
    )
RETURN
    CALCULATE (
        SUM ( Inventory[QuantityOnHand] ),
        REMOVEFILTERS ( Dates ),
        Inventory[SnapshotDate] = Snapshot
    )
```

On 2025-12-31 this reads the December snapshot (dated 2025-12-01); on
2025-12-15 it reads November's. Reading `SnapshotDate` as the as-of date would
shift every balance one month early. At quarterly grain the period is the
quarter: balances (`QuantityOnHand`, `QuantityOnOrder`) are the quarter's last
month and flows (`QuantitySold`, `QuantityReceived`) are summed over it.

So take the demand from `Inventory[QuantitySold]`, not from `Sales`. The
measure below is the **subcategory coverage** of the three coverage metrics
defined in [Analytical semantics](ANALYTICAL_SEMANTICS.md#coverage):

| Metric | Use | Seed 42, full catalog |
|---|---|---|
| Aggregate coverage | Run-level realism | 130 days |
| Subcategory coverage (below) | Compare with `TargetStockCoverageDays` | median 102 days at the last snapshot |
| Product-warehouse coverage | Diagnose slow movers | median 149 days |

```DAX
Stock Coverage Days =
VAR LastSnapshot =
    CALCULATE ( MAX ( Inventory[SnapshotDate] ) )
VAR OnHand =
    CALCULATE ( SUM ( Inventory[QuantityOnHand] ), Dates[Date] = LastSnapshot )
VAR DemandWindow =
    DATESINPERIOD ( Dates[Date], LastSnapshot, -3, MONTH )
VAR UnitsSold =
    CALCULATE ( SUM ( Inventory[QuantitySold] ), DemandWindow )
VAR DaysInWindow =
    SUMX (
        CALCULATETABLE ( VALUES ( Inventory[SnapshotDate] ), DemandWindow ),
        DAY ( EOMONTH ( Inventory[SnapshotDate], 0 ) )
    )
RETURN
    DIVIDE ( OnHand, DIVIDE ( UnitsSold, DaysInWindow ) )

Subcategories Over Coverage Target =
COUNTROWS (
    FILTER (
        ProductSubcategory,
        VAR Coverage = [Stock Coverage Days]
        RETURN NOT ISBLANK ( Coverage )
            && Coverage > ProductSubcategory[TargetStockCoverageDays]
    )
)
```

- `Dates[Date] = LastSnapshot` replaces the date filter with the last snapshot
  in context (point-in-time, semi-additive); the demand window uses the three
  snapshot months ending there. This is right for month, quarter and year
  rows; for a mid-month as-of date use the logic of `[On Hand (as of)]`.
- Coverage is BLANK, and the target does not apply, where a subcategory has no
  stock. Computer Setup & Service and Download Games never have any, because
  services and digital products are not stocked. Other subcategories can have
  none in some months, when none of their products is stocked yet or all of them
  are in ABC class C (`inventory.abc_filter` stocks A and B only).
- Product, warehouse and date filters apply to both sides of the ratio because
  both come from `Inventory`.

### Coverage is not the reciprocal of turnover

Two turnover measures answer different questions:

- **Unit turnover** = units sold over a period ÷ average units on hand.
  `Warehouse[TargetInventoryTurnover]` is a unit target: the generator sizes
  stock at 12 ÷ turnover months of unit demand (7.4 turns ≈ 49 days).
- **Financial turnover** = cost of goods sold over a period ÷ average inventory
  value at cost. Inventory carries no cost, so join the product's unit cost.

```DAX
Average Units On Hand =
AVERAGEX ( VALUES ( Inventory[SnapshotDate] ), CALCULATE ( SUM ( Inventory[QuantityOnHand] ) ) )

Unit Turnover (annualised) =
VAR Months = DISTINCTCOUNT ( Inventory[SnapshotDate] )
RETURN DIVIDE ( SUM ( Inventory[QuantitySold] ), [Average Units On Hand] ) * DIVIDE ( 12, Months )
```

Compare `[Unit Turnover (annualised)]` with `Warehouse[TargetInventoryTurnover]`
per warehouse; at seed 42 the median warehouse turns 1.6 times a year against a
target of 7.3. Financial turnover at cost:

```DAX
Inventory Value = SUMX ( Inventory, Inventory[QuantityOnHand] * RELATED ( Products[UnitCost] ) )

Average Inventory Value =
AVERAGEX ( VALUES ( Inventory[SnapshotDate] ), [Inventory Value] )

Inventory COGS = SUMX ( Inventory, Inventory[QuantitySold] * RELATED ( Products[UnitCost] ) )

Inventory Turns (annualised) =
VAR Months = DISTINCTCOUNT ( Inventory[SnapshotDate] )
RETURN DIVIDE ( [Inventory COGS], [Average Inventory Value] ) * DIVIDE ( 12, Months )
```

At seed 42 the median warehouse's financial turnover is 1.50 against a unit
turnover of 1.61: in a typical warehouse the stock on hand costs a little more
per unit than the units sold.
`Products[UnitCost]` is the dimension's cost; use the month's posted
`Sales[UnitCost]` if cost history matters.

Coverage days is a **point-in-time, unit-based** ratio (one snapshot's stock
over a trailing demand rate). Financial turnover is a **period-average,
cost-based** ratio. `365 / coverage` only approximates unit turnover when stock
and demand are stable over the period, and financial turnover only when, in
addition, the units sold have the same cost profile as the stock. In this
dataset, coverage targets were calibrated directly and should not be converted
into turnover targets.

## 9. Return rate against threshold — date roles

`Returns` is filtered by `ReturnDate` (active relationship). The threshold is
defined on a **sale-date cohort**: units returned from lines sold in the period
divided by units sold in the period. A multi-column virtual relationship on the
order line keys gives the cohort view:

```DAX
Returned Units (sale cohort) =
VAR SoldLines =
    SUMMARIZE ( Sales, Sales[OrderNumber], Sales[OrderLineNumber] )
RETURN
    CALCULATE (
        SUM ( Returns[ReturnQuantity] ),
        REMOVEFILTERS ( Dates ),
        TREATAS ( SoldLines, Returns[OrderNumber], Returns[OrderLineNumber] )
    )

Return Rate (sale cohort) = DIVIDE ( [Returned Units (sale cohort)], [Units Sold] )

Return Rate (return date) = DIVIDE ( SUM ( Returns[ReturnQuantity] ), [Units Sold] )
```

- The cohort measure removes the return-date filter and keeps only returns of
  lines sold in the current context; product, store and customer filters apply
  to both facts consistently because returns carry the original sale's keys.
- The return-date version mixes returns of earlier sales with this period's
  sales; it differs most at the start and end of the date range.
- `SUMMARIZE` over sales lines is expensive on large selections; this is a good
  candidate for comparing server timings against a physical alternative.

```DAX
Subcategories Over Return Threshold =
COUNTROWS (
    FILTER (
        ProductSubcategory,
        [Return Rate (sale cohort)] > ProductSubcategory[ReturnRateThresholdPct]
    )
)
```

## 10. Exercises built from rejected column candidates

- **Quality risk score:** combine percentile ranks of return rate, defect rate
  (`ProductProfile[DefectRateBase]`) and complaint rate per subcategory into a
  weighted score with `RANKX` / `PERCENTX.INC`.
- **Demand volatility:** coefficient of variation of monthly units,
  `DIVIDE ( STDEVX.P ( VALUES ( Dates[MonthYearNumber] ), [Units Sold] ), AVERAGEX ( VALUES ( Dates[MonthYearNumber] ), [Units Sold] ) )`;
  compare small and large subcategories to see the sample-size effect.
