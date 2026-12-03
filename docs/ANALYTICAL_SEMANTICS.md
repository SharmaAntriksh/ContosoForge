# Analytical measure and event semantics

This document defines the generator contracts that matter when aggregating the
model or validating a generated dataset.

See [Customer dimensions](CUSTOMER_DIMENSIONS.md) for identity, end-window
snapshots, household history, subscription attribution, estimate renames and
observed customer activity metrics.

## Sales and returns

### Grain and attribution

- `Sales` and `OrderDetail` each contain one row per sold line, identified by
  `(OrderNumber, OrderLineNumber)` when order identifiers are available. A
  dataset that publishes both representations contains the same sales in each.
- `OrderHeader` contains one row per order. Join it to `OrderDetail` on
  `OrderNumber` to recover order-level attribution in split output.
- `Returns` contains one row per return event, identified by
  `(OrderNumber, OrderLineNumber, ReturnSequence)`. The first two columns link
  each event to its original sold line. Customer, product, store, and employee
  keys identify the original sale, including its historical customer and
  product versions.

### Monetary fields and currency

- `Sales.UnitPrice`, `Sales.UnitCost`, and `Sales.NetPrice` are **per-unit**
  values. Sales line revenue is `NetPrice * Quantity`; line cost is
  `UnitCost * Quantity`.
- `Sales.DiscountAmount` is a per-unit discount and satisfies
  `UnitPrice - DiscountAmount = NetPrice` after cent rounding.
- `Returns.ReturnNetPrice` is the positive **return-event amount** calculated
  from `Sales.NetPrice * ReturnQuantity`. Sum the field directly.
- Prices are synthetic nominal amounts. The generator assigns the selling
  store's local `CurrencyKey` and uses the same product-month price schedule
  across stores without applying FX, so 100 JPY and 100 USD are both "100".
  Report monetary totals by currency and label them as nominal. A converted
  total requires an explicit rate, date, and conversion policy.
- For currency, channel, or promotion analysis, get the attribute from the
  original sold line or its order header. Returns lacks those keys. Without
  an explicit sale-line filter, a slicer on those attributes can filter sales
  while leaving return amounts unchanged.

#### Totals and ratios across currencies

| Measure | Correct definition | Why |
|---|---|---|
| Monetary total | Per currency, or converted at a stated rate and date policy, for example each order month's `ExchangeRatesMonthly.AvgRate` | A nominal sum adds unlike units |
| Ratio (margin, discount rate, shares) | Per currency, or computed from converted amounts | A nominal ratio over several currencies is a weighted average of the per-currency ratios, weighted by nominal amounts |

`ExchangeRatesMonthly` holds USD → X rates (`FromCurrency = USD`), so a local
amount converts to USD by dividing by the rate; USD lines use 1.

A ratio computed on nominal amounts summed across currencies and the same ratio
computed on converted amounts use different weights. They coincide only when
every currency has the same ratio. At seed 42 with the checked-in configuration:

| Figure | Nominal, summed | Converted to USD at the order month's `AvgRate` |
|---|---|---|
| Net sales | 856.6M | 611.3M |
| JPY share of net sales | 5.1% | 0.05% |
| CNY share of net sales | 16.3% | 3.3% |
| Gross margin | 25.24% | 25.23% |

The two margins are close only because the per-currency margins happen to lie
within 25.1%–25.9% in that run. That is an observation about one dataset, not
an equivalence, and it does not carry over to other seeds, filters or
measures. The [realism experiments](realism/README.md) compare runs of one
configuration on nominal ratios; that is a labelled convention for comparing
runs, not a currency-correct measure.

### Dates, return reasons, and measures

- `OrderDate` defines sale cohorts. `DueDate` and `DeliveryDate` measure line
  fulfillment. A line is late when `DeliveryDate > DueDate`. `IsOrderDelayed`
  marks an entire order when any line was late.
- A `Late delivery` return reason requires that the returned line was late.
  `Damaged in shipping` is independent of lateness. When none of the configured
  reasons with positive weight is eligible for a line, the reason is `Other`.
- `ReturnDate` defines return-event activity and can extend beyond the final
  sales date. Cohort measures follow the selected sold lines to their later
  events under an explicit observation cutoff. Recent cohorts can have less
  follow-up time.
- **Cohort maturity.** Returns are generated to completion, including events
  after the last sales date (inside the Date dimension's post-sale tail). A
  sale-month cohort is **mature** when the as-of date is at least *L* days past
  the cohort's last day, where *L* is the longest return lag,
  `max(ReturnDate − OrderDate)`, in the dataset: 91 days at seed 42 with the
  checked-in configuration. The generator places a return at most
  `returns.max_days_after_sale` + (`max_splits` − 1) × `split_max_gap` days after
  `DeliveryDate` (60 + 2 × 20 = 100 with the checked-in files; the last two
  settings are in the `models.yaml` returns block), so re-derive *L*
  when those settings change. Compare return rates with thresholds on mature
  cohorts only, and show immature cohorts separately. At seed 42 (end date
  2025-12-31), 1.5% of return events fall after the end date (lag median 19
  days); as of 2025-12-31 the December 2025 cohort shows a 3.0% unit return
  rate against an eventual 7.6%, and November 7.3% against 7.6%.

| Measure | Calculation |
|---|---|
| Sales lines | Count sold-line rows. |
| Orders | Count distinct `OrderNumber`. |
| Sales after discounts | Sum `NetPrice * Quantity`. |
| Return events | Count return-event rows. |
| Returned lines | Count distinct returned `(OrderNumber, OrderLineNumber)` pairs. |
| Returned units | Sum `ReturnQuantity` over eligible return events. |
| Return amount | Sum `ReturnNetPrice` in the same currency as the sold lines. |
| Returned-line rate | Returned lines divided by sold lines in the same cohort. |
| Returned-unit rate | Returned units divided by sold units in the same cohort. |

When calculating sales after returns at line grain, aggregate return amounts
by `(OrderNumber, OrderLineNumber)` before left-joining them to sold lines.
Joining raw events repeats sold revenue and quantity on multi-event lines.

## Dates and customer lifecycle

- Sales eligibility is exact to the day and inclusive:
  `CustomerStartDate <= OrderDate <= CustomerEndDate` when an end date exists.
- Sales and subscriptions stop at `defaults.dates.end`.
- `dates.post_sale_tail_days` extends the Date dimension only, allowing genuine
  post-sale returns, complaints, and resolutions to remain date-conformed. It
  does not create extra sales demand months.
- The quality report verifies that return, complaint, and resolution dates all
  fall inside the generated Date dimension.

## Promotions

- `Promotions.DiscountPct` is the **nominal target depth** associated with the
  selected promotion identity.
- Realized depth is `Sales.DiscountAmount / Sales.UnitPrice`. It can be lower
  than nominal when minimum-net-price or margin constraints cap the discount.
- Date, product/category, channel, loyalty, and exact new-customer-window rules
  are eligibility constraints; promotion salience affects selection among
  eligible promotions only.
- `Promotions.PromotionCategory` is the channel scope: `Store` (physical
  channels), `Online` (digital channels) and `Region` (all channels).

### Planned calendar model

With `promotions.model: planned_calendar`:

- Each order carries one `PromotionKey` on all of its lines.
- `PromotionCategoryScope (PromotionKey, CategoryKey)` lists the categories a
  scoped promotion covers. A promotion with no rows there covers every
  category. Lines outside the scope keep the order's `PromotionKey` with
  `DiscountAmount = 0`, so count promoted orders by key but measure discount
  by amount.
- Every promoted order has at least one line in scope; Volume Discount orders
  have at least 10 units and Bundle Deal orders at least 2 lines (defaults in
  `models.promotions.planned`).
- Holidays repeat every year with a steady depth, so year-over-year discount
  comparisons are meaningful. On the annual basis a year's promotions are the
  same whatever the run's horizon.

## Wishlists

- Wishlist participation is sampled independently of later sales outcomes;
  future purchasers and high-frequency buyers receive no selection preference.
- The reported conversion definition is a purchase of the same
  customer/product pair on or after `AddedDate`.
- Converted wishlist rows are anchored to a stable purchase date; the configured
  `conversion_rate` targets this dated definition, not lifetime pair overlap.
- `pre_browse_days` permits browsing before acquisition within the documented
  lookback window.

## Complaints

- Product and fulfillment complaints are dated on or after `DeliveryDate`.
  Billing complaints are dated on or after `OrderDate`.
- When the relevant causal event falls outside the customer's observable
  lifecycle, the complaint remains a general-service event rather than being
  assigned an impossible order-line link.

## Subscriptions

- A trial is labeled `TrialNonConversion` only after the complete configured
  trial window has been observed. Trials cut off by the dataset or customer
  lifecycle end are right-censored and retain the corresponding boundary
  termination reason.

## Inventory

Figures below are from the legacy inventory model at seed 42 with the
checked-in configuration; the stored values are in
[realism results](realism/README.md).

### Grain, dates and additivity

- One row per `(ProductKey, WarehouseKey, SnapshotDate)` for **stocked pairs**:
  products in the `inventory.abc_filter` classes (A and B by default) with at
  least `inventory.min_demand_months` months of demand, at the warehouses that
  serve the stores selling them. C-class and short-history products have no
  rows (3,806 of 7,612 selling products at seed 42).
- `SnapshotDate` is the **first day of the snapshot period** (the month, or the
  quarter at quarterly grain). It labels the period; it is not an as-of date.
- **Balances** are at the period end: `QuantityOnHand` and `QuantityOnOrder`.
  **Flows** are period totals: `QuantitySold`, `QuantityReceived`,
  `ShrinkageQuantity` and `DaysOutOfStock`.
- **Semi-additive rule.** Across products and warehouses, balances and flows
  both sum. Across dates, flows sum and balances take the **last period in the
  filter**; summing `QuantityOnHand` over twelve months adds twelve month-end
  balances.
- **Stock never limits sales.** `QuantitySold` is the sales demand assigned to
  the warehouse, even in a stockout period: a stockout appears in Inventory but
  no sale is lost. "No sale" therefore always means no demand.

| Column at quarterly grain | Aggregation from the monthly simulation |
|---|---|
| `QuantityOnHand` | Last month of the quarter |
| `QuantitySold`, `QuantityReceived`, `ShrinkageQuantity` | Sum of the months |
| `DaysOutOfStock` | Sum of the months, capped at 90 |
| `ReorderFlag`, `StockoutFlag` | True if any month is true |
| `QuantityOnOrder` | Sum of the months: **legacy defect** |

`QuantityOnOrder` is a balance, so the quarterly sum of three month-end values
has no business meaning; use it at monthly grain only. The fix is planned with
the inventory model work ([roadmap](GENERATOR_REALISM_ROADMAP.md), Phase 3).
Because a quarter is flagged if any month stocked out, flag rates are not
comparable across grains: the stockout rate is 21% of rows at quarterly grain
against 8% at monthly grain for the same seed.

### Flags

- `StockoutFlag = true` means demand exceeded available stock during the
  snapshot period.
- `DaysOutOfStock` estimates the resulting whole days without stock, rounded up
  and capped at 30 for monthly grain (90 after quarterly aggregation).
- A stockout always has at least one out-of-stock day; a non-stockout has zero.
- `ReorderFlag = true` is a **replenishment requirement**: the inventory
  position (on hand + on order) was at or below the reorder threshold, the
  larger of the profile `ReorderPointUnits` and the target stock, both raised in
  the product's seasonal months. It does **not** mean an order was placed: with
  `inventory.reorder_compliance` 0.65, 35% of triggered orders are skipped and
  retried the next month, and an order whose quantity is zero is not placed.
  Inventory has no ordered-quantity column; a placed order raises
  `QuantityOnOrder` unless a receipt offsets it in the same month.
- Under the legacy model the profile `ReorderPointUnits` is at or above the
  inventory position in every row at seed 42, so the flag is true in 100% of
  rows (in all 45 runs of the sensitivity matrix, to four decimals). It carries
  no signal in legacy output.

### Demand-driven model (`inventory.model: demand_driven`)

The opt-in model ([design](INVENTORY_MODEL_DESIGN.md)) keeps the grain, date
and additivity rules above and changes what the rows mean in these ways:

- **Stock points, not every selling pair.** A row's warehouse is where the
  product is stocked. Each January (and in the first month) a product-warehouse
  pair that sold under `stocking.pool_below_units_per_month` over the trailing
  12 months is served from its continent's hub (the largest warehouse), so the
  hub's `QuantitySold` includes the slow pairs' demand. A stock point opens
  once it has demand in 3 of the last 12 months, and products leave when they
  fall outside `abc_filter` at a review. ABC classes are ranked each review
  from demand observed so far.
- **Balance identity on every row.** previous `QuantityOnHand` +
  `QuantityReceived` − `ShrinkageQuantity` − `QuantitySold` +
  `ShortageQuantity` = `QuantityOnHand`, where the previous balance is 0 when
  the stock point had no row in the previous period. Opening stock arrives as a
  receipt. When a review retires a stock point, its stock and open orders move
  to the product's stock point in the same pool and show there as
  `QuantityReceived`.
- **No look-ahead.** Forecasts, safety stock, ABC classes and pooling use only
  months already observed; changing later demand leaves earlier rows unchanged.
- **Flags.** `ReorderFlag` means the inventory position (on hand + on order)
  was at or below `ReorderPointQuantity`; an order was placed when
  `QuantityOrdered > 0` (10% of orders are late or missed, so a placed order
  does not always arrive on time). `StockoutFlag` is true exactly when
  `ShortageQuantity > 0`, and `DaysOutOfStock > 0` exactly then.
- **Quarterly grain.** Balances (`QuantityOnHand`, `QuantityOnOrder`,
  `ReorderPointQuantity`, `OrderUpToQuantity`) take the last month of the
  quarter; flows, including `QuantityOrdered` and `ShortageQuantity`, sum. The
  legacy `QuantityOnOrder` defect does not apply.
- **Single-process and parallel output are identical.**

| Extra column | Kind | Meaning |
|---|---|---|
| `QuantityOrdered` | Flow | Units ordered at the end of the period (0 when no order or the order was missed) |
| `ShortageQuantity` | Flow | Demand not covered by stock; `QuantitySold` still records the full demand |
| `ReorderPointQuantity` | Policy level | Order when the inventory position is at or below this |
| `OrderUpToQuantity` | Policy level | Target inventory position after ordering (the service-level quantile of demand over lead time plus one month) |

The extra columns are published when `publish_policy_columns` is true (the
default); the SQL scripts and the Power BI project include them only then.

At the reference run (seed 42, full catalog, 1M rows): 863,015 rows over
32,396 stock points; coverage 128 days (2.6× the 49.7-day median warehouse
target); stockouts in 3.6% of rows (unit fill rate 94%); `ReorderFlag` 30%.
Coverage by year ranges from 104 to 155 days. Stock points selling under one
unit a month stock out least (2%), those selling 3–10 a month most (5.6%).

### Turnover

| Measure | Definition | Seed 42, median warehouse |
|---|---|---|
| Unit turnover | Annualized units sold ÷ average units on hand | 1.2 |
| Financial turnover | Annualized cost of goods sold ÷ average inventory at cost | 1.0 (at `Products.UnitCost`) |
| `Warehouses.TargetInventoryTurnover` | Target **unit** turnover | 7.4 |

The engine consumes `TargetInventoryTurnover` as a unit-based target: target
stock is 12 ÷ turnover months of average unit demand (before the ABC and
seasonal multipliers), so 7.4 turns is about 49 days of units. Inventory
carries no cost, so financial turnover needs a cost per unit joined from the
product (`Products.UnitCost`, or the month's posted `Sales.UnitCost` when cost
history matters). The two measures differ whenever the stocked mix and the sold
mix have different cost profiles.

### Coverage

| Metric | Definition | Seed 42, full catalog | Use |
|---|---|---|---|
| Aggregate coverage | Σ `QuantityOnHand` ÷ (Σ `QuantitySold` ÷ days per period), over all rows | 198 days | Run-level realism; compare runs |
| Subcategory coverage | Subcategory on hand at a snapshot ÷ average daily units sold over the three snapshot months ending there | Median 156 days at the last snapshot (80 stocked subcategories) | Compare with `ProductSubcategory.TargetStockCoverageDays` |
| Product-warehouse coverage | Per pair, mean on hand ÷ mean daily units sold | Median 167 days | Diagnose slow movers |

All three take stock and demand from Inventory, so products, locations and
periods match (see the taxonomy measurement rules below). Coverage is a
point-in-time ratio in days; it is not the reciprocal of turnover except in a
steady state.

## Product taxonomy policy attributes

`ProductCategory` and `ProductSubcategory` carry planning attributes appended
after their original columns. They describe business intent (targets,
thresholds, weights). **No generator reads them**: sales, returns, budget and
inventory are produced exactly as without them, so actual results meet some
targets and miss others. Curated values live in `src/defaults.py`; the build is
`src/dimensions/products/taxonomy_policy.py`. Teaching measures are in
[Product taxonomy DAX examples](PRODUCT_TAXONOMY_DAX_EXAMPLES.md).

| Table | Column | Definition | Aggregation |
|---|---|---|---|
| ProductCategory | `CategoryRole` | Category-management role: Destination, Routine, Occasional, Convenience | group by |
| ProductCategory | `TargetGrossMarginPct` | Planned (net sales − cost) ÷ net sales | sales-weighted, never summed |
| ProductCategory | `MaxDiscountPct` | Deepest allowed DiscountAmount ÷ UnitPrice; not enforced, so lines above it are policy exceptions | per line |
| ProductCategory | `InvestmentPoints` | Share of the merchandising investment budget; categories sum to exactly 1,000 | additive across categories |
| ProductCategory | `ReviewCycleDays` | Days between range reviews (91, 182, 364) | per category |
| ProductSubcategory | `MerchandiseClass` | Cross-category grouping by product nature | group by |
| ProductSubcategory | `StrategicPriorityScore` | Leadership priority, 1.0–10.0, ties intentional | rank or band |
| ProductSubcategory | `TargetAssortmentSize` | Planned distinct products (`ProductID`) with recorded sales in a trailing 12 months, chain-wide | additive across subcategories |
| ProductSubcategory | `ReturnRateThresholdPct` | Highest acceptable returned units ÷ sold units, by sale-date cohort | per subcategory |
| ProductSubcategory | `TargetStockCoverageDays` | Planned Inventory units on hand ÷ average daily Inventory units sold | per subcategory |
| ProductSubcategory | `NoSaleClearanceDays` | Days without a sale, across all versions of a product, before clearance review | per product |

Derived columns:

- `TargetAssortmentSize = round(catalog products × (0.75 + 0.04 × StrategicPriorityScore))`,
  where catalog products is the distinct `ProductID` count of current product
  rows. It is 0 when the selected catalog has no products in the subcategory.
- `TargetStockCoverageDays` rounds to 5 days the merchandise-class base
  (Consumables 100; Softlines, Accessories, Media & Games 130; Electronics,
  Leisure & Hardlines 140; Home Durables 200) plus 4 × the median
  `LeadTimeDays` of the subcategory's catalog products.
- Both follow the generated product catalog, so the subcategory file is rebuilt
  whenever `scale.products` or the catalog changes. The category file depends
  only on its source and the curated values.

Measurement rules:

- **Product populations.** Three different populations; never substitute one
  for another:

  | Population | Definition | Seed 42, full catalog |
  |---|---|---|
  | Catalog | Distinct `ProductID` in the product dimension | 7,930 |
  | Sales-eligible | The `products.active_ratio` subset chosen at sales time; **not published** | not observable |
  | Selling | Distinct `ProductID` with at least one sale in a stated window | 7,612 ever; 7,612 in the last 12 months |

  `TargetAssortmentSize` is compared with the selling population over a
  trailing 12 months, and never with the catalog or with SCD2 versions. "Ever
  sold" is the closest observable proxy for eligibility (96.0% of the catalog,
  matching `active_ratio` 0.96), but it is not the same set. No product stops
  selling during the horizon: every product that ever sold also sold in the
  last 12 months, so assortment and clearance measures see no product
  lifecycle.
- **Stock coverage** is the *subcategory coverage* defined under
  [Inventory → Coverage](#coverage). It uses Inventory for both stock and
  demand, so products (stocked A/B classes), locations (warehouses) and periods
  (`QuantityOnHand` is the period-end balance, `QuantitySold` the period's
  demand) match. Sales contains other products and store-level locations and
  must not be mixed into the ratio.
- **Coverage is not the reciprocal of turnover.** Coverage is a point-in-time,
  unit-based ratio; financial turnover is period cost of goods sold over
  average inventory at cost (see [Inventory → Turnover](#turnover)).
  `365 ÷ coverage` only approximates unit turnover in a steady state.
- **Clearance** is evaluated per `ProductID` across all SCD2 versions; products
  with no sale by the as-of date (318 at seed 42) are reported separately.
  "No recent sale" does not imply stock to clear. At an as-of snapshot each
  flagged product is in one of three inventory states:

  | State | Meaning | Share of flagged products, seed 42 at 2025-12-31 |
  |---|---|---|
  | Stock on hand | `QuantityOnHand > 0` at the snapshot | 31% |
  | Zero on hand | An Inventory record with `QuantityOnHand = 0` | 0% |
  | No Inventory record | Never stocked: C-class, or fewer than `min_demand_months` demand months | 69% |

  A clearance *candidate* is a product that sold before, is past its
  `NoSaleClearanceDays`, and has stock on hand at the as-of snapshot. Because
  stock never limits sales, a missing sale always means missing demand, never
  an out-of-stock product.
- **Returns** are compared with the threshold by sale-date cohort: returns are
  attached to their sold line through `OrderNumber` and `OrderLineNumber`.
- `MaxDiscountPct` and the return threshold apply to lines and subcategories;
  `TargetGrossMarginPct` must be weighted by sales when categories are combined.

Calibration at the two reference datasets (checked-in `config.yaml`, seed 42,
1,003,295 sales rows, 2021–2025, catalog `all`). **Legacy** has both models
`legacy`; **modern** adds `inventory.model: demand_driven` and
`promotions.model: planned_calendar` (annual count basis). The expectations are
pinned in `tests/golden/reference_legacy.json` and
`tests/golden/reference_modern.json`; the figures below are in
`docs/realism/results/semantics_reference.jsonl`.

| Measure | Legacy | Modern |
|---|---|---|
| Categories meeting the margin target | 7 of 16 | 6 of 16 |
| Overall gross margin | 25.2% | 25.7% |
| Discount rate (lowest–highest year) | 6.6% (3.6–9.5%) | 6.0% (4.6–7.7%) |
| Lines over the discount cap, lowest category | 0% (Clothing & Apparel, cap 0.40) | 0% (Clothing & Apparel) |
| Lines over the discount cap, highest category | 11.7% (Food & Beverage, cap 0.20) | 11.8% (Office & Stationery) |
| Subcategories over the return threshold, full period (per sale year) | 11 of 85 (10–17) | 9 of 85 (11–16) |
| Subcategories meeting the assortment target | 41 of 85 | 41 of 85 |
| Stocked subcategories over the coverage target, December 2021 → 2025 | 78/80 → 36/80 | 14/85 → 7/85 (peak 42/84 in 2022) |
| Sold products past their clearance threshold at 2025-12-31 | 6.7% (11.5% at 2023-03-31) | 6.5% |

Margin attainment is measured on nominal amounts summed across currencies (see
[Totals and ratios across currencies](#totals-and-ratios-across-currencies)).

Seed 42 is a favourable run for margin under legacy: its promotion schedule has
the lowest discount rate of 13 seeds, and across seeds 1–12 a median of 1
category meets its margin (0–3). Under the modern models the median is 10
(7–14), so seed 42 is the less favourable modern run. The modern models also
narrow the spread across seeds (see the
[realism README](realism/README.md#reference-datasets)).

Targets are calibrated to the **legacy** generator, which holds about five to
seven months of stock and sells most products every week, so coverage targets
are long and clearance thresholds short by retail standards. The generated
`TargetStockCoverageDays` span 120–320 days (20 distinct values, median 165),
against a warehouse unit-turnover target of about 49 days. The excess stock
comes from legacy replenishment rounding every order up to a whole case on thin
per-pair demand; it is not a property of the targets. Under the demand-driven
model, which holds about four months, most stocked subcategories sit under
their coverage target. Whether to recalibrate the targets is a separate
decision ([roadmap](GENERATOR_REALISM_ROADMAP.md), Phase 6).

Attainment depends on the run. Overall margin shifts with the seed (seed 7 sits
about 2 points lower in every category, so only 1 of 16 categories meets its
margin target), and `catalog: contoso` sells fewer products more often, so no
stocked subcategory exceeds its coverage target after 2022 and only 0.4% of
products reach the clearance threshold. The curated values are intentionally
fixed; treat them as policy, not as a forecast of any particular run.

## Stores and workforce

### Grain and analytical roles

| Table | Grain and identity | Analytical purpose |
|---|---|---|
| `Stores` | One physical or online store per `StoreKey`. | Store attributes, organizational rollups, operating dates, and planned roster size. |
| `Employees` | One person per opaque `EmployeeKey`; nullable `ParentEmployeeKey` references another employee. | Employee identity, employment lifecycle, and the generated home organization. It is not an effective-dated organization history. |
| `EmployeeStoreAssignments` | One primary assignment segment per `AssignmentKey`; `AssignmentSequence` orders segments within an employee. `EmployeeKey` and `StoreKey` reference their respective dimensions. | Effective store, role, and FTE. A transfer creates another segment, not another employee. |
| `Sales` | One order line; `(OrderNumber, OrderLineNumber)` identifies it when order columns are published. | Transaction measures and attribution to the employee and store on `OrderDate`. In split output, `OrderHeader` holds order-level attribution and `OrderDetail` holds lines. |

The assignment bridge is a sequence of primary placements, not a model of
simultaneous allocations across stores. Count distinct employees and sum segment
FTE **after** selecting a date; counting all history rows counts transfers too.
Employee keys do not encode role, hierarchy level, or store identity.

### Location, hierarchy, and current flags

- `Stores.StoreDistrictId` and `Stores.StoreRegionId` are the authoritative
  organizational identities. `StoreDistrict` and `StoreRegion` are display
  labels derived from those integer IDs. A district and region never cross a
  country-within-zone boundary.
- `Employees.HomeStoreKey` is the employee's original generated home store.
  Permanent transfers, temporary assignments, and closure reassignments do not
  update it. `ParentEmployeeKey`, `RegionId`, `DistrictId`, and `GeographyKey`
  likewise retain the original home organization. A retained employee can
  therefore have a closed home store while working at an open destination.
  This is the retained home-organization contract, not a dataset-end work
  location or an effective reporting hierarchy. Use
  `EmployeeStoreAssignments.StoreKey` with the inclusive condition
  `StartDate <= AsOfDate <= EndDate` for point-in-time location, role, and FTE.
- An assigned employee has exactly one `IsCurrentAssignment = true` segment.
  This flag identifies the **latest segment in the generated history**, including
  a terminated employee's final `Completed` segment. It does not by itself mean
  that the employee is still working. For dataset-end staffing, the current SQL
  views additionally require `AssignmentStatus = 'Active'`.
  Consecutive inclusive assignment segments are contiguous: the next segment
  starts one day after the previous segment ends.
- Corporate employees have null region, district, home-store, and geography
  keys. Regional managers carry only a region; district managers carry region
  and district; store-level employees carry the full home-store hierarchy.
- `Stores.EmployeeCount` remains the planned roster size for compatibility.
  Actual current headcount and FTE come from current active assignment rows and
  are published separately by `vw_StoreStaffingActualVsPlan`.
  The plan includes the physical store manager; online stores have a planned
  roster of one online sales representative. It is a headcount plan, not an FTE
  plan. A part-time employee contributes one to headcount and their assignment
  FTE to FTE. Do not sum `Employees.FTE` over a join to the entire bridge.
  Plans are not effective-dated and remain populated after closure; a closed
  store's negative headcount variance is not evidence of an unfilled vacancy.
- Store transaction actuals are fact-derived using the
  [store sales example](WORKFORCE_SQL_EXAMPLES.md#store-sales-actuals).
  Warehouse `TargetInventoryTurnover` and `TargetShrinkageRatePct` are targets;
  `InventorySnapshot.ShrinkageQuantity` is the observed generated outcome.

### Event dates and historical attribution

Dataset end means `defaults.dates.end`, not today's date, `dates.as_of_date`, or
the end of the Date dimension's post-sale tail. Historical placement uses
`StartDate <= AsOfDate <= EndDate` without filtering on current/status flags.
Employment includes both `HireDate` and `TerminationDate` when present. A store
operates from `OpeningDate` inclusive until `ClosingDate` exclusive; renovation
excludes `[RenovationStartDate, RenovationEndDate)`.

For example, a transfer on June 10 ends the source segment on June 9 and starts
the destination segment on June 10. A renovation reassignment uses the same
split, then returns the employee to the original store when renovation ends.
Closure ends the source placement on the day before closure: terminated staff
end employment that day, while retained staff move to another operating store
on the closing date. Historical sales at the source remain attributed there.

For every sale, resolve the employee/store pair on `OrderDate`, then check the
employee's employment dates, eligible sales role, and the store's operating
dates. A matching foreign key or an overlapping assignment alone is insufficient.
Store Managers do not qualify as salespeople. The online representative role
belongs to online stores; the configured primary sales role belongs to physical
stores. Employee and store dataset-end status flags cannot answer this
historical question.

### Manager identity and implementation limits

`Stores.StoreManager` and its first/last-name fields supply the original manager's
display name. They are not identity keys or a dated management relationship.
Use `EmployeeKey` for identity and `RoleAtStore = 'Store Manager'` in the effective
bridge for store management on a date. `ParentEmployeeKey` describes the generated
home reporting hierarchy; the bridge does not provide effective-dated reporting
lines or manager succession.

Store Managers are excluded from closure retention and terminate on the day
before closure. The retention target is still calculated from the full roster,
capped by the number of eligible non-manager employees. This prevents closure
reassignments from adding a second manager to an already managed destination.
Previously generated datasets can still contain that conflict and need
regeneration; joining multiple manager rows to sales multiplies transaction
amounts. Do not pick an arbitrary manager to hide such a conflict.

Optional `sales.coverage_policy: repair` extends existing sales assignment
segments only when the whole extension fits within the employee's inclusive
employment dates and overlaps none of their other assignments, including
non-sales roles. It never extends employment itself. Gaps without a safe
candidate remain unrepaired and are reported; missing employee data prevents
repair. Planned `Stores.EmployeeCount` is passed into transfer classification
so a destination below plan can produce the `Backfill` reason.

Generated SQL publishes `vw_CurrentEmployeesByStore`, `vw_CurrentStoreManager`,
and `vw_StoreStaffingActualVsPlan` for both SQL Server
and PostgreSQL. The PascalCase and snake_case import bundles are rendered from
the same view roster. CSV and Parquet Power BI models relate the assignment
bridge to Employee and Store so home-store and effective-store analysis remain
distinct.
These relationships do not automatically apply an assignment-date range to
sales. A historical employee/store analysis must supply that interval predicate
in SQL or an explicit measure/filter in Power BI.
`CurrentStoreManager` requires the placement store to match `HomeStoreKey` and
both employee title and assignment role to be Store Manager. Visiting managers
are excluded. A home manager temporarily working elsewhere is absent from this
view; no replacement or reporting-line change is inferred.

Assignment history, effective salesperson lookups, and store transaction
aggregates are [documentation examples](WORKFORCE_SQL_EXAMPLES.md), rather than
default SQL objects. The examples explain date predicates, currency grouping,
and order-level averages. `NetPrice * Quantity` is net of discounts, before
returns, and is labeled `NetSalesAmount`, replacing the incorrect gross label.

The packaged quality report enforces the assignment timeline and salesperson
as-of joins, workforce hierarchy/location contracts, country-bounded store
rollups, management/FTE/department policies, employee lifecycle consistency,
store closure causality, and the associated primary and foreign keys.

Sales attribution checks cover both `Sales` and `OrderHeader` when present.
Each transaction must match an eligible assignment role, the employee's inclusive
employment dates, and the store's operating dates, excluding renovation windows.
Dataset-end employee and assignment status flags do not disqualify historical
transactions. Missing eligibility columns are reported as verification failures.
The SQL and standalone Python coverage diagnostics check the union of eligible
assignment intervals over the observed assignment date range, including partial
months and online stores; they cannot detect a missing period outside that range.

## Currency and geography

- Geography `ISOCode` contains the local three-letter currency code used to join
  Geography, Currency, Stores, Sales, and Exchange Rates.
- Missing currency joins are fatal. The generator never silently substitutes
  USD or the first currency in the dimension.
- Norway, Poland, Sweden, and Switzerland use NOK, PLN, SEK, and CHF respectively.
