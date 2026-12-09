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
- `Returns.ReturnNetPrice` is also **per unit**: it equals the sold line's
  `Sales.NetPrice`, and every event of a split return carries the same value.
  Return amount is `ReturnNetPrice * ReturnQuantity`, the same pattern as
  Sales (`SUMX ( Returns, Returns[ReturnQuantity] * Returns[ReturnNetPrice] )`).
  Summing `ReturnNetPrice` directly adds unit prices and is not an amount.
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
amount converts to USD by dividing by the rate. Both rate tables also have
USD → USD rows with rate 1, so a join on the sale's currency finds every line.

A ratio computed on nominal amounts summed across currencies and the same ratio
computed on converted amounts use different weights. They coincide only when
every currency has the same ratio. At seed 42 with the checked-in configuration:

| Figure | Nominal, summed | Converted to USD at the order month's `AvgRate` |
|---|---|---|
| Net sales | 181.4M | 163.0M |
| JPY share of net sales | 1.6% | 0.01% |
| CNY share of net sales | 8.0% | 1.3% |
| Gross margin | 25.62% | 25.62% |

The two margins agree only because the per-currency margins happen to lie
within 25.3%–26.5% in that run. That is an observation about one dataset, not
an equivalence, and it does not carry over to other seeds, filters or
measures. The [realism experiments](realism/README.md) compare runs of one
configuration on nominal ratios; that is a labelled convention for comparing
runs, not a currency-correct measure.

### Dates, return reasons, and measures

- `OrderDate` defines sale cohorts. `DueDate` and `DeliveryDate` measure line
  fulfillment. A line is late when `DeliveryDate > DueDate`. `IsOrderDelayed`
  marks an entire order when any line was late.
- `DeliveryStatus` is the state on the last day of the data. A line that
  arrives after it and is not yet due on that day is `In Transit`: its
  `DeliveryDate` is the planned arrival, and it is not late in
  `IsOrderDelayed`. A line already past its due date on that day is `Delayed`.
  Leave `In Transit` lines out of delivery times and on-time shares.
- `DueDate = OrderDate` marks exactly the lines handed over at once: purchases
  in a store or at a kiosk, except large items delivered to the home, and
  downloads. Shipped lines arrive at least one day after the order, so
  `DeliveryDate = OrderDate` marks the same lines. Leave these lines out of
  delivery times and late shares, or they hide how shipping performs.
- A `Late delivery` return reason requires that the returned line was late.
  `Damaged in shipping` requires that the line was shipped, and is independent of
  lateness. When none of the configured
  reasons with positive weight is eligible for a line, the reason is `Other`.
  A line returned on several days keeps one reason for all of its events.
- Returns follow how the item was bought. Lines ordered online, in the app, on
  a marketplace or through social media come back about twice as often as
  lines bought in a store, company orders about half as often, and downloads
  rarely. Orders from 15 November to 24 December come back more often, and most
  of their returns arrive after Christmas, so January has the most returns.
- No return is dated after the customer's `CustomerEndDate`, or on or after the
  `ClosingDate` of the store where the line was sold.
- `ReturnDate` defines return-event activity and can extend beyond the final
  sales date. Cohort measures follow the selected sold lines to their later
  events under an explicit observation cutoff. Recent cohorts can have less
  follow-up time.
- **Cohort maturity.** Returns are generated to completion, including events
  after the last sales date (inside the Date dimension's post-sale tail). A
  sale-month cohort is **mature** when the as-of date is at least *L* days past
  the cohort's last day, where *L* is the longest return lag,
  `max(ReturnDate − OrderDate)`, in the dataset: 86 days at seed 42 with the
  checked-in configuration. The generator places a return at most
  `returns.max_days_after_sale` + (`max_splits` − 1) × `split_max_gap` days after
  `DeliveryDate` (60 + 2 × 20 = 100 with the checked-in files; the last two
  settings are in the `models.yaml` returns block). Gift returns of orders from
  15 November to 24 December stay within the same limit. Re-derive *L* when
  those settings change. Compare return rates with thresholds on mature cohorts
  only, and show immature cohorts separately. At seed 42 (end date 2025-12-31),
  3.0% of return events fall after the end date (lag median 20 days); as of
  2025-12-31 the December 2025 cohort shows a 2.7% unit return rate against an
  eventual 9.2%, and November 6.6% against 8.8%.

| Measure | Calculation |
|---|---|
| Sales lines | Count sold-line rows. |
| Orders | Count distinct `OrderNumber`. |
| Sales after discounts | Sum `NetPrice * Quantity`. |
| Return events | Count return-event rows. |
| Returned lines | Count distinct returned `(OrderNumber, OrderLineNumber)` pairs. |
| Returned units | Sum `ReturnQuantity` over eligible return events. |
| Return amount | Sum `ReturnNetPrice * ReturnQuantity` per event, in the same currency as the sold lines. |
| Returned-line rate | Returned lines divided by sold lines in the same cohort. |
| Returned-unit rate | Returned units divided by sold units in the same cohort. |

When calculating sales after returns at line grain, aggregate return amounts
by `(OrderNumber, OrderLineNumber)` before left-joining them to sold lines.
Joining raw events repeats sold revenue and quantity on multi-event lines.

### What people buy, where and at what price

- **Stores.** Most people shop in their own city and have a usual store. Purchases
  abroad in a physical store are rare trips, and nobody visits stores of two
  countries on one day. Someone who orders twice on a day can use two stores, when
  the first one does not carry a replacement item. The customer's country and the
  store's country are still different questions, also because online stores sell to every country: use the
  customer's `GeographyKey` for where buyers live and the store's for where sales
  are booked.
- **Moves.** With customer history on, people shop near the address of the version
  that is valid on `OrderDate`.
- **Channels.** Online orders need an account and app orders need the app.
- **Ranges.** A store type sells only part of the subcategories
  (`stores.assortment` in `config.yaml`), so a convenience store without
  refrigerator sales is not a missing value. Compare categories between store
  types with this in mind.
- **Repeat purchases.** Food and care products are bought often and then mostly the
  same ones. Devices, appliances and furniture are replaced after years, so a low
  repeat rate there is normal.
- **Seasons.** Weather and school seasons are reversed south of the equator. A
  worldwide monthly chart mixes both; compare seasons per country.
- **Prices.** `UnitPrice` stays the same for 6 or 12 months and then catches up
  with inflation. Products change in different months, so the average price rises
  gradually.

## Dates and customer lifecycle

- Sales eligibility is exact to the day and inclusive:
  `CustomerStartDate <= OrderDate <= CustomerEndDate` when an end date exists.
- Part of the customers joined before the first date of the data (30% with the
  default trend). Their `CustomerStartDate` is up to three years earlier with that
  trend, so it can lie outside the Date dimension, and their first order in the
  data is not their first order ever. Count new customers by `CustomerStartDate`,
  not by first order.
- Orders follow the retail calendar. Black Friday and Cyber Monday are the busiest
  days of most years, sales rise towards 23 December, and few people order on
  Christmas Day and New Year's Day. Compare days with the same weekday or holiday
  of the year before.
- Sales and subscriptions stop at `defaults.dates.end`.
- `dates.post_sale_tail_days` extends the Date dimension and the exchange rates,
  so genuine returns, complaints, and resolutions after the last order date have
  a date and a rate. It does not create extra sales demand months. The rates run
  to the end of that month, so the last monthly rate covers a whole month (unless
  the Date dimension ends earlier, as it can with `dates.buffer_years: 0`).
- The quality report verifies that return, complaint, and resolution dates all
  fall inside the generated Date dimension.

## Promotions

- `Promotions.DiscountPct` is the **nominal target depth** associated with the
  selected promotion identity. It is never above 40%, the deepest discount the
  checked-in pricing settings allow.
- Realized depth is `Sales.DiscountAmount / Sales.UnitPrice`. It can be lower
  than nominal when minimum-net-price or margin constraints cap the discount.
  All other discounts are exact to the cent.
- Date, product/category, channel, country, loyalty, and exact new-customer-window rules
  are eligibility constraints; promotion salience affects selection among
  eligible promotions only. Loyalty offers need a tier on the order date, also
  when customer history changes the tier later.
- `Promotions.PromotionCategory` is the channel scope: `Store` (physical
  channels), `Online` (digital channels) and `Region` (all channels).
- `Promotions.PromotionCountry` is `All`, or the one country whose stores give
  the promotion. Only Diwali is limited, to stores in India; it is left out when
  the dataset has no India.

### Calendar and assignment

The calendar is planned per year ([design](PROMOTION_MODEL_DESIGN.md)):

- Each order carries one `PromotionKey` on all of its lines.
- `PromotionCategoryScope (PromotionKey, CategoryKey)` lists the categories a
  scoped promotion covers. A promotion with no rows there covers every
  category. Lines outside the scope keep the order's `PromotionKey` with
  `DiscountAmount = 0`, so count promoted orders by key but measure discount
  by amount.
- Every promoted order has at least one line in scope; Volume Discount orders
  have at least 10 units and Bundle Deal orders at least 2 lines
  (`models.promotions.order_conditions`).
- Holidays repeat every year with a steady depth, so year-over-year discount
  comparisons are meaningful. `promotions.annual_rates` are per year, so a
  year's promotions are the same whatever the run's horizon. Promotions that
  run across the first or last date of the data are cut to it.
- Holiday sales follow the holiday, also when its date moves:

  | Sale | Runs | Channels |
  |---|---|---|
  | New Year | 26 December – 5 January, named after the new year | All or stores |
  | Easter | From 9 days before Easter Sunday to Easter Monday | All or stores |
  | Back-to-School | 1 July – 15 September | All or stores |
  | Diwali (India) | From 21 days before the festival to 2 days after | All |
  | Black Friday | Monday to Sunday of that week | All |
  | Cyber Monday | Monday to Thursday after Black Friday | Online |
  | Christmas | 10 – 25 December | All |

  A sale can start up to 3 days later or end up to 3 days earlier in some years.
- Seasonal events lie inside their season of the northern hemisphere, and two
  campaigns with the same name do not overlap (unless `annual_rates` are so high
  that there is no room).
- `PromotionYear` is the year in which a promotion starts; for New Year it is the
  new year. It can therefore lie one year outside the data.

## Wishlists

- Wishlist participation is sampled independently of later sales outcomes;
  future purchasers and high-frequency buyers receive no selection preference.
- The reported conversion definition is a purchase of the same
  customer/product pair on or after `AddedDate`.
- Converted wishlist rows are anchored to a stable purchase date; the configured
  `conversion_rate` targets this dated definition, not lifetime pair overlap.
- Items are added no earlier than the customer's start date and the first day
  of the data, and no later than the customer's end date. A converted item is
  added at most `pre_browse_days` before the purchase.
- With customer history on, `CustomerKey` is the version of the customer valid
  on `AddedDate`.

## Complaints

- Product and fulfillment complaints are dated on or after `DeliveryDate`.
  Billing complaints are dated on or after `OrderDate`.
- When the relevant causal event falls outside the customer's observable
  lifecycle, the complaint remains a general-service event rather than being
  assigned an impossible order-line link.

- Complaints about late delivery or damage in transit are never about lines that
  were handed over in the store or downloaded. Late Delivery complaints are
  only about lines that arrived after the promised date.
- Complaints are dated between the customer's start and end dates. With
  customer history on, `CustomerKey` is the version valid on the complaint date.
- Severity, resolution type and the channel of the complaint depend on the
  complaint type: a damaged item is more often severe and replaced, a billing
  error refunded. Complaints about an order come in through a channel that fits
  how it was placed, the store counter for store purchases.
- `Status` is the state on the last day of the data: most complaints are
  answered within `max_response_days`, so only recent ones are still Open or
  Escalated. A customer who leaves has every complaint settled by their last
  day, so no open complaint belongs to a customer who has left.

## Subscriptions

- Subscriptions of customers from before the data can be running on its first
  day. Their rows begin on that day and continue the count in
  `BillingCycleNumber`, and no row has `IsFirstPeriod`. Count new subscriptions
  with `IsFirstPeriod`, not with the earliest `PeriodStartDate`.
- A billing period that began before the data is cut to its first day and priced
  for the remaining days, like a period cut off by the end of the data. For
  monthly revenue, spread `PeriodPrice` over the days of its period. Summed by
  `PeriodStartDate` instead, the first month is too high, because all running
  plans start there, and the last months are too low.
- A trial is labeled `TrialNonConversion` only after the complete configured
  trial window has been observed. Trials cut off by the dataset or customer
  lifecycle end are right-censored and retain the corresponding boundary
  termination reason.

## Inventory

The InventorySnapshot model is demand-driven
([design](INVENTORY_MODEL_DESIGN.md)). Figures below are from the reference run
(seed 42, full catalog, checked-in configuration, 1M sales rows, 2021–2025);
the stored values are in [realism results](realism/README.md).

### Grain, dates and additivity

- One row per `(ProductKey, WarehouseKey, SnapshotDate)` for **stock points**:
  the warehouse where a product is stocked. Drop-shipped, digital and service
  products (`ProductProfile.FulfillmentType`) are never stocked. Each January (and in the first
  month) a product-warehouse pair that sold under
  `inventory.stocking.pool_below_units_per_month` over the trailing 12 months
  is served from its continent's hub (the largest warehouse), so the hub's
  `QuantitySold` includes the slow pairs' demand. A stock point opens once it
  has demand in `stocking.activation_demand_months` (3) of the last 12 months;
  in the first year, months before the data count with the expected sales, so
  stock points of products that sell from the start open in the first month,
  and products leave when they fall outside `inventory.abc_filter` (A and B by
  default) at a review. ABC classes are ranked each review from demand observed
  so far. At the reference: 730,937 rows over 16,089 stock points.
- `SnapshotDate` is the **first day of the snapshot period** (the month, or the
  quarter at quarterly grain). It labels the period; it is not an as-of date.
- **Balances** are at the period end: `QuantityOnHand`, `QuantityOnOrder`,
  `ReorderPointQuantity` and `OrderUpToQuantity`. **Flows** are period totals:
  `QuantitySold`, `QuantityReceived`, `ShrinkageQuantity`, `QuantityOrdered`,
  `ShortageQuantity` and `DaysOutOfStock`.
- **Semi-additive rule.** Across products and warehouses, balances and flows
  both sum. Across dates, flows sum and balances take the **last period in the
  filter**; summing `QuantityOnHand` over twelve months adds twelve month-end
  balances.
- **Balance identity on every row.** previous `QuantityOnHand` +
  `QuantityReceived` − `ShrinkageQuantity` − `QuantitySold` +
  `ShortageQuantity` = `QuantityOnHand`, where the previous balance is 0 when
  the stock point had no row in the previous period. Opening stock arrives as a
  receipt. When a review retires a stock point, its stock and open orders move
  to the product's stock point in the same pool and show there as
  `QuantityReceived`.
- **Stock never limits sales.** `QuantitySold` is the sales demand assigned to
  the stock point, even in a stockout period: `ShortageQuantity` records the
  part not covered by stock, but no sale is lost. "No sale" therefore always
  means no demand.
- **No look-ahead.** Forecasts, safety stock, ABC classes and pooling use only
  months already observed; changing later demand leaves earlier rows unchanged.
  Single-process and parallel output are identical.
- **Shrinkage.** `inventory.shrinkage.rate` is an annual rate spread over the
  months; a warehouse's `TargetShrinkageRatePct` takes precedence where set.
  A fraction of a unit is lost as a whole unit with that chance, so total
  shrinkage follows the rate also where stock points are small.
- **Product versions.** With product history on, stock belongs to the product
  family (`ProductID`) and carries over when a new version starts. Each row
  carries the `ProductKey` of the version valid on the first day of the
  period, so old versions hold no stock after a new one takes over.

| Column at quarterly grain | Aggregation from the monthly simulation |
|---|---|
| `QuantityOnHand`, `QuantityOnOrder`, `ReorderPointQuantity`, `OrderUpToQuantity` | Last month of the quarter |
| `QuantitySold`, `QuantityReceived`, `ShrinkageQuantity`, `QuantityOrdered`, `ShortageQuantity` | Sum of the months |
| `DaysOutOfStock` | Sum of the months, capped at 90 |
| `ReorderFlag`, `StockoutFlag` | True if any month is true |

Because a quarter is flagged if any month is, flag rates are not comparable
across grains: at the reference the stockout rate is 8.8% of rows at quarterly
grain against 3.3% at monthly grain, and `ReorderFlag` 65% against 31%.

### Flags and policy columns

- `ReorderFlag = true` is a **replenishment requirement**: the inventory
  position (on hand + on order) was at or below `ReorderPointQuantity`. An
  order was placed when `QuantityOrdered > 0`; 8% of orders arrive a month late
  and 2% are missed (`inventory.order_outcomes`), so a placed order does not
  always arrive on time. At the reference the flag is true in 33% of rows and
  an order is placed in 32%.
- `StockoutFlag = true` exactly when `ShortageQuantity > 0`, and
  `DaysOutOfStock > 0` exactly then. `DaysOutOfStock` estimates the whole days
  without stock, rounded up and capped at 30 at monthly grain. At the reference
  3.4% of rows stock out and the unit fill rate is 93%.
- The profile `ProductProfile.ReorderPointUnits` is a catalog attribute, not
  the simulation's reorder point: the inventory position is at or below it in
  almost every row. Use `ReorderPointQuantity`.

| Policy column | Kind | Meaning |
|---|---|---|
| `QuantityOrdered` | Flow | Units ordered at the end of the period (0 when no order or the order was missed) |
| `ShortageQuantity` | Flow | Demand not covered by stock; `QuantitySold` still records the full demand |
| `ReorderPointQuantity` | Policy level | Order when the inventory position is at or below this |
| `OrderUpToQuantity` | Policy level | Target inventory position after ordering (the service-level quantile of demand over lead time plus one month) |

The policy columns are published when `inventory.publish_policy_columns` is
true (the default); the SQL scripts and the Power BI project include them only
then.

### Turnover

| Measure | Definition | Reference, median warehouse |
|---|---|---|
| Unit turnover | Annualized units sold ÷ average units on hand | 4.2 |
| Financial turnover | Annualized cost of goods sold ÷ average inventory at cost | 3.3 (at `Products.UnitCost`) |
| `Warehouses.TargetInventoryTurnover` | Target **unit** turnover | 5.3 |

`TargetInventoryTurnover` is a published warehouse policy; the inventory model
does not read it (stock levels come from the demand forecast and service
level). Compare it with unit turnover: 5.3 turns is about 70 days of units.
Targets follow the warehouse type, and within it warehouses that serve more
stores aim higher. The median warehouse reaches about 80% of its target: a
long tail of slow items holds a fifth of the stock.
Inventory carries no cost, so financial turnover needs a cost per unit joined
from the product (`Products.UnitCost`, or the month's posted `Sales.UnitCost`
when cost history matters). The two measures differ whenever the stocked mix
and the sold mix have different cost profiles.

### Coverage

| Metric | Definition | Reference | Use |
|---|---|---|---|
| Aggregate coverage | Σ `QuantityOnHand` ÷ (Σ `QuantitySold` ÷ days per period), over all rows | 98 days | Run-level realism; compare runs |
| Subcategory coverage | Subcategory on hand at a snapshot ÷ average daily units sold over the three snapshot months ending there | Median 139 days at the last snapshot (76 stocked subcategories) | Compare with `ProductSubcategory.TargetStockCoverageDays` |
| Product-warehouse coverage | Per stock point, mean on hand ÷ mean daily units sold | Median 147 days | Diagnose slow movers |

All three take stock and demand from Inventory, so products, locations and
periods match (see the taxonomy measurement rules below). Coverage is a
point-in-time ratio in days; it is not the reciprocal of turnover except in a
steady state. Coverage falls as demand per stock point grows: across the
sensitivity matrix it is 201 days at 250K sales rows, 98 at 1M and 48 at 4M,
because whole-unit order-up-to levels hold months of stock for a product that
sells a few units a year.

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
  | Selling | Distinct `ProductID` with at least one sale in a stated window | 7,600 ever; 7,384 in the last 12 months |

  `TargetAssortmentSize` is compared with the selling population over a
  trailing 12 months, and never with the catalog or with SCD2 versions. "Ever
  sold" is the closest observable proxy for eligibility (95.8% of the catalog,
  close to `active_ratio` 0.96), but it is not the same set: a few slow sellers
  never sell. A fifth of the products makes up about 72% of the order lines, and
  the slowest ones go months without a sale. Products are not taken out of the
  range, so this is slow demand, not a product lifecycle.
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
  with no sale by the as-of date (330 at seed 42) are reported separately.
  "No recent sale" does not imply stock to clear. At an as-of snapshot each
  flagged product is in one of three inventory states:

  | State | Meaning | Share of flagged products, seed 42 at 2025-12-31 |
  |---|---|---|
  | Stock on hand | `QuantityOnHand > 0` at the snapshot | 14% |
  | Zero on hand | An Inventory record with `QuantityOnHand = 0` | 0% |
  | No Inventory record | Never stocked: drop-shipped, digital or a service, outside `abc_filter` (C-class), or never active (demand in fewer than 3 of the trailing 12 months) | 86% |

  A clearance *candidate* is a product that sold before, is past its
  `NoSaleClearanceDays`, and has stock on hand at the as-of snapshot. Because
  stock never limits sales, a missing sale always means missing demand, never
  an out-of-stock product.
- **Returns** are compared with the threshold by sale-date cohort: returns are
  attached to their sold line through `OrderNumber` and `OrderLineNumber`.
- `MaxDiscountPct` and the return threshold apply to lines and subcategories;
  `TargetGrossMarginPct` must be weighted by sales when categories are combined.

Calibration at the reference dataset (checked-in `config.yaml`, seed 42,
1,003,295 sales rows, 2021–2025, catalog `all`). The expectations are pinned in
`tests/golden/reference.json`; the figures below are in
`docs/realism/results/semantics_reference.jsonl`, and the distribution over
seeds 1–12 in `docs/realism/results/sensitivity_matrix.jsonl`.

| Measure | Reference (seed 42) | Seeds 1–12: median (range) |
|---|---|---|
| Categories meeting the margin target | 6 of 16 | 8.5 (4–11) |
| Overall gross margin | 25.6% | 26.1% (25.1–26.7%) |
| Discount rate (lowest–highest year) | 5.4% (5.1–5.7%) | 5.2% (4.9–5.7%) |
| Lines over the discount cap, lowest category | 0% (Clothing & Apparel, cap 0.40) | |
| Lines over the discount cap, highest category | 6.8% (Food & Beverage) | |
| Subcategories over the return threshold, full period (per sale year) | 26 of 85 (26–33) | |
| Subcategories meeting the assortment target | 38 of 85 | |
| Stocked subcategories over the coverage target, December 2021 → 2025 | 48/71, 49/79, 42/73, 44/80, 39/76 | |
| Sold products past their clearance threshold at 2025-12-31 | 32% | 32% (32–33%) |

Margin attainment is measured on nominal amounts summed across currencies (see
[Totals and ratios across currencies](#totals-and-ratios-across-currencies)).

Seed 42 is a little below typical for margin: 6 categories meet their target
against a median of 8.5 across seeds 1–12. The promotion schedule moves
margin and the base seed hardly does (see the
[realism README](realism/README.md#reference-dataset)).

`TargetStockCoverageDays` was recalibrated in Phase 6 to the demand-driven
inventory model (candidate K5: class bases of 105–145 days plus one times the
subcategory's median lead time). The generated targets span 110–175 days
(9 distinct values, median 135). About 60% of stocked subcategories sit
over target in an average month. The share falls as demand grows, from 74% in
2022 to 51% in 2025. Electronics, appliances, clothing and sports goods are over
target most of the time, and food never is: it turns over quickly, so the total
stock covers only about three months. The warehouse
unit-turnover target of about 70 days is shorter than any subcategory target.

Attainment depends on the run. More sales per product (more rows or a smaller
catalog) means products sell more often, so fewer reach the clearance threshold
(12% at 4M sales rows, 20% with `catalog: contoso`, 13% at 2,500 products),
while thin demand raises it (61% at 250K sales rows). The curated values are intentionally fixed; treat
them as policy, not as a forecast of any particular run.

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
  labels derived from those integer IDs. Larger countries have districts and
  regions of their own; small countries in the same `StoreZone` share them. A
  district never crosses a region, and a region never crosses a zone, but either
  can span countries: use `GeographyKey` for country totals.
- `Stores.CloseReason` follows from the store's own data: `Low Sales` needs
  `RevenueClass` C, `Lease Ended` a leased store, and `Franchise Ended` a
  franchised or licensed one. `Moved Location` means that a store of the same
  type and brand opened in the same city within 180 days; `SuccessorStoreKey`
  names it. `Restructuring` is for the rest. Moves only occur when stores open
  during the data (`stores.allow_mid_window_openings`). Renovated stores reopen,
  so a renovation is never a reason to close.
- A warehouse serves nearby stores and is in the main city among them;
  `Country` is the country of that city, also for a warehouse that serves
  several countries. A few stores of a small country can join the nearest
  warehouse of their zone without changing its location; `Territory` lists that
  country last. Floor space grows with the number of stores, and `Capacity` with
  floor space. The online fulfillment center has
  `Country` `Global`, although its `GeographyKey` is a real city.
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

People only change store within their country. Voluntary moves keep a store
within 15% (at least one person) of `Stores.EmployeeCount`, or go from a
short-staffed store to one that is shorter still, and favour stores with
vacancies. A store that will close keeps its staff until the closing date, so
everyone with `TerminationReason` `Store Closure` worked there until the end.
Retained staff first go to the store that replaces theirs, then to
stores with room in their region and country. They add at most 10% to the
planned staff of a country, so fewer people are retained in small countries, and
nobody is retained in a country with one store.

For every sale, resolve the employee/store pair on `OrderDate`, then check the
employee's employment dates, eligible sales role, and the store's operating
dates. A matching foreign key or an overlapping assignment alone is insufficient.
Store Managers do not qualify as salespeople. The online representative role
belongs to online stores; the configured primary sales role belongs to physical
stores. Employee and store dataset-end status flags cannot answer this
historical question.

### Hiring, pay and names

Everyone is hired before the data begins (or, for a store that opens later,
around its opening), and nobody resigns. `HireDate` is spread over the years
before, longer for higher levels, and never precedes the opening team of the
store, which starts up to three weeks before it opens (managers up to 45 days).

`Employees.BaseRate` is an hourly rate in **US dollars** for everybody. It
depends on the level, the role, the country and the years of service. Within a
country every level earns more than the one below; across countries it does not,
so compare pay within a country or within a level. Regional and district
managers follow the pay level of the best-paid country in their area partly, so
they earn more than everyone who reports to them. The head office follows none.

Names fit the country where somebody works. Regional, district and head office
staff have no `GeographyKey`; their names follow the country with the most
stores in their area. `EmergencyContactName` is the partner of most married
people and otherwise a relative, not another employee.

### Manager identity and implementation limits

`Stores.StoreManager` and its first/last-name fields supply the original manager's
display name, which is also the manager's name in `Employees`. They are not identity keys or a dated management relationship.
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
as-of joins, workforce hierarchy/location contracts, zone-bounded store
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
- Denmark, Norway, Poland, Sweden, and Switzerland use DKK, NOK, PLN, SEK, and CHF
  respectively.
- Saved rates are the Federal Reserve's daily H.10 rates from 2000 on, with the
  European Central Bank's for PLN and the official peg for AED. Weekends and
  holidays repeat the last rate. Newer days come from Yahoo Finance, and days
  without a published rate are estimated.
