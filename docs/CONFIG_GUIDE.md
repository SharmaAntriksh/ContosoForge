# Configuration Reference (`config.yaml`)

Customer seed precedence, household percentage, snapshot dates and schema
migration are documented in [Customer dimensions](CUSTOMER_DIMENSIONS.md).
`customers.seed` is optional; null inherits `defaults.seed`, while
`customers.override.seed` takes precedence over both. `household_pct` is in
[0, 1] and counts all individuals in multi-person households, including heads.

This guide documents every section and knob in `config.yaml`. Sections are listed in the same order as the config file.

Settings are checked before anything is generated. A misspelled section or key is
an error, and so is a probability or share outside 0 to 1 (write 5% as `0.05`).
`customers.region_mix` and `customers.org_pct` are the exceptions: they are
percentages. Run `python main.py --dry-run` to check a config.

---

## Scale

Top-level entity counts. Start here to size your dataset.

| Key | Description | Example |
|-----|-------------|---------|
| `scale.sales_rows` | Total sales transaction rows to generate. This is the primary driver of output size and run time. | `1003295` |
| `scale.products` | Number of products in the product dimension. The base Contoso catalog has 5167 products; values above that expand via stratified duplication, below that trim. | `5167` |
| `scale.customers` | Number of unique customers. Determines the customer dimension size and how many buyers are in the sales pool. | `82851` |
| `scale.stores` | Total store count (physical + online combined). | `200` |

---

## Defaults

Global settings that apply across all generators.

| Key | Description | Example |
|-----|-------------|---------|
| `defaults.seed` | Master random seed. All generators derive sub-seeds from this for reproducibility. Same seed + same config = identical output. | `42` |
| `defaults.random` | When `true`, ignores all seeds and uses OS entropy. Produces non-deterministic output every run. | `false` |
| `defaults.view_schema` | SQL schema name for generated views. `"dbo"` creates views with `vw_` prefix in dbo schema. Any other value (e.g. `"report"`, `"bi"`) creates a dedicated schema. | `"bi"` |
| `defaults.final_output` | Root folder where timestamped output packages are written. Each run creates a subfolder here. | `"./generated_datasets"` |
| `defaults.dates.start` | Global start date for all time-dependent generators (sales, exchange rates, budget, inventory). Individual sections cannot override this. | `"2021-01-01"` |
| `defaults.dates.end` | Global end date. Same coupling rules as start. | `"2025-12-31"` |

---

## Sales

Controls the sales fact table: output format, structure, and performance tuning.

### Output format

| Key | Description | Example |
|-----|-------------|---------|
| `sales.file_format` | Output format for all fact tables. `"csv"` = chunked CSVs + auto-generated SQL scripts. `"parquet"` = merged single parquet file. `"deltaparquet"` = Delta Lake with ACID transactions. | `"csv"` |
| `sales.sales_output` | Table structure for sales output. `"sales"` = flat denormalized table. `"sales_order"` = normalized header + detail tables. `"both"` = generates all three tables. | `"sales"` |
| `sales.max_lines_per_order` | Maximum line items per sales order. More than half of the orders have one line; with the default of 8 the average is about 2, and a little more in November and December. Lower values cut off the large baskets. | `8` |

### Merge & partitioning

| Key | Description | Example |
|-----|-------------|---------|
| `sales.merge.enabled` | Merge parquet chunk files into a single output file after generation. When off, each fact table is a folder of files, which the Power BI project also reads. Only applies to parquet/deltaparquet. | `true` |
| `sales.merge.file` | Filename for the merged parquet output. | `"sales.parquet"` |
| `sales.merge.delete_chunks` | Delete individual chunk files after successful merge. | `true` |
| `sales.partition_by` | Partition columns for deltaparquet output. Set to `null` or `[]` to disable partitioning. | `["Year", "Month"]` |

### Post-processing

| Key | Description | Example |
|-----|-------------|---------|
| `sales.sort_merged_parquet` | Sort merged parquet files by key columns for better read performance (predicate pushdown). Only applies to parquet format. Adds time to the packaging step. | `false` |
| `sales.sort_delta_parts` | Sort each delta partition part by key columns for better read performance. Only applies to deltaparquet format. | `false` |
| `sales.quality_report` | Generate an HTML data quality report after packaging. Checks that required tables are present, keys are unique and valid, and totals agree, and summarizes row counts, nulls and distributions. | `false` |

### Advanced / performance

| Key | Description | Example |
|-----|-------------|---------|
| `sales.advanced.chunk_size` | Rows per parallel worker chunk. Smaller chunks mean more parallelism but more overhead. Default 1M is a good balance for most machines. | `1_000_000` |
| `sales.advanced.workers` | Number of worker processes for parallel sales generation. Set to `null` for auto-detect (CPU count). Don't exceed your CPU count. | `8` |
| `sales.advanced.row_group_size` | Parquet row group size. Controls memory usage during reads and predicate pushdown granularity. | `1_000_000` |
| `sales.advanced.compression` | Parquet compression codec. Options: `snappy` (fast), `zstd` (smaller), `gzip`, `brotli`, `lz4`, `none`. | `"snappy"` |

---

## Returns

Sales return fact table. Generates return events linked to original sales orders.

| Key | Description | Example |
|-----|-------------|---------|
| `returns.enabled` | Master toggle. When `false`, no returns are generated. | `true` |
| `returns.return_rate` | Fraction of sales rows that generate a return event. 0.08 = 8% of sales are returned. Online orders come back more often than store purchases, and downloads rarely; see [MODELS_GUIDE.md](MODELS_GUIDE.md#returns). | `0.08` |
| `returns.min_days_after_sale` | Minimum days between sale date and return date. | `1` |
| `returns.max_days_after_sale` | Maximum days between sale date and return date. The Date dimension must cover the resulting event through `dates.post_sale_tail_days`. | `60` |

`ReturnNetPrice` is per unit and equals the sold line's `Sales.NetPrice`; the
return amount is `ReturnNetPrice * ReturnQuantity`, as with Sales line revenue
(`NetPrice * Quantity`). See [Analytical semantics](ANALYTICAL_SEMANTICS.md).

---

## Products

Product dimension configuration: pricing, lifecycle, and SCD2 versioning.

### Pricing

| Key | Description | Example |
|-----|-------------|---------|
| `products.active_ratio` | Fraction of products marked as active/sellable. Inactive products exist in the dimension but won't appear in new sales. | `0.96` |
| `products.value_scale` | Multiplier on every catalog price. `2` doubles ListPrice and UnitCost, up to the `price_range` maximum. Must be greater than 0. | `1` |
| `products.price_range` | `[min, max]` ListPrice after scaling. Prices outside it move to the nearest price point inside it, so a minimum of `20` gives 20.99; prices inside it are not stretched. The shipped catalog runs from $0.95 to $5,412. | `[0.99, 5500]` |
| `products.margin_range` | `[min, max]` margin as a fraction of ListPrice. 0.15 means UnitCost is 85% of ListPrice. Both values must be between 0 and 1. Rounding to price points can move a margin slightly outside the range. | `[0.15, 0.45]` |

ListPrice is the catalog price times `value_scale`, rounded to the price points in `models.yaml` that fall within `price_range` (see [Appearance](MODELS_GUIDE.md#appearance)). A product's price does not depend on which catalog or how many products you select. Brand normalization, when on, is the exception: it moves prices toward the median of the selected products.

Colors of one product share its margin, supplier, physical attributes and price history.

The expert block `products.pricing` replaces all of these settings. If a file has both, `products.pricing` wins and the run warns about each setting it ignores. Set `products.pricing.base.rescale_to_range: true` to stretch catalog prices across the whole price range.

### Brand normalization

| Key | Description | Example |
|-----|-------------|---------|
| `products.brand_normalize` | When `true`, pulls brand-level average prices toward the global median. Reduces price spread between premium and budget brands. | `false` |
| `products.brand_normalize_alpha` | How much brand identity to retain during normalization. 0.35 = brands keep 65% of their original price identity, 35% pulled to median. | `0.35` |

### SCD Type 2 (price history)

| Key | Description | Example |
|-----|-------------|---------|
| `products.scd2.enabled` | Enable SCD Type 2 price history tracking. Creates multiple version rows per product with different prices over time. | `false` |
| `products.scd2.revision_frequency` | Months between price revisions. 12 = prices change roughly once per year. | `12` |
| `products.scd2.price_drift` | Magnitude of price change per revision as a fraction. 0.20 = prices shift up to ~20% per revision. | `0.20` |
| `products.scd2.max_versions` | Maximum version rows per product. Caps how many historical price points are tracked. | `4` |

A revision that would leave both price and cost unchanged after rounding adds no row, so cheap products can have fewer versions.

The first product version starts on `defaults.dates.start`. Later revisions use the same day of the target month, or its final day if that month is shorter. Changing the date window refreshes the cached product tables.

### Suppliers

| Key | Description | Default |
|-----|-------------|---------|
| `suppliers.num_suppliers` | Number of suppliers. | `250` |
| `suppliers.include_country` | Fill the supplier's country. | `true` |
| `suppliers.include_reliability` | Fill the supplier's reliability score. | `true` |
| `suppliers.countries` | Countries to draw from. | Built-in list |
| `products.supplier_assignment.strategy` | How products get a supplier; see below. | `by_brand` |
| `products.supplier_assignment.enabled` | Link products to suppliers. | `true` |

| Strategy | Result |
|---|---|
| `by_brand` | Each brand buys each kind of product from up to four suppliers in that trade. Private-label suppliers work only for the Contoso brand. |
| `by_base_product` | Suppliers are dealt out by base product, whatever they make. |
| `by_subcategory` | One supplier per subcategory, whatever it makes. |
| `uniform` | Random supplier per product. |

Unknown keys in either section are rejected.

Set `products.supplier_assignment.enabled` to `false` to link every ProductProfile row to the `Unassigned` supplier (key `0`). This adds one row to Suppliers beyond the configured real supplier count. The unassigned row has no country or reliability score.

### Products that are not stocked

Products with `FulfillmentType` `DropShip`, `Digital` or `Service` sell like other products but never pass through a warehouse. They have no inventory rows, and their reorder point and safety stock are 0.

Products in the Computer Setup & Service subcategory are services: `FulfillmentType` and `ShippingClass` are `Service`, and they have no weight or size.

---

## Customers

Customer dimension: demographics, regional distribution, and SCD2 versioning.

### Demographics

| Key | Description | Example |
|-----|-------------|---------|
| `customers.seed` | Optional customer seed; null inherits defaults.seed. customers.override.seed takes precedence. | `null` |
| `customers.active_ratio` | Fraction of customers who are active buyers. Inactive customers exist in the dimension but won't generate sales. | `0.95` |
| `customers.first_year_pct` | Share of customers who exist when the data begins, from `0.05` to `1.0`. The others join during the data. Leave it out to use the share of the trend, for example 30% with `gradual-growth`. | `0.30` |
| `customers.household_pct` | Target fraction of individuals in multi-person households, including heads and members. Infeasible targets log achieved participation. | `0.35` |
| `customers.region_mix` | Regional distribution of customers by weight. Values are relative (auto-normalized to 100%). Accepted keys: `Americas` (aliases: `US`, `USA`), `Europe` (alias: `EU`), `India`, `APAC` (aliases: `Asia`, `Asia-Pacific`). | `{ Americas: 41, Europe: 39, India: 2, APAC: 18 }` |
| `customers.org_pct` | Percentage of customers that are organizations (B2B accounts) rather than individuals. Organizations get an OrganizationProfile record. | `1` |

### SCD Type 2 (life events)

| Key | Description | Example |
|-----|-------------|---------|
| `customers.scd2.enabled` | Enable SCD Type 2 history tracking. Simulates life events (career changes, marriage, relocation) that create new version rows. | `false` |
| `customers.scd2.change_rate` | Fraction of individuals selected for personal changes over the observation window. Short histories may have no eligible events. | `0.15` |
| `customers.scd2.max_versions` | Maximum sampled personal versions per entity. Additional household-boundary splits may exceed this cap. | `4` |

---

## Wishlists

Customer wishlist fact table. Generates product wishlists linked to customers.

| Key | Description | Example |
|-----|-------------|---------|
| `wishlists.enabled` | Master toggle for wishlist generation. | `true` |
| `wishlists.participation_rate` | Fraction of customers who have wishlists. Participants are sampled independently of future purchases. | `0.35` |
| `wishlists.avg_items` | Mean wishlist items per participating customer (Poisson lambda). Actual counts vary randomly, and customers from before the data have fewer items, because only those added during the data are listed. | `3.5` |
| `wishlists.max_items` | Hard cap on wishlist items per customer. | `20` |
| `wishlists.pre_browse_days` | The most days an item that the customer later bought can sit on the wishlist before the purchase. Wishlists start no earlier than the customer's start date and the first day of the data. | `90` |
| `wishlists.affinity_strength` | Probability that the next wishlist item comes from the same subcategory as a previous item. Higher values create more focused wishlists. | `0.6` |
| `wishlists.conversion_rate` | Target fraction of wishlist rows with a same-customer/product purchase on or after `AddedDate`. Converted rows are anchored to a stable purchase date. | `0.50` |
| `wishlists.seed` | Random seed for wishlist generation. | `500` |

---

## Complaints

Customer complaint fact table. Generates complaint/resolution records.

| Key | Description | Example |
|-----|-------------|---------|
| `complaints.enabled` | Master toggle for complaint generation. | `true` |
| `complaints.complaint_rate` | Fraction of customers who file at least one complaint. | `0.03` |
| `complaints.repeat_complaint_rate` | Fraction of complainers who file more than one complaint. | `0.15` |
| `complaints.max_complaints` | Maximum complaints per customer. | `5` |
| `complaints.resolution_rate` | Fraction of complaints answered within `max_response_days`. The others take up to a few times as long. A complaint is open, or escalated, only while its answer still lies after the last day of the data, so only recent complaints are open. | `0.85` |
| `complaints.escalation_rate` | Fraction of the slow complaints that get escalated to management. Still unanswered at the end of the data, they show as "Escalated"; the other unanswered ones as "Open". | `0.10` |
| `complaints.min_days_after_anchor` | Minimum lag after the causal event. Product/fulfillment issues use delivery date; billing issues use order date. | `0` |
| `complaints.max_days_after_anchor` | Maximum lag after the same type-specific causal event. | `30` |
| `complaints.avg_response_days` | Mean days to answer a quick Medium complaint (exponential distribution, at most `max_response_days`). Low complaints take 1.3 times as long, High 0.8 times and Critical half. | `5` |
| `complaints.max_response_days` | Days within which the quick complaints (`resolution_rate`) are answered. | `30` |
| `complaints.seed` | Random seed for complaint generation. | `600` |

---

## Subscriptions

Customer subscription bridge table for DAX many-to-many patterns.

| Key | Description | Example |
|-----|-------------|---------|
| `subscriptions.enabled` | Master toggle for subscription generation. | `true` |
| `subscriptions.generate_bridge` | Generate the `CustomerSubscriptionBridge` table (DAX bridge pattern for many-to-many). | `true` |
| `subscriptions.participation_rate` | Fraction of customers who have at least one subscription. | `0.65` |
| `subscriptions.avg_subscriptions_per_customer` | Mean subscriptions per subscriber (Poisson lambda). | `1.5` |
| `subscriptions.max_subscriptions` | Maximum subscriptions per customer. Companies have at most 5, one for each type of plan they can take. | `5` |
| `subscriptions.churn_rate` | Fraction of subscriptions that are cancelled before their natural expiry date. | `0.25` |
| `subscriptions.trial_rate` | Fraction of new subscriptions that start with a free trial, among plans that offer one (`Plans.HasFreeTrial`). | `0.30` |
| `subscriptions.trial_conversion_rate` | Fraction of trial users who convert to a paid subscription after the trial ends. | `0.85` |
| `subscriptions.trial_days` | Inclusive free-trial window. Non-conversion is emitted only when the full window is observable; otherwise the trial is right-censored. | `14` |
| `subscriptions.seed` | Random seed for subscription generation. | `700` |

---

## Geography

Geography dimension. Derived from a curated master file. Generally left empty — the generator uses built-in curated city/country data.

```yaml
geography: {}
```

---

## Promotions

Promotion dimension configuration.

| Key | Description | Example |
|-----|-------------|---------|
| `promotions.annual_rates` | Promotions started per year by type (`seasonal`, `clearance`, `limited`, `flash`, `volume`, `loyalty`, `bundle`, `new_customer`). Fractions accumulate across years (0.6 gives three promotions every five years), so a year's promotions do not depend on how many years the run covers. Types listed in `programmes` ignore their rate. `--promotions N` (CLI) and the web UI's *Promotions / year* scale these rates to N campaigns per year, keeping the mix. | `{ seasonal: 2.2, clearance: 0.8, limited: 1.0, flash: 1.2, loyalty: 0.6, bundle: 0.6 }` |
| `promotions.programmes` | Types that run as one full-year offer every year instead of separate campaigns. | `[volume, new_customer]` |
| `promotions.holidays.depth_jitter` | Each holiday keeps one base depth for the run; each year moves it by at most this much. | `0.03` |
| `promotions.holidays.channel_change` | Chance that a holiday runs in a different channel scope in a given year. Only for holidays that can have more than one: New Year, Easter and Back-to-School. | `0.05` |
| `promotions.holidays.boundary_jitter_days` | A sale starts up to this many days later and ends up to this many days earlier (at most a quarter of its length). It never misses the holiday itself. | `3` |
| `promotions.holidays.category_events` | Holidays limited to a number of product categories, chosen once per run. | `{ Back-to-School: 4, Diwali: 4 }` |
| `promotions.scope.seasonal_categories` | Categories each seasonal campaign covers (0 = all). | `4` |
| `promotions.scope.clearance_categories` | Categories each clearance covers, favouring slow sellers (0 = all). | `2` |
| `promotions.new_customer_window_months` | Number of calendar months after the exact customer start date during which the "New Customer" offer applies. 0 = acquisition date only. | `3` |
| `promotions.seed` | Seed for the promotion calendar (defaults to `defaults.seed`). | `42` |

The calendar is planned like a retailer's: holidays repeat every year at a steady depth, campaigns run at steady annual rates, and each order carries at most one promotion. Holiday sales follow the real date of the holiday, and Diwali runs only in stores in India ([dates and channels](ANALYTICAL_SEMANTICS.md#calendar-and-assignment)). See [promotion design](PROMOTION_MODEL_DESIGN.md).

> Promotions are assigned per order, keyed on `OrderNumber`, which every Sales output always carries. Promotions also write a `PromotionCategoryScope (PromotionKey, CategoryKey)` bridge table, included in the output, SQL scripts and views, and the Power BI project. Redemption and order rules are in `models.yaml` under `models.promotions` ([Models guide](MODELS_GUIDE.md#promotions)).

---

## Stores

Store dimension: physical and online store configuration.

| Key | Description | Example |
|-----|-------------|---------|
| `stores.online_stores` | Number of online-only stores carved from the total store count (`scale.stores`). These get StoreType "Online" instead of physical store types. | `5` |
| `stores.ensure_iso_coverage` | When `true`, ensures at least one store exists per ISO currency code used in exchange rates. Prevents missing-store gaps in cross-currency analytics. | `true` |
| `stores.region_weights` | Share of the stores per currency, for example `{ USD: 0.40, EUR: 0.30 }`. Leave it out to place stores where the customers live. | not set |
| `stores.assortment.enabled` | Whether a store sells only part of the catalog. When `false`, every store sells everything. | `true` |
| `stores.assortment.coverage` | Share of all subcategories that each type of store sells. Small stores start with food and care products; only online stores and the largest stores sell furniture and appliances. | `{ Online: 1.0, Hypermarket: 0.85, Supermarket: 0.50, Convenience: 0.25 }` |
| `stores.staffing_ranges` | `[min, max]` planned headcount per physical store type, including the manager. Online stores have a planned headcount of 1. Actual headcount stays close to it after transfers and closures. | `{ Supermarket: [8, 20], Hypermarket: [15, 40], Convenience: [2, 6] }` |
| `stores.closing.enabled` | Master toggle for store closures. When `false`, all stores remain open for the entire date range. | `true` |
| `stores.closing.close_share` | Fraction of physical stores that close. Closing dates are distributed across the simulation period. | `0.20` |

---

## Warehouses

Warehouse dimension: distribution centers derived from store geography.

| Key | Description | Example |
|-----|-------------|---------|
| `warehouses.seed` | Random seed for warehouse generation. | `42` |

---

## Employees

Employee dimension: HR configuration and inter-store transfers.

| Key | Description | Example |
|-----|-------------|---------|
| `employees.hr.email_domain` | Domain suffix for generated employee email addresses. | `"contoso.com"` |
| `employees.transfers.enabled` | Enable voluntary inter-store staff transfers in `EmployeeStoreAssignments`. Closure and renovation reassignments are separate lifecycle operations. Transfers preserve the employee's original `HomeStoreKey` and home reporting hierarchy. | `true` |
| `employees.transfers.annual_rate` | Fraction of eligible staff drawn to transfer per year. People only move within their country and to stores with room, so fewer really move: about 19% of all store staff per year with the default settings, and nobody in a country with one store or from a store that will close. | `0.40` |
| `employees.transfers.min_tenure_months` | Minimum months at current store before an employee is eligible for transfer. | `6` |
| `employees.transfers.same_region_pref` | Probability that a transfer stays within the same store region (`StoreRegionId`), if a store there has room. Otherwise it can go anywhere in the country. `1.0` never leaves the region. | `0.70` |

Use the assignment bridge's inclusive `StartDate`/`EndDate` interval to find
where an employee worked on a date. `IsCurrentAssignment` identifies the latest
segment, including a terminated employee's completed segment; it does not alone
establish active employment. Dataset-end staffing views also filter for active
assignments. See [Stores and workforce](ANALYTICAL_SEMANTICS.md#stores-and-workforce)
for grain, date boundaries, planned versus actual staffing, and manager limits.

---

## Dates

Date dimension: calendar systems and fiscal year configuration.

### Core settings

| Key | Description | Example |
|-----|-------------|---------|
| `dates.fiscal_start_month` | Month number (1-12) when the fiscal year begins. 5 = fiscal year starts in May. Affects all fiscal calendar columns (FiscalYear, FiscalQuarter, etc.). | `5` |
| `dates.as_of_date` | Reference date for `IsToday`, `IsCurrentMonth`, etc. columns. Set to `null` to use the actual current date at generation time. Useful for reproducible demos. | `null` |
| `dates.post_sale_tail_days` | Days added to the Date dimension and exchange rates after the global sales end for returns, complaints, and resolutions. Does not extend sales or subscriptions. | `120` |

### Include toggles

| Key | Description | Example |
|-----|-------------|---------|
| `dates.include.calendar` | Include standard Gregorian calendar columns (Year, Quarter, Month, Day, etc.). Always `true`. | `true` |
| `dates.include.iso` | Include ISO 8601 week-based calendar columns (ISOYear, ISOWeekNumber, etc.). | `false` |
| `dates.include.fiscal` | Include month-based fiscal calendar columns (FiscalYear, FiscalQuarter, FiscalMonth, etc.). | `true` |

### Weekly fiscal calendar

| Key | Description | Example |
|-----|-------------|---------|
| `dates.include.weekly_fiscal.enabled` | Include weekly fiscal calendar columns (4-4-5, 4-5-4, or 5-4-4 patterns). Common in retail and CPG industries. | `true` |
| `dates.include.weekly_fiscal.first_day_of_week` | Day the fiscal week starts. 0 = Monday, 6 = Sunday. | `0` |
| `dates.include.weekly_fiscal.weekly_type` | How the fiscal year end is determined. `"Last"` = last occurrence of the week start day. `"Nearest"` = nearest occurrence. | `"Last"` |
| `dates.include.weekly_fiscal.quarter_week_type` | Week distribution pattern across fiscal quarters. `"445"` = 4-4-5 weeks per quarter. Also supports `"454"` and `"544"`. | `"445"` |
| `dates.include.weekly_fiscal.type_start_fiscal_year` | Which calendar year the fiscal year label uses. 1 = year the fiscal year starts in. | `1` |

---

## Exchange Rates

Exchange rate dimension: currency pairs and rate simulation.

| Key | Description | Example |
|-----|-------------|---------|
| `exchange_rates.from_currencies` | List of source currency codes. Combined with `to_currencies` to determine which pairs to generate. | `["USD"]` |
| `exchange_rates.to_currencies` | List of target currency codes. Rates are generated as each `from` → each `to` pair via triangulation through USD. Each `from` currency also gets a rate of 1 to itself. | `["CAD", "GBP", "EUR", "INR", "AUD", "CNY", "JPY"]` |
| `exchange_rates.base_currency` | The reference currency for the master FX file. Must be `"USD"` (master file is USD-based). | `"USD"` |
| `exchange_rates.future_annual_drift` | Yearly trend of estimated rates, only for a currency with less than about a year of saved rates. Others follow their own trend of the last 10 years. | `0.02` |
| `exchange_rates.include_monthly` | Generate `exchange_rates_monthly.parquet` with monthly aggregated rates alongside the daily rates table. When `false`, the Power BI project is packaged without the `ExchangeRateMonthly` table. | `true` |

> Exchange rate dates are always coupled to `defaults.dates.start/end`. You cannot set FX dates independently. Rates continue for `dates.post_sale_tail_days` after the end, to the end of that month, so late returns have a rate.

> The saved rates (`data/exchange_rates_master/fx_master.parquet`) are official daily rates for 20 currencies from 2000 on. Newer days are downloaded from Yahoo Finance. Without a connection the run continues with a warning and estimates them, as it does for future dates. Estimates are never saved with the real rates, and the next run tries the download again. The Danish krone follows the euro, and the Hong Kong dollar and UAE dirham the US dollar.

---

## Budget

Budget fact tables: yearly and monthly budget forecasts by country and category.
Each budget year starts from the actual sales of the year before. The first year
of the data has none, so its budget is its own sales divided by how far the
next year's budget missed in the same country and category: it misses its
actuals about as much as a later budget does. When the first or second year
of the data is not a whole year, or the data has only one year, the sales of
part of a year cannot be compared with a budget for all of it; the first
budget then misses its actuals by up to 10%. Sales of every product version
count under that version's own category.

| Key | Description | Example |
|-----|-------------|---------|
| `budget.enabled` | Master toggle for budget generation. | `true` |
| `budget.scenarios` | Named scenarios with growth adjustments applied on top of the base forecast. Each scenario produces a separate set of budget rows. | `{ Low: -0.03, Medium: 0.00, High: 0.05 }` |
| `budget.growth_caps` | Upper and lower bounds on computed growth rates. Prevents unrealistic budget swings. | `{ high: 0.30, low: -0.20 }` |
| `budget.weights` | Blending weights for the three growth signal sources. `local` = country-level historical growth. `category` = product category growth. `global` = overall dataset growth. Must sum to 1.0. | `{ local: 0.60, category: 0.30, global: 0.10 }` |
| `budget.default_backcast_growth` | Default growth rate used when insufficient historical data exists for backcasting. | `0.05` |

---

## Inventory Snapshot

Inventory snapshot fact table: periodic stock levels by product and store.

### Core settings

| Key | Description | Example |
|-----|-------------|---------|
| `inventory.enabled` | Master toggle for inventory generation. | `true` |
| `inventory.seed` | Random seed for inventory simulation. | `42` |
| `inventory.grain` | Snapshot frequency. `"monthly"` = one row per product/store/month. `"quarterly"` = one per quarter. Monthly produces ~12x more rows. | `"monthly"` |
| `inventory.partition_by` | Partition columns for deltaparquet output. Set to `null` or `[]` to disable. | `["Year"]` |
| `inventory.abc_filter` | Filter products by ABC classification. `null` = include all classes. `["A", "B"]` = exclude C-class products to reduce output size. | `["A", "B"]` |
| `inventory.write_chunk_rows` | Rows per CSV chunk. Inventory compresses well, so larger chunks are fine. | `3_000_000` |

### Shrinkage

| Key | Description | Example |
|-----|-------------|---------|
| `inventory.shrinkage.enabled` | Enable inventory shrinkage (theft, damage, spoilage). Reduces on-hand quantities by a small percentage each period. | `true` |
| `inventory.shrinkage.rate` | Annual shrinkage rate as a fraction of on-hand stock, spread evenly over the months. Each warehouse's own `TargetShrinkageRatePct` takes precedence; this rate applies only where a warehouse has none. Fragile products shrink 2.5 times as fast. A fraction of a unit is lost as a whole unit with that chance, so small stock points lose their share too. | `0.02` |

### Replenishment

Each month a stock point forecasts demand from the months it has already seen, orders up to a service-level target, and receives orders on time, late or not at all. See [inventory design](INVENTORY_MODEL_DESIGN.md). All keys are optional.

| Key | Description | Default |
|-----|-------------|---------|
| `inventory.forecast.method` | `auto`: Croston-SBA for intermittent demand (a sale less than about every 1.3 months), exponential smoothing otherwise. `ses`, `sba` or `tsb` force one method (`tsb` replaces SBA for intermittent demand). | `auto` |
| `inventory.forecast.alpha` | Smoothing weight of the latest month (0–1). | `0.2` |
| `inventory.forecast.prior_weight_months` | How many months of history the popularity-based starting forecast is worth. A stock point with *n* months of history weighs its own forecast *n*/(*n*+3). | `3` |
| `inventory.service_level` | Chance of no stockout in a month, by ABC class. Higher means more stock and fewer stockouts. | `{ A: 0.97, B: 0.95, C: 0.90 }` |
| `inventory.case_pack.rule` | When orders round up to whole cases (`CasePackQty`): `max_weeks` only when a case is at most `max_weeks` of demand; `always`; `never`; `min_order` orders at least the smaller of a case and `max_weeks` of demand. | `max_weeks` |
| `inventory.case_pack.max_weeks` | Weeks of demand used by `max_weeks` and `min_order`. | `8` |
| `inventory.lead_time` | `fractional` uses `LeadTimeDays` exactly (an order can arrive one month or the next); `whole_months` rounds it. | `fractional` |
| `inventory.order_outcomes` | Share of orders arriving on time and one month late; the rest are missed. `on_time + late` must not exceed 1. | `{ on_time: 0.90, late: 0.08 }` |
| `inventory.seasonality` | `shared` plans with the same seasonality table Sales uses; `none` ignores seasonality. | `shared` |
| `inventory.stocking.pool_below_units_per_month` | Product-warehouse pairs selling less than this (trailing 12 months, reviewed every January) are stocked at one hub warehouse per product and pool instead of locally. `0` stocks every pair locally. | `3.0` |
| `inventory.stocking.pool_scope` | Pool for slow pairs: `continent` (hub = the continent's largest warehouse), `country`, or `product` (one hub across all physical warehouses). The online warehouse is always its own pool. | `continent` |
| `inventory.stocking.activation_demand_months` | A stock point opens once it has demand in this many of the last 12 months. In the first year, the months before the data count with the sales the settings lead to expect, so stock points of products that sell open in the first month. | `3` |
| `inventory.publish_policy_columns` | Add `QuantityOrdered`, `ShortageQuantity`, `ReorderPointQuantity` and `OrderUpToQuantity` to InventorySnapshot (and to the SQL scripts and Power BI project). | `true` |


---

> **SQL identifier casing is chosen at import, not generation.** The generated
> SQL scripts are always PascalCase. When you import a CSV run into SQL Server or
> PostgreSQL you pick `pascal` or `snake` (`snake` lets Postgres query without
> double-quoting), and the importer re-renders the SQL in that case from the
> run's config — the CSV/parquet data files are never touched. See
> [sql-server-import](operations/sql-server-import.md) /
> [postgres-import](operations/postgres-import.md).

---

## Scaling tips

Chart quality and data realism depend on the balance between customers, sales rows, and date range.

### Rules of thumb

- **More customers relative to rows** → spikier, more realistic charts (each customer averages fewer orders, so monthly variation is visible)
- **Fewer customers relative to rows** → smoother, flatter charts (law of large numbers averages out variance)
- **Longer date ranges** → need fewer customers for the same row count (rows spread over more months)
- **Target ~1.5 orders per customer per month**: `customers ≈ sales_rows / months / 1.5`

### Recommended customer counts

For visually interesting charts at ~1.5 orders/customer/month:

| Sales Rows | 3 years (36 mo) | 6 years (72 mo) | 10 years (120 mo) | 20 years (240 mo) |
|---|---|---|---|---|
| 2M | 37K | 19K | 11K | 6K |
| 10M | 185K | 93K | 56K | 28K |
| 20M | 370K | 185K | 111K | 56K |
| 100M | 1.85M | 925K | 555K | 278K |

### Effects on output

| Symptom | Likely cause | Fix |
|---|---|---|
| Charts look "too smooth" / flat | Too few customers relative to rows | Increase `customers` toward the table above |
| Sparse purchase history per customer | Too many customers relative to rows | Decrease `customers`, or increase `sales_rows` |
| Spiky charts with unrealistic gaps | Date range too long for row count | Increase `sales_rows` or narrow the date range |

