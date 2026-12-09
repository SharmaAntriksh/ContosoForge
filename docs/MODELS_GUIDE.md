# Models Reference (`models.yaml`)

For customer snapshots, historical attributes, estimated versus realized values,
and currency/observation-window rules, see [Customer dimensions](CUSTOMER_DIMENSIONS.md).

This file controls product-level sales behavior: units per line, prices, promotions, baskets, company orders, delivery and returns. Unlike `config.yaml` (which controls shape and scale), `models.yaml` controls *how* sales behave at the transaction level.

Business shape (revenue trajectory, customer lifecycle, demand curves) is controlled by the `macro_demand.trend` preset — see [Macro Demand](#macro-demand) below.

> **Note:** `models.yaml` is not overridable via CLI flags. Edit it directly or use the web UI's Models tab.

---

## Macro Demand

Controls the overall demand shape via a **trend preset**. Each preset defines a coherent story across revenue curve, customer lifecycle, and demand behavior.

| Key | Description | Example |
|-----|-------------|---------|
| `macro_demand.trend` | Named preset that controls the business shape. See the preset table below. | `"gradual-growth"` |

### Available presets

**Directional presets** (extend over time):

| Preset | Revenue Shape | Customer Curve |
|--------|--------------|----------------|
| `steady-growth` | Gentle 5%/yr upward line | Stable base, gradual acquisition |
| `strong-growth` | Exponential acceleration | Continuously growing |
| `gradual-growth` | S-curve with dips | Ramp then level off |
| `hockey-stick` | Explosive years 4-6 | Rapid ramp |
| `decline` | Steady erosion | Shrinking (high churn) |
| `new-market-entry` | Near-zero then accelerating | Very slow then ramping |
| `slow-decline` | Gentle ~10%/yr drop | Gradual erosion |
| `plateau` | Growth for 4 years, then flat | Growth then stable |
| `seasonal-with-growth` | Growth + retail seasonality | Growing with seasonal waves |

**Cyclical presets** (repeat every 10 years):

| Preset | Revenue Shape | Customer Curve |
|--------|--------------|----------------|
| `boom-and-bust` | Rapid rise then collapse | Rise then crash |
| `recession-recovery` | U-shape dip | Stable (dip from orders) |
| `seasonal-dominant` | Flat trend, strong seasonal | Flat with seasonal waves |
| `volatile` | Wild year-to-year swings | Flat with noise |
| `double-dip` | Two downturns | Gradual decline |
| `stagnation` | Flat | Nearly flat (no churn) |

`stagnation`, `slow-decline`, `plateau` and `seasonal-dominant` describe revenue: sales volume is lowered as prices rise, so the shape holds at any `pricing.inflation` setting. The other presets describe sales volume, and inflation adds to their revenue. Your own `year_level_factors.values` always set sales volume.

Each preset internally controls: `year_level_factors`, `row_share_of_growth`, `noise_std`, `shock_probability`, `monthly_seasonality`, `early_month_cap`, and embedded `lifecycle` (acquisition curve, churn, customers who exist when the data begins) + `customers` (participation ratios, seasonal spikes) sub-dicts.

### How a trend becomes months and days

- **Growth is gradual.** Each yearly level of a preset is the total of 12 months, counted from the first month of the data. These are calendar years only when the data starts in January. Within the 12 months, sales rise or fall towards the next level, so there is no jump between two years.
- **The season follows the calendar.** Every preset except `stagnation` has a quiet start of the year and a peak in November and December. It is mild in most presets and strong in `seasonal-with-growth` and `seasonal-dominant`. Data that starts in July starts in the middle of the season. Set `macro_demand.seasonality` to `retail`, `mild-retail`, `summer-peak`, `q4-heavy`, `back-to-school`, `flat` or 12 numbers to choose another season.
- **The seed varies the months, not the years.** Another `defaults.seed` gives other good and bad months, while the years keep the levels of the preset. A later end date keeps the shape of the earlier months.
- **Days differ within a month.** Black Friday has about 2.5 to 3 times the orders of the days before it, Cyber Monday about twice, and sales rise towards 23 December. Christmas Day and New Year's Day are very quiet. These days only move sales inside their month (`SALES_BLACK_FRIDAY_LIFTS` and the settings after it in `src/defaults.py`).
- **Buyers follow orders.** More orders bring more buyers, and some buyers order several times in a month. `customers.first_year_pct` in `config.yaml` sets the share of customers who exist when the data begins, in place of the preset's own share.

The old settings `macro_demand.bootstrap_months`, `customers.new_customer_share`, `customers.max_new_fraction_per_month` and `customers.discovery_shape` no longer do anything. Files that still have them work, with a warning.

---

## Quantity

Controls how many units of a product are on an order line. Every line has one unit plus a random number of extra ones. How many depends on the kind of product: people buy several drinks at a time, sometimes two T-shirts, and one refrigerator.

| Key | Description | Example |
|-----|-------------|---------|
| `quantity.base_poisson_lambda` | Extra units of food and drinks, on average. The other kinds of product follow in proportion: care products and paper have half as many, clothing about a fifth, devices and large items almost none (`SHOPPING_KINDS` in `src/defaults.py`). | `1.6` |
| `quantity.min_qty` | Floor clamp on quantity. No order line will have fewer than this many items. | `1` |
| `quantity.max_qty` | Most units a person buys on one line. Companies can buy more. | `8` |
| `quantity.noise_sigma` | Random variation in the expected number of extra units. | `0.12` |
| `quantity.elasticity.price_elasticity` | How much more a cheap product sells per line than an expensive one of the same subcategory. 0 = price makes no difference. | `0.5` |
| `quantity.elasticity.reference_price` | Price that counts as normal. `null` = the median list price of the product's subcategory. | `null` |
| `quantity.elasticity.propensity_strength` | How much more a popular product sells per line. | `0.4` |

The old setting `quantity.max_redraw_attempts` no longer does anything. Files that still have it work, with a warning.

### Monthly factors

Twelve multipliers (Jan-Dec) for the extra units. Values above 1.0 give more units per line in that month, values below 1.0 fewer.

```yaml
quantity.monthly_factors:
  - 0.99    # Jan — post-holiday lull
  - 0.98    # Feb — fewest units per line
  - 1.00    # Mar
  - 1.00    # Apr
  - 1.01    # May
  - 1.02    # Jun — summer buying
  - 1.02    # Jul
  - 1.01    # Aug — back to school
  - 1.00    # Sep
  - 1.03    # Oct — pre-holiday build
  - 1.06    # Nov — Black Friday / holiday peak
  - 1.05    # Dec — holiday season
```

---

## What people buy and where

These rules are part of the generator and have no settings in `models.yaml`. The tables are in `src/defaults.py`.

- **Usual store.** Most people shop in their own city, and about 60% of visits go to the store they always use. Larger stores attract more people. Few orders come from a trip abroad. Orders of one person on one day come from the same store, unless one is for something that store does not carry.
- **Channels.** Only customers with an account order online, and only those who use the app order in it.
- **Store range.** Each type of store sells part of the catalog (`stores.assortment` in `config.yaml`).
- **Needs.** Laptops, refrigerators and furniture are bought again only after a few years. Food and care products are bought often, and then mostly the same products (`SUBCATEGORY_SHOPPING`).
- **Bestsellers.** A fifth of the products makes up almost three quarters of the order lines. `ProductProfile.PopularityScore` decides which (`POPULARITY_SALES_EXPONENT`).
- **Seasons.** Products follow `ProductProfile.SeasonalityProfile`. Winter, summer, spring and school products sell half a year later south of the equator (`SEASONALITY_MONTH_FACTORS`).
- **Gender.** People mostly buy clothes made for their own gender, and sometimes for others (`GENDER_PREFERENCE`).

---

## Basket

| Key | Description | Example |
|-----|-------------|---------|
| `basket.enabled` | When `false`, the products of an order have nothing to do with each other. | `true` |
| `basket.strength` | Share of the lines after the first that come from a subcategory that goes with the first product, such as computer accessories with a laptop (`BASKET_GROUPS` in `src/defaults.py`). | `0.5` |

The old setting `basket.num_themes` no longer does anything. Files that still have it work, with a warning.

---

## Segments

How income and companies change what is bought. These settings never change the number of order lines or who orders.

| Key | Description | Example |
|-----|-------------|---------|
| `segments.income_product_preference.strength` | How strongly people with a high income prefer expensive products. | `0.45` |
| `segments.organization.business_channel_share` | Share of company orders through the business channels. | `0.70` |
| `segments.organization.b2b_channel_share` | Share of those through B2B; the others go through a partner. | `0.70` |
| `segments.organization.quantity_multiplier` | Units per line of a middle-sized company, compared with a person. | `4.0` |
| `segments.organization.company_scale_strength` | How much more large companies buy. 2.2 = the largest buys about 9 times as much per line as the smallest (e^2.2). | `2.2` |
| `segments.organization.procurement_strength` | How much more companies buy at a time when they order rarely. | `0.3` |
| `segments.organization.category_strength` | How strongly the industry decides which categories a company buys. | `0.55` |

---

## Pricing

Controls how prices change over time and how they look. Three sub-systems work together: inflation, markdown discounts, and appearance (price points).

`UnitPrice`, `UnitCost`, `NetPrice`, and `DiscountAmount` are per-unit sales
measures. Promotion `DiscountPct` is the nominal target; the realized discount
can be smaller when margin or minimum-price constraints apply. See
[Analytical semantics](ANALYTICAL_SEMANTICS.md) for aggregation contracts.

### Inflation

A product starts at its `ListPrice` and keeps its price for months. 65% of the products change their price once a year and 35% twice, each in its own months (`PRICE_CHANGE_INTERVALS` in `src/defaults.py`). At a change the price catches up with inflation. All sales of a product in a month have the same `UnitPrice`.

| Key | Description | Example |
|-----|-------------|---------|
| `pricing.inflation.annual_rate` | Inflation per year. 0.03 = a product of $100 costs about $103 a year later and $116 after five years. | `0.03` |
| `pricing.inflation.month_volatility_sigma` | How much a price change differs from inflation. High values also make some prices fall. | `0.008` |
| `pricing.inflation.factor_clip` | `[min, max]` bounds on the cumulative inflation factor. `[1.00, 3.00]` = prices can triple but never drop below the list price. With a low maximum, prices stop rising in long datasets. Must be two numbers, with a maximum above 0. | `[1.00, 3.00]` |
| `pricing.inflation.volatility_seed` | Random seed for inflation noise. Another seed lets products change their prices in other months. | `123` |

With product history on (`products.scd2`), prices come from the versions in the Products table instead.

### Markdown

Controls discount amounts applied to individual sales transactions. Only lines with a promotion get a discount: they get exactly the promotion's `DiscountPct`, to the cent, unless one of the limits below stops it (19% off 289.99 is 55.10). The ladder sets discount depths for callers that have no promotion depth.

| Key | Description | Example |
|-----|-------------|---------|
| `pricing.markdown.enabled` | Master toggle for markdowns. When `false`, all sales are at full price (DiscountAmount = 0). | `true` |
| `pricing.markdown.max_pct_of_price` | Maximum discount as a fraction of unit price. 0.40 = discounts can't exceed 40% off. Promotions offer up to 40% whatever this setting, so with a lower one sales give less than `Promotions.DiscountPct`. | `0.40` |
| `pricing.markdown.min_net_price` | Floor on the net price after discount. Prevents items from being sold for less than this amount. | `0.01` |
| `pricing.markdown.allow_negative_margin` | When `false`, discounts are clamped so that `NetPrice` never drops below `UnitCost`. Prevents selling at a loss. | `false` |

#### Discount ladder

A weighted list of discount tiers. Each sale randomly picks one tier based on the weights. Weights must sum to 1.0.

```yaml
pricing.markdown.ladder:
  - { kind: none, value: 0.0,   weight: 0.55 }   # 55% of sales: no discount
  - { kind: pct,  value: 0.05,  weight: 0.14 }   # 14% of sales: 5% off
  - { kind: pct,  value: 0.10,  weight: 0.13 }   # 13% of sales: 10% off
  - { kind: pct,  value: 0.15,  weight: 0.08 }   #  8% of sales: 15% off
  - { kind: pct,  value: 0.20,  weight: 0.05 }   #  5% of sales: 20% off
  - { kind: pct,  value: 0.25,  weight: 0.03 }   #  3% of sales: 25% off
  - { kind: pct,  value: 0.30,  weight: 0.02 }   #  2% of sales: 30% off
```

- `kind: none` — no discount applied
- `kind: pct` — percentage discount (value is the fraction, e.g., 0.10 = 10% off)

### Appearance

Controls how prices are rounded and snapped to look realistic. Without this, prices would have arbitrary decimal values (e.g., $47.3291). With appearance rules, they snap to values like $47.99 or $45.00.

| Key | Description | Example |
|-----|-------------|---------|
| `pricing.appearance.enabled` | Master toggle. When `false`, prices keep their raw calculated values without any rounding or snapping. | `true` |

Each price column (`unit_price`, `unit_cost`, `discount`) has its own appearance rules:

#### Rounding

| Key | Description | Options |
|-----|-------------|---------|
| `rounding` | How to round the price before applying the ending. | `floor` (round down), `nearest` (round to nearest) |

#### Endings

Defines the decimal portion of the final price. A weighted list — with more than one ending, each product gets one and keeps it.

```yaml
endings:
  - { value: 0.99, weight: 1.0 }   # all prices end in .99 (e.g., $49.99)
```

Common endings: `0.99` (psychological pricing), `0.00` (clean prices), `0.95`, `0.49`.

#### Price bands

Controls the step size for rounding based on the price magnitude. Cheaper items get finer rounding; expensive items get coarser rounding.

```yaml
bands:
  - { max: 10,   step: 0.10 } # up to $10: $1.29, $2.49, ...
  - { max: 100,  step: 1 }    # $10-$100: round to nearest $1
  - { max: 500,  step: 5 }    # $100-$500: round to nearest $5
  - { max: 2000, step: 10 }   # $500-$2000: round to nearest $10
  - { max: 5000, step: 25 }   # $2000-$5000: round to nearest $25
  - { max: 1e18, step: 50 }   # above $5000: round to nearest $50
```

With a step under 1, only the part of the ending that fits the step is used: step `0.10` with ending `0.99` gives prices ending in 9 cents. Keep small steps for low prices, or cheap items round to the same few values. Costs and discounts have their own low bands for the same reason. The discount bands only apply to discounts from the ladder. Such a discount smaller than its step stays in cents instead of rounding to zero, and a cost stays in cents when rounding would take too much of the margin.

> **Important:** If you change appearance rules, run `--regen-dimensions products` to sync product dimension prices. Both the product dimension and sales-time pricing use the same price grid.

---

## Promotions

`models.promotions` shapes how sales pick among eligible promotions. `salience`
weights make some promotion types more likely to be picked when several are
active.

### Assignment rules

Each order carries at most one promotion. These keys sit directly under
`models.promotions`.

| Key | Meaning | Default |
|---|---|---|
| `precedence` | How an order picks among eligible promotions. `tiers`: holiday and flash events beat seasonal, clearance and limited campaigns, which beat volume, bundle, loyalty and new-customer offers; ties are picked by salience. `salience`: salience only. `deepest`: the deepest discount. | `tiers` |
| `redemption.loyalty` | Share of eligible orders (loyalty members) that use a Loyalty Exclusive offer. | `0.5` |
| `redemption.new_customer` | Share of eligible orders (customers inside their new-customer window) that use a New Customer offer. | `0.7` |
| `order_conditions.volume_min_units` | Units an order needs for a Volume Discount. | `10` |
| `order_conditions.bundle_min_lines` | Lines an order needs for a Bundle Deal. | `2` |

With `pricing.markdown` enabled, discounts are always reconciled with
promotions: only promoted lines carry a `DiscountAmount`, so a line without a
promotion is always sold at full price.

---

## Brand Popularity

The old settings under `brand_popularity` no longer do anything. Files that still have them work, with a warning. Which categories, brands and colors are popular changes over time with the trend.

---

## Fulfillment

When orders arrive, and how that affects returns.

- Purchases in a store or at a kiosk are taken along: `DueDate` and `DeliveryDate` equal `OrderDate`. Large items, such as furniture and refrigerators, are delivered to the home in 3 to 7 days.
- Downloads arrive at once.
- Everything else is shipped, and arrives after at least one day.

The shares below are shares of shipped lines. With the default settings, 5% of all orders have a late line.

| Key | Description | Example |
|-----|-------------|---------|
| `fulfillment.enabled` | When `false`, everything arrives on its due date. | `true` |
| `fulfillment.p_early` | Share of lines delivered early. | `0.10` |
| `fulfillment.p_delayed` | Share of lines delivered late. | `0.08` |
| `fulfillment.delay_min`, `delay_mode`, `delay_max` | Shortest, most common and longest delay in days. | `1`, `3`, `10` |
| `fulfillment.return_prob_boost` | How much more often lines with delivery problems are returned. | `1.0` |
| `fulfillment.return_lag_shorten` | How much sooner they are returned. | `0.5` |

---

## Returns

Controls the return reason distribution, timing, and quantity behavior. The overall return rate is set in `config.yaml` (`returns.return_rate`); this section controls the *characteristics* of those returns.

Some rules are fixed in `src/defaults.py` and keep the overall rate unchanged:

- Lines ordered online, in the app, on a marketplace or through social media come back about twice as often as lines bought in a store or at a kiosk; call-center orders 1.5 times as often, and company (B2B) orders about half as often (`RETURN_RATE_BY_CHANNEL`).
- Downloads come back about a seventh as often as other products (`RETURN_RATE_DOWNLOAD_FACTOR`).
- Orders placed from 15 November to 24 December are returned 1.3 times as often, and 60% of their returns wait until after Christmas, from 26 December over the next 24 days (`RETURN_HOLIDAY_*`, `RETURN_GIFT_*`), but never later than `returns.max_days_after_sale` after delivery. January has the most returns of the year.
- The share of lines returned stays `returns.return_rate`, also when a high rate gives some lines a chance of 100%.
- No return is dated after the customer's `CustomerEndDate` or on or after the `ClosingDate` of the store of the sale; such returns are left out.

| Key | Description | Example |
|-----|-------------|---------|
| `returns.enabled` | Master toggle for the returns model. When `false`, returns use default reason distribution. | `true` |

### Reasons

A weighted list of return reasons. Each returned line picks one reason based on the weights; when the line comes back over several days, every event keeps that reason. Weights must sum to 1.0. Labels and categories are defined in `defaults.py` — only the `key` and `weight` are set here.

```yaml
returns.reasons:
  - { key: 1, weight: 0.20 }   # Defective (Quality)
  - { key: 2, weight: 0.12 }   # Damaged in shipping (Logistics)
  - { key: 3, weight: 0.14 }   # Wrong item (Fulfillment)
  - { key: 4, weight: 0.10 }   # Not as described (Customer)
  - { key: 5, weight: 0.14 }   # No longer needed (Customer)
  - { key: 6, weight: 0.08 }   # Late delivery (Logistics)
  - { key: 7, weight: 0.07 }   # Better price found (Customer)
  - { key: 8, weight: 0.15 }   # Other (Other)
```

- `key` — integer key written to the `ReturnReasonKey` column (joins to the `ReturnReason` dimension)
- `weight` — relative selection weight among eligible reasons. `Late delivery`
  applies only when the returned line's delivery date is after its due date.
  `Damaged in shipping` applies only to lines that were shipped, also when they
  were on time. If eligible reasons have no
  positive weight, the sampler assigns `Other`.

### Return timing

Controls the delay between the line's delivery date and the return date.

| Key | Description | Example |
|-----|-------------|---------|
| `returns.lag_days.distribution` | Statistical distribution for the return delay. `"triangular"` produces a realistic right-skewed shape (most returns happen quickly, a long tail of late returns). | `"triangular"` |
| `returns.lag_days.mode` | Mode (peak) of the triangular distribution in days. 7 = most returns happen about a week after purchase. The min/max bounds come from `config.yaml` (`returns.min_days_after_sale` / `returns.max_days_after_sale`). | `7` |
| `returns.lag_days.split_min_gap` | Minimum days between split return events when a return is spread across multiple shipments. | `3` |
| `returns.lag_days.split_max_gap` | Maximum days between split return events. | `20` |

### Return quantity

| Key | Description | Example |
|-----|-------------|---------|
| `returns.quantity.full_line_probability` | Probability that a return covers the full quantity of the original order line. 0.85 = 85% of returns are full-line returns; 15% are partial returns (random fraction of the original quantity). | `0.85` |
| `returns.quantity.split_return_rate` | Fraction of returns that are split across multiple return events (e.g., customer returns items in separate shipments). | `0.20` |
| `returns.quantity.max_splits` | Maximum number of return events per original order line when a return is split. | `3` |
