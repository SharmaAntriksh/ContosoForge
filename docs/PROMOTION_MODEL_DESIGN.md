# Planned-calendar promotion model: design

Design for [roadmap](GENERATOR_REALISM_ROADMAP.md) Phase 4a. It chooses how the
opt-in `planned_calendar` promotion model works before any generator code is
written (Phase 4b). The legacy model is unchanged and stays the default.

Status: approved 2026-12-03. Every recommendation (marked **Recommended**) was
accepted, including all the decisions listed at the end; Phase 4b implements them.

> **Update (Phase 6 follow-up): the legacy model was removed.** The planned
> calendar is now the only promotion model. There is no `promotions.model`
> switch and no `count_basis`: rates are always per year, set in
> `promotions.annual_rates`, and the other keys sit directly under
> `promotions:` (see [CONFIG_GUIDE](CONFIG_GUIDE.md)). `PromotionCategoryScope`
> is always published, and `--promotions N` sets campaign promotions per year.
> This document is kept as the design record: "legacy" below means the retired
> bucket generator, whose code and prototype scripts are in the git history at
> tag `legacy-models-archive` (commit `0335a17`); the prototype results are archived in
> `docs/realism/results/legacy/`.

> **Update (December 2026 review): real holiday dates.** Holiday sales follow the
> real date of Easter, Black Friday and Diwali, run in channels that fit them,
> and Diwali only in India (`PromotionCountry`). No promotion is deeper than the
> 40% that sales can give, seasonal events stay in their season, and date jitter
> only shortens a sale. The calendar is planned for whole years and then cut to
> the data. Dates, depths and figures below describe the first version; the
> current rules are in [Analytical semantics](ANALYTICAL_SEMANTICS.md#calendar-and-assignment).

## Summary

The roadmap expected persistent holidays to be the main fix. They are not
enough. Most of the year-to-year swing comes from offers that exist in some
years and not others (the quarter-long volume offer, the new-customer window)
and from the two long holidays, Back-to-School and Diwali, which run storewide
for six weeks or more. The recommended model therefore also runs volume and
new-customer offers as year-round programmes and scopes long and seasonal
events to a few categories. The discount rate then **falls** instead of rising
to the 8.2% the roadmap forecast for seed 42.

| Reference run (seed 42, full catalog, 1M rows, 2021–2025), 13 promotion seeds | Legacy | Recommended (`P8`) |
|---|---|---|
| Discount rate, seed 42 | 6.6% | 6.0% |
| Discount rate across seeds: median (range) | 9.5% (6.6–10.2%) | 6.1% (4.5–7.1%) |
| Spread across seeds | 3.7 points | 2.5 points (0.70 of legacy) |
| Within-run year range: median / worst | 4.5 / 9.5 points | 1.5 / 3.3 points |
| Worst year-to-year change in discounted share of lines | 53.6 points | 9.9 points |
| Orders with more than one eligible promotion, seed 42 | 11.4% | 4.1% |
| Categories meeting target gross margin (median of 16) | 0 | 9 |
| 2-year run (2024–2025, 1M rows): median rate | 13.0% | 6.9% |
| Effect of a promotion-only change on other facts | Moves every Sales column, Inventory pairs, Returns rows, Complaints, Wishlists and Budget rows when the draw count changes | None by construction: promotion draws are counter-based |

The recommended model:

- draws each holiday's depth, channel scope and (for Back-to-School and Diwali)
  a 4-category product scope once per run, with ±3 points of yearly depth
  jitter, a 5% yearly chance of a channel change and ±3 days on the dates;
- places other promotions from explicit annual rates, allocated
  systematically so every year gets its share and a year does not depend on
  the horizon; `count_basis` must be stated before legacy totals are used;
- runs volume and new-customer offers as always-on programmes;
- scopes seasonal campaigns to 4 categories and clearance to 2 slow-selling
  categories;
- picks one promotion per order by precedence tier (event > campaign >
  targeted), with redemption rates and order conditions for coupon-like offers;
- draws everything from keyed generators and `hash_u01`, never from the chunk
  random stream.

## Evidence

`scripts/realism/promotion_calendar_prototype.py` keeps a run's sales lines
(order, date, channel, customer, product, quantity, list price and cost) and
replaces only the promotions. For each variant and each of 13 promotion seeds
(42 and 1–12) it builds a calendar, assigns at most one promotion per order,
recomputes the discount with the `build_prices` formula and scores the result.
Promotions have no causal effect on quantities, rows or customers (there is
no promotional lift). Legacy does reshuffle them through the shared random
stream (see the downstream check below), but the planned model removes that
side effect, so a replay on fixed lines measures how the planned model will
behave. Results are in
[realism results](realism/README.md) (`promotion_calendar_prototype_*`).

The replay was checked three ways:

- The legacy calendar regenerates identically from `generate_promotions_catalog`
  with the run's seed.
- The discount formula applied to the published `PromotionKey` reproduces the
  published discount exactly (`PUBF` = `PUB`).
- The legacy rule replayed with the prototype's hashed pick (`LEG`) matches
  the published seed-42 discount rate to within 0.004 points at both horizons
  (6.561% vs 6.565%; 12.399% vs 12.403%). Across the 12 other seeds it stays
  within 0.04 points of the stored sensitivity matrix (P group), and each
  year's rate within 0.11 points.

All monetary ratios are nominal, summed across currencies, as in the rest of
the realism results. "Year range" is the gap between a run's highest and lowest
full-year discount rate. "Discounted share" is the share of sales lines with a
non-zero discount; its year-to-year change is the tier-3 promoted-share band.

### Reference run, step by step

Each row adds one change to the row it names (`K2` is `K1` with depth jitter
±3 points, channel change 15% and ±3 days, using legacy placement of
non-holiday promotions). Rates are nominal discount ÷ gross sales over the
whole run.

| Variant | Change | Rate, seed 42 | Rate across seeds: median (min–max) | Spread (pts) | Year range: median / worst (pts) | Worst yearly change in discounted share (pts) | Discounted lines, seed 42 | Categories meeting margin (median of 16) |
|---|---|---|---|---|---|---|---|---|
| `LEG` | Legacy calendar and rule | 6.6% | 9.5% (6.6–10.2%) | 3.7 | 4.5 / 9.5 | 53.6 | 39% | 0 |
| `K1` | Persistent holidays, no yearly variation | 11.2% | 9.3% (5.8–11.7%) | 5.9 | 3.6 / 4.9 | 38.0 | 58% | 0 |
| `K3` | `K2` + legacy totals stratified across years | 12.0% | 9.4% (5.3–12.0%) | 6.7 | 4.4 / 6.6 | 35.2 | 61% | 0 |
| `K4` | `K2` + annual rates (reference counts ÷ 5) | 12.1% | 9.3% (5.7–12.1%) | 6.4 | 4.0 / 6.5 | 38.3 | 62% | 0 |
| `K4c` | `K4` without yearly variation | 11.4% | 9.3% (5.4–11.7%) | 6.3 | 3.1 / 6.0 | 36.1 | 61% | 0 |
| `R1` | `K4` + precedence tiers | 13.0% | 9.5% (5.9–13.0%) | 7.2 | 3.7 / 6.3 | 38.3 | 62% | 0 |
| `R2` | `K4` + deepest offer wins | 13.1% | 9.5% (6.0–13.1%) | 7.1 | 3.6 / 6.6 | 38.3 | 62% | 0 |
| `R3` | `R1` + redemption and order conditions (volume ≥ 6 units) | 12.7% | 9.1% (5.3–12.7%) | 7.3 | 3.5 / 5.7 | 31.5 | 59% | 1 |
| `R4` | `R3` + seasonal and clearance scope | 10.8% | 7.8% (4.4–10.8%) | 6.3 | 2.5 / 5.6 | 21.1 | 50% | 3 |
| `P1` | `R3` + volume and new-customer programmes (volume ≥ 10 units) | 12.9% | 10.1% (7.2–12.9%) | 5.7 | 2.7 / 5.2 | 20.7 | 61% | 0 |
| `P2` | `P1` + seasonal and clearance scope | 11.0% | 8.4% (6.0–11.0%) | 5.0 | 2.2 / 4.2 | 18.3 | 52% | 1 |
| `P5` | `P2` with channel change 5% | 10.6% | 8.1% (6.1–11.1%) | 5.0 | 1.5 / 2.9 | 17.9 | 51% | 3 |
| `P6` | `P2` without channel change | 10.4% | 8.1% (5.7–11.1%) | 5.4 | 1.5 / 2.9 | 9.1 | 50% | 3 |
| **`P8`** | `P5` + Back-to-School and Diwali as 4-category events | 6.0% | 6.1% (4.5–7.1%) | 2.5 | 1.5 / 3.3 | 9.9 | 31% | 9 |
| `P9` | `P8` without channel change | 5.9% | 6.0% (4.4–7.1%) | 2.7 | 1.5 / 3.3 | 9.9 | 31% | 9 |
| `P10` | `P8` with the legacy salience pick | 6.0% | 6.0% (4.5–6.9%) | 2.3 | 1.4 / 3.5 | 10.3 | 32% | 9 |
| `P11` | `P8` on `count_basis: total` | 6.0% | 6.0% (4.3–7.1%) | 2.8 | 1.5 / 3.2 | 10.5 | 31% | 9 |

The full set (including `K2`, `K4a`/`K4b` jitter sizes, `K5`, `R5`, `P3`, `P4`
and `P7`) is in `promotion_calendar_prototype_reference.csv`. Seed 42 is the
lowest of the 13 legacy schedules, which is why most planned variants raise its
rate while leaving the median where it was.

Under `P8`, seed 42's yearly rates are 7.6%, 6.4%, 5.8%, 4.6% and 6.6%
(legacy: 8.2%, 9.5%, 4.8%, 3.6%, 8.0%). The gentle decline to 2024 is the
new-customer programme: the share of lines from customers in their first three
months falls as the customer base matures. Across seeds (median), holidays carry
53% of the discount, the volume programme 17% and the new-customer programme
12%.

### Two-year horizon

Same configuration with `defaults.dates.start` 2024-01-01 (the matrix run D3).

| Variant | Rate, seed 42 | Rate across seeds: median (min–max) | Spread (pts) | Year range: median / worst (pts) | Worst yearly change in discounted share (pts) | Categories meeting margin (median) |
|---|---|---|---|---|---|---|
| `LEG` | 12.4% | 13.0% (8.7–14.9%) | 6.2 | 1.7 / 3.9 | 26.3 | 0 |
| `K3` (totals stratified) | 15.2% | 12.3% (9.8–15.2%) | 5.3 | 2.2 / 6.5 | 42.3 | 0 |
| `K4` (annual rates) | 13.0% | 9.0% (5.5–13.3%) | 7.8 | 2.1 / 6.1 | 33.0 | 0 |
| **`P8`** | 7.2% | 6.9% (4.4–8.2%) | 3.8 | 1.3 / 2.8 | 14.7 | 9 |
| `P11` (`count_basis: total`) | 8.2% | 7.6% (5.8–9.0%) | 3.3 | 1.5 / 3.2 | 17.3 | 5 |

Annual rates remove the horizon effect: the median rate is 6.9% over two years
against 6.1% over five, where legacy goes from 9.5% to 13.0% (and seed 42 from
6.6% to 12.4%). The remaining gap is the new-customer programme (23% of the
discount over two years against 12% over five): every customer of a 2-year
dataset is new in its first year. That is a property of the data, not of the
calendar. On `count_basis: total` the five-year counts are packed into two
years and the rate rises to 7.6%, which is the legacy meaning of the counts.

### Downstream check (legacy generator)

The tool rewrote the reference run's promotions file, reran only Sales and
compared every fact with the original:

| Change | Draws from the chunk stream | Columns or rows that changed |
|---|---|---|
| Holiday depth held at its first year | Same count | Sales `PromotionKey`, `DiscountAmount`, `NetPrice`; Returns `ReturnNetPrice`; Budget amounts and quantities. Inventory, Complaints and Wishlists identical |
| Holiday depth and channel held | Different count | All 20 Sales columns, including `OrderNumber`, `CustomerKey`, `ProductKey`, `StoreKey`, `EmployeeKey` and `Quantity` (row count unchanged); Returns rows differ by 71, Inventory rows by 9,901 (about 240 product-warehouse pairs), Budget row counts too; Complaints and Wishlists values change |

`PromotionKey` moves in the depth-only case because the salience weights depend
on depth. Everything else in the second case moves because the chunk stream is
shifted: `_assign_salespersons` and `build_extra_columns` draw from it after
promotions in the same month, and every later month draws its order dates,
customers, stores, products and channels from it. This confirms the roadmap's
suspicion and is why the planned model must not touch that stream.

### Findings that change the roadmap

- **Holiday persistence is not the main lever.** `K1`–`K4` cut the worst year
  range from 9.5 to about 5–6.5 points, but the discounted share still swings
  35–40 points between years. Programmes (`P1`) and category scope (`R4`,
  `P2`) bring it to about 20 points. Category events for the long holidays
  (`P8`) bring it under 10.
- **The discount rate falls.** The roadmap expected seed 42 to rise to about
  8.2% and margin attainment to fall from 7 to 2 categories. With `P8` the
  rate is 6.0% for seed 42 and the median across seeds drops from 9.5% to
  6.1%; the median number of categories meeting target margin rises from 0 to
  9 (seed 42: 7 → 6). Phase 6 should expect better, not worse, margin
  attainment.
- **Assignment is per order, not per line.** `PromotionKey` is an order-header
  column, so redemption is drawn per order and category scope decides which
  lines of the promoted order are discounted.
- **Precedence barely matters.** Tiers, salience and deepest-wins differ by
  under 0.1 points of median rate (`P8`, `P10`; `R1`, `R2`). The choice is about
  explainability.
- **Clearance almost disappears** when scoped to two slow categories: 0.8% of
  the discount under `P8`, against 5–9% under legacy. The slow categories sell
  little. See decision 5.

## Design

### 1. Holidays: persistent strategy, moderate yearly variation

Each holiday draws a base depth (uniform in its legacy range), a channel scope
and, for category events, a product scope **once per run**. Each year then
applies:

- depth jitter of ±3 points around the base, clipped to the holiday's range;
- a 5% chance of a different channel scope that year;
- boundary jitter of ±3 days, limited to a quarter of the event's length so
  Black Friday and Cyber Monday keep their shape (unbounded jitter dropped
  them in some years).

**Recommended:** these values (`P8`). Within the recommended model, dropping
the channel change (`P9`) leaves the year range unchanged. On the earlier `K4`
calendar, ±5 points and a 25% channel change widened the median year range
from 4.0 to 5.4 points, and ±2 points with 10% narrowed it to 3.5. The channel
change is kept small because a channel switch on a long holiday is the largest
single-year effect the model can produce.

### 2. Non-holiday frequencies and `count_basis`

The planned model never reads `scale.promotions` as annual frequencies.
`promotions.planned_calendar.count_basis` has no default and must be stated:

- `annual`: per-year rates from `annual_rates` (defaults in `src/defaults.py`
  are the reference counts ÷ 5: seasonal 2.2, clearance 0.8, limited 1.0,
  flash 1.2, loyalty 0.6, bundle 0.6). A year's count comes from systematic
  allocation on a fixed time axis: the expected cumulative count grows at the
  annual rate from 2000-01-01, shifted by a phase drawn once per seed and type,
  and a year gets the number of whole units crossed inside its window. A full
  year gets floor or ceil of the rate, the long-run mean is exact, and a year's
  promotions do not depend on the length of the horizon.
- `total`: `scale.promotions` counts spread over the horizon by largest-remainder
  allocation in proportion to each year's days. This keeps the legacy meaning
  (a 2-year run is more promotional than a 5-year run) but removes the
  random-year clustering.

Each promotion's placement within its year is drawn from a generator keyed on
(seed, type, year, sequence), so adding a year never moves another year's
promotions.

**Recommended:** `annual` for new datasets; `total` for reproducing a legacy
dataset's promotion volume with the planned calendar.

### 3. Always-on programmes

Volume and New Customer offers run as **programmes**: one promotion per year
covering the whole year, with a channel scope and base depth drawn once per
run and the same ±3-point yearly depth jitter. Under legacy placement a
quarter-long volume offer and the new-customer window exist in some years and
not others, and they were the largest source of year-to-year swings in the
promoted share. A programme is also how retailers run these offers.

### 4. Category scope

| Type | Scope | Rationale |
|---|---|---|
| Seasonal | 4 categories, uniform | A seasonal campaign is a themed range, not storewide |
| Clearance | 2 categories, weighted toward slow sellers (1 ÷ mean `PopularityScore`) | Clearance targets the stock that is not moving; the link to aged inventory waits for Phase 3b |
| Back-to-School, Diwali | 4 categories, drawn once per run | Long events (1.5 and 2.5 months) that are storewide today and dominate their years |
| Other holidays, Limited, Flash, Loyalty, Bundle, programmes | All categories | Short or customer-targeted offers |

An order is eligible for a scoped promotion when at least one of its lines is
in scope. Lines outside the scope keep the order's `PromotionKey` (it is an
order-header column) and get no discount.

### 5. Eligibility and precedence

The legacy channel and audience rules stay:

- `PromotionCategory` Store → physical channels, Online → digital channels,
  Region → all channels. **Recommended:** keep the column and value names
  (renaming breaks published schemas) and document Region as "all channels" in
  `ANALYTICAL_SEMANTICS.md`.
- Business and assisted channels get only all-channel promotions.
- Loyalty Exclusive needs `LoyaltyTierKey > 0`; New Customer needs the order
  within `promotions.new_customer_window_months` of the customer's first start.

Among the eligible promotions the order gets the one in the highest
**precedence tier** (event > campaign > targeted offer), then a
salience-weighted pick within the tier as today:

| Tier | Types |
|---|---|
| 3 (event) | Holiday, Flash |
| 2 (campaign) | Seasonal, Clearance, Limited |
| 1 (targeted) | Volume, Bundle, Loyalty, New Customer |

No stacking: one promotion per order. **Recommended:** tiers. Precedence barely
moves the aggregates (`P8` and `P10` differ by 0.03 points of median rate), and
tiers make the result explainable ("the holiday beat the loyalty offer").
Deepest-offer-wins gives similar aggregates (`R2`) but is harder to explain
once category scope applies.

### 6. Redemption and order conditions

Storewide events and campaigns keep full participation of eligible orders.
Coupon-like offers get a redemption probability, drawn **per order and
promotion** with `hash_u01`:

| Type | Condition |
|---|---|
| Loyalty Exclusive | Redeemed by 50% of eligible orders |
| New Customer | Redeemed by 70% of eligible orders (replaces the legacy force-assignment) |
| Volume Discount | Order of at least 10 units |
| Bundle Deal | Order of at least 2 lines |

The roadmap proposed a per-line draw; it must be per order because
`PromotionKey` is an order-header column (`OrderHeader` in the `sales_order`
output, with `FK_OrderHeader_Promotions`).

### 7. Realized discount

Set in `build_prices`: `DiscountPct` is the nominal depth;
the per-unit discount is `min(DiscountPct, 0.40) × UnitPrice`, capped to keep
one cent of margin, and rounded to the cent. Out-of-scope lines
pass a depth of 0. Product taxonomy targets such as `MaxDiscountPct` stay
descriptive and are not read.

### 8. Random stream (roadmap open decision 4)

Legacy promotion selection draws from the chunk generator in
`build_chunk_table`, which is shared with everything assigned after it in the
same month (salesperson, extra columns) and with every later month's order
dates, customers, stores, products and channels. The number of draws depends
on how many orders have an eligible promotion, so a promotion-only change
moves those columns. Quantities and prices are already hash-based on order and
line numbers; Returns and Complaints use their own generators.

The planned model uses no chunk generator:

- the calendar uses generators keyed on (seed, type, year, sequence);
- the redemption draw is `hash_u01(salt, OrderNumber, PromotionKey)`;
- the pick within the top tier is `hash_u01(salt, OrderNumber)`.

A promotion-only change then moves only `PromotionKey`, `DiscountAmount`,
`NetPrice` and amounts derived from them, and the assignment is identical for
any worker count or chunk size. The downstream check above shows what this
prevents; tier 2 in 4b tests it on the planned model.

When order columns were omitted the generator had no order identifiers, so
there was nothing stable to hash on. That option has since been removed: order
identifiers are always generated, which Returns and Complaints also rely on.

## Published columns

The Promotions table keeps its columns and meaning. Category scope is new
information an analyst needs to explain an order with a promotion on some lines
and not others. Options:

| Option | Shape | Effect |
|---|---|---|
| A (**Recommended**) | Bridge `PromotionCategoryScope (PromotionKey, CategoryKey)`, written only for the planned model, one row per scoped promotion and category | Star-schema friendly; legacy output unchanged |
| B | Text column `ScopeCategories` on Promotions for both models | Changes the legacy Promotions file and fingerprint |
| C | Not published | Out-of-scope lines with a promotion and no discount look like a data error |

Sales columns are unchanged. One semantic change is documented: under the
planned model a line can carry a `PromotionKey` with `DiscountAmount = 0`
(outside the promotion's scope). Legacy already allows a zero discount when the
margin cap binds.

## Configuration

```yaml
promotions:                              # config.yaml
  model: legacy                          # legacy | planned_calendar
  new_customer_window_months: 3
  planned_calendar:
    count_basis: annual                  # required: annual | total
    annual_rates: { seasonal: 2.2, clearance: 0.8, limited: 1.0, flash: 1.2, loyalty: 0.6, bundle: 0.6 }
    programmes: [volume, new_customer]
    holidays: { depth_jitter: 0.03, channel_change: 0.05, boundary_jitter_days: 3,
                category_events: { Back-to-School: 4, Diwali: 4 } }
    scope: { seasonal_categories: 4, clearance_categories: 2 }
```

```yaml
models:                                  # models.yaml
  promotions:
    beta: 3.0
    max_weight_ratio: 12.0
    planned:                             # read only by planned_calendar
      precedence: tiers                  # tiers | salience | deepest
      redemption: { loyalty: 0.5, new_customer: 0.7 }
      order_conditions: { volume_min_units: 10, bundle_min_lines: 2 }
```

The calendar belongs in `config.yaml` because it is the shape of the dataset and
sets the promotions dimension's version key. Assignment behavior belongs in
`models.yaml` beside `beta`. `scale.promotions` keeps its legacy meaning and is
read by the planned model only with `count_basis: total`. Setting
`model: planned_calendar` without `count_basis` is a `ConfigError`.

## Architecture

- `src/dimensions/promotions.py`: `generate_planned_calendar` beside
  `generate_promotions_catalog`, dispatched on `promotions.model`. The version
  key includes the model and the `planned_calendar` section, so a cached
  dimension rebuilds when either changes. The scope bridge is written in the
  same step.
- `src/facts/sales/sales_logic/core/promotions.py`: a counter-based
  `assign_planned_promotions` (eligibility matrix per order, scope reduced over
  the order's lines, redemption, tiers, hashed pick). `chunk_builder.py`
  dispatches on the model; the planned path never receives the chunk `rng`, so
  the legacy path and its draw sequence are untouched.
- The planned assignment runs **after quantities** (it needs order units).
  Quantities are hash-based and do not depend on the promotion, so moving the
  step changes nothing else. `_apply_new_customer_promo` is not called; the
  audience rule and redemption replace it.
- Worker state: tier, redemption, order conditions and a category × promotion
  scope matrix are small arrays bound once per worker with the existing
  promotion arrays.
- `build_prices` receives a per-line depth of 0 for out-of-scope lines.
- Performance: the prototype assigns 1M lines in about 1 s per calendar
  in vectorized NumPy, comparable with the legacy step; calendar generation is
  under 0.1 s.

## Acceptance criteria for 4b (amended)

| Tier | Check |
|---|---|
| 1 | Every order with a promotion has it active on the order date, passes the channel, audience and order conditions, and has at least one line in scope; one `PromotionKey` per order (header consistency holds); lines outside scope have `DiscountAmount = 0`; no discount without a promotion; `DiscountAmount ≤ 0.40 × UnitPrice` and margin stays positive; scope bridge keys resolve |
| 2 | Identical Sales for 1 and 4 workers and two chunk sizes; under the annual basis, a year's promotions are identical for 2- and 5-year horizons; a promotion-only change (for example a holiday channel) moves only `PromotionKey`, `DiscountAmount`, `NetPrice`, `ReturnNetPrice`, Budget amounts and customer value aggregates; Inventory, Returns selection, Complaints and Wishlists unchanged; legacy Promotions and Sales fingerprints unchanged |
| 3 (provisional) | Every full year's discount rate 3–12% at the reference and at a 2-year horizon (`P8` across 13 seeds: 3.5–8.6% and 3.4–9.2%); within-run year range under 5 points; year-to-year change in discounted share under 15 points (`P8`: worst 9.9 at the reference, 14.7 over two years) |
| 5 | Across-seed spread of the discount rate at least half of legacy (`P8`: 2.5 vs 3.7 points at the reference). Since December 2026 compared relative to the median rate: orders got believable sizes, so fewer earn a Volume Discount, and the rate and its spread in points both fell |

The roadmap's tier-3 "promoted share" is measured as the discounted share of
lines: with category scope, a line can carry the order's `PromotionKey` with no
discount. The 15-point band is tight at two years (14.7); review it with 5b.

## Decisions (accepted)

All accepted as recommended on 2026-12-03. The alternatives are kept for the
record.

1. **Recommended rule set (`P8`).** Accept that the planned model lowers the
   median discount rate from about 9.5% to about 6% and raises margin
   attainment, instead of the roadmap's forecast rise. Amend the 4b expected
   output changes accordingly.
2. **Volume and New Customer as always-on programmes.** This changes what
   those promotion types mean in the planned model (one per year, all year).
   Alternative: keep them as dated offers and accept year-to-year swings of
   about 30 points (`R3`).
3. **`count_basis` with no default, annual rates from `src/defaults.py`.**
   Matches the approved decision that legacy counts are never silently annual.
   Alternative: default to `annual`, which still never reads legacy counts.
4. **Publishing category scope.** Recommended: a bridge table written only for
   the planned model (option A). This is a conditional output like the 3a
   inventory columns and needs the same Power BI pruning step.
5. **Clearance scope.** Two slow categories make clearance a minor promotion.
   Alternatives: 3 categories, or weighting by the square root of slowness. A
   real link to aged stock waits for Phase 3b.
6. **Random stream (roadmap open decision 4).** Recommended as the roadmap
   framed it: the planned model is counter-based and leaves non-monetary facts
   unchanged under a promotion-only change; the legacy model keeps the shared
   stream, because moving it would change legacy fingerprints.
7. **Runs without order columns.** Resolved: the option to omit order columns
   was removed, so the planned model always has order identifiers.

## Out of scope

Promotional lift (quantity response to discounts), stacking several promotions
on one order, product-level (SKU) promotions, clearance driven by aged
inventory (needs Phase 3b), promotion budgets in the Budget fact, and coupon
codes as a dimension.
