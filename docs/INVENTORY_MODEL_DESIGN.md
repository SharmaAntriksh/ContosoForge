# Demand-driven inventory model: design

Design for [roadmap](GENERATOR_REALISM_ROADMAP.md) Phase 3a. It chooses how the
opt-in `demand_driven` inventory model works before any generator code is
written (Phase 3b). The legacy model is unchanged and stays the default.

Status: approved 2026-12-03. Every recommendation (marked **Recommended**) was
accepted, including all the decisions listed at the end; Phase 3b implements them.

> **Update (Phase 6 follow-up): the legacy model was removed.** The
> demand-driven model is now the only InventorySnapshot model. There is no
> `inventory.model` switch; its settings sit directly under `inventory:`
> (see [CONFIG_GUIDE](CONFIG_GUIDE.md#replenishment)), and the legacy-only keys
> (`min_demand_months`, `reorder_compliance`, `abc_stock_multiplier`, the
> supply-chain simulation) are gone. This document is kept as the design
> record: "legacy" below means the retired engine, whose code, prototype
> scripts and fingerprints are in the git history at tag `legacy-models-archive` (commit `0335a17`); the
> prototype results are archived in `docs/realism/results/legacy/`.

## Summary

The prototype changes one expectation in the roadmap. Holding stockouts near 5%
at the reference density needs about 120–170 days of coverage, not 50–70.
Demand is too sparse and lumpy for less: a product-warehouse pair sells a
median 0.7 units a month, in lumps averaging 4 units, so its variance is about
four times its mean. Removing case-pack rounding alone reached 57 days only
because it allowed 14% stockouts.

| At the reference run (seed 42, full catalog, 1M rows) | Legacy | Recommended model |
|---|---|---|
| Aggregate coverage | 198 days (4.0× the 49-day unit target) | 122 days (2.5×) |
| Stockout rate (pair-months) | 8.0% | 6.3% |
| `ReorderFlag` rate | 100% | 31% |
| Rows (stocked product-warehouse pairs) | 36,071 | 21,809 |
| Forecast | Five-year average, including the future | Uses only months already observed |
| Single-process vs parallel output | Differs (per-chunk seeds) | Identical by construction |

The recommended model:

- forecasts intermittent demand with Croston-SBA and smooth demand with
  exponential smoothing, blended with a popularity prior while history is short;
- sets safety stock from a negative-binomial distribution whose dispersion is
  learned per pair;
- rounds to whole cases only when a case is at most 8 weeks of demand;
- pools pairs selling under 1 unit a month at one hub warehouse per product
  and continent;
- uses fractional lead times, records late and missed orders explicitly, and
  shares one seasonality table with Sales;
- publishes `QuantityOrdered`, `ShortageQuantity`, `ReorderPointQuantity` and
  `OrderUpToQuantity` only when the model is enabled.

## Evidence

`scripts/realism/inventory_policy_prototype.py` replays each run's demand (the
published snapshot turned back into product, warehouse and month demand, as in
the Phase 1 ablation) through candidate policies. It shares the legacy pair set
and activation months, so every variant covers the same products, warehouses
and periods. `L0` is the unmodified legacy engine on the same demand. Results
are in `docs/realism/results/legacy/inventory_policy_prototype_<dataset>.csv`; the
unit tests for its building blocks are in `tests/test_realism_tools.py`.

Stockout rate is the share of active pair-months with unmet demand. Coverage
ratio divides aggregate coverage by the median warehouse unit target (49.4 days,
`TargetInventoryTurnover` 7.4), as the provisional bands do.

### Reference run, one change at a time from M1

M1 is the base policy without pooling: SBA/SES forecast, negative-binomial
safety stock at A 0.97 / B 0.95, cases only when at most 8 weeks of demand,
fractional lead time, outcomes 90% on time / 8% one month late / 2% missed,
shared seasonality.

| Variant | Coverage | Ratio | Stockouts | `ReorderFlag` | Reading |
|---|---|---|---|---|---|
| L0 legacy | 198 d | 4.0× | 8.0% | 100% | Baseline |
| M1 base | 170 d | 3.4× | 5.3% | 24% | Less stock and fewer stockouts than legacy |
| M2 always round to cases | 294 d | 6.0× | 3.3% | 14% | Case rounding still adds 73% |
| M3 eaches, M4 ≤ 4 weeks, M5 ≤ 13 weeks | 169–172 d | 3.4–3.5× | 5.2–5.3% | 24% | The week limit barely matters at this density |
| M6 minimum order min(case, 8 weeks) | 176 d | 3.6× | 5.1% | 23% | +4% stock for little gain |
| M7 exponential smoothing for every pair | 200 d | 4.1× | 4.4% | 18% | Overstocks intermittent pairs |
| M8 TSB for intermittent pairs | 172 d | 3.5× | 5.3% | 19% | Same as SBA here |
| M9 no safety stock | 41 d | 0.8× | 16.6% | 21% | Lower bound |
| M15 Poisson safety stock | 86 d | 1.7× | 11.3% | 22% | Understates lumpy demand; unit fill rate 61% |
| M16 service 0.93 / 0.90 | 106 d | 2.1× | 9.8% | 24% | The service-level lever |
| M10 service 0.99 / 0.98 | 265 d | 5.4× | 2.1% | 25% | |
| M11 no seasonality | 162 d | 3.3× | 5.6% | 23% | Seasonality adds 5% stock, removes 0.3 points of stockouts |
| M12 whole-month lead times (legacy rounding) | 247 d | 5.0× | 2.5% | 25% | Rounding up lead time adds 45% |
| M13 legacy compliance (35% missed) | 160 d | 3.2× | 6.2% | 31% | Flag rate 31% vs order rate 20% |
| M14 every order on time | 172 d | 3.5× | 5.1% | 24% | |
| C1 pool slow pairs at one hub per product | 89 d | 1.8× | 7.4% | 36% | 13,005 rows |
| C4 pool within each country | 160 d | 3.2× | 5.5% | 25% | Most countries have one warehouse |
| **C5 pool within each continent** | **122 d** | **2.5×** | **6.3%** | **31%** | **21,809 rows; recommended** |

### Across densities

| Dataset | L0 ratio / stockouts | M1 | C5 (recommended) |
|---|---|---|---|
| Reference (full catalog, 1M rows, 5 years) | 4.0× / 8.0% | 3.4× / 5.3% | 2.5× / 6.3% |
| Contoso catalog | 2.1× / 9.4% | 2.0× / 6.6% | 1.8× / 7.0% |
| 250K rows | 6.2× / 6.7% | 5.0× / 4.7% | 4.6× / 4.8% |
| 4M rows | 1.9× / 9.5% | 1.8× / 7.0% | 1.7× / 7.3% |
| 2 years, 1M rows | 1.9× / 11.4% | 1.6× / 9.5% | 1.5× / 9.7% |

The recommended model has fewer stockouts and less stock than legacy at every
density, and `ReorderFlag` falls to 20–42%. Coverage still follows density: at
250K rows it stays above the 3× band. That is a property of the data, not the
policy, and the band needs a stated density range (see acceptance criteria).

### Findings that change the roadmap

1. **Coverage expectation.** "About 50–70 days with 5–8% stockouts" is not
   reachable at the reference density without pooling across continents (C1,
   89 days, 7.4%) or accepting about 10% stockouts (M16). The realistic target
   with regional pooling is about 120 days.
2. **Year drift.** Every policy, legacy included, peaks in 2022 (M1: 120, 231,
   209, 154, 146 days for 2021–2025). Active pairs grow 18% in 2021–22 while
   units grow 8%, so demand per pair dips. The causal forecast removes the
   late-year understocking of the look-ahead average, not the 2022 peak.
3. **Demand classes.** 93% of pairs are intermittent and 7% lumpy by the
   Syntetos-Boylan rule; smooth pairs exist only after pooling. The slow-mover
   method is the model.
4. **Option (c), "do not stock below one case a year,"** would remove 36% of
   pairs; pooling achieves the same goal while keeping the demand visible.

## Design

### 1. Forecast

**Recommended:** classify each pair from its own history (average demand
interval above 1.32 months = intermittent). Croston with the SBA bias
correction for intermittent pairs, simple exponential smoothing for the rest,
both with α = 0.2. Before a pair has history, blend a prior with weight
n ÷ (n + 3) on the observed forecast after n months.

Prior = popularity share × expected chain units per month × warehouse share.
The popularity share counts each product once, whatever its number of versions,
and follows what the stores carry. Expected chain units come from
`scale.sales_rows`, the month count and the expected units per line, which
include `min_qty`, prices and the larger quantities of companies. Warehouse
share comes from the store → warehouse mapping and the store demand weights. All are known at dimension time; no new
fact-to-dimension write. Popularity rank-correlates only 0.22 with realized
units, so the credibility weight matters.

TSB gives the same coverage and a lower flag rate; keep it as an option.
Exponential smoothing on intermittent pairs overstocks (M7, +18%).

### 2. Demand distribution and safety stock

**Recommended:** negative binomial for protection-interval demand up to a mean
of 30 units, normal above. The variance-to-mean ratio is learned per pair from
its history (deseasonalized) and shrunk toward the pooled ratio with a weight
of 6 months. Observed ratios: median 4.0, 10th–90th percentile 2.4–5.8.
Poisson would understate the variance fourfold (M15: 11% stockouts, 61% unit
fill rate).

Service level is a cycle service level by ABC class: A 0.97, B 0.95 (C is not
stocked by default). Lumpy demand means a 94% chance of no stockout in a month
still loses about 14% of units at the reference: the unit fill rate is 86%.
Document both measures; a fill-rate target is out of scope.

### 3. Reorder point and order-up-to level

Monthly review (R = 1 month); protection interval P = lead time + R.
**Order-up-to** S = the service-level quantile of demand over P.
**Reorder point** = S − expected demand over R. An order is required when on
hand + on order ≤ reorder point (`ReorderFlag`), and its quantity is S − position
before case rounding.

### 4. Case packs

**Recommended:** option (a), round up to whole cases only when a case is at
most 8 weeks of forecast demand; otherwise order in eaches. Always rounding
adds 73% stock (M2); the week limit between 4 and 13 weeks moves coverage by
under 2%. Option (b) adds 4% stock for 0.2 points fewer stockouts. Option (c)
is replaced by pooling (§5).

### 5. Stocking scope (open decision 3)

**Recommended:** pool. A pair whose trailing 12-month demand is under 1 unit a
month is stocked at one hub per product and continent: the continent's
highest-capacity physical warehouse that serves the product. The online
warehouse is its own pool. Faster pairs keep their own stock. Pooled rows carry
the summed demand of the pairs they serve.

| Option | Rows | Coverage | Stockouts | Trade-off |
|---|---|---|---|---|
| Stock everywhere (M1) | 36,071 | 170 d | 5.3% | Simple; coverage above band |
| Pool per country (C4) | 33,140 | 160 d | 5.5% | Little effect |
| **Pool per continent (C5)** | **21,809** | **122 d** | **6.3%** | Realistic regional hubs; fewer rows |
| One hub per product (C1) | 13,005 | 89 d | 7.4% | Cross-continent supply is unrealistic |

Teaching impact: InventorySnapshot rows fall by 40%, and a hub row's
`QuantitySold` includes demand from stores served by other warehouses. Pair
counts are no longer comparable with legacy. Sales, its store → warehouse
mapping and the warehouse dimension do not change.

The prototype classified and chose hubs with full-horizon demand. The model
classifies on trailing demand at each January review and picks the hub from
warehouse capacity, both causal. A pair that crosses the threshold changes
stocking at the next review, so a 3b test must show the transition rows
reconcile.

### 6. Lead times

**Recommended:** fractional. Lead time L = `LeadTimeDays` ÷ 30.44 months.
An order placed at the end of month t arrives for month t + 1 + ⌊L⌋, one
month later with probability equal to L's fractional part. Legacy rounds
almost every product to one whole month; doing that here adds 45% stock (M12).
The legacy ±40% jitter is dropped; variability enters through order outcomes.

### 7. Order outcomes

**Recommended:** new keys, legacy `reorder_compliance` untouched: 90% on time,
8% one review period late, 2% missed (re-evaluated next month). They affect
stock only modestly (M13, M14); their value is that on-order, received and
ordered quantities reconcile with explicit outcomes.

### 8. Seasonality

**Recommended:** keep the Sales seasonality table in `src/defaults.py`
(`SEASONALITY_MONTH_FACTORS`) and use it in both
Sales and the model, as a multiplicative index normalized to a mean of 1 per
year. Forecasts learn from deseasonalized demand, and the index is applied over
the protection interval. Legacy keeps its own table. Effect: +5% stock, −0.3
points of stockouts (M11).

### 9. Causality beyond the forecast

- **Activation.** Legacy stocks a pair from its first demand month if it has
  `min_demand_months` of demand over the whole horizon. The model activates a
  pair once it has had demand in `min_demand_months` of the trailing 12 months
  (default 3), so the decision at month t uses months up to t only.
- **ABC class for stocking and service levels.** The model ranks families on
  trailing 12-month volume at each January review. The published
  `ProductProfile.ABCClassification` write-back keeps its current
  full-horizon definition: it is descriptive, and the roadmap keeps it.
- **No-look-ahead test (3b):** changing demand after month t leaves every row up
  to t unchanged.

### 10. Partition-independent randomness

Every draw is `hash_u01(salt, pair key, month)` with one salt per decision
stream (order outcome, arrival month), as in Sales. Shrinkage stays
deterministic. Pools span warehouses, so the parallel path partitions by
product, not by warehouse. Single-process and parallel output must be
identical at any worker count.

### 11. Opening balance and the balance identity

At activation the order-up-to level from the prior arrives as a receipt in the
activation month, so no opening-balance column is needed and every row satisfies

previous `QuantityOnHand` + `QuantityReceived` − `ShrinkageQuantity` −
`QuantitySold` + `ShortageQuantity` = `QuantityOnHand`

with a previous balance of 0 in the activation month. Shrinkage keeps the legacy
rule (warehouse rate, fragile items × 2.5); the prototype omitted it. The
fraction of a unit left over each month is lost as a whole unit with that
chance (a hashed draw per stock point and month), so small stock points shrink
at the rate too.

### 12. Quarterly grain

Balances (`QuantityOnHand`, `QuantityOnOrder`, `ReorderPointQuantity`,
`OrderUpToQuantity`) take the quarter's last month; flows (`QuantitySold`,
`QuantityReceived`, `ShrinkageQuantity`, `QuantityOrdered`,
`ShortageQuantity`, `DaysOutOfStock` capped at 90) sum; flags are true if any
month is. This fixes the legacy `QuantityOnOrder` sum for the new model only;
legacy output stays byte-identical.

## Published columns (open decision 1)

| Column | Type | Meaning | Recommendation |
|---|---|---|---|
| `QuantityOrdered` | INT | Units ordered in the period (missed orders excluded) | Add |
| `ShortageQuantity` | INT | Demand not covered by available stock | Add; closes the identity |
| `ReorderPointQuantity` | INT | Reorder point in force at period end | Add |
| `OrderUpToQuantity` | INT | Order-up-to level in force at period end | Add |

`ReorderFlag` keeps its meaning; an order-placed flag is `QuantityOrdered > 0`.
The two policy columns let students compare stock with policy and are not
derivable from published data (the forecast is internal).

**Recommended:** conditional schema; the columns exist only when
`inventory.model: demand_driven`, so legacy files and fingerprints stay
identical. Required changes:

- `src/utils/static_schemas.py`: `get_inventory_snapshot_schema(model)`, like
  the Sales schema variant of the time; the identifier name map uses the
  superset, as it does for Sales.
- DDL and load generation read the run's model from
  `config/sql_generation.json`, as they already do for the Sales variant. The
  constraint and index roster is unchanged (same keys).
- Verification SQL: the balance identity and `QuantityOrdered > 0 ⇒
  ReorderFlag`, emitted only for the new model.
- Power BI: templates are copied as they are, and the parquet partition
  reads whatever columns the file has, so a model column missing from the data
  breaks refresh. Templates should declare the superset, and packaging should
  remove the column blocks (and CSV type-list entries) the run did not produce.
  That is a new, generic packaging step. It would also cover the Sales template,
  which then declared `OrderNumber` even when the order columns were omitted.
  That option has since been removed, so Sales always carries `OrderNumber`.
  Done: `src/engine/powerbi_model_sync.py` matches every table and column to the
  packaged files.

## Configuration

```yaml
inventory:
  model: legacy                     # legacy | demand_driven
  min_demand_months: 6              # legacy: whole horizon; demand_driven: trailing 12 months (default 3 there)
  demand_driven:
    forecast: { method: auto, alpha: 0.2, prior_weight_months: 3 }   # auto | ses | sba | tsb
    service_level: { A: 0.97, B: 0.95 }
    case_pack: { rule: max_weeks, max_weeks: 8 }                     # always | max_weeks | min_order | never
    lead_time: fractional                                            # fractional | whole_months
    order_outcomes: { on_time: 0.90, late: 0.08 }                    # remainder missed
    seasonality: shared                                              # shared | none
    stocking: { pool_below_units_per_month: 3.0, pool_scope: continent, activation_demand_months: 3 }
    publish_policy_columns: true
```

Legacy keys keep their meaning and are ignored by `demand_driven`, except
`enabled`, `seed`, `grain`, `partition_by`, `abc_filter`, `shrinkage` and
`write_chunk_rows`. `InventoryConfig` gains `model` and a nested
`DemandDrivenConfig`; the web editor edits YAML and needs no schema change.

## Architecture

- New `src/facts/inventory/demand_driven.py` with the model. `runner.py`
  dispatches on `inventory.model`; `engine.py` is untouched, which keeps the
  legacy path byte-identical.
- The demand accumulator, the store → warehouse rollup and the ABC write-back
  are shared. Pooling reroutes demand to hubs inside the new module.
- Hub selection needs `Warehouses.Capacity` and the country → continent mapping
  from Geography; both exist at dimension time.
- Performance: the prototype runs each policy in 0.7 s at the reference and
  1.8 s at 4M rows, against 0.7 s and 1.6 s for the legacy engine in the same
  replay; the 2× budget holds with room for shrinkage and output assembly.

## Acceptance criteria for 3b (amended)

| Tier | Check |
|---|---|
| 1 | Balance identity on every row; non-negative quantities; `StockoutFlag` iff `ShortageQuantity > 0` iff `DaysOutOfStock > 0`; `QuantityOrdered > 0` implies `ReorderFlag`; quarterly balances equal the last month's |
| 2 | Identical output single-process vs parallel and at 1 and 4 workers; no look-ahead; legacy Inventory fingerprints unchanged |
| 3 (provisional) | At the reference: coverage ratio 2–3×, stockouts 5–8%, `ReorderFlag` 20–45%. Across the matrix: stockouts 3–15%, `ReorderFlag` under 60%, coverage under legacy at every density. The 0.5–3× coverage band applies from the reference density upward; at 250K rows (4.6× in the prototype) it is reported, not required |
| 5 | Coverage and stockout spread across 12 seeds no wider than legacy |

Phase 6 note: the recommended model's reference coverage (122 days) sits at the
bottom of the `TargetStockCoverageDays` range (120–320, median 165). Expect most
subcategories under target instead of the legacy mix, but not the wholesale
flip the roadmap anticipated for 50–70 days.

## Decisions (accepted)

All accepted as recommended on 2026-12-03. The alternatives are kept for the
record.

1. **New columns (roadmap open decision 1).** Recommended: conditional schema
   with all four columns. Alternative: publish them for both models, which
   changes legacy files and fingerprints.
2. **Stocking scope (roadmap open decision 3).** Recommended: pool pairs under
   1 unit a month per product and continent. Alternatives: stock everywhere
   (coverage about 3.4× at the reference), or one global hub per product
   (about 1.8×, unrealistic supply).
3. **Coverage expectation.** Accept about 120 days (2.5×) at the reference with
   5–8% stockouts, replacing the roadmap's 50–70 days.
4. **Service levels.** A 0.97 / B 0.95 are the defaults; 0.93 / 0.90 halves
   coverage at the cost of about 10% stockouts.
5. **Power BI column pruning.** A generic packaging step, needed for the
   conditional columns.

## Out of scope

Lost sales from stockouts (Inventory stays downstream of Sales), localized
prices, product discontinuation, a weekly internal loop (fractional lead times
made it unnecessary in the prototype), fill-rate service targets, and changing
the published ABC definition.
