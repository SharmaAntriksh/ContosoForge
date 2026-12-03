# Generator realism roadmap

Implementation plan for the follow-up to the product-taxonomy calibration review
and the generator realism assessment. Evidence for every number here is in
[realism results](realism/README.md); the experiments are reproducible with
`scripts/realism/`.

Status (2026-12-03): every phase is complete. Phases 1, 2 and 5a are done;
the 3a and 4a designs are approved; 3b, 4b and 5b are accepted (3b with its 3.6%
reference stockout rate); Phase 6 adopted K5; Phase 7 removed the legacy
models. The tier-3 realism bands stay provisional (triaged, not enforced).

## Approved decisions

> **Superseded in part (2026-12-03, Phase 7).** After Phase 6 the project
> dropped backward compatibility: the legacy inventory and promotion models
> were removed and the modern models are the only ones. The decisions below
> about legacy preservation, opt-in switches and legacy count parameters
> describe Phases 1–6 and no longer apply; see
> [Phase 7](#phase-7--single-model-legacy-removed).

- Keep all 11 taxonomy attributes, their fixed business policies and the
  product-dependent target definitions. No per-seed recalibration.
- Legacy generator behavior and existing reference fingerprints are preserved.
- Inventory and promotion modernization are **independent, opt-in models**.
  Each defaults to `legacy`.
- Taxonomy target values are reassessed only after the modern models are
  implemented and validated (Phase 6).
- Testing uses five tiers: structural integrity, determinism, business realism,
  reference teaching dataset, expected statistical variation.
- Inventory stays downstream of Sales. No lost-sales coupling.
- `ReorderFlag` keeps its meaning (a replenishment requirement). It is not
  redefined as "order placed".
- Legacy promotion count parameters are never silently reinterpreted as annual
  frequencies.
- The recommendations of the [inventory design](INVENTORY_MODEL_DESIGN.md) and
  the [promotion design](PROMOTION_MODEL_DESIGN.md), including their decision
  lists, are approved as written (2026-12-03).

## Phase overview

| Phase | Goal | Changes generated data? | Depends on | Review gate |
|---|---|---|---|---|
| 1 | Preserve the investigation | No | — | Done |
| 2 | Analytical semantics corrections | No (docs, model descriptions) | 1 | Done |
| 5a | Test framework foundation: tier labels, legacy inventory/promotion fingerprints, matrix bands | No | 1 | Done |
| 3a | Inventory design document ([design](INVENTORY_MODEL_DESIGN.md)) | No | 1, 2 | Approved |
| 3b | Opt-in demand-driven inventory model | Only when enabled | 3a, 5a | Accepted |
| 4a | Promotion design document ([design](PROMOTION_MODEL_DESIGN.md)) | No | 1, 2 | Approved |
| 4b | Opt-in planned-calendar promotion model | Only when enabled | 4a, 5a | Accepted |
| 5b | Modern reference datasets and tier-4/5 expectations | No legacy change | 3b and/or 4b | Accepted |
| 6 | Taxonomy target reassessment | Coverage targets (K5) | 5b | Adopted |
| 7 | Single model: legacy inventory and promotions removed | Yes (every run uses the modern models) | 6 | Done |

3 and 4 are independent and can proceed in parallel once 5a is in place. The
design phases (3a, 4a) add only a design document under `docs/` and change no
code, configuration or output; their review approves or amends the 3b/4b
tables below.

---

## Phase 1 — Preserve the investigation (complete)

| Item | Detail |
|---|---|
| Affected files | `scripts/realism/{common,isolated_run,metrics,sensitivity_matrix,promotion_counterfactuals,inventory_ablation,export_results}.py`, `tests/test_realism_tools.py`, `docs/realism/README.md`, `docs/realism/results/*`, this roadmap |
| Architectural changes | None to the generator. The tools drive the existing pipeline through `run_pipeline` in a fresh interpreter per run |
| Configuration changes | None. Runs use the checked-in `config.yaml` and `models.yaml` with dotted-path overrides |
| Dependencies | None beyond the dev environment |
| Expected output changes | None. Results are stored as JSONL and CSV under `docs/realism/results/` |
| Backward compatibility | Not applicable |
| Tests | `tests/test_realism_tools.py` (20 tests): work directories inside the repository are refused, unmarked folders are never deleted, every output path is redirected, the matrix defines the stored 45 specs, metric formulas on hand-built frames |
| Performance | Full matrix about 20 minutes; counterfactuals about 8 minutes; each inventory replay about 2 minutes |
| Rollback | Delete `scripts/realism/`, `docs/realism/` and the test file |

Isolation: every run uses its own config copy, dimension cache, scratch and
packaged output, version store and FX master copy, under
`<system temp>/contosoforge-realism` by default. A run folder is deleted only if
it carries the tool's marker file. Across the full regeneration (45 matrix runs,
8 counterfactual base runs with 32 sales reruns, 2 inventory replays) no file
under `data/` or `generated_datasets/` changed. The regenerated results matched
the original investigation exactly.

One correction surfaced while preserving the work: the inventory replay matches a
published snapshot exactly only when that run used the single-process inventory
path. The seed-42 full-catalog run used the parallel path (`seed + chunk index`
per warehouse chunk), so its replay matches to within 0.03 days, not bit for bit.
The assessment document has been corrected. This is itself evidence for the
partition-dependent randomness item in Phase 3.

---

## Phase 2 — Analytical semantics corrections (complete)

Documentation and model-description changes only. No generated data changes.

**Outcome.** The eight corrections below are in `docs/ANALYTICAL_SEMANTICS.md`
(currency totals and ratios, return cohort maturity, and new Inventory
subsections on grain and additivity, flags, turnover and coverage; product
populations, clearance states and calibration in the taxonomy section) and
`docs/PRODUCT_TAXONOMY_DAX_EXAMPLES.md` (currency caveat and converted
measures, `[On Hand (as of)]`, clearance candidates with stock, unit vs
financial turnover, coverage metric names). The six `Inventory.tmdl` templates
and the three parquet `TMDLScripts/Tables.tmdl` copies describe `SnapshotDate`,
`QuantityOnHand` and `ReorderFlag`. Numbers not already in the Phase 1 results
are stored in `docs/realism/results/semantics_reference.jsonl`, produced by
`scripts/realism/semantics_reference.py` (formulas tested in
`tests/test_realism_tools.py`); every overlapping figure matches the stored
`T42` matrix row. The two shared review documents were corrected to match.

Findings while checking the numbers:

- **Maturity bound.** 91 days is the longest observed lag at seed 42, not a
  generator limit. A return lands at most `max_days_after_sale` +
  (`max_splits` − 1) × `split_max_gap` days after `DeliveryDate` (100 with the
  checked-in files). The documented rule therefore uses the dataset's longest
  lag, *L* = max(`ReturnDate` − `OrderDate`), and asks for it to be re-derived
  when those settings change.
- **Clearance states.** At seed 42 none of the 509 flagged products has a
  zero-stock Inventory record: 31% have stock and 69% have no record at all.
- **Converted measures in Power BI.** The templates relate
  `ExchangeRateMonthly` to `Currency` on `FromCurrencyKey`, which is always
  USD, so a `Currency` slicer empties the rate table. The documented DAX looks
  rates up by `ToCurrency` with the `Currency` and `Dates` filters removed.
  Whether the relationship should change is a template question outside this
  roadmap.

### Corrections

1. **Cross-currency totals and ratios.** Sales amounts are nominal in each
   store's currency with one shared price schedule. A ratio summed across
   currencies is a nominal-weighted average of the per-currency ratios; a
   converted ratio uses converted weights. They coincide only if every currency
   has the same ratio. The 25.24% nominal vs 25.23% converted margin at seed 42
   is an observation about that dataset, not an equivalence. Recommended
   definitions: totals per currency, or converted at a stated rate and date
   policy (for example the order month's `AvgRate`); ratios per currency, or
   from converted amounts. The realism metric set keeps nominal ratios as a
   labelled convention for comparing runs of one configuration.
2. **Unit vs financial inventory turnover.** `Warehouses.TargetInventoryTurnover`
   is consumed by the engine as a unit-based target (12 ÷ turnover months of
   unit demand). Define both measures: unit turnover = units sold ÷ average units
   on hand; financial turnover = cost of goods sold ÷ average inventory at cost,
   which needs a cost per unit (Inventory has none; join the product's unit cost
   for the snapshot month). Label the assessment's "realized turnover" as unit
   turnover.
3. **Period-start labels vs period-end balances.** `SnapshotDate` is the first
   day of the month (quarter, at quarterly grain); `QuantityOnHand` is the
   balance at the period end; `QuantitySold`, `QuantityReceived` and
   `ShrinkageQuantity` are period totals. State the semi-additive rule (last
   period in the filter for balances, sum for flows). Record a legacy defect for
   Phase 3: quarterly aggregation **sums** `QuantityOnOrder`, a balance, across
   the quarter's months.
4. **Return cohort maturity.** Returns are generated to completion: 1.5% of
   return events fall after the last sales date (observed lag median 19 days,
   maximum 91, inside the Date dimension's post-sale tail). Define a maturity
   rule: a sale-month cohort is mature when the as-of date is at least the
   longest return lag (91 days at seed 42) past its last day. Compare thresholds on mature cohorts; show immature ones
   separately. At seed 42 the December 2025 cohort shows 3.0% as of 2025-12-31
   against an eventual 7.6%.
5. **Product populations.** Catalog (distinct `ProductID` in Products, 7,930),
   sales-eligible (the `products.active_ratio` subset chosen at sales time; not
   published), selling (with a sale in a stated window; 7,612 ever and in the
   last 12 months). Note that no product stops selling during the horizon.
   Publishing the eligibility flag is a separate decision (see Open decisions).
6. **Clearance eligibility.** Three inventory states per product at an as-of
   snapshot: stock on hand > 0; an Inventory record with zero on hand; no
   Inventory record (C-class or fewer than `min_demand_months` demand months,
   never stocked). Only 31% of products flagged at 2025-12-31 have stock on
   hand. Never-sold products are reported separately. "No sale" always means no
   demand here, because stock never limits sales.
7. **Replenishment requirement vs order placement.** `ReorderFlag` means the
   inventory position (on hand + on order) was at or below the reorder threshold.
   It does not mean an order was placed: 35% of triggered orders are skipped by
   `reorder_compliance`, and a triggered order can round to zero. Today the
   threshold includes the profile `ReorderPointUnits`, which exceeds the position
   in every row, so the flag is true in 100% of rows.
8. **Coverage target range and coverage metrics.** The generated
   `TargetStockCoverageDays` span **120–320 days** (20 distinct values, median 165)
   at seed 42 with the full catalog. The merchandise-class bases are 100–200 days
   before the lead-time term; the assessment's "100–290 days" was wrong and is
   corrected there. Name three coverage metrics and their uses:

   | Metric | Definition | Seed 42, full catalog | Use |
   |---|---|---|---|
   | Aggregate coverage | Σ on hand ÷ (Σ units sold ÷ days per period), all rows | 198 days | Run-level realism |
   | Subcategory coverage | Subcategory on hand at a snapshot ÷ average daily units over the 3 snapshot months ending there | median 156 days (last snapshot) | Compare with `TargetStockCoverageDays` |
   | Product-warehouse coverage | Per pair, mean on hand ÷ mean daily units | median 167 days | Diagnose slow movers |

| Item | Detail |
|---|---|
| Affected files | `docs/ANALYTICAL_SEMANTICS.md` (monetary fields, inventory, taxonomy calibration paragraph), `docs/PRODUCT_TAXONOMY_DAX_EXAMPLES.md` (currency caveat on margin measures, snapshot semi-additivity, clearance states, coverage metric names), `docs/realism/README.md`; optionally the `///` descriptions of `SnapshotDate` and `ReorderFlag` in the six `Inventory.tmdl` templates; the two shared review documents |
| Architectural changes | None |
| Configuration changes | None |
| Dependencies | Phase 1 results |
| Expected output changes | None to data. TMDL description edits change packaged PBIP text only |
| Backward compatibility | Full |
| Tests and acceptance | Every number quoted in the docs matches `docs/realism/results/`; if TMDL descriptions change, the template tests still pass |
| Performance | None |
| Rollback | Revert the doc commit |

---

## Phase 3 — Inventory modernization

### 3a. Design document (to review before any code)

**Outcome.** [Demand-driven inventory model: design](INVENTORY_MODEL_DESIGN.md),
with evidence from `scripts/realism/inventory_policy_prototype.py` on five
datasets (`docs/realism/results/legacy/inventory_policy_prototype_*`). It recommends an
option for every item below and amends 3b. Three expectations in this section
did not hold:

- Monthly pair demand has a variance about four times its mean (sale lines carry
  several units), so safety stock needs a negative-binomial model; Poisson gives
  11% stockouts.
- About 50–70 days of coverage with 5–8% stockouts is not reachable at the
  reference density. The recommended model (pooling slow pairs per product and
  continent) gives 122 days (2.5× the unit target) with 6.3% stockouts.
- The 2022 coverage peak appears under every policy, including causal ones: it
  comes from pairs activating faster than demand grows. The causal forecast
  fixes the late-year understocking, not the peak.

The table below is the original investigation plan, kept for reference.

Each investigation item, the options to evaluate, and how to decide:

| Item | Options to evaluate | Evidence to produce |
|---|---|---|
| Demand-aware case-pack ordering | (a) round to whole cases only when a case is at most *k* weeks of forecast demand, else order in eaches; (b) minimum order quantity = min(case, *k* weeks); (c) do not stock a pair whose annual forecast is below one case | Coverage, stockout rate, receipts per pair-year at 250K / 1M / 4M rows. Ablation bound: case pack 1 gives 57 days (full) and 49 days (Contoso) against a 49-day target |
| Intermittent-demand forecasting and safety stock | Classify pairs by average demand interval and CV² (smooth, erratic, intermittent, lumpy). Simple exponential smoothing for smooth; Croston/SBA or TSB for intermittent. Safety stock from a Poisson or negative-binomial quantile of lead-time + review demand for slow movers; normal approximation for fast movers; service level by ABC class | 74% of full-catalog pairs sell under 1 unit a month, so the slow-mover method dominates the result. Removing case packs without safety stock raises stockouts from 8% to 14% |
| Causal forecasts | Only periods before *t* inform the decision at *t*. Cold start: prior = popularity share × expected chain units (from `scale.sales_rows`), blended with observations by a credibility weight *n* ÷ (*n* + *k*) | A no-look-ahead test (below). Today's five-year average gives 272 days of coverage in 2022 and 160 in 2025 |
| Warehouse-level demand allocation | Keep store → warehouse mapping; decide whether slow pairs are stocked locally, consolidated, or ordered in eaches. Consolidation changes which pairs appear | Row counts and pair counts by option; teaching impact of fewer pairs |
| Effective lead times | Fractional lead time (days ÷ 30.44) for lead-time demand; probabilistic arrival month; or an internal weekly loop with monthly output | 99.6% of products round to a 1-month lead today and the ±40% jitter has no effect. Measure runtime of a weekly loop |
| Order delays and compliance | Replace "skipped" with explicit outcomes: on time, late by one period, missed; new parameters, legacy `reorder_compliance` untouched | On-order and received columns reconcile with the outcome counts |
| Shared seasonality | One seasonality table in `src/defaults.py` used by Sales and the modern inventory model; legacy keeps its own table | December build-up matches the sales peak (+1.0 vs +0.6 today) |
| Partition-independent randomness | Counter-based draws `hash_u01(salt, ProductKey·WarehouseKey, period)` per decision stream, as Sales does | Single-process and parallel runs produce identical snapshots |

**Columns.** `ReorderFlag` stays a requirement flag. Candidates, judged on
reconciliation and teaching value, avoiding anything derivable:

| Candidate | Purpose | Recommendation |
|---|---|---|
| `QuantityOrdered` | Units ordered in the period | Add. Separates requirement (`ReorderFlag`) from action; an order-placed flag is `QuantityOrdered > 0`, so no separate flag |
| `ShortageQuantity` | Demand not covered by available stock | Add. Closes the balance: previous on hand + received − shrinkage − sold + shortage = on hand. Without it the identity fails in every stockout period |
| `ReorderPointQuantity`, `OrderUpToQuantity` | The policy in force for the period | Evaluate. Lets students compare actual stock with policy; safety stock is derivable from these and the forecast, so not published separately |
| Opening on hand | Balance at period start | Do not add: equals the previous row's on hand. Initial stock needs one explicit treatment (first-period receipt or a documented opening balance) |
| Order-placed flag | Action indicator | Do not add: derivable from `QuantityOrdered` |

New columns appear only when the modern model is enabled, so the legacy schema
and files stay identical. This needs conditional schemas in
`src/utils/static_schemas.py`, the SQL roster and the PBIP templates. Sales
then varied its schema with an option to omit order columns (since removed);
the design must confirm that pattern extends to InventorySnapshot.

### 3b. Implementation (accepted)

**Outcome.**

- `inventory.model: demand_driven` is opt-in; `legacy` stays the default and
  its fingerprints are unchanged. The model is in
  `src/facts/inventory/demand_driven.py`; `runner.py` dispatches by model and
  partitions the parallel path by product. Everything that spans products
  (pooled dispersion, ABC ranking, pooling routes) is computed once from demand
  in `build_inputs`, and every random draw is `hash_u01(seed salt, stock point,
  month)`, so single-process and parallel output are identical.
- The four policy columns are in `STATIC_SCHEMAS` as a superset;
  `get_inventory_snapshot_schema` drops them unless the run publishes them, so
  the DDL follows the run's model. The Power BI step is the reverse of the
  planned pruning: templates keep the legacy 11 columns and packaging adds the
  four column blocks (and CSV type entries) to `Inventory.tmdl` only when the
  packaged data has them, so legacy projects are copied byte for byte. The SQL
  Server verification procedure checks the balance identity and the flag rules
  when the columns exist.
- `tests/test_inventory_demand_driven.py`: tier 1 (identity with gaps, non-negative
  quantities, flag rules, quarterly = aggregate of monthly, stock moved at
  reviews reappears as receipts), tier 2 (single vs parallel and 1 vs 4
  workers identical; product partitions reproduce the whole; perturbing demand
  after a month leaves earlier rows unchanged), plus DDL, Power BI and config
  validation.
- At the reference run (seed 42, full catalog, 1M rows), inventory takes 2.9 s
  on 8 workers: 863,015 rows, 32,396 stock points, coverage 128 days (2.58×),
  `ReorderFlag` 30%, unit fill rate 94%, coverage by year 104–155 days. The
  balance identity holds on every row.
- Stockouts are 3.6%, below the design's provisional 5–8% band (within the
  original 3–15%). The prototype replayed the legacy pair set; the
  implementation opens a stock point after 3 demand months and ranks ABC each
  year, which adds slow stock points (22% of rows, 2% stockouts). The approved
  service levels are kept; lowering them trades coverage for stockouts.
- Decisions taken during implementation:
  - The prior's warehouse share is the warehouse's share of stores; expected
    units per line are E[clip(Poisson(λ), min, max)] from `models.quantity`.
  - The hub is per pool, not per product: the pool's highest-capacity
    warehouse. A stock point's opening receipt tops it up to the order-up-to
    level and is not rounded to cases.
  - A retired stock point's units go to the stock point its own demand now
    uses, else the product's busiest stock point in the pool that past demand
    justifies; with `abc_filter` a product leaving the filter takes its stock
    out of the fact.
  - The reorder point uses next month's seasonal demand.
- Tier 5 (done with 5b): across seeds 1–12 the coverage spread is 8.5 days
  against 27.5 for legacy and the stockout-rate spread 0.4 points against 1.0.

**Plan as approved.**


| Item | Detail |
|---|---|
| Affected files | New `src/facts/inventory/demand_driven.py` (the model); `engine.py` only to dispatch by model; `runner.py`, `worker.py` (dispatch, partition-independent draws for the new model); `src/engine/config/config_schema.py` (`InventoryConfig.model`, nested settings); `config.yaml` comments; `src/defaults.py` (shared seasonality, service levels); conditionally `src/utils/static_schemas.py`, `src/tools/sql/schema_model.py`, the six `Inventory.tmdl` templates and `scripts/sql/bootstrap/verification`; `docs/CONFIG_GUIDE.md`, `docs/ANALYTICAL_SEMANTICS.md`; web config editor schema if it lists inventory fields |
| Architectural changes | Model dispatch inside the inventory stage. Inventory stays downstream of Sales. No new fact-to-dimension writes: the popularity prior uses config known at dimension time |
| Configuration changes | `inventory.model: legacy \| demand_driven` (default `legacy`) plus a `demand_driven` block (service levels by ABC, forecast method and smoothing, case-pack rule, lead-time resolution, delay rates, policy-column switch). Legacy keys keep their meaning |
| Dependencies | 3a approved; 5a legacy inventory fingerprint in place |
| Expected output changes | None with `legacy`. With `demand_driven`: InventorySnapshot values and pair counts (pooling), the ABC write-back unchanged (it uses sales volume). Superseded by the design's measured expectations: about 122 days of coverage (2.5×), 6.3% stockouts and 31% `ReorderFlag` at the reference, with 21,809 instead of 36,071 rows. The design also amends the acceptance criteria below |
| Backward compatibility | Legacy output byte-identical; enforced by the 5a fingerprint |
| Tests and acceptance | Tier 1: balance identity with `ShortageQuantity`; non-negative balances; `StockoutFlag` iff `DaysOutOfStock > 0`; `QuantityOrdered > 0` implies `ReorderFlag`. Tier 2: identical output for single-process vs parallel and any worker count; no look-ahead (changing demand after period *t* leaves rows up to *t* unchanged); legacy fingerprint unchanged. Tier 3 (provisional): aggregate coverage within 0.5–3× the warehouse target at 250K–4M rows; stockout rate 3–15%; `ReorderFlag` rate below 60%. Tier 5: coverage spread across 12 seeds no wider than legacy |
| Performance | Legacy runs about 2 s at 1M rows. Target: modern model within 2× of legacy at monthly resolution; a weekly internal loop needs a measured budget before adoption |
| Rollback | Leave `inventory.model: legacy`; the new module is isolated and can be removed without touching the legacy engine |

---

## Phase 4 — Promotion modernization

### 4a. Design document (to review before any code)

**Outcome.** [Planned-calendar promotion model: design](PROMOTION_MODEL_DESIGN.md),
with evidence from `scripts/realism/promotion_calendar_prototype.py` on the
reference run and a 2-year run, 13 promotion seeds each
(`docs/realism/results/legacy/promotion_calendar_prototype_*`). It recommends an
option for every item below and amends 4b. Four expectations in this section
did not hold:

- Persistent holidays are not the main lever. Year-to-year swings come mostly
  from volume and new-customer offers that exist in some years only and from
  the two long storewide holidays. The recommended model runs volume and new
  customer as always-on programmes and scopes Back-to-School, Diwali and
  seasonal campaigns to 4 categories: worst year range 9.5 → 3.3 points, worst
  yearly change in discounted share 53.6 → 9.9 points.
- The discount rate falls instead of rising: median across seeds 9.5% → 6.1%
  (seed 42: 6.6% → 6.0%), and the median number of categories meeting target
  margin rises from 0 to 9.
- `PromotionKey` is an order-header column, so redemption is drawn per order,
  not per line; category scope decides which lines of a promoted order are
  discounted.
- The downstream effect of the shared chunk stream is larger than the
  counterfactuals showed: a holiday channel change moved every Sales column
  (order numbers, customers, products, quantities) and the row counts of
  Returns, Inventory and Budget.

The table below is the original investigation plan, kept for reference.

| Item | Options to evaluate | Evidence to produce |
|---|---|---|
| Persistent holiday strategies | Each holiday draws a base channel scope and depth once per run (or takes them from config) | Within-run year range of discount rate. Holding channel and depth from the first year cut the worst range from 9.5 to 5.6 points while the spread across schedules stayed 6.2–10.6% |
| Moderate annual variation | Yearly depth jitter (for example ±2–3 points, clipped to the range), a small probability of a channel change, duration ± a few days | The same metric, tuned so years differ visibly but no single draw decides a year |
| Stratified non-holiday promotions | Allocate each type's count across years evenly (largest-remainder), then place within the year | Remaining within-run variation (median 3.6 points with persistent holidays) |
| Explicit annual frequencies | New per-year rate parameters used only by the planned model. If only legacy totals are given, the planned model refuses to start unless `count_basis: total` or `annual` is stated | A 2-year run is no longer twice as promotional as a 5-year run (12.4% vs 6.6% today) |
| Overlap and precedence | Today the pick among active eligible promotions is weighted by salience. Evaluate precedence tiers (storewide holiday over targeted offers), a cap on concurrent promotions, no stacking | Share of lines with more than one eligible promotion; depth distribution |
| Product, customer and channel eligibility | Keep the loyalty and new-customer rules. Consider category scope for seasonal and clearance promotions (clearance aimed at aged stock links to the clearance concept). Rename or document `PromotionCategory = Region` as "all channels" | Eligible-line shares by type |
| Participation and redemption | Storewide campaigns keep full participation of eligible lines. Coupon-like types (loyalty, new customer, volume, bundle) get a redemption probability below 1, drawn per line with `hash_u01` | Promoted-line share and discount rate by type |
| Variability between seeds | Keep wide depth ranges and per-run draws; do not centre everything (fixing midpoints and opening every channel pushed every run to 11–12% and no category met its margin) | Tier 5: across-seed spread of the discount rate stays at least half of legacy while the within-run year range falls |

**Downstream effects (measured).** Promotions do not change quantities (no
promotional lift), row counts or return selection logic; Returns use the sold
`NetPrice` for amounts; Budget is built from sales actuals (quantity × net
price). In the counterfactual runs, changing only holiday depths left
Inventory, Returns and clearance metrics identical. Changing holiday channel
scope changed them (for example Inventory pairs 36,188 → 36,259, return rate
7.52% → 7.53%, list margin 30.15% → 30.16%). The likely cause: promotion
selection draws from the shared chunk random stream, and the number of draws
depends on how many lines have an eligible promotion, which shifts later
consumers of that stream. The design must identify those consumers and move
promotion selection to its own counter-based stream, so a promotion change
moves only `PromotionKey`, `DiscountAmount`, `NetPrice` and the amounts derived
from them (`ReturnNetPrice`, Budget amounts, customer value aggregates).
Complaints reference order lines and are expected to be unaffected; the design
confirms this with a run.

### 4b. Implementation (accepted)

**Outcome.**

- `promotions.model: planned_calendar` is opt-in; `legacy` stays the default
  and its Promotions and Sales fingerprints are unchanged. The calendar is in
  `src/dimensions/promotions_planned.py`. Sales assignment
  (`assign_planned_promotions` in `sales_logic/core/promotions.py`) runs after
  quantities and uses only counter-based hashes. The `PromotionCategoryScope`
  bridge is written, packaged and included in the SQL DDL, constraints and
  indexes only under the planned model.
- `tests/test_promotions_planned.py` covers tier 1 (eligibility, one key per
  order, zero discount outside scope, order conditions, bridge keys, config
  errors), tier 2 (worker invariance, monthly row totals across chunk sizes, a
  year's calendar independent of the horizon, a promotion-only change moving
  only `PromotionKey`, `DiscountAmount` and `NetPrice`) and tier 3 (yearly
  discount rate 3–12%, year range under 5 points, discounted share of lines
  changing under 15 points a year). The sales snapshot has a
  `planned_promotions` fixture with its own three cells.
- At the test scale (12,000 lines, 2022–2023, seed 1234) the discount rate is
  6.9% and 7.1%.
- Decisions taken during implementation:
  - Promotions always run after products, but a products rebuild cascades
    into promotions only under the planned model, so legacy regeneration is
    unchanged.
  - The bundled Power BI template does not load the bridge yet; the table is
    in the output folder and the SQL scripts.
  - Switching an existing dataset from legacy to planned changes the other
    Sales columns once, as expected above: the legacy step draws from the
    chunk stream. Replaying those draws in a test run left only
    `PromotionKey`, `DiscountAmount` and `NetPrice` different.
- Tier 5 (done with 5b): across seeds 1–12 the discount-rate spread is 2.6
  points against 1.8 for legacy (at least half required), and the median
  within-run year range falls from 4.3 to 1.3 points (worst 9.6 to 3.3).

**Plan as approved.**

| Item | Detail |
|---|---|
| Affected files | `src/dimensions/promotions.py` (planned-calendar generator beside the legacy one); `src/defaults.py` (holiday strategy defaults); `src/engine/config/config_schema.py` and `config.py` (`promotions.model`, annual rates, `count_basis`); `src/facts/sales/sales_logic/core/promotions.py` (counter-based order-level assignment), `chunk_builder.py` (dispatch after quantities), `src/facts/sales/prep/correlation_lookups.py`, worker config schema and builder (tiers, redemption, order conditions, scope matrix); `models.yaml` and the models schema (`models.promotions.planned`); `src/utils/static_schemas.py`, `src/tools/sql/schema_model.py` and Power BI packaging for the `PromotionCategoryScope` bridge; `docs/CONFIG_GUIDE.md`, `docs/MODELS_GUIDE.md`, `docs/ANALYTICAL_SEMANTICS.md` |
| Architectural changes | Model dispatch in the promotions dimension and in sales-time assignment. The promotions version key includes the model and its settings, so cached promotions rebuild when they change |
| Configuration changes | `promotions.model: legacy \| planned_calendar` (default `legacy`) and `promotions.planned_calendar` in `config.yaml` (required `count_basis`, annual rates, programmes, holiday variation, category scope); `models.promotions.planned` in `models.yaml` (precedence, redemption, order conditions). `scale.promotions` keeps its legacy meaning and is read only with `count_basis: total`. See the [design](PROMOTION_MODEL_DESIGN.md#configuration) |
| Dependencies | 4a approved; 5a promotions and sales fingerprints for the legacy model; the Power BI pruning step from 3b if the scope bridge is conditional |
| Expected output changes | None with `legacy`. With `planned_calendar`: Promotions rows and a `PromotionCategoryScope` bridge; Sales `PromotionKey`, `DiscountAmount`, `NetPrice`; `ReturnNetPrice`; Budget amounts. Relative to legacy the other Sales columns also change once, because the planned model stops drawing from the chunk stream. Prototype at the reference: worst year range 9.5 → 3.3 points; median rate across seeds 9.5% → 6.1% (seed 42: 6.6% → 6.0%); median categories meeting target margin 0 → 9 |
| Backward compatibility | Legacy promotions and sales fingerprints unchanged; the new model gets its own fingerprint cells |
| Tests and acceptance | As amended in the [design](PROMOTION_MODEL_DESIGN.md#acceptance-criteria-for-4b-amended). Tier 1: every promoted order has an active, eligible promotion on its order date with at least one line in scope; one promotion per order; no discount without a promotion or outside scope. Tier 2: worker and chunk invariance; a year's promotions independent of the horizon (annual basis); a promotion-only change moves only `PromotionKey`, `DiscountAmount`, `NetPrice` and derived amounts. Tier 3 (provisional): every full year's discount rate 3–12%; within-run year range under 5 points; year-to-year change in the discounted share of lines under 15 points. Tier 5: across-seed spread at least half of legacy |
| Performance | Calendar generation is negligible; the prototype assigns 1M lines in about 1 s, comparable with legacy |
| Rollback | Leave `promotions.model: legacy` |

---

## Phase 5 — Testing and validation

### 5a. Foundation (complete)

**Outcome.**

- **Markers.** Five tier markers are registered in `pyproject.toml`. Modules
  whose tier is clear are tagged: `tier2_determinism` on the CPU, worker,
  chunk-size, sales, dates and store-cluster snapshot guardrails; `tier1_integrity`
  on the temporal, workforce, conformance and order-number integrity checks. The
  statistical-fidelity tests stay untagged: they block today, and tier 3 does
  not.
- **Inventory fingerprints.** `tests/test_inventory_snapshot.py` pins the
  legacy snapshot and the ABC write-back in five cells: single-process and
  forced-parallel paths at 1 and 4 workers, plus quarterly grain. Both paths are
  worker-invariant. A strict xfail records that the parallel path differs from
  the single-process one (per-chunk seeds, Phase 3). The test also checks tier-1
  identities (grain, period-start dates, non-negative quantities,
  `StockoutFlag` iff `DaysOutOfStock > 0`).
- **Promotions fingerprints.** `tests/test_promotions_snapshot.py` pins four
  cells (fixture at 1 and 4 workers, five-year horizon, another
  `promotions.seed`). It also pins the legacy behavior Phase 4 must not
  reinterpret: a five-year run has the same non-holiday count as a two-year run.
- **Bands.** `docs/realism/bands_provisional.yaml` and
  `scripts/realism/evaluate_bands.py`. `tests/test_realism_tools.py` checks that
  the evaluator reproduces the "Legacy status" column below from the stored
  matrix.
- Both fingerprint modules run in about 20 seconds together on the small
  fixture.

| Item | Detail |
|---|---|
| Affected files | `pyproject.toml` (register markers `tier1_integrity`, `tier2_determinism`, `tier3_realism`, `tier4_reference`, `tier5_variation`); existing tests tagged where the tier is clear; new `tests/test_inventory_snapshot.py` and `tests/test_promotions_snapshot.py` with fingerprints under `tests/_snapshots/`; `scripts/realism/evaluate_bands.py` and a provisional bands file under `docs/realism/`; `tests/README.md` |
| Architectural changes | None |
| Configuration changes | None |
| Dependencies | Phase 1 |
| Expected output changes | None. The new fingerprints pin current legacy output for Inventory and Promotions, which today have no stored fingerprint |
| Backward compatibility | Full |
| Tests and acceptance | Legacy Inventory and Promotions fingerprints recorded from the current code and stable across worker counts; the bands evaluator reproduces the realism verdicts from the stored matrix results |
| Performance | Fingerprint tests use the small fixtures in `tests/sales_gen.py`; the matrix stays a scheduled or manual job (about 20 minutes), not part of the unit suite |
| Rollback | Remove markers and new tests |

### Tier definitions and acceptance

| Tier | Asserts | Scope | Failure means |
|---|---|---|---|
| 1 Structural integrity | Keys, grains, domains, identities | Every configuration | Bug; blocks the build |
| 2 Determinism | Same seed and config give identical output across workers, chunk sizes, CPU dispatch and partitioning | Every configuration | Bug; blocks the build |
| 3 Business realism | Provisional bands with units | The supported matrix | Triage; does not block until a band is confirmed across the matrix |
| 4 Reference teaching dataset | Approved properties of a named reference | That reference only | Intentional change needs review and a documented re-baseline |
| 5 Expected statistical variation | Distributions across seeds | Seed sweeps | A distribution shift signals a behavior change |

**Provisional realism bands** (from the stored legacy matrix; to be confirmed
across the supported configurations before any band becomes binding):

| Metric | Legacy observed (45 runs) | Provisional band | Legacy status |
|---|---|---|---|
| Discount rate, run | 6.5–12.4% | 3–12% | Outside at 2-year horizons |
| Discount rate, year range within a run (highest year − lowest year) | up to 9.6 points | under 5 points | Outside in 27 of 45 runs |
| Aggregate coverage ÷ warehouse unit target | 1.9–6.2× (49-day median target) | 0.5–3× | Outside at the reference scale (4.0×); inside at 4M rows, 2-year horizons and catalogs of about 2,500 products |
| Stockout rate, monthly | 6.7–12.1% | 3–15% | Inside (the quarterly run is out of scope) |
| `ReorderFlag` rate | 100% | under 60% | Outside |
| Return unit rate | 7.4–7.7% | within ±1 point of `returns.return_rate` | Inside |

Legacy is expected to fail some tier-3 bands; that is the reason for the modern
models, not a regression.

### 5b. Reference datasets

**Review (2026-12-03): accepted.** Reviewed as re-baselined by Phase 7: the
single reference `T42` regenerates from the current code and matches
`tests/golden/reference.json` (`CONTOSOFORGE_REFERENCE_CHECK=1`), and the
45-run matrix is inside all six provisional bands except the 250K-row run `V1`
(coverage 7.2×, stockout 1.1%), the documented, pinned exception. The outcome
below describes the two-reference state before Phase 7.

**Outcome.**

- The modern reference `M42` and the seed sweep `M01`–`M12` are group M of the
  sensitivity matrix (`MODERN_OVERRIDES` in `sensitivity_matrix.py`); the
  stored matrix has 58 rows. A fresh legacy `T42` reproduced its stored row
  exactly, so the legacy reference is unchanged.
- Expectation files: `tests/golden/reference_legacy.json` and
  `tests/golden/reference_modern.json`, built by
  `scripts/realism/reference_expectations.py write`. Tier 4 is the reference
  run's metrics (counts exact, ratios to a relative 1e-6); tier 5 is each
  metric's distribution over seeds 1–12.
- Modern fingerprints: `tests/_snapshots/inventory_demand_driven_fingerprints.json`
  (monthly, quarterly, monthly without policy columns) and the
  `planned_promotions/*` cells added to `sales_fact_fingerprints.json` in 4b.
- `tests/test_reference_expectations.py`: tier-4 tests for both references
  (files match the stored results, overrides, both configs validate, approved
  properties) and the tier-5 acceptance checks of 3b and 4b. With
  `CONTOSOFORGE_REFERENCE_CHECK=1` it regenerates both references (about 40
  seconds); both matched.
- Every modern matrix run is inside every provisional tier-3 band; legacy is
  outside on the year range, coverage and `ReorderFlag` (unchanged).
- `semantics_reference.py` also records taxonomy attainment (discount cap,
  return threshold, assortment); the calibration section of
  `ANALYTICAL_SEMANTICS.md` shows legacy and modern side by side. At seed 42
  modern meets the margin target in 6 of 16 categories (legacy 7), but across
  seeds 1–12 the median is 10 (legacy 1): seed 42 is the most favourable legacy
  schedule.
- Decisions taken during implementation:
  - Spread is the range over the 12 seeds. Coverage levels differ between the
    models, so the coverage check is also made relative to the median; both
    pass.
  - The unit suite reads the stored results and runs no pipeline; full
    regeneration is opt-in and the sweep stays in the matrix.

**Plan as approved.**


- **Legacy reference:** seed 42, full catalog, checked-in config, both models
  `legacy`. Its tier-4 expectations are the current calibration (for example 7 of
  16 categories meet margin). Fingerprints never change.
- **Modern reference:** the same seed and config with the modern models enabled.
  Separate tier-4 expectations and fingerprints, created only once 3b/4b pass
  their acceptance criteria.
- The two are documented side by side; neither replaces the other.

| Item | Detail |
|---|---|
| Affected files | New expectation files under `tests/golden/` (one per reference), modern-model fingerprint cells under `tests/_snapshots/`, `docs/ANALYTICAL_SEMANTICS.md` calibration section (legacy and modern columns), `tests/README.md` |
| Architectural changes | None |
| Configuration changes | None; the modern reference is the checked-in config plus the two model switches |
| Dependencies | 3b and/or 4b accepted |
| Expected output changes | None to legacy; new baselines for the modern configuration only |
| Backward compatibility | Legacy fingerprints and tier-4 expectations untouched |
| Tests and acceptance | Tier-4 tests run against both references; tier-5 distributions recorded for both over at least 12 seeds |
| Performance | Reference tests reuse small fixtures; the seed sweep stays in the scheduled matrix |
| Rollback | Remove the modern expectation files; legacy tests are unaffected |

---

## Phase 6 — Taxonomy target reassessment

**Outcome (2026-12-03): K5 adopted.** With the legacy models removed
(Phase 7) the coverage target is calibrated to the only inventory model.
`TAXONOMY_COVERAGE_BASE_DAYS` is now Consumables 105, Softlines 125,
Accessories 125, Media & Games 125, Electronics 130, Leisure & Hardlines 130,
Home Durables 145, and the lead-time multiplier is 1 (was 4). Generated targets
span 110–175 days (median 135). Re-measured at seeds 1–12
(`docs/realism/results/taxonomy_*`): a median 49% of stocked
subcategory-Decembers sit over target (44–54% by seed; 92% in 2022, 12% in
2025), against 24% under the previous table. The other targets are unchanged:
a median 10 of 16 categories meet margin, 11 of 85 subcategories exceed the
return threshold, 43.5 of 85 meet the assortment target, and 6.5% of sold
products are past their clearance threshold. The measurement below is the
two-model analysis that led to the decision (results archived in
`docs/realism/results/legacy/`).

**Measurement (2026-12-03).** `scripts/realism/taxonomy_attainment.py` ran
both models at seeds 1–12 and 42 (`taxonomy_attainment*` results). Medians
over seeds 1–12:

| Target | Legacy | Modern | Reading |
|---|---|---|---|
| `TargetGrossMarginPct` | 1 of 16 categories met (0–3) | 10 of 16 (7–14) | Fits modern: the same categories lead and trail in every seed |
| `MaxDiscountPct` | worst category 17.0% of lines over | 7.9% | Mixed under both |
| `ReturnRateThresholdPct` | 9.5 of 85 over (per year 10–18) | 11 of 85 (11–17.5) | Unchanged; returns do not depend on the models |
| `TargetAssortmentSize` | 43.5 of 85 met | 43.5 of 85 | Unchanged |
| `NoSaleClearanceDays` | 6.4% of sold products flagged | 6.5% | Unchanged |
| `TargetStockCoverageDays` | 77% of stocked subcategories over (95% in 2021 → 47% in 2025) | 24% (52% in 2022 → 4% in 2025) | Calibrated to legacy's excess stock |

Only the coverage target depends on the reference. Modern coverage hardly
differs by merchandise class (about 110–160 days) and follows the demand trend
(high in 2022–23, low in 2024–25); the 4 × lead-time term gives Home Durables
a 310-day target that neither model reaches. Candidates scored on the stored
coverage (`taxonomy_coverage_candidates.csv`) show one table cannot serve both
models: any table that gives modern mixed attainment puts legacy about 93–96%
over. Candidate `K5` (class bases 105–145 days, lead time × 1) gives modern 49%
over on average (92% in 2022, 12% in 2025) and legacy 93%. No policy value has
changed; a change needs explicit approval and is best decided together with
which model is the default.


After the modern reference exists: measure attainment of every taxonomy target
under both references and the matrix. Targets stay fixed business policies; the
question is which reference they are calibrated to. Expected pressure points:
`TargetStockCoverageDays` (120–320 days, median 165) against modern coverage of
about 122 days in the 3a design, and margin attainment under the planned promotion calendar, which lowers the
median discount rate (9.5% → 6.1% across seeds) and raises the median number of
categories meeting target margin from 0 to 9 in the 4a prototype. Any change follows the same review as the original
enrichment, with legacy attainment documented rather than recalibrated.

| Item | Detail |
|---|---|
| Affected files | If values change: `src/defaults.py` policy tables, the taxonomy calibration section of `docs/ANALYTICAL_SEMANTICS.md`, `tests/test_product_taxonomy_policy.py` expectations |
| Architectural changes | None; the taxonomy stays descriptive and is read by no generator |
| Configuration changes | None |
| Dependencies | 5b |
| Expected output changes | Only `ProductCategory` / `ProductSubcategory` policy values, and only if the review changes them; facts unaffected |
| Backward compatibility | Changed targets alter the two taxonomy dimension files for every model; this needs the same explicit approval as the original enrichment |
| Tests and acceptance | Policy-table and derivation tests; attainment under each reference recorded, with mixed attainment as a tier-4 property of the reference only |
| Performance | None |
| Rollback | Revert the policy-table commit |

---

## Phase 7 — Single model (legacy removed)

**Decision (2026-12-03).** Backward compatibility is not a goal for this
project, so keeping two inventory and two promotion models only doubled the
configuration, tests and documentation. The legacy models were removed and the
modern models are the only ones.

**Outcome.**

- Inventory: `src/facts/inventory/engine.py` and the legacy runner path are
  gone; the demand-driven settings sit directly under `inventory:` (no
  `inventory.model`, no `demand_driven:` block). Legacy-only keys
  (`min_demand_months`, `reorder_compliance`, `abc_stock_multiplier`, the
  supply-chain simulation) were removed. The policy columns are part of the
  schema whenever `publish_policy_columns` is true.
- Promotions: the bucket generator and `scale.promotions` are gone. The
  calendar settings sit directly under `promotions:`; rates are always per year
  (`promotions.annual_rates`; no `count_basis`). `PromotionCategoryScope` is
  always published, and promotions always depend on products.
  The option to omit order columns from Sales was later removed entirely, so
  OrderNumber is always available to promotions, returns and complaints.
- `--promotions N` (CLI) and the web UI's "Promotions / year" set campaign
  promotions per year, scaling the six campaign rates and keeping their mix.
  Guided presets no longer set a promotion count: annual rates do not depend on
  the horizon.
- Tests and baselines: the legacy fingerprints, the legacy reference and the
  prototype tests were removed. The sales `default` cells now equal the former
  `planned_promotions` cells byte for byte, and every matrix `T` run equals
  the former `M` run, so removing the legacy code did not change the modern
  output. The demand-driven inventory fingerprints were re-recorded because
  their fixture had used legacy promotions; the promotions fingerprints now pin
  the planned calendar and its scope bridge.
- Single reference `T42` (`tests/golden/reference.json`); the tier-5
  acceptance checks compare with the retired legacy spreads, frozen in
  `reference_expectations.py`. The matrix has 45 runs; all are inside every
  band except the 250K-row run (`V1`), which is documented and pinned.
- Fixed while re-baselining: a partial first or last month received a full
  month's sales volume (a range starting on 31 January put all of January's
  orders on one day and could overflow the order-number band). Months are now
  weighted by the share of their days in range; month-aligned ranges are
  unchanged.
- The two-model results are archived in `docs/realism/results/legacy/`; the
  prototype scripts are in the git history at tag `legacy-models-archive` (commit `0335a17`).

---

## Decisions formerly open

Resolved 2026-12-03 with the 3a and 4a approvals.

1. **Conditional inventory columns.** Resolved: conditional schemas with the
   four columns, written only by the demand-driven model, and a Power BI
   pruning step at packaging. Legacy files and fingerprints are unchanged.
2. **Sales-eligibility flag.** Resolved: deferred. Adding it to `ProductProfile`
   would change a legacy dimension file, and neither modern model needs it.
3. **Stocking scope for slow pairs.** Resolved: consolidate pairs selling under
   1 unit a month per product and continent (36,071 → 21,809 rows at the
   reference), in the demand-driven model only.
4. **Promotion random stream.** Resolved: the planned model draws only from
   keyed generators and `hash_u01`, so within it a promotion-only change leaves
   non-monetary facts unchanged. Legacy keeps the shared chunk stream so its
   fingerprints do not change; switching models changes downstream draws once.
