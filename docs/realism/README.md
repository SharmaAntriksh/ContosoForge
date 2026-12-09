# Generator realism experiments

Stored results and reproduction steps for the generator realism assessment.
The implementation plan that follows from them is the
[generator realism roadmap](../GENERATOR_REALISM_ROADMAP.md).

All current results come from the single-model generator (demand-driven
inventory, planned promotion calendar): the checked-in `config.yaml` and
`models.yaml`, end date 2025-12-31, Parquet output, plus the overrides recorded
on each row. `results/MANIFEST.json` records the commit, whether the working
tree had uncommitted changes, and package versions. Results from the
two-model era (Phases 1–6), including the inventory and promotion prototypes,
are archived in [`results/legacy/`](results/legacy/README.md).

## Result files

| File | Rows | Content |
|---|---|---|
| `results/sensitivity_matrix.jsonl` / `.csv` | 45 | One-axis-at-a-time pipeline runs and their metrics |
| `results/taxonomy_attainment.jsonl` / `.csv` | 13 | Attainment of every taxonomy target at seeds 1–12 and 42 |
| `results/taxonomy_attainment_categories.jsonl` / `.csv` | | Per run and category: gross margin and lines over the discount cap, with the targets |
| `results/taxonomy_attainment_subcategories.jsonl` / `.csv` | | Per run and subcategory: December coverage, sale-cohort return rate, trailing-12-month selling products, clearance-flagged share, with the targets and the coverage-target inputs |
| `results/taxonomy_coverage_candidates.csv` | | Coverage-target tables scored on the stored coverage: share of stocked subcategories over target per December (`CUR` is the published table) |
| `results/semantics_reference.jsonl` / `.csv` | 1 | Reference figures behind [Analytical semantics](../ANALYTICAL_SEMANTICS.md): nominal vs converted currency totals and ratios, return lag and cohort maturity, the three coverage metrics and coverage targets, clearance inventory states, `ReorderFlag` against the profile reorder point, unit vs cost-based turnover, and taxonomy policy attainment (discount cap, return threshold, assortment) |

### Sensitivity matrix groups

| Group | Runs | Varies | Fixed |
|---|---|---|---|
| P | 12 | `promotions.seed` 1–12 | `defaults.seed` 42 |
| S | 12 | `defaults.seed` 1–12 | `promotions.seed` 42 |
| T | 13 | `defaults.seed` 1–12 and 42 (promotions inherit) | — |
| V | 2 | `scale.sales_rows` 250K, 4M | seed 42 |
| D | 3 | start 2023 at 600K rows; start 2024 at 400K and 1M rows | seed 42 |
| C | 2 | Contoso catalog; full catalog at 2,500 products | seed 42 |
| I | 1 | `inventory.grain: quarterly` | seed 42 |

The reference run (seed 42, 1M rows, full catalog, 2021–2025) is `T42`. Its
tier-4 expectations and tier-5 distributions (seeds 1–12) are in
`tests/golden/reference.json`, built from this file by
`reference_expectations.py write` (see [Reference dataset](#reference-dataset)).

### Metric definitions

Defined in `scripts/realism/metrics.py`. Monetary ratios (discount rate, gross
margin, list margin) are computed on **nominal amounts summed across
currencies**. That is a labelled convention for comparing runs of the same
configuration; it is not a currency-correct financial measure. A nominal ratio
is an average of the per-currency ratios weighted by nominal amounts, so it
matches the converted ratio only when every currency has the same ratio (see
[Totals and ratios across currencies](../ANALYTICAL_SEMANTICS.md#totals-and-ratios-across-currencies);
the reference run's converted figures are in `semantics_reference`).

Coverage metrics are unit-based and use Inventory only. `inv_agg_cov_days` is
the *aggregate coverage* and `inv_median_pair_cov_days` the *product-warehouse
coverage* of [Analytical semantics](../ANALYTICAL_SEMANTICS.md#coverage);
`semantics_reference` adds the *subcategory coverage* compared with
`TargetStockCoverageDays`. "Realized turnover" in the inventory ablation
(`unit_turnover_median_warehouse`) is **unit** turnover: annualized units sold
÷ average units on hand, compared with the unit target
`Warehouses.TargetInventoryTurnover`.

## Provisional realism bands

`bands_provisional.yaml` holds the tier-3 bands from the roadmap (Phase 5a):
discount rate, its within-run year range, aggregate coverage against the
warehouse unit target, monthly stockout rate, `ReorderFlag` rate and return-rate
deviation. They are provisional: an "outside" verdict is a defect to triage,
not a build failure, until a band is confirmed across the supported
configurations. Evaluate any results file:

```powershell
.venv/Scripts/python.exe scripts/realism/evaluate_bands.py docs/realism/results/sensitivity_matrix.jsonl
```

On the stored matrix every run is inside every band except `V1` (250K sales
rows), which is outside two:

- **Coverage** 201 days, 4.1× the warehouse target (band up to 3×). At a
  quarter of the reference density most stock points sell a few units a year,
  and whole-unit order-up-to levels hold many months of stock for them.
- **Monthly stockout rate** 1.7% (band from 3%), the other side of the same
  overstock.

This is a property of thin demand, not a defect to fix in the model: coverage
falls steadily with density (201 / 98 / 48 days at 250K / 1M / 4M rows) and
the 4M run is inside every band. `test_realism_tools.py` pins the two verdicts
(`KNOWN_OUTSIDE`), so a new outside verdict fails the suite until it is
triaged and documented here.

## Reference dataset

The reference is `T42`: the checked-in config at seed 42 (roadmap Phase 5b).
Fingerprints for it live in `tests/_snapshots/` (`sales_fact_fingerprints.json`,
`inventory_demand_driven_fingerprints.json`, `promotions_fingerprints.json`).

Tier-5 distributions over seeds 1–12 (`T01`–`T12`); spread is the range across
the 12 seeds. The acceptance checks of 3b and 4b compare the spreads with the
retired legacy models, whose figures are frozen in
`scripts/realism/reference_expectations.py` (`RETIRED_LEGACY_TIER5`):

| Metric | Median (range) | Retired legacy median (range) | Acceptance |
|---|---|---|---|
| Discount rate | 5.2% (4.9–5.7%) | 9.5% (8.4–10.3%) | Spread relative to the median at least half of legacy: 16% vs 19% |
| Within-run year range of the discount rate | 1.2 points (worst 1.9) | 4.3 points (worst 9.6) | Falls |
| Aggregate coverage | 97 days (94–99) | 211 days (197–225) | Spread no wider than legacy: 5.0 vs 27.5 days |
| Monthly stockout rate | 3.4% (3.4–3.5%) | 7.5% (7.1–8.1%) | Spread no wider than legacy: 0.2 vs 1.0 points |
| `ReorderFlag` rate | 32.9% (32.5–33.1%) | 100% | |
| Gross margin | 26.1% (25.1–26.7%) | 23.0% (22.3–24.1%) | |
| Categories meeting their margin target (of 16) | 8.5 (4–11) | 1 (0–3) | |
| Return unit rate | 7.8% | 7.6% | |

Seed 42 is a little below typical for margin: 6 of 16 categories meet their
target, against a median of 8.5.

The discount spread was first compared in points. Since orders got believable
sizes (December 2026), fewer of them earn a Volume Discount, so the rate fell from
6.2% to 5.2% and its spread from 1.4 to 0.9 points. The promotion calendars differ
between seeds as before, so the spread is now compared relative to the rate.

```powershell
.venv/Scripts/python.exe scripts/realism/reference_expectations.py write    # rebuild the file from the matrix results
.venv/Scripts/python.exe scripts/realism/reference_expectations.py tier5    # print the across-seed acceptance checks
.venv/Scripts/python.exe scripts/realism/reference_expectations.py check    # regenerate and compare (about 20 s)
```

The unit suite (`tests/test_reference_expectations.py`) checks the file against
the stored results and the tier-5 criteria without generating data; set
`CONTOSOFORGE_REFERENCE_CHECK=1` to also regenerate the reference. The seed
sweep itself stays in the matrix (`--only` the T specs).

## Headline results

| Finding | Evidence |
|---|---|
| The promotions seed sets the discount rate; the base seed hardly does | Across 12 promotion schedules (base fixed) the rate spans 4.8–5.8%; across 12 base seeds (promotions fixed) 5.3–5.4% |
| A promotion-only change leaves inventory unchanged | Every P run has the same Inventory rows, coverage and flags as `T42` |
| Years within one run are steady | Within-run year range: median 1.2 points, worst 1.9 |
| Coverage falls with demand per stock point | 201 / 98 / 48 days at 250K / 1M / 4M sales rows; 51–57 days with 2,500-product catalogs or a 2-year horizon at 1M rows |
| `ReorderFlag` carries signal | 33% of rows at the reference (22–43% across the monthly runs), against 100% under the retired legacy model |

For the two-model comparisons behind the inventory and promotion designs, see
the [legacy results](results/legacy/README.md) and the design documents.

## Reproduce

From the repo root, with the dev environment synced. Runs go to
`<system temp>/contosoforge-realism` and are deleted after scoring; the tools
refuse a work directory inside the repository.

```powershell
.venv/Scripts/python.exe scripts/realism/sensitivity_matrix.py --results docs/realism/results/sensitivity_matrix.jsonl
.venv/Scripts/python.exe scripts/realism/semantics_reference.py --results docs/realism/results/semantics_reference.jsonl
.venv/Scripts/python.exe scripts/realism/taxonomy_attainment.py --build --evaluate --out-dir docs/realism/results
.venv/Scripts/python.exe scripts/realism/reference_expectations.py write
.venv/Scripts/python.exe scripts/realism/export_results.py docs/realism/results
```

All three tools append to their results files and skip runs already present, so
an interrupted run resumes. To start over, delete every `.jsonl` file
directly in `docs/realism/results` first (`legacy/` stays). `--list` prints the
specs and `--only "<name>"` runs selected ones. A single run takes about 19
seconds at the checked-in scale; the full matrix about 15 minutes.

### Reproducibility notes

- Metrics are deterministic for a given commit, configuration and seed;
  re-running a spec reproduces its stored row exactly.
- The current results were recorded after products took their real catalog
  prices, customers got consistent families and names, stores, warehouses and staff were made consistent, promotions followed the real holidays, sales got a year-end peak, gradual growth and customers from before the data, and people got usual stores, needs and believable quantities (December 2026). Before the price change, prices were stretched to $20–$4,000, so
  money figures and margins differ from the archived matrix.
