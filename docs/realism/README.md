# Generator realism experiments

Stored results and reproduction steps for the generator realism assessment.
The implementation plan that follows from them is the
[generator realism roadmap](../GENERATOR_REALISM_ROADMAP.md).

All results were produced with the **legacy** generator: the checked-in
`config.yaml` and `models.yaml`, end date 2025-12-31, Parquet output, plus the
overrides recorded on each row. `results/MANIFEST.json` records the commit,
whether the working tree had uncommitted changes, and package versions.

## Result files

| File | Rows | Content |
|---|---|---|
| `results/sensitivity_matrix.jsonl` / `.csv` | 58 | One-axis-at-a-time pipeline runs and their metrics (45 legacy, 13 modern) |
| `results/taxonomy_attainment.jsonl` / `.csv` | 26 | Attainment of every taxonomy target, legacy (`T`) and modern (`M`) at seeds 1–12 and 42 (roadmap Phase 6) |
| `results/taxonomy_attainment_categories.jsonl` / `.csv` | 416 | Per run and category: gross margin and lines over the discount cap, with the targets |
| `results/taxonomy_attainment_subcategories.jsonl` / `.csv` | 2,210 | Per run and subcategory: December coverage, sale-cohort return rate, trailing-12-month selling products, clearance-flagged share, with the targets and the coverage-target inputs |
| `results/taxonomy_coverage_candidates.csv` | 12 | Candidate `TargetStockCoverageDays` tables scored on the stored coverage: share of stocked subcategories over target per December |
| `results/promotion_counterfactuals.jsonl` / `.csv` | 40 | 8 promotion seeds × (base run + control + 3 rewritten schedules) |
| `results/inventory_ablation_<catalog>_variants.csv` | 10 per catalog | Published snapshot, unmodified replay and 8 single-input variants |
| `results/inventory_ablation_<catalog>_bands.csv` | | Coverage by product-warehouse demand band, per variant |
| `results/inventory_ablation_<catalog>_years.csv` | | Published coverage by year |
| `results/inventory_ablation_<catalog>_profile.csv` | | Profile reorder points and case packs against actual demand |
| `results/inventory_policy_prototype_<dataset>.csv` | 22 (reference), 10 (others) | Candidate demand-driven replenishment policies on replayed demand, with the legacy replay (`L0`) for comparison; evidence for the [inventory design](../INVENTORY_MODEL_DESIGN.md). Datasets: `full_catalog`, `contoso_catalog`, `rows_250k`, `rows_4m`, `two_years_1m` |
| `results/inventory_policy_prototype_<dataset>_years.csv` | | Coverage by year for each prototype variant |
| `results/promotion_calendar_prototype_<dataset>.csv` | 27 (reference), 7 (`two_years_1m`) | Candidate promotion calendars and assignment rules replayed on a run's sales lines, summarized over 13 promotion seeds, with the published run (`PUB`), the formula check (`PUBF`) and the legacy replay (`LEG`); evidence for the [promotion design](../PROMOTION_MODEL_DESIGN.md). Datasets: `reference` (2021–2025, 1M rows), `two_years_1m` (2024–2025, 1M rows) |
| `results/promotion_calendar_prototype_<dataset>_seeds.csv` / `_years.csv` | | The same variants per promotion seed, and per seed and year |
| `results/promotion_calendar_prototype_reference_downstream.csv` | 14 | Legacy generator: which published fact columns change when only holiday depth, or holiday depth and channel, is rewritten and sales rerun |
| `results/semantics_reference.jsonl` / `.csv` | 2 | Legacy (`T42`) and modern (`M42`) reference figures behind [Analytical semantics](../ANALYTICAL_SEMANTICS.md): nominal vs converted currency totals and ratios, return lag and cohort maturity, the three coverage metrics and coverage targets, clearance inventory states, `ReorderFlag` against the profile reorder point, unit vs cost-based turnover, and taxonomy policy attainment (discount cap, return threshold, assortment) |

`<catalog>` is `full_catalog` (7,930 products) or `contoso_catalog` (2,517).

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
| M | 13 | `defaults.seed` 1–12 and 42 with the modern models | `inventory.model: demand_driven`, `promotions.model: planned_calendar` (annual count basis) |

The legacy reference run (seed 42, 1M rows, full catalog, 2021–2025) is `T42`;
the modern reference is `M42`, the same run with both modern models. Their
tier-4 expectations and tier-5 distributions (seeds 1–12) are in
`tests/golden/reference_legacy.json` and `tests/golden/reference_modern.json`,
built from this file by `reference_expectations.py write` (see
[Reference datasets](#reference-datasets)).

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

On the stored legacy matrix (every group except M): the discount rate is outside only at 2-year
horizons; the year range is outside in 27 of 45 runs (worst 9.6 points);
coverage is 1.9–6.2× the target and inside only at 4M rows, 2-year horizons
and catalogs of about 2,500 products; every monthly stockout rate and every
return rate is inside; `ReorderFlag` is outside in every run. Every modern run
(group M) is inside every band.

## Reference datasets

Two named references (roadmap Phase 5b), documented side by side; neither
replaces the other. Both use the checked-in config at seed 42.

| | Legacy (`T42`) | Modern (`M42`) |
|---|---|---|
| Models | both `legacy` | `inventory.model: demand_driven`, `promotions.model: planned_calendar` (annual count basis) |
| Tier-4 expectations | `tests/golden/reference_legacy.json` | `tests/golden/reference_modern.json` |
| Fingerprints | legacy cells in `tests/_snapshots/` (never change) | `inventory_demand_driven_fingerprints.json`, `planned_promotions/*` cells in `sales_fact_fingerprints.json` |

Tier-5 distributions over seeds 1–12 (`T01`–`T12`, `M01`–`M12`); spread is the
range across the 12 seeds:

| Metric | Legacy median (range) | Modern median (range) | Acceptance |
|---|---|---|---|
| Discount rate | 9.5% (8.4–10.3%) | 6.1% (4.5–7.1%) | Modern spread at least half of legacy: 2.6 vs 1.8 points |
| Within-run year range of the discount rate | 4.3 points (worst 9.6) | 1.3 points (worst 3.3) | Falls |
| Aggregate coverage | 211 days (197–225) | 127 days (122–131) | Spread no wider than legacy: 8.5 vs 27.5 days |
| Monthly stockout rate | 7.5% (7.1–8.1%) | 3.6% (3.4–3.8%) | Spread no wider than legacy: 0.4 vs 1.0 points |
| `ReorderFlag` rate | 100% | 30.5% (29.9–31.2%) | |
| Gross margin | 23.0% (22.3–24.1%) | 25.8% (24.9–27.0%) | |
| Categories meeting their margin target (of 16) | 1 (0–3) | 10 (7–14) | |
| Return unit rate | 7.6% | 7.6% | |

The seed-42 reference is unusual under legacy: its promotion schedule gives the
lowest discount rate of 13 seeds (6.6%), which is why 7 of 16 categories meet
margin there against a median of 1 across seeds 1–12.

```powershell
.venv/Scripts/python.exe scripts/realism/reference_expectations.py write          # rebuild both files from the matrix results
.venv/Scripts/python.exe scripts/realism/reference_expectations.py tier5          # print the across-seed acceptance checks
.venv/Scripts/python.exe scripts/realism/reference_expectations.py check --reference both   # regenerate and compare (about 20 s each)
```

The unit suite (`tests/test_reference_expectations.py`) checks the files against
the stored results and the tier-5 criteria without generating data; set
`CONTOSOFORGE_REFERENCE_CHECK=1` to also regenerate both references. The seed
sweep itself stays in the matrix (`--only` the M or T specs).

## Headline results

| Finding | Evidence |
|---|---|
| The promotions seed sets the discount rate | Across 12 base seeds (promotions fixed) the rate moves 6.52–6.61%; across 12 promotion schedules it spans 8.4–10.2%; the reference schedule is the lowest of 13 at 6.6% |
| Years within one run swing sharply | Up to 9.5 points between a run's lowest and highest year (seed 42: 3.6% in 2024, 9.5% in 2022) |
| Promotion counts do not scale with the horizon | 12.4% discount rate over 2 years vs 6.6% over 5 years with the same counts |
| Case-pack rounding drives excess stock coverage | Replay with case packs of 1: 197.7 → 56.9 days (full), 105.5 → 48.9 days (Contoso); reorder points ×10 change nothing |
| Coverage falls with per-pair volume | 306 / 198 / 96 days at 250K / 1M / 4M sales rows |
| `ReorderFlag` is always true under legacy | 100% of rows in every run |
| A promotion channel change moves downstream facts | Holding holiday channel from the first year (variant b) changes Inventory pairs, return rate and list margin; changing depth only (variant a) does not |
| A planned promotion calendar steadies years and removes the horizon effect | Prototype `P8` across 13 seeds: worst year range 9.5 → 3.3 points, median rate 9.5% → 6.1%, 2-year median 13.0% → 6.9% (`promotion_calendar_prototype_*`) |
| The shared chunk stream spreads a promotion change to every fact | Holding holiday channel changed all 20 Sales columns and the Returns, Inventory and Budget row counts; holding depth only (same draw count) changed only the discount columns (`promotion_calendar_prototype_reference_downstream`) |

## Reproduce

From the repo root, with the dev environment synced. Runs go to
`<system temp>/contosoforge-realism` and are deleted after scoring; the tools
refuse a work directory inside the repository.

```powershell
.venv/Scripts/python.exe scripts/realism/sensitivity_matrix.py --results docs/realism/results/sensitivity_matrix.jsonl
.venv/Scripts/python.exe scripts/realism/promotion_counterfactuals.py --results docs/realism/results/promotion_counterfactuals.jsonl
.venv/Scripts/python.exe scripts/realism/inventory_ablation.py --build --set defaults.seed=42 --label full_catalog --out-dir docs/realism/results
.venv/Scripts/python.exe scripts/realism/inventory_ablation.py --build --set defaults.seed=42 --set scale.products.catalog=contoso --label contoso_catalog --out-dir docs/realism/results
.venv/Scripts/python.exe scripts/realism/semantics_reference.py --results docs/realism/results/semantics_reference.jsonl
.venv/Scripts/python.exe scripts/realism/semantics_reference.py --results docs/realism/results/semantics_reference.jsonl --name "M42 modern, seed 42" --set defaults.seed=42 --set inventory.model=demand_driven --set promotions.model=planned_calendar --set promotions.planned_calendar.count_basis=annual
.venv/Scripts/python.exe scripts/realism/inventory_policy_prototype.py --build --set defaults.seed=42 --label full_catalog --out-dir docs/realism/results
.venv/Scripts/python.exe scripts/realism/inventory_policy_prototype.py --build --set defaults.seed=42 --set scale.products.catalog=contoso --label contoso_catalog --out-dir docs/realism/results --only L0 M1 M2 M15 M16 C1 C2 C3 C4 C5
.venv/Scripts/python.exe scripts/realism/promotion_calendar_prototype.py --build --set defaults.seed=42 --label reference --out-dir docs/realism/results --downstream-check
.venv/Scripts/python.exe scripts/realism/promotion_calendar_prototype.py --build --set defaults.seed=42 --set 'defaults.dates.start="2024-01-01"' --label two_years_1m --out-dir docs/realism/results --only PUB LEG K3 K4 P8 P11
.venv/Scripts/python.exe scripts/realism/taxonomy_attainment.py --build --evaluate --out-dir docs/realism/results
.venv/Scripts/python.exe scripts/realism/export_results.py docs/realism/results
```

The matrix appends to its results file and skips specs already present, so an
interrupted run resumes; delete the file to start over. `--list` prints the
specs and `--only "<name>"` runs selected ones. A single run takes about 16
seconds at the checked-in scale; the full matrix about 20 minutes.

### Reproducibility notes

- The stored files were regenerated with these scripts after the original
  investigation. Every one of the 45 matrix rows, the 24 counterfactual rows
  the investigation had produced, and both inventory replays matched the
  original values exactly. `MANIFEST.json` records `working_tree_dirty: true`
  because the product taxonomy enrichment was uncommitted at the time; no
  generator reads those columns.
- Metrics are deterministic for a given commit, configuration and seed;
  re-running a spec reproduces its stored row exactly.
- The inventory replay compares variants with the **unmodified replay**, not
  with the published file. It matches the published snapshot exactly only when
  the original run used the single-process inventory path (Contoso). Runs with
  at least `INVENTORY_PARALLEL_THRESHOLD` qualifying pairs are simulated per
  warehouse chunk with `seed + chunk index`; their replay matches to within
  0.03 days (full catalog: 197.68 vs 197.70).
- The promotion `control` variant rewrites the generated promotions file
  unchanged and reruns sales; it must reproduce the `base` row.
