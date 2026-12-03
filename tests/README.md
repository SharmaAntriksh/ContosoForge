# Tests

Install the locked development tools from the repo root:

```powershell
uv sync --locked --extra dev
.venv/Scripts/python.exe -m pytest
```

On POSIX use `.venv/bin/python`. `pyproject.toml` sets `-v --tb=short`.
Use `--collect-only -q` to discover current tests; keep this guide focused on
contracts rather than test counts or temporary implementation phases.
`httpx` comes with the dev extra so web tests do not silently skip. Both database
Python drivers are default dependencies. Importer unit tests use fake connections;
live database connectivity, permissions, and server-side file access need a
separate integration run when that is the task.

## Choose checks by the changed behavior

All filenames in the table are under `tests/`. Pass the relevant files to
`.venv/Scripts/python.exe -m pytest`.

| Change | Useful test groups |
|---|---|
| Config/coercion | `test_config_loader.py`, `test_schema.py`, `test_state.py` |
| Sales worker boundary | `test_sales_contract.py`, `test_worker_cfg_validation.py`, `test_state.py` |
| Sales sampling / determinism | `test_sales_determinism_workers.py`, `test_sales_determinism_chunksize.py`, `test_sales_snapshot.py` |
| CPU-independent generation / tied ranks | `test_cpu_determinism.py` (fresh processes with native and baseline NumPy CPU dispatch) |
| Temporal mix | `test_temporal_mix.py`, `test_customer_temporal_mix.py`, `test_product_temporal_mix.py`, `test_temporal_mix_calibration.py` |
| Counter-based sampling | `test_product_sampling_counter.py`, `test_channel_time_counter.py`, `test_hashing.py` |
| Sales output schemas / writers | `test_sales_schema_consistency.py`, `test_sales_writer.py`, `test_sales_writer_atomic.py`, `test_delta_writer_schema.py` |
| Dates registry / calendars | `test_dates.py`, `test_dates_snapshot.py` |
| Workforce / temporal coverage | `test_workforce_acceptance.py`, `test_workforce_verification.py`, `test_workforce_sql_examples.py`, `test_temporal_contracts.py`, `test_workforce_published_contract.py`, `test_store_warehouse_causality.py`, `test_coverage_preflight.py` |
| SQL generation / casing | `test_dialect.py`, `test_dialect_postgres.py`, `test_constraint_generation.py`, `test_view_generation.py`, `test_identifier_case_e2e.py`, `test_reemit_sql.py` |
| Importers / PowerShell | `test_sql_import_hardening.py`, `test_postgres_import.py`, `test_import_entrypoints.py`, `test_powershell_driver_preflight.py` |
| Web routes / preview / import | `test_web_api.py`, `test_web_routes.py`, `test_web_data_preview.py`, `test_web_import_routes.py` |
| Frontend build and serving | `test_web_frontend.py`; also `npm run build:check` from `web/frontend/` |
| Packaging / published output | `test_package_output.py`, `test_packaging.py`, `test_published_data_conformance.py`, `test_analytical_quality.py` |
| Product taxonomy policy columns | `test_product_taxonomy_policy.py` (policy tables, derivations, cache invalidation, SQL roster, all six PBIP templates) |
| Realism experiment tooling (`scripts/realism/`) | `test_realism_tools.py` (work-directory isolation, experiment definitions, metric formulas, provisional band verdicts; runs no pipeline) |
| Inventory / promotions generators | `test_inventory_snapshot.py`, `test_promotions_snapshot.py` (legacy fingerprints, worker invariance, identities); `test_inventory_demand_driven.py`, `test_promotions_planned.py` (opt-in modern models) |
| Reference datasets | `test_reference_expectations.py` (tier-4 expectations of the legacy and modern references, tier-5 acceptance across seeds; runs no pipeline unless opted in) |
| Benchmark / release tooling | `test_benchmark_release.py`, `test_release_manifest.py`, `test_release_validator.py` |

Use the relevant area skill for additional focused tests; this table is not the
entire suite. PowerShell tests run Windows PowerShell 5.1 and PowerShell 7 when
available, skip unavailable shells, and mock installation rather than changing
the developer's environment.

## Requirement tiers

Markers registered in `pyproject.toml` say which kind of requirement a test
enforces ([realism roadmap](../docs/GENERATOR_REALISM_ROADMAP.md), Phase 5):

| Marker | Asserts | Failure means |
|---|---|---|
| `tier1_integrity` | Keys, grains, domains and identities, for every configuration | Bug; blocks the build |
| `tier2_determinism` | Same seed and config give identical output across workers, chunk sizes, CPU dispatch and partitioning; stored fingerprints | Bug; blocks the build |
| `tier3_realism` | Provisional business-realism bands over the supported matrix | Triage; not binding until confirmed |
| `tier4_reference` | Approved properties of a named reference dataset | Intentional change needs review and a documented re-baseline |
| `tier5_variation` | Distributions across seed sweeps | A shift signals a behavior change |

Only modules whose tier is clear are tagged (for example `-m tier2_determinism`
selects the worker, chunk-size, CPU and snapshot guardrails); an untagged test is
not tier-free. Tier-3 bands live in `docs/realism/bands_provisional.yaml` and are
evaluated over stored or new matrix results by
`scripts/realism/evaluate_bands.py`, a manual or scheduled job (the matrix takes
about 20 minutes), not part of the unit suite. `test_realism_tools.py` checks
that the evaluator reproduces the stored legacy verdicts and that every modern
matrix run is inside every band.

Tier 4 and tier 5 cover the two reference datasets (roadmap Phase 5b): legacy
(`T42`: seed 42, checked-in config) and modern (`M42`: the same plus
`inventory.model: demand_driven` and `promotions.model: planned_calendar`).
Each has an expectation file, `tests/golden/reference_legacy.json` and
`tests/golden/reference_modern.json`, holding the reference run's metrics
(tier 4; counts exact, ratios to a relative 1e-6) and their distributions over
seeds 1–12 (tier 5). `test_reference_expectations.py` checks the files against
the stored matrix results and the 3b/4b across-seed criteria without generating
data. Regenerating both references takes about 40 seconds and is opt-in:

```powershell
$env:CONTOSOFORGE_REFERENCE_CHECK = "1"
try { .venv/Scripts/python.exe -m pytest tests/test_reference_expectations.py -q }
finally { Remove-Item Env:CONTOSOFORGE_REFERENCE_CHECK }
```

The seed sweep stays in the scheduled matrix. After an intended change to a
reference, rerun its matrix specs, rebuild the files with
`scripts/realism/reference_expectations.py write` and explain the diff; the
legacy file should never change.

## Sales determinism and stored snapshots

Workforce checks establish different kinds of evidence:

- `test_workforce_acceptance.py` runs the real pipeline in temporary directories,
  with a separate version directory and FX-master copy. Its oracle enumerates
  every operating day and evaluates every emitted employee/store/date tuple
  without calling the generator's workforce lookup or quality-report helpers.
  The scenario requires openings, closures, renovation reassignments, and
  transfers to occur. It checks flat sales and split-order attribution,
  employment boundaries, primary-assignment exclusivity, original hierarchy,
  and dataset-end staffing. This is sampled end-to-end evidence, not a proof
  over every seed/configuration.
- `test_workforce_verification.py` injects independently specified invalid and
  valid cases into diagnostics. It checks whether the diagnostics detect errors;
  passing it alone does not prove the generator avoids those errors.
- `test_coverage_preflight.py` and `test_transfers.py` isolate repair and transfer
  rules. The runner-level backfill case additionally detects omitted input
  columns that direct helper tests cannot expose.
- `test_workforce_sql_examples.py` executes published example queries and the
  retained workforce view bodies on hand-built data. It checks relational
  results: visitors versus home managers, fractional FTE, historical eligibility,
  and order-level averages. SQLite execution is not live SQL Server/PostgreSQL
  compilation or deployment evidence.
- Roster, schema, rendering, and TMDL visibility assertions establish published
  shape and wiring. They do not independently establish business correctness,
  effective-date filtering in Power BI measures, or reporting authority.

Snapshots establish reproducibility against accepted output. Worker/CPU
comparisons establish invariance across execution settings. Neither establishes
that the accepted output is business-correct: sibling runs can share a bug.
Use the independent workforce cases alongside them. Live database execution,
Power BI measure evaluation, additional seeds, and other configured sales roles
remain separate integration/coverage questions.

These are different checks:

- **Worker invariance:** fixed seed/config/chunk size, different worker counts,
  identical canonical sales fingerprints. Keep the second seed `20250701` in
  `test_sales_determinism_workers.py`; it exercises a cache path seed 1234 misses.
- **Chunk-shape invariance:** row totals, monthly row totals, and monthly distinct
  customer coverage agree across chunk sizes. Full row multiset identity is not
  asserted; chunk-sharded order labels and chunk-local draws may differ.
- **Absolute fingerprints:** `test_sales_snapshot.py` checks each fixture/worker/
  chunk-size cell against `tests/_snapshots/sales_fact_fingerprints.json`.
  The fingerprint covers schema, count, and key-sorted LF-normalized values;
  it is not a hash of physical parquet files.

Reuse `tests/sales_gen.py` (`small_config`, `run_pipeline_stage`, `load_sales`)
for small pipeline tests. It reads the real YAML defaults, patches scale and
paths, and supplies fixed seeds. Use temporary output/dimension directories and
isolate `src.versioning.version_store.VERSION_DIR` when exercising versioning;
do not overwrite the developer's dimension cache or generated datasets.

A behavior-preserving edit must leave stored fingerprints unchanged. When an
intentional generation change moves output, first inspect the affected cells
and explain the change. Regenerate the sales baseline with:

```powershell
$env:REGEN_SALES_SNAPSHOT = "1"
try { .venv/Scripts/python.exe -m pytest tests/test_sales_snapshot.py -q }
finally { Remove-Item Env:REGEN_SALES_SNAPSHOT }
```

Restore the previous value instead if the caller already set that environment
variable. POSIX equivalent:

```bash
REGEN_SALES_SNAPSHOT=1 .venv/bin/python -m pytest tests/test_sales_snapshot.py -q
```

Commit the explained baseline diff with the behavior change.

Inventory and promotions have legacy fingerprints of their own, pinned so that
opt-in models can prove the legacy path unchanged:
`tests/_snapshots/inventory_snapshot_fingerprints.json` (single-process and
forced-parallel paths at two worker counts, quarterly grain, and the ABC
write-back) and `tests/_snapshots/promotions_fingerprints.json`. Regenerate an
explained change with `REGEN_INVENTORY_SNAPSHOT=1` or
`REGEN_PROMOTIONS_SNAPSHOT=1`, as above. The strict xfail
`test_parallel_path_matches_single_process` records that the legacy parallel
inventory path differs from the single-process path (per-chunk seeds); when
partition-independent draws remove that, drop the marker.

The modern models have fingerprints of their own:
`tests/_snapshots/inventory_demand_driven_fingerprints.json` (monthly,
quarterly, and monthly without the policy columns; regenerate with
`REGEN_INVENTORY_DEMAND_DRIVEN_SNAPSHOT=1`) and the `planned_promotions/*`
cells of `sales_fact_fingerprints.json` (`REGEN_SALES_SNAPSHOT=1`).

Dates and store cluster snapshots have their own fixture/regen mechanisms; inspect
`test_dates_snapshot.py` and `test_store_cluster_snapshot.py` before updating
`tests/golden/dates_snapshots.json` or
`tests/_snapshots/store_cluster_fingerprints.json`.

Some historical regressions used strict `xfail` markers. Inspect the current
markers rather than assuming an old phase plan is still active. If a fixed
behavior produces strict XPASS, remove that marker and retain the assertion.

## Release checks versus working-tree checks

`scripts/validate_web_release.py` validates an isolated archive of **committed
HEAD**. Run local pytest/build checks to validate uncommitted work. The release
validator can be useful after committing, but cannot certify pending edits.
`scripts/benchmark_output_modes.py` defaults to a 20M-row workload; provide
explicit small `--rows` and `--workers` values for a smoke benchmark.
