# Review Map

The generator divided into 14 parts, each small enough to review on its own.
This is a map only: code stays where it is, and every source file belongs to
exactly one part.

To start a review, name the part: *"Review part 4"* or *"Review part 4, pricing
only"*. A reviewer should read that part's files, treat its **Takes in** and
**Hands on** lines as the boundary, and note problems found outside the boundary
against the part that owns them instead of following them.

## The parts

| Reviewed | # | Part | Stage | Lines |
|:---:|---|---|---|---:|
| ✅ | 1 | [Settings and command line](#part-1-settings-and-command-line) | Setup | 5,400 |
| ✅ | 2 | [Pipeline control and shared tools](#part-2-pipeline-control-and-shared-tools) | Setup | 4,900 |
| ✅ | 3 | [Customers and subscriptions](#part-3-customers-and-subscriptions) | Dimensions | 6,100 |
| ✅ | 4 | [Products and suppliers](#part-4-products-and-suppliers) | Dimensions | 4,500 |
| ✅ | 5 | [Stores, warehouses and employees](#part-5-stores-warehouses-and-employees) | Dimensions | 5,800 |
| ✅ | 6 | [Dates, currency, promotions and lookups](#part-6-dates-currency-promotions-and-lookups) | Dimensions | 3,600 |
| ✅ | 7 | [Sales: planning](#part-7-sales-planning) | Facts | 4,600 |
| ✅ | 8 | [Sales: building the rows](#part-8-sales-building-the-rows) | Facts | 7,600 |
| | 9 | [Sales: workers, returns and writing](#part-9-sales-workers-returns-and-writing) | Facts | 5,400 |
| | 10 | [Budget, inventory, wishlists and complaints](#part-10-budget-inventory-wishlists-and-complaints) | Facts | 6,000 |
| ✅ | 11 | [Packaging, Power BI and quality report](#part-11-packaging-power-bi-and-quality-report) | Output | 4,700 |
| ✅ | 12 | [SQL scripts and database import](#part-12-sql-scripts-and-database-import) | Output | 6,500 |
| | 13 | [Web interface](#part-13-web-interface) | Interface | 3,300 |
| | 14 | [Maintenance, realism and release scripts](#part-14-maintenance-realism-and-release-scripts) | Tooling | 6,500 |

✅ means the part was reviewed and the agreed fixes are in. Lines are approximate
and count Python only.

## Still open

Found during those reviews and not fixed or checked yet:

- [ ] **Part 10:** stock turns over much more slowly than the target in Warehouses. With the default settings warehouses reach about half of `TargetInventoryTurnover` (median 0.51), just enough to pass. With customer and product history on they reach 0.42, so the quality report fails its turnover check.
- [ ] **Part 10:** with customer history on, some complaints are dated after the customer left (77 of 2,282 in a default run). `src/facts/complaints/runner.py` reads the end dates of current customer versions only.
- [ ] **Part 10:** complaints about late delivery can be about lines that arrived on time. They only leave out lines handed over in the store or downloaded.
- [ ] **Part 12:** run a SQL Server import into a container, where the server sees the files under another path (`-ServerDataPath`). Imports into a local SQL Server work.

## Suggested order

Follow the data, because a mistake upstream shows up in everything after it:

1. **Dimensions:** 4, 3, 5, 6. These are mostly independent of each other.
2. **Sales:** 7, 8, 9, in that order.
3. **Other facts:** 10.
4. **Output:** 11, 12.
5. **Setup, interface and tooling:** 1, 2, 13, 14, whenever convenient.

If the question is only "is the data realistic?", parts 3 to 8 and 10 are enough.

---

## Part 1: Settings and command line

What the user can ask for, and how it is checked before anything runs.

- **Files:** `main.py`, `src/cli.py`, `src/defaults.py`, `src/engine/config/**`, `src/utils/config_*.py`, `src/utils/trend_presets.py`
- **Also:** `config.yaml`, `models.yaml`
- **Takes in:** the two YAML files and command-line flags.
- **Hands on:** validated `cfg` and `models_cfg` objects to every other part.
- **Review for:** settings that are accepted but ignored, wrong precedence (flags beat YAML), unclear errors, trend presets that do not match their names.
- **Tests:** `test_config_loader.py`, `test_schema.py`, `test_customer_profiles.py` (despite its name, this covers trend presets)
- **Read first:** `config-schema` skill, [config guide](CONFIG_GUIDE.md), [models guide](MODELS_GUIDE.md), [CLI reference](cli-reference.md)

## Part 2: Pipeline control and shared tools

What runs, in what order, what is reused from last time, and the helpers everyone uses.

- **Files:** `src/__init__.py`, `src/exceptions.py`, `src/engine/__init__.py`, `src/engine/dimension_loader.py`, `src/engine/runners/**`, `src/versioning/**`, `src/dimensions/__init__.py`, `src/facts/__init__.py`, `src/utils/__init__.py`, `src/utils/hashing.py`, `src/utils/logging_utils.py`, `src/utils/output_utils.py`, `src/utils/pool.py`, `src/utils/shared_arrays.py`, `src/utils/static_schemas.py`, `src/utils/write_metrics.py`
- **Takes in:** validated settings from part 1.
- **Hands on:** run order, cache decisions, published column lists (`static_schemas.py`), shared memory and process pools.
- **Review for:** stale dimensions being reused, missing dependencies between dimensions, published schemas that disagree with what is generated.
- **Tests:** `test_integration.py`, `test_dimension_loader.py`, `test_version_store.py`, `test_run_safety.py`, `test_run_edge_cases.py`, `test_utils.py`, `test_pool.py`, `test_hashing.py`, `test_output_utils_delta.py`, `test_cpu_determinism.py`, `test_determinism.py`, `test_gotchas_and_guards.py`
- **Read first:** [pipeline flowchart](PIPELINE_FLOWCHART.md)

## Part 3: Customers and subscriptions

Who the customers are, how they change over time, and what they subscribe to.

- **Files:** `src/dimensions/customers/**`, `src/utils/name_pools.py`
- **Also:** `data/name_pools/`
- **Takes in:** geography (part 5).
- **Hands on:** customers, customer and organization profiles, plans and customer subscriptions. Sales (parts 7 and 8) depends on customer start and end dates.
- **Split further:** customer attributes (`generator.py`, `helpers.py`, `org_profile.py`), households and referrals, history (`scd2.py`), `subscriptions/`.
- **Review for:** believable combinations of age, income, education and family; history rows that overlap or leave gaps; subscriptions outside a customer's lifetime.
- **Tests:** `test_customer_semantics.py`, `test_customer_realism.py`, `test_subscriptions.py`, `test_dimensions.py` (shared with part 5)
- **Read first:** [customer dimensions](CUSTOMER_DIMENSIONS.md)

## Part 4: Products and suppliers

What is sold, how it is categorized, and what it costs.

- **Files:** `src/dimensions/products/**`, `src/utils/price_grid.py` (part 8 uses it too)
- **Also:** `data/contoso_products/`
- **Takes in:** the source catalog and the pricing bands in `models.yaml`.
- **Hands on:** products, product profile, categories and suppliers to promotions (6), sales (7 and 8) and inventory (10).
- **Split further:** catalog (`catalog_builder.py`, the `contoso_*` files), `pricing.py`, `product_profile.py`, history (`scd2.py`), `taxonomy_policy.py`, suppliers and certification (`suppliers.py`, `sourcing.py`), color families (`families.py`).
- **Review for:** price and margin believable within each category, variants linked to the right base product, price history without gaps.
- **Watch:** with product history on, `BaseProductID` matches `ProductID`, not `ProductKey`.
- **Tests:** `test_products.py`, `test_product_realism.py`, `test_product_scd2.py`, `test_product_taxonomy_policy.py`, `test_product_dimension_cache.py`
- **Read first:** [product taxonomy examples](PRODUCT_TAXONOMY_DAX_EXAMPLES.md)

## Part 5: Stores, warehouses and employees

Where the business operates and who works there. These stay together because
store openings and closures drive warehouse allocation and staff assignments.

- **Files:** `src/dimensions/geography.py`, `src/dimensions/stores/**`, `src/dimensions/warehouses/**`, `src/dimensions/employees/**`
- **Also:** `data/geography/`
- **Takes in:** the geography master file.
- **Hands on:** geography to customers (3); stores, employees and store assignments to sales (7 and 8); warehouses to inventory (10).
- **Split further:** geography; stores and warehouses; employees and HR; assignments and transfers.
- **Review for:** staff assigned to closed stores, days with no salesperson, overlapping primary assignments, moves abroad, staffing far from plan, believable store sizes and hierarchy.
- **Tests:** `test_geography.py`, `test_dimensions.py` (shared with part 3), `test_warehouses.py`, `test_mid_window_openings.py`, `test_store_cluster_snapshot.py`, `test_store_warehouse_causality.py`, `test_store_workforce_realism.py`, `test_transfers.py`, `test_workforce_acceptance.py`, `test_workforce_published_contract.py`, `test_workforce_verification.py`, `test_workforce_sql_examples.py`
- **Read first:** [workforce verification](WORKFORCE_VERIFICATION.md)

## Part 6: Dates, currency, promotions and lookups

The calendars, exchange rates, promotion plan and small reference tables.

- **Files:** `src/dimensions/dates/**`, `src/dimensions/exchange_rates/**`, `src/dimensions/promotions.py`, `src/dimensions/promotions_planned.py`, `src/dimensions/lookups.py`, `src/dimensions/return_reasons.py`, `src/integrations/**`, `src/utils/promotion_rates.py`
- **Also:** `data/exchange_rates_master/`
- **Takes in:** the global date range, product categories (part 4) for promotion scope, and countries (part 5) for holidays of one country.
- **Hands on:** dates, time, currency, exchange rates, promotions, channels, loyalty tiers, acquisition channels and return reasons.
- **Split further:** dates and time; currency and exchange rates; promotions; lookups.
- **Review for:** fiscal and 4-4-5 calendar correctness, missing rate dates, promotion timing and depth.
- **Tests:** `test_dates.py`, `test_dates_snapshot.py`, `test_promotions_planned.py`, `test_promotions_snapshot.py`, `test_fx_rates.py`, `test_published_data_conformance.py`
- **Read first:** [promotion model design](PROMOTION_MODEL_DESIGN.md)

## Part 7: Sales: planning

Everything decided once, before the parallel workers start.

- **Files:** `src/facts/sales/__init__.py`, `src/facts/sales/sales.py`, `src/facts/sales/prep/**`
- **Takes in:** all dimensions (parts 3 to 6) and `models_cfg`.
- **Hands on:** the monthly plan (rows, orders, distinct customers) and the worker settings to parts 8 and 9.
- **Review for:** monthly totals that follow the chosen trend, customer growth, salesperson coverage, memory and chunk sizing.
- **Watch:** the monthly plan is global. Nothing may be allocated per chunk.
- **Tests:** `test_coverage_preflight.py`, `test_sales_contract.py`, `test_worker_cfg_validation.py`, `test_sales_bugpins.py`, `test_customer_temporal_mix.py`, `test_product_temporal_mix.py`
- **Read first:** `sales-internals` skill

## Part 8: Sales: building the rows

Who bought what, where, when, how many and at what price. This is the largest
part and the one that most shapes realism, so review it in the pieces below.

- **Files:** `src/facts/sales/sales_logic/**`, `src/facts/sales/sales_models/**`
- **Takes in:** the plan and worker settings from part 7.
- **Hands on:** finished sales rows for each chunk to part 9.
- **Split further:**
  - **8a Customers and orders:** `core/customer_sampling.py`, `core/allocation.py`, `core/orders.py`, `eligibility.py`
  - **8b Product choice and row assembly:** `chunk_builder.py`, `core/store_choice.py`, `core/product_choice.py`, `weights.py`, `columns.py`, `globals.py`, `plan_math.py`
  - **8c Price, quantity, promotion and delivery:** `pricing_pipeline.py`, `quantity_model.py`, `core/pricing.py`, `core/promotions.py`, `core/delivery.py`
  - **8d Mix changing over time:** `temporal_mix.py`, `temporal_mix_diagnostics.py`
- **Review for:** believable baskets and repeat buying, sales only while customer, store and product are active, discounts that agree with promotions, ID overflow.
- **Watch:** results must not change with the number of workers. `UnitPrice` and `UnitCost` are fixed per product and month.
- **Tests:** `test_sales_logic.py`, `test_shopping.py`, `test_pricing_pipeline.py`, `test_quantity_model.py`, `test_state.py`, `test_order_date_clamp.py`, `test_employee_key_drop.py`, `test_chunk_id_integrity.py`, `test_store_demand_weight.py`, `test_channel_time_counter.py`, `test_temporal_mix.py`, `test_temporal_mix_calibration.py`, `test_sales_phase3_fidelity.py`, `test_sales_single_source.py`, `test_sales_determinism_workers.py`, `test_sales_determinism_chunksize.py`, `test_sales_snapshot.py`
- **Read first:** `sales-internals` skill, [analytical semantics](ANALYTICAL_SEMANTICS.md)

## Part 9: Sales: workers, returns and writing

Running the chunks in parallel, deriving order headers and returns, and saving files.

- **Files:** `src/facts/sales/sales_worker/**`, `src/facts/sales/sales_writer/**`, `src/facts/sales/chunk_result.py`, `src/facts/sales/format_writer.py`, `src/facts/sales/output_assembler.py`, `src/facts/sales/output_paths.py`
- **Takes in:** plan and settings (7), rows (8), return reasons (6).
- **Hands on:** sales, order header/detail and returns files to part 11; per-chunk summaries to part 10.
- **Split further:** worker setup and tasks; `returns_builder.py`; writers and merging.
- **Review for:** returns before delivery or above the quantity bought, headers that disagree with lines, lost or duplicated chunks, different results between CSV, Parquet and Delta.
- **Tests:** `test_multi_event_returns.py`, `test_salesperson_performance.py`, `test_chunk_result_collector.py`, `test_sales_schema_consistency.py`, `test_sales_writer.py`, `test_sales_writer_atomic.py`, `test_delta_writer_schema.py`, `test_write_path_optimizations.py`
- **Read first:** `sales-internals` skill

## Part 10: Budget, inventory, wishlists and complaints

The other fact tables, built from summaries of sales.

- **Files:** `src/facts/budget/**`, `src/facts/inventory/**`, `src/facts/wishlists/**`, `src/facts/complaints/**`, `src/facts/shared/**`
- **Takes in:** per-chunk sales summaries (9) and dimensions (3 to 6).
- **Hands on:** four independent sets of fact tables to part 11.
- **Split further:** one folder at a time; each can be reviewed alone, with `shared/` as background.
- **Review for:** stock that does not reconcile with sales, budgets that track actuals too perfectly, complaints before the order, wishlist conversions before the wish.
- **Watch:** inventory updates `ABCClassification` in `product_profile.parquet`, which part 4 owns.
- **Tests:** `test_inventory_demand_driven.py`, `test_wishlists.py`, `test_complaints.py`, `test_fact_writers.py`, `test_temporal_contracts.py`, `test_sales_channel_budget_decouple.py`, `test_sales_logic.py` (budget and inventory cases)
- **Read first:** [inventory model design](INVENTORY_MODEL_DESIGN.md)

## Part 11: Packaging, Power BI and quality report

Turning working files into the final dataset folder, and checking it.

- **Files:** `src/engine/packaging/**`, `src/engine/powerbi_packaging.py`, `src/engine/powerbi_model_sync.py`, `src/engine/quality_report.py`
- **Also:** `samples/powerbi/`
- **Takes in:** dimension files (3 to 6), fact files (9 and 10), SQL generators (12).
- **Hands on:** the folder in `generated_datasets/`.
- **Split further:** packaging; Power BI project and templates; `quality_report.py`.
- **Review for:** missing or partly copied tables, Power BI columns and relationships that differ from the data, quality checks that cannot fail.
- **Tests:** `test_package_output.py`, `test_packaging.py`, `test_powerbi_model_sync.py`, `test_quality_report.py`, `test_analytical_quality.py`, `test_reemit_sql.py`
- **Read first:** [analytical semantics](ANALYTICAL_SEMANTICS.md)

## Part 12: SQL scripts and database import

Table, key, index and view scripts, and loading SQL Server and PostgreSQL.

- **Files:** `src/tools/sql/**`, `scripts/sql/**`
- **Also:** `scripts/run_sql_server_import.ps1`, `scripts/run_postgres_import.ps1`
- **Takes in:** published schemas (2) and a packaged CSV dataset (11).
- **Hands on:** SQL scripts to part 11, and a loaded database.
- **Split further:** script generation; the two importers; views; verification queries.
- **Review for:** wrong keys or types, unsafe quoting, differences between the two databases, views that double count.
- **Watch:** keys, indexes and views come from `schema_model.py`. Passing tests use fake connections, so they do not prove a live import works.
- **Tests:** `test_sql_tools.py`, `test_dialect.py`, `test_dialect_postgres.py`, `test_constraint_generation.py`, `test_view_generation.py`, `test_name_map.py`, `test_identifier_case.py`, `test_identifier_case_e2e.py`, `test_identifier_case_wiring.py`, `test_verification_gating.py`, `test_postgres_constraints.py`, `test_postgres_indexes.py`, `test_postgres_views_and_admin.py`, `test_postgres_import.py`, `test_sql_import_hardening.py`, `test_sql_import_reliability.py`, `test_import_entrypoints.py`, `test_powershell_driver_preflight.py`, `test_powershell_import_python.py`
- **Read first:** `sql-and-dialects` skill, [operations guides](operations/)

## Part 13: Web interface

The browser screens and the server behind them.

- **Files:** `web/**`
- **Takes in:** settings from the browser, checked by part 1.
- **Hands on:** generation and import runs, started as separate processes.
- **Split further:** server (`api.py`, `routes/`); browser code (`web/frontend/`).
- **Review for:** screens that disagree with the real settings, simultaneous edits, stopping a run cleanly, exposure beyond localhost.
- **Watch:** `web/frontend/dist/` is built output; review the source instead. Frontend source is not in the line count above.
- **Tests:** `test_web_api.py`, `test_web_routes.py`, `test_web_data_preview.py`, `test_web_import_routes.py`, `test_web_frontend.py`
- **Read first:** `web-layer` skill

## Part 14: Maintenance, realism and release scripts

Tools run separately from the generator. A normal generation run does not call them.

- **Files:** `scripts/*.py`, `scripts/realism/**`, `src/tools/customer_analytics.py`
- **Also:** the remaining `scripts/*.ps1`, `.github/`, `docs/realism/`
- **Takes in:** finished datasets, or a configuration to experiment with.
- **Hands on:** reports, optimized files and release checks.
- **Split further:** file optimization; realism experiments; verifiers; benchmarks and release.
- **Review for:** tools that overwrite data unexpectedly, verifiers that repeat the generator's own assumptions.
- **Tests:** `test_realism_tools.py`, `test_reference_expectations.py`, `test_verify_employee_store_sales.py`, `test_optimize_parquet_dict.py`, `test_benchmark_release.py`, `test_release_manifest.py`, `test_release_validator.py`
- **Read first:** [realism results](realism/README.md)

---

## Keeping this map current

After a part is reviewed and its fixes are in, tick it in the table and list anything
left over under **Still open**.

When a source or test file is added or moved, put it in one part. If a file seems
to belong to two, give it to the part that writes the output and mention it under
**Takes in** for the other.
