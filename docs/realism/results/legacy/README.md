# Retired results (two-model era)

Results recorded while the generator still had two inventory models
(`inventory.model: legacy | demand_driven`) and two promotion models
(`promotions.model: legacy | planned_calendar`), up to tag `legacy-models-archive` (commit `0335a17`).
The legacy models were removed afterwards; the demand-driven inventory and
the planned-calendar promotions are now the only models.

These files are kept as the evidence behind the design documents
(`docs/INVENTORY_MODEL_DESIGN.md`, `docs/PROMOTION_MODEL_DESIGN.md`) and the
Phase 3–6 roadmap entries. Nothing in the test suite reads them, and the
scripts that produced the prototype and ablation files exist only in the git
history (check out the `legacy-models-archive` tag to rerun them).

- `sensitivity_matrix.*`: the 58-spec matrix, legacy (`T`, `P`, `S`, …) and
  modern (`M`) rows.
- `reference_legacy.json`, `reference_modern.json`: the two Phase 5b
  reference expectations. The tier-5 spreads of the legacy reference are
  frozen in `scripts/realism/reference_expectations.py`
  (`RETIRED_LEGACY_TIER5`) as the acceptance baseline.
- `taxonomy_attainment*`, `taxonomy_coverage_candidates.csv`: Phase 6
  attainment under both models and the coverage-target candidates (K5 was
  adopted).
- `inventory_ablation_*`, `inventory_policy_prototype_*`: Phase 3a evidence.
- `promotion_calendar_prototype_*`, `promotion_counterfactuals.*`: Phase 4a
  evidence.
- `semantics_reference.*`: analytical-semantics rows for the legacy reference.
