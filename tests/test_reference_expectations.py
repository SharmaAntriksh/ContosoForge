"""Tier-4/5 expectations for the legacy and modern reference datasets (roadmap Phase 5b).

The expectation files under ``tests/golden/`` are built by
``scripts/realism/reference_expectations.py write`` from the sensitivity-matrix
results. The unit suite checks them against the recorded results and the
acceptance criteria without generating data. Regenerating a reference takes
about 20 seconds per reference and is opt-in:

    CONTOSOFORGE_REFERENCE_CHECK=1 python -m pytest tests/test_reference_expectations.py

The seed sweep behind the tier-5 distributions stays in the scheduled matrix.
"""
from __future__ import annotations

import os

import pytest
import yaml

from scripts.realism.common import isolated_config, read_jsonl
from scripts.realism.reference_expectations import (
    REFERENCES, RESULTS, SEEDS, build_expectation, check_reference, compare_metrics,
    golden_path, load_expectation, tier5_checks,
)
from scripts.realism.sensitivity_matrix import MODERN_OVERRIDES, matrix_specs

_REFS = sorted(REFERENCES)
_CHECK_ENV = "CONTOSOFORGE_REFERENCE_CHECK"


@pytest.fixture(scope="module")
def expectations() -> dict[str, dict]:
    return {ref: load_expectation(ref) for ref in _REFS}


# ── tier 4: the named references ────────────────────────────────────


@pytest.mark.tier4_reference
@pytest.mark.parametrize("reference", _REFS)
def test_expectation_file_is_well_formed(expectations, reference):
    exp = expectations[reference]
    assert golden_path(reference).name == f"reference_{reference}.json"
    assert exp["reference"] == reference
    assert exp["overrides"] == REFERENCES[reference][1]
    assert exp["tier4"]["lines"] > 0 and exp["tier4"]["inv_rows"] > 0
    assert len(exp["tier5"]["specs"]) == len(SEEDS) >= 12
    assert exp["tier5"]["metrics"], "no tier-5 distributions recorded"


@pytest.mark.tier4_reference
def test_reference_overrides():
    """Legacy is the checked-in config at seed 42; modern adds only the model switches."""
    assert REFERENCES["legacy"][1] == {"defaults.seed": 42}
    assert REFERENCES["modern"][1] == {"defaults.seed": 42, **MODERN_OVERRIDES}
    assert MODERN_OVERRIDES["inventory.model"] == "demand_driven"
    assert MODERN_OVERRIDES["promotions.model"] == "planned_calendar"
    specs = {name: overrides for name, _, overrides in matrix_specs()}
    for reference, (prefix, overrides) in REFERENCES.items():
        assert specs[f"{prefix}42 " + ("seed 42" if reference == "legacy" else "modern, seed 42")] == overrides
        for s in SEEDS:
            name = next(n for n in specs if n.startswith(f"{prefix}{s:02d} "))
            assert specs[name] == {**overrides, "defaults.seed": s}


@pytest.mark.tier4_reference
@pytest.mark.parametrize("reference", _REFS)
def test_reference_config_validates(tmp_path, reference):
    """Both reference configs load through the real config normalizer."""
    from src.engine.config.config import load_config

    cfg = isolated_config(tmp_path, REFERENCES[reference][1])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    loaded = load_config(path)
    expected_inventory = "demand_driven" if reference == "modern" else "legacy"
    expected_promotions = "planned_calendar" if reference == "modern" else "legacy"
    assert loaded.inventory.model == expected_inventory
    assert loaded.promotions.model == expected_promotions


@pytest.mark.tier4_reference
@pytest.mark.parametrize("reference", _REFS)
def test_expectations_match_recorded_results(expectations, reference):
    """The checked-in expectations are exactly what the recorded matrix rows give.

    If the matrix results were re-recorded, rebuild the files with
    ``reference_expectations.py write`` and explain the change.
    """
    rebuilt = build_expectation(reference, read_jsonl(RESULTS))
    assert rebuilt["tier4"] == expectations[reference]["tier4"]
    assert rebuilt["tier5"] == expectations[reference]["tier5"]


@pytest.mark.tier4_reference
def test_legacy_reference_calibration(expectations):
    """Approved properties of the legacy reference (the current calibration)."""
    t4 = expectations["legacy"]["tier4"]
    assert t4["categories_with_sales"] == 16
    assert t4["categories_meeting_gm"] == 7
    assert t4["inv_reorder_flag_rate"] == 1.0
    assert "inv_unit_fill_rate" not in t4  # legacy publishes no policy columns


@pytest.mark.tier4_reference
def test_modern_reference_shares_the_sales_volume(expectations):
    """The model switches change inventory and promotions, not the order volume."""
    legacy, modern = expectations["legacy"]["tier4"], expectations["modern"]["tier4"]
    assert modern["lines"] == legacy["lines"]
    assert modern["catalog_product_ids"] == legacy["catalog_product_ids"]
    assert modern["inv_reorder_flag_rate"] < 0.6
    assert 0.0 < modern["inv_unit_fill_rate"] <= 1.0


@pytest.mark.tier4_reference
def test_compare_metrics_tolerances():
    base = {"lines": 10, "rate": 0.25, "kind": "1"}
    assert compare_metrics(base, dict(base)) == []
    assert compare_metrics(base, {**base, "rate": 0.25 * (1 + 1e-9)}) == []
    assert compare_metrics(base, {**base, "rate": 0.2501})
    assert compare_metrics(base, {**base, "lines": 11})
    assert compare_metrics(base, {**base, "kind": "2"})
    assert compare_metrics(base, {"lines": 10, "rate": 0.25})
    assert compare_metrics(base, {**base, "extra": 1})


@pytest.mark.tier4_reference
@pytest.mark.skipif(os.environ.get(_CHECK_ENV) != "1",
                    reason=f"regenerates a full reference; set {_CHECK_ENV}=1")
@pytest.mark.parametrize("reference", _REFS)
def test_reference_regenerates(tmp_path, reference):
    diffs = check_reference(reference, tmp_path / "work")
    assert not diffs, f"{reference} reference changed:\n" + "\n".join(diffs)


# ── tier 5: distributions across seeds ──────────────────────────────


@pytest.mark.tier5_variation
@pytest.mark.parametrize("reference", _REFS)
def test_tier5_distributions_recorded(expectations, reference):
    metrics = expectations[reference]["tier5"]["metrics"]
    for key in ("discount_rate", "discount_rate_year_range", "inv_agg_cov_days", "inv_stockout_rate"):
        d = metrics[key]
        assert d["min"] <= d["median"] <= d["max"]
        assert d["range"] == pytest.approx(d["max"] - d["min"])


@pytest.mark.tier5_variation
@pytest.mark.parametrize("index", range(6))
def test_tier5_acceptance(expectations, index):
    """3b: coverage and stockout spreads no wider than legacy. 4b: discount-rate
    spread at least half of legacy while the within-run year range falls."""
    check = tier5_checks(expectations["legacy"], expectations["modern"])[index]
    assert check["ok"], f"{check['check']}: modern {check['modern']:.4g}, legacy {check['legacy']:.4g}"
