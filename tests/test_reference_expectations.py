"""Tier-4/5 expectations for the reference dataset (roadmap Phase 5b).

The expectation file ``tests/golden/reference.json`` is built by
``scripts/realism/reference_expectations.py write`` from the sensitivity-matrix
results. The unit suite checks it against the recorded results and the
acceptance criteria without generating data. Regenerating the reference takes
about 20 seconds and is opt-in:

    CONTOSOFORGE_REFERENCE_CHECK=1 python -m pytest tests/test_reference_expectations.py

The seed sweep behind the tier-5 distributions stays in the scheduled matrix.
"""
from __future__ import annotations

import os

import pytest
import yaml

from scripts.realism.common import isolated_config, read_jsonl
from scripts.realism.reference_expectations import (
    REFERENCE_OVERRIDES, REFERENCE_PREFIX, RESULTS, SEEDS, build_expectation, check_reference,
    compare_metrics, golden_path, load_expectation, tier5_checks,
)
from scripts.realism.sensitivity_matrix import matrix_specs

_CHECK_ENV = "CONTOSOFORGE_REFERENCE_CHECK"


@pytest.fixture(scope="module")
def expectation() -> dict:
    return load_expectation()


# ── tier 4: the reference ───────────────────────────────────────────


@pytest.mark.tier4_reference
def test_expectation_file_is_well_formed(expectation):
    assert golden_path().name == "reference.json"
    assert expectation["overrides"] == REFERENCE_OVERRIDES
    assert expectation["tier4"]["lines"] > 0 and expectation["tier4"]["inv_rows"] > 0
    assert len(expectation["tier5"]["specs"]) == len(SEEDS) >= 12
    assert expectation["tier5"]["metrics"], "no tier-5 distributions recorded"


@pytest.mark.tier4_reference
def test_reference_overrides():
    """The reference is the checked-in config at seed 42; the sweep varies only the seed."""
    assert REFERENCE_OVERRIDES == {"defaults.seed": 42}
    specs = {name: overrides for name, _, overrides in matrix_specs()}
    assert specs[f"{REFERENCE_PREFIX}42 seed 42"] == REFERENCE_OVERRIDES
    for s in SEEDS:
        name = next(n for n in specs if n.startswith(f"{REFERENCE_PREFIX}{s:02d} "))
        assert specs[name] == {"defaults.seed": s}


@pytest.mark.tier4_reference
def test_reference_config_validates(tmp_path):
    """The reference config loads through the real config normalizer."""
    from src.engine.config.config import load_config

    cfg = isolated_config(tmp_path, REFERENCE_OVERRIDES)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    loaded = load_config(path)
    assert loaded.defaults.seed == 42
    assert loaded.inventory.enabled


@pytest.mark.tier4_reference
def test_expectation_matches_recorded_results(expectation):
    """The checked-in expectation is exactly what the recorded matrix rows give.

    If the matrix results were re-recorded, rebuild the file with
    ``reference_expectations.py write`` and explain the change.
    """
    rebuilt = build_expectation(read_jsonl(RESULTS))
    assert rebuilt["tier4"] == expectation["tier4"]
    assert rebuilt["tier5"] == expectation["tier5"]


@pytest.mark.tier4_reference
def test_reference_calibration(expectation):
    """Approved properties of the reference (the current calibration)."""
    t4 = expectation["tier4"]
    assert t4["categories_with_sales"] == 16
    assert t4["inv_reorder_flag_rate"] < 0.6
    assert 0.0 < t4["inv_unit_fill_rate"] <= 1.0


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
def test_reference_regenerates(tmp_path):
    diffs = check_reference(tmp_path / "work")
    assert not diffs, "reference changed:\n" + "\n".join(diffs)


# ── tier 5: distributions across seeds ──────────────────────────────


@pytest.mark.tier5_variation
def test_tier5_distributions_recorded(expectation):
    metrics = expectation["tier5"]["metrics"]
    for key in ("discount_rate", "discount_rate_year_range", "inv_agg_cov_days", "inv_stockout_rate"):
        d = metrics[key]
        assert d["min"] <= d["median"] <= d["max"]
        assert d["range"] == pytest.approx(d["max"] - d["min"])


@pytest.mark.tier5_variation
@pytest.mark.parametrize("index", range(6))
def test_tier5_acceptance(expectation, index):
    """3b: coverage and stockout spreads no wider than the retired legacy model.
    4b: relative discount-rate spread at least half of legacy while the within-run year
    range falls."""
    check = tier5_checks(expectation)[index]
    assert check["ok"], f"{check['check']}: {check['value']:.4g}, legacy {check['legacy']:.4g}"
