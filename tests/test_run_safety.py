"""A run must check its settings first, survive interruption and honour "off".

Covers --clean, --dry-run validation, interrupted dimension builds, --only sales
against dimensions from other settings, and switches that left old data behind.
"""
from __future__ import annotations

import copy
import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from src.engine.config.config import load_config
from src.engine.config.config_schema import AppConfig, ModelsConfig
from src.engine.runners import dimensions_runner, pipeline_runner
from src.engine.runners.pipeline_runner import PipelineOverrides, run_pipeline
from src.exceptions import ConfigError
from src.versioning import version_store
from tests import sales_gen


@pytest.fixture
def versions(tmp_path, monkeypatch):
    folder = tmp_path / "versions"
    folder.mkdir()
    monkeypatch.setattr(version_store, "VERSION_DIR", folder)
    return folder


class Workspace:
    """One config + models pair with private dimension, scratch and final folders."""

    def __init__(self, root):
        self.root = root
        self.dims = root / "dims"
        self.final = root / "final"
        self.cfg = sales_gen.small_config(
            dims_dir=self.dims, scratch_dir=root / "scratch", final_dir=self.final,
            workers=1, chunk_size=12_000, total_rows=3_000, customers=400,
        )
        # A private copy: building rates may extend the shared master file.
        master = root / "fx_master.parquet"
        shutil.copyfile(
            sales_gen.REPO_ROOT / "data/exchange_rates_master/fx_master.parquet", master,
        )
        self.cfg["exchange_rates"]["master_file"] = str(master)
        self.models = sales_gen.models_config()

    def run(self, **kwargs):
        cfg_path, models_path = self.root / "config.yaml", self.root / "models.yaml"
        cfg_path.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        models_path.write_text(yaml.safe_dump(self.models), encoding="utf-8")
        return run_pipeline(
            config_path=str(cfg_path), models_config_path=str(models_path), **kwargs,
        )

    def table(self, name):
        return pd.read_parquet(self.dims / f"{name}.parquet")


@pytest.fixture
def ws(tmp_path, versions):
    return Workspace(tmp_path)


def _set(tree, path, value):
    *parents, last = path.split(".")
    for key in parents:
        tree = tree.setdefault(key, {})
    tree[last] = value


# ---------------------------------------------------------------------------
# --clean
# ---------------------------------------------------------------------------

@pytest.fixture
def old_dataset(ws):
    old = ws.final / "earlier run"
    old.mkdir(parents=True)
    (old / "sales.parquet").write_bytes(b"old")
    return old


def test_clean_keeps_datasets_when_settings_are_wrong(ws, old_dataset):
    ws.models["models"]["macro_demand"]["trend"] = "steady-grwth"
    with pytest.raises(ConfigError, match="Unknown trend preset"):
        ws.run(clean=True)
    assert (old_dataset / "sales.parquet").exists()


def test_clean_removes_datasets_only_after_success(ws, old_dataset, monkeypatch):
    monkeypatch.setattr(pipeline_runner, "generate_dimensions", lambda *a, **k: {})

    def fail_sales(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline_runner, "run_sales_pipeline", fail_sales)
    with pytest.raises(OSError, match="disk full"):
        ws.run(clean=True)
    assert old_dataset.exists()

    def write_dataset(*args, **kwargs):
        assert old_dataset.exists()
        (ws.final / "new run").mkdir()

    monkeypatch.setattr(pipeline_runner, "run_sales_pipeline", write_dataset)
    ws.run(clean=True)
    assert [p.name for p in ws.final.iterdir()] == ["new run"]


def test_run_ends_by_naming_the_output_folder(ws, monkeypatch, capsys):
    folder = ws.final / "2026-01-01 Customers 400 Sales 3K Parquet"
    monkeypatch.setattr(pipeline_runner, "generate_dimensions", lambda *a, **k: {})
    monkeypatch.setattr(pipeline_runner, "run_sales_pipeline", lambda *a, **k: folder)
    result = ws.run()
    assert result["final_folder"] == str(folder)
    lines = capsys.readouterr().out.strip().splitlines()
    assert "All pipelines completed" in lines[-2]
    assert lines[-1].endswith(f"| Output folder: {folder.name}")


def test_dimensions_only_run_names_no_output_folder(ws, monkeypatch, capsys):
    monkeypatch.setattr(pipeline_runner, "generate_dimensions", lambda *a, **k: {})
    result = ws.run(only="dimensions")
    assert result["final_folder"] is None
    assert "Output folder:" not in capsys.readouterr().out


@pytest.mark.parametrize("dims", ["dims", "work/dims", "."])
def test_clean_keeps_working_folders_inside_the_output_root(ws, old_dataset, monkeypatch, dims):
    """The dimensions this run just built must survive, wherever they live."""
    folder = ws.final / dims
    ws.cfg["sales"]["parquet_folder"] = str(folder)

    def build(cfg, parquet_dims, **kwargs):
        (parquet_dims / "customers.parquet").write_bytes(b"new")
        return {}

    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pipeline_runner, "generate_dimensions", build)
    monkeypatch.setattr(pipeline_runner, "run_sales_pipeline", lambda *a, **k: None)
    ws.run(clean=True)
    assert (folder / "customers.parquet").read_bytes() == b"new"
    if dims != ".":
        assert not old_dataset.exists()


# ---------------------------------------------------------------------------
# Validation before anything runs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path, value", [
    ("inventry.enabled", False),
    ("returns.return_rate", 8),
    ("returns.min_days_after_sale", 90),
    ("complaints.complaint_rate", 3),
    ("wishlists.participation_rate", -1),
    ("subscriptions.churn_rate", 25),
    ("stores.closing.close_share", 20),
    ("sales.sales_output", "order"),
    ("sales.advanced.compression", "snapy"),
    ("sales.advanced.compression", "uncompressed"),  # PyArrow only knows "none"
    ("sales.max_lines_per_order", 0),
    ("dates.include.weekly_fiscal.weekly_type", "Nearst"),
    ("dates.include.weekly_fiscal.quarter_week_type", "446"),
    ("dates.fiscal_start_month", 15),
    ("customers.region_mix", {"US": 0}),
    ("exchange_rates.base_currency", "EUR"),
    ("inventory.abc_filter", ["Z"]),
])
def test_dry_run_rejects_bad_config_value(ws, path, value):
    _set(ws.cfg, path, value)
    with pytest.raises((ConfigError, ValueError)):
        ws.run(dry_run=True)


@pytest.mark.parametrize("path, value", [
    ("modles", {}),
    ("models.macro_demand.trend", "steady-grwth"),
    ("models.macro_demand.seasonality", "xmas"),
    ("models.quantity.min_qty", 9),
    ("models.quantity.monthly_factors", [1.0] * 11),
])
def test_dry_run_rejects_bad_models_value(ws, path, value):
    _set(ws.models, path, value)
    with pytest.raises((ConfigError, ValueError)):
        ws.run(dry_run=True)


@pytest.mark.parametrize("overrides", [
    {"start_date": "banana"},
    {"start_date": "01/02/2022"},
    {"start_date": "2026-01-01", "end_date": "2021-01-01"},
    {"promotions": 100_000},
])
def test_dry_run_rejects_bad_override(ws, overrides):
    with pytest.raises(ConfigError):
        ws.run(dry_run=True, overrides=PipelineOverrides(**overrides))


def test_regen_names_are_checked_and_web_aliases_work(ws):
    with pytest.raises(ConfigError, match="product"):
        ws.run(dry_run=True, regen_dimensions=["product"])
    result = ws.run(dry_run=True, regen_dimensions=["return_reasons", "lookups"])
    assert result["force_regenerate"] == [
        "customer_acquisition_channels", "loyalty_tiers", "return_reason", "sales_channels",
    ]


def test_misspelled_section_gets_a_suggestion(ws):
    ws.cfg["inventry"] = {"enabled": False}
    with pytest.raises(ConfigError, match="did you mean 'inventory'"):
        ws.run(dry_run=True)


def test_choices_ignore_case_and_dumped_configs_still_validate():
    cfg = AppConfig.model_validate({
        "sales": {"compression": "ZSTD", "sales_output": "Both"},
        "dates": {"include": {"weekly_fiscal": {"weekly_type": "nearest"}}},
        "inventory": {"abc_filter": ["a"]},
    })
    assert (cfg.sales.compression, cfg.sales.sales_output) == ("zstd", "both")
    assert cfg.dates.include.weekly_fiscal.weekly_type == "Nearest"
    assert cfg.inventory.abc_filter == ["A"]
    AppConfig.from_raw_dict(cfg.model_dump())
    ModelsConfig.from_raw_dict(sales_gen.models_config())


def test_packaged_config_from_an_older_version_can_still_be_read(ws):
    """SQL re-rendering at import reads the dataset's own, already used config."""
    ws.cfg["old_section"] = {"x": 1}
    ws.cfg["returns"].update(return_rate=8, min_days_after_sale=90)
    path = ws.root / "packaged.yaml"
    path.write_text(yaml.safe_dump(ws.cfg), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)
    assert load_config(path, lenient=True).returns.return_rate == 8


# ---------------------------------------------------------------------------
# Interrupted dimension builds
# ---------------------------------------------------------------------------

def test_interrupted_build_does_not_leave_stale_customers(ws, monkeypatch):
    """Geography rebuilt, then the run stops: the next run must rebuild customers."""
    full_list = list(ws.cfg["exchange_rates"]["to_currencies"])
    ws.run(only="dimensions")
    expected = ws.table("customers")

    ws.cfg["exchange_rates"]["to_currencies"] = ["CAD", "GBP"]
    ws.run(only="dimensions")

    def stop(*args):
        raise KeyboardInterrupt

    ws.cfg["exchange_rates"]["to_currencies"] = full_list
    specs = dimensions_runner.DIM_SPECS
    with monkeypatch.context() as patch:
        patch.setattr(dimensions_runner, "DIM_SPECS", [
            replace(s, run_fn=stop) if s.name == "customers" else s for s in specs
        ])
        with pytest.raises(KeyboardInterrupt):
            ws.run(only="dimensions")
    with pytest.raises(ConfigError, match="did not finish"):
        ws.run(only="sales")

    ws.run(only="dimensions")
    pd.testing.assert_frame_equal(ws.table("customers"), expected)


def test_dependents_lose_their_version_as_soon_as_upstream_changes(tmp_path, monkeypatch):
    dropped = []

    def write(cfg, folder):
        (folder / "geography.parquet").write_bytes(b"new")

    def stop(cfg, folder):
        raise KeyboardInterrupt

    runs = {"geography": write, "customers": stop}
    monkeypatch.setattr(dimensions_runner, "delete_version", lambda name, folder: dropped.append(name))
    monkeypatch.setattr(dimensions_runner, "DIM_SPECS", [
        replace(s, run_fn=runs.get(s.name, lambda cfg, folder: None))
        for s in dimensions_runner.DIM_SPECS
    ])
    with pytest.raises(KeyboardInterrupt):
        dimensions_runner.generate_dimensions(AppConfig(), tmp_path)
    assert sorted(dropped) == ["customers", "promotions", "stores", "warehouses"]


def test_changed_hash_drops_the_old_version(tmp_path, versions):
    """A build that stops midway must not look current after a config revert."""
    out = tmp_path / "x.parquet"
    out.write_bytes(b"A")
    version_store.save_version("x", {"v": "A"}, out)
    assert version_store.should_regenerate("x", {"v": "B"}, out)
    assert version_store.should_regenerate("x", {"v": "A"}, out)


def test_each_dimension_folder_has_its_own_record(tmp_path, versions):
    """Config A, then B with another folder and setting, then A with B's setting."""
    a, b = tmp_path / "a" / "x.parquet", tmp_path / "b" / "x.parquet"
    for path, setting in ((a, "A"), (b, "B")):
        path.parent.mkdir()
        path.write_bytes(b"data")
        version_store.save_version("x", {"v": setting}, path)
    assert not version_store.should_regenerate("x", {"v": "A"}, a)
    assert not version_store.should_regenerate("x", {"v": "B"}, b)
    assert version_store.should_regenerate("x", {"v": "B"}, a)


def test_second_config_does_not_reuse_outdated_dimensions(ws, tmp_path):
    ws.run(only="dimensions")
    old = ws.table("stores")

    first_folder = ws.cfg["sales"]["parquet_folder"]
    ws.cfg["sales"]["parquet_folder"] = str(tmp_path / "other_dims")
    ws.cfg["defaults"]["seed"] = 7
    ws.run(only="dimensions")
    expected = pd.read_parquet(tmp_path / "other_dims" / "stores.parquet")
    assert not old.equals(expected)

    ws.cfg["sales"]["parquet_folder"] = first_folder
    ws.run(only="dimensions")
    pd.testing.assert_frame_equal(ws.table("stores"), expected)


# ---------------------------------------------------------------------------
# --only sales against dimensions from other settings
# ---------------------------------------------------------------------------

@pytest.fixture
def stamped(ws, monkeypatch):
    """Dimensions 'built' by stubs, sales stubbed: only the settings check is real."""
    monkeypatch.setattr(dimensions_runner, "DIM_SPECS", [
        replace(s, run_fn=lambda cfg, folder: None) for s in dimensions_runner.DIM_SPECS
    ])
    ws.sales_runs = []
    monkeypatch.setattr(
        pipeline_runner, "run_sales_pipeline", lambda *a, **k: ws.sales_runs.append(1),
    )
    ws.run(only="dimensions")
    return ws


@pytest.mark.parametrize("change, named", [
    (lambda w: w.models["models"]["macro_demand"].update(trend="decline"), "customers"),
    (lambda w: w.cfg["scale"].update(stores=6), "stores"),
    (lambda w: w.cfg["defaults"].update(dates={"start": "2022-01-01", "end": "2024-12-31"}),
     "dates range"),
    (lambda w: w.cfg["inventory"].update(enabled=True), "products"),
    (lambda w: w.cfg["returns"].update(enabled=True), "return_reason"),
])
def test_only_sales_stops_on_changed_dimension_settings(stamped, change, named):
    change(stamped)
    with pytest.raises(ConfigError, match=named):
        stamped.run(only="sales")
    assert not stamped.sales_runs


@pytest.mark.parametrize("saved", ["older version", "no versions"])
def test_only_sales_stops_on_dimensions_of_another_generator_version(stamped, saved):
    path = stamped.dims / dimensions_runner.STAMP_FILE
    stamp = json.loads(path.read_text(encoding="utf-8"))
    if saved == "older version":
        stamp["versions"]["promotions"] -= 1
    else:
        del stamp["versions"]
    path.write_text(json.dumps(stamp), encoding="utf-8")
    with pytest.raises(ConfigError, match="another version of the generator"):
        stamped.run(only="sales")
    assert not stamped.sales_runs


def test_only_sales_allows_sales_settings_to_change(stamped):
    cfg, models = stamped.cfg, stamped.models["models"]
    cfg["scale"]["sales_rows"] = 5_000
    cfg["sales"]["advanced"].update(workers=2, chunk_size=1_000)
    cfg["stores"]["assortment"] = {"enabled": False}
    cfg["products"]["active_ratio"] = 0.9
    cfg["promotions"]["new_customer_window_months"] = 6
    models["quantity"]["base_poisson_lambda"] = 2.0
    models["pricing"]["inflation"]["annual_rate"] = 0.0
    stamped.run(only="sales")
    assert stamped.sales_runs == [1]


@pytest.mark.parametrize("case", ["seed", "no stamp"])
def test_only_sales_warns_but_continues(stamped, monkeypatch, case):
    warnings = []
    monkeypatch.setattr(dimensions_runner, "warn", warnings.append)
    if case == "seed":
        stamped.cfg["defaults"]["seed"] += 1
    else:
        (stamped.dims / dimensions_runner.STAMP_FILE).unlink()
    stamped.run(only="sales")
    assert len(warnings) == 1 and stamped.sales_runs == [1]


# ---------------------------------------------------------------------------
# Switches that must really switch off
# ---------------------------------------------------------------------------

def test_turning_monthly_rates_off_removes_the_old_file(ws):
    ws.run(only="dimensions")
    monthly = ws.dims / "exchange_rates_monthly.parquet"
    assert monthly.exists()
    stale = monthly.read_bytes()

    ws.cfg["exchange_rates"]["include_monthly"] = False
    ws.run(only="dimensions")
    assert not monthly.exists()

    # Also when the daily table is reused, as in caches left by older versions.
    monthly.write_bytes(stale)
    ws.run(only="dimensions")
    assert not monthly.exists()


@pytest.mark.parametrize("value, enabled", [
    (None, False), ([], False), (["Year"], True), ("absent", True),
])
def test_null_partition_by_disables_delta_partitioning(ws, value, enabled):
    cfg = copy.deepcopy(ws.cfg)
    cfg["sales"]["file_format"] = "deltaparquet"
    cfg["sales"].pop("partition_by", None)
    if value != "absent":
        cfg["sales"]["partition_by"] = value
    path = ws.root / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sales = load_config(path).sales
    assert sales.partition_enabled is enabled
    assert bool(sales.partition_cols) is enabled


def test_turning_inventory_off_restores_abc_classes(tmp_path, versions):
    from src.dimensions.products import run_suppliers
    from src.dimensions.products.generator import load_product_dimension

    cfg = AppConfig(
        defaults={"dates": {"start": "2024-01-01", "end": "2024-12-31"}},
        products={"num_products": 40},
        inventory={"enabled": False},
    )
    run_suppliers(cfg, tmp_path)
    _, clean, _ = load_product_dimension(cfg, tmp_path)

    cfg.inventory = SimpleNamespace(enabled=True)
    _, profile, _ = load_product_dimension(cfg, tmp_path)
    # What the inventory stage does after sales.
    profile.assign(ABCClassification="C").to_parquet(tmp_path / "product_profile.parquet")
    _, reused, regenerated = load_product_dimension(cfg, tmp_path)
    assert not regenerated and (reused["ABCClassification"] == "C").all()

    cfg.inventory = SimpleNamespace(enabled=False)
    _, restored, regenerated = load_product_dimension(cfg, tmp_path)
    assert regenerated
    pd.testing.assert_series_equal(restored["ABCClassification"], clean["ABCClassification"])


@pytest.mark.parametrize("offset, month", [(0, 1), (7, 7)])
def test_retired_fiscal_offset_still_loads(offset, month):
    cfg = AppConfig.from_raw_dict({"dates": {"fiscal_month_offset": offset}})
    assert cfg.dates.fiscal_start_month == month


@pytest.mark.parametrize("codec", ["snappy", "zstd", "gzip", "brotli", "lz4", "none"])
def test_accepted_compression_can_be_written(tmp_path, codec):
    AppConfig.from_raw_dict({"sales": {"total_rows": 1, "compression": codec}})
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "t.parquet", compression=codec)
