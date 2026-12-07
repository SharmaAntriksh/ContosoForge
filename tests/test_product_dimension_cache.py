from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import pandas as pd
import pytest

from src.dimensions.products import contoso_loader, generate_product_dimension, run_suppliers
from src.dimensions.products.generator import load_product_dimension
from src.engine.config.config_schema import AppConfig
from src.engine.runners import dimensions_runner
from src.versioning import version_store
from tests import sales_gen


@pytest.fixture(autouse=True)
def isolate_versions(tmp_path, monkeypatch):
    versions = tmp_path / "versions"
    versions.mkdir()
    monkeypatch.setattr(version_store, "VERSION_DIR", versions)


def test_force_products_invalidates_products_suppliers_and_promotions(tmp_path, monkeypatch):
    invalidated = []
    specs = [replace(spec, run_fn=lambda cfg, path: None) for spec in dimensions_runner.DIM_SPECS]
    monkeypatch.setattr(dimensions_runner, "DIM_SPECS", specs)
    monkeypatch.setattr(dimensions_runner, "delete_version", lambda name, folder: invalidated.append(name))

    dimensions_runner.generate_dimensions(AppConfig(), tmp_path, force_regenerate={"products"})

    # Promotions scope categories by the catalog's sales weights, so they follow products.
    assert invalidated == ["products", "promotions", "suppliers"]


@pytest.mark.parametrize("scd2", [False, True])
def test_date_only_changes_refresh_product_tables(tmp_path, scd2):
    cfg = AppConfig(
        defaults={"dates": {"start": "2024-01-01", "end": "2024-01-31"}},
        products={"num_products": 20, "scd2": {
            "enabled": scd2, "revision_frequency": 1, "revision_probability": 0.99,
        }},
    )
    run_suppliers(cfg, tmp_path)
    assert generate_product_dimension(cfg, tmp_path)["_regenerated"]
    assert not generate_product_dimension(cfg, tmp_path)["_regenerated"]

    cfg.defaults.dates.start = "2024-01-31"
    shifted = generate_product_dimension(cfg, tmp_path)
    assert shifted["_regenerated"]
    assert (shifted["product"]["EffectiveStartDate"] == pd.Timestamp("2024-01-31")).all()

    cfg.defaults.dates.end = "2024-03-31"
    extended = generate_product_dimension(cfg, tmp_path)
    assert extended["_regenerated"]
    assert (extended["product"]["VersionNumber"].max() > 1) == scd2
    assert extended["product"]["ProductKey"].equals(extended["product_profile"]["ProductKey"])
    assert not generate_product_dimension(cfg, tmp_path)["_regenerated"]

    (tmp_path / "product_profile.parquet").unlink()
    assert generate_product_dimension(cfg, tmp_path)["_regenerated"]


def test_catalog_cache_tracks_selected_source_and_fallback(tmp_path, monkeypatch):
    catalog_dir = tmp_path / "catalog"
    catalog_dir.mkdir()
    original = Path("data/contoso_products")
    combined = catalog_dir / "products.parquet"
    selected = catalog_dir / "contoso_products.parquet"
    copyfile(original / combined.name, combined)
    monkeypatch.setattr(contoso_loader, "_SOURCE_DIR", catalog_dir)

    cfg = AppConfig(products={"catalog": "contoso", "num_products": 20})
    run_suppliers(cfg, tmp_path)
    assert load_product_dimension(cfg, tmp_path)[2]
    assert not load_product_dimension(cfg, tmp_path)[2]

    catalog = pd.read_parquet(combined)
    catalog.loc[catalog["Source"] == "Contoso", "ProductName"] = "Updated fallback"
    catalog.to_parquet(combined, index=False)
    products, _, regenerated = load_product_dimension(cfg, tmp_path)
    assert regenerated
    assert (products["ProductName"] == "Updated fallback").all()

    copyfile(original / selected.name, selected)
    assert load_product_dimension(cfg, tmp_path)[2]
    catalog.to_parquet(combined, index=False)
    assert not load_product_dimension(cfg, tmp_path)[2]

    catalog = pd.read_parquet(selected)
    catalog["ProductName"] = "Updated selected source"
    catalog.to_parquet(selected, index=False)
    products, _, regenerated = load_product_dimension(cfg, tmp_path)
    assert regenerated
    assert (products["ProductName"] == "Updated selected source").all()


def test_supplier_cache_tracks_sparse_keys_and_assignment_toggle(tmp_path):
    cfg = AppConfig(products={"num_products": 40}, suppliers={"num_suppliers": 4})
    run_suppliers(cfg, tmp_path)
    path = tmp_path / "suppliers.parquet"
    suppliers = pd.read_parquet(path)
    suppliers["SupplierKey"] = [10, 20, 30, 40]
    suppliers.to_parquet(path, index=False)
    assert load_product_dimension(cfg, tmp_path)[2]

    suppliers["SupplierKey"] = [10, 21, 29, 40]
    suppliers.to_parquet(path, index=False)
    _, profile, regenerated = load_product_dimension(cfg, tmp_path)
    assert regenerated
    assert set(profile["SupplierKey"]) == {10, 21, 29, 40}

    cfg.products.supplier_assignment = {"enabled": False}
    run_suppliers(cfg, tmp_path)
    _, profile, regenerated = load_product_dimension(cfg, tmp_path)
    assert regenerated
    assert set(profile["SupplierKey"]) == {0}
    assert set(pd.read_parquet(path)["SupplierKey"]) == {0, 1, 2, 3, 4}

    cfg.products.supplier_assignment = {"enabled": True}
    run_suppliers(cfg, tmp_path)
    _, profile, regenerated = load_product_dimension(cfg, tmp_path)
    assert regenerated
    assert set(profile["SupplierKey"]) == set(pd.read_parquet(path)["SupplierKey"]) == {1, 2, 3, 4}


def test_csv_rerun_publishes_valid_supplier_and_product_history(tmp_path):
    from src.engine.runners.pipeline_runner import run_pipeline

    final = tmp_path / "final"
    cfg = sales_gen.small_config(
        dims_dir=tmp_path / "dims", scratch_dir=tmp_path / "scratch", final_dir=final,
        workers=1, chunk_size=1_000, customers=1_000, total_rows=2_000,
    )
    fx_master = tmp_path / "fx_master.parquet"
    copyfile(Path("data/exchange_rates_master/fx_master.parquet"), fx_master)
    cfg["exchange_rates"]["master_file"] = str(fx_master)
    cfg["defaults"]["dates"]["start"] = "2022-01-31"
    cfg["sales"]["file_format"] = "csv"
    cfg["products"]["supplier_assignment"] = {"enabled": False}
    cfg["products"]["scd2"]["enabled"] = True
    config_path, models_path = sales_gen.write_configs(tmp_path, cfg)
    run_pipeline(config_path=config_path, models_config_path=models_path)
    first_packages = set(final.iterdir())

    cfg["defaults"]["dates"]["start"] = "2022-02-28"
    config_path, models_path = sales_gen.write_configs(tmp_path, cfg)
    rerun = run_pipeline(config_path=config_path, models_config_path=models_path)
    assert rerun["dimensions"]["regenerated"]["products"]
    package, = set(final.iterdir()) - first_packages

    suppliers = pd.read_csv(next(package.rglob("suppliers.csv")))
    profile = pd.read_csv(next(package.rglob("product_profile.csv")))
    assert set(profile["SupplierKey"]) == {0}
    assigned = profile.merge(suppliers, on="SupplierKey", how="left", validate="many_to_one")
    assert (assigned["SupplierName"] == "Unassigned").all()
    assert assigned[["Country", "ReliabilityScore"]].isna().all().all()

    products = pd.read_csv(next(package.rglob("products.csv")))
    assert set(products.loc[products["VersionNumber"] == 1, "EffectiveStartDate"]) == {"2022-02-28"}
    sales = pd.concat([pd.read_csv(path) for path in package.rglob("sales_chunk*.csv")])
    assert len(sales) == 2_000
    sold = sales.merge(products, on="ProductKey", how="left", validate="many_to_one")
    assert sold["OrderDate"].between(sold["EffectiveStartDate"], sold["EffectiveEndDate"]).all()
