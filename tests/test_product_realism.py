"""The product dimension must look like a real catalog, and its settings must work."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.dimensions.products.contoso_loader import load_contoso_products
from src.dimensions.products.families import add_family_key, family_keys
from src.dimensions.products.pricing import apply_product_pricing, snap_drifted_prices
from src.dimensions.products.products import generate_product_dimension
from src.dimensions.products.scd2 import generate_scd2_versions
from src.dimensions.products.sourcing import (
    SUBCATEGORY_SECTOR, assign_suppliers_by_brand, supplier_sectors,
)
from src.dimensions.products.suppliers import generate_suppliers_table, run_suppliers
from src.engine.config.config import build_product_pricing, drop_duplicate_pricing, load_config
from src.engine.config.config_schema import AppConfig
from src.exceptions import ConfigError
from src.facts.inventory.runner import _drop_not_stocked
from src.facts.sales.sales_models import pricing_pipeline as pp

CATALOG = "data/contoso_products/products.parquet"


def _build(folder, **products):
    cfg = AppConfig(products={"pricing": build_product_pricing(products), **products})
    run_suppliers(cfg, folder)
    out = generate_product_dimension(cfg, folder)
    df = out["product"].merge(out["product_profile"].drop(columns="ProductID"), on="ProductKey")
    df = df.merge(out["subcategory"][["SubcategoryKey", "Subcategory", "CategoryKey"]], on="SubcategoryKey")
    df = df.merge(out["category"][["CategoryKey", "Category"]], on="CategoryKey")
    return df.merge(pd.read_parquet(folder / "suppliers.parquet"), on="SupplierKey"), out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from src.versioning import version_store

    folder = tmp_path_factory.mktemp("dims")
    (folder / "versions").mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(version_store, "VERSION_DIR", folder / "versions")
        yield _build(folder)


@pytest.fixture(scope="module")
def catalog(built):
    return built[0]


# -- Prices -----------------------------------------------------------------

def test_products_keep_their_catalog_price(catalog):
    raw = pd.read_parquet(CATALOG)
    price = raw.assign(n=raw["ProductName"].str.split().str.join(" ")).drop_duplicates("n").set_index("n")
    price = price["UnitPrice" if "UnitPrice" in price else "ListPrice"]
    ratio = catalog["ListPrice"] / catalog["ProductName"].map(price)
    assert ratio.between(0.95, 1.05).all()


def test_price_does_not_depend_on_the_other_products():
    df = load_contoso_products(None, "all")
    cfg = build_product_pricing({})
    alone = apply_product_pricing(df.iloc[100:200], cfg, seed=1)
    together = apply_product_pricing(df, cfg, seed=1).iloc[100:200]
    pd.testing.assert_frame_equal(alone[["ListPrice", "UnitCost"]], together[["ListPrice", "UnitCost"]])


def test_value_scale_multiplies_prices_and_the_range_caps_them():
    df = pd.DataFrame({"ProductKey": [1, 2, 3, 4], "ListPrice": [0.5, 40.0, 100.0, 900.0], "UnitCost": 0.1})
    cfg = build_product_pricing({"value_scale": 2, "price_range": [5, 1000]})
    assert apply_product_pricing(df, cfg, seed=1)["ListPrice"].tolist() == [5.09, 79.99, 199.99, 999.99]


def _models_appearance(monkeypatch, change=None):
    with open("models.yaml", encoding="utf-8") as f:
        models = yaml.safe_load(f)["models"]
    if change:
        change(models["pricing"]["appearance"])
    monkeypatch.setattr(pp.State, "models_cfg", models, raising=False)
    pp._reset_caches()
    return pp._load_appearance_cfg()


@pytest.fixture
def clean_price_caches():
    yield
    pp._reset_caches()


@pytest.mark.parametrize("limits, lowest, highest", [
    ([20, 4000], 20.99, 3999.99),
    ([1, 999], 1.09, 989.99),
    ([100, 2500], 104.99, 2499.99),  # 100.99 is no price point: steps are 5 above 100
    ([0.99, 5500], 0.99, 5499.99),
])
def test_products_at_a_price_limit_sell_at_list_price(monkeypatch, clean_price_caches, limits, lowest, highest):
    df = pd.DataFrame({"ProductKey": range(1, 2002), "ListPrice": np.geomspace(0.5, 9000, 2001)})
    price = apply_product_pricing(df, build_product_pricing({"price_range": limits}), seed=1)["ListPrice"].to_numpy()
    assert (price.min(), price.max()) == (lowest, highest)
    acfg = _models_appearance(monkeypatch)
    u = np.random.default_rng(0).random((2, price.size))
    np.testing.assert_allclose(pp._snap_unit_price(price, acfg, hash_round=u[0], hash_end=u[1]), price, atol=0.006)


def test_cheap_products_stay_profitable(catalog):
    margin = 1 - catalog["UnitCost"] / catalog["ListPrice"]
    assert margin.between(0.20 - 0.051, 0.35 + 0.051).all()
    low, cost = snap_drifted_prices(np.array([0.4, 1.0, 9000.0]), np.array([0.3, 0.7, 6000.0]), build_product_pricing({}))
    assert low.tolist() == [0.99, 0.99, 5499.99]
    assert (cost < low).all()


@pytest.mark.parametrize("margins", [[0.01, 0.03], [0.02, 0.06], [0.05, 0.15]])
def test_low_margins_survive_rounding(monkeypatch, clean_price_caches, margins):
    df = load_contoso_products(None, "all")
    cfg = build_product_pricing({"margin_range": margins})
    out = apply_product_pricing(df, cfg, seed=1)
    price, cost = out["ListPrice"].to_numpy(), out["UnitCost"].to_numpy()
    assert (cost < price).all()

    for drift in (0.93, 1.04):
        new_price, new_cost = snap_drifted_prices(price * drift, cost * drift, cfg)
        assert (np.round(new_cost, 2) < np.round(new_price, 2)).all()

    _models_appearance(monkeypatch)
    monkeypatch.setattr(pp.State, "date_pool", np.array(["2021-01-01"], dtype="datetime64[D]"), raising=False)
    monkeypatch.setattr(pp.State, "product_scd2_active", False, raising=False)
    sold = pp.build_prices(
        np.full(price.size, np.datetime64("2023-06-15")), np.ones(price.size),
        {"final_unit_price": price, "final_unit_cost": cost, "discount_amt": 0 * price, "final_net_price": price},
        product_ids=out["ProductKey"].to_numpy())
    assert (sold["final_unit_cost"] < sold["final_unit_price"]).all()


def test_price_history_keeps_the_configured_ending():
    cfg = build_product_pricing({})
    cfg["appearance"]["price_ending"] = 0.0
    price, _ = snap_drifted_prices(np.array([50.3, 61.0, 121.0]), np.array([30.0, 40.0, 80.0]), cfg)
    assert price.tolist() == [50.0, 60.0, 120.0]


def test_an_undrifted_price_sells_at_list_price(catalog, monkeypatch, clean_price_caches):
    acfg = _models_appearance(monkeypatch)
    price = catalog["ListPrice"].to_numpy()
    u = np.random.default_rng(0).random((2, price.size))
    np.testing.assert_allclose(pp._snap_unit_price(price, acfg, hash_round=u[0], hash_end=u[1]), price, atol=0.006)
    # Drifted prices are rounded up as often as down, at every price level.
    for level in (1.23, 7.77, 33.3, 333.3):
        n = np.full(20_000, level)
        u = np.random.default_rng(1).random((2, n.size))
        assert pp._snap_unit_price(n, acfg, hash_round=u[0], hash_end=u[1]).mean() == pytest.approx(level, rel=0.01)


def test_small_discounts_are_not_rounded_away(monkeypatch, clean_price_caches):
    disc, price = np.array([0.0, 0.32, 0.598, 1.8]), np.array([1.99, 1.99, 2.99, 8.99])
    acfg = _models_appearance(monkeypatch)
    np.testing.assert_allclose(pp._snap_discount(disc, price, acfg), [0.0, 0.30, 0.55, 1.75])
    # models.yaml files from before the fine steps start at $1.
    old = _models_appearance(monkeypatch, lambda a: a["discount"].update(bands=[{"max": 10, "step": 1}]))
    np.testing.assert_allclose(pp._snap_discount(disc, price, old), [0.0, 0.32, 0.59, 1.0])


def test_every_price_version_changes_the_price():
    n = 400
    base = pd.DataFrame({
        "ProductKey": np.arange(1, n + 1), "ProductID": np.arange(1, n + 1),
        "ListPrice": 29.99, "UnitCost": 20.0,
    })
    scd2 = SimpleNamespace(revision_frequency=6, price_drift=0.04, max_versions=4, revision_probability=0.9)
    out = generate_scd2_versions(
        np.random.default_rng(3), base, scd2, pd.Timestamp("2021-01-01"), pd.Timestamp("2025-12-31"))
    before = out.groupby("ProductID")[["ListPrice", "UnitCost"]].shift()
    later = out["VersionNumber"] > 1
    assert later.any()
    assert (out.loc[later, ["ListPrice", "UnitCost"]] != before[later]).any(axis=1).all()
    assert (out["VersionNumber"] == out.groupby("ProductID").cumcount() + 1).all()
    assert (out.groupby("ProductID")["IsCurrent"].sum() == 1).all()


def test_colors_of_a_product_share_their_price_history():
    base = apply_product_pricing(load_contoso_products(None, "all"), build_product_pricing({}), seed=1)
    base["ProductID"] = base["ProductKey"]
    scd2 = SimpleNamespace(revision_frequency=12, price_drift=0.2, max_versions=4, revision_probability=0.6)
    out = generate_scd2_versions(
        np.random.default_rng(3), base, scd2, pd.Timestamp("2021-01-01"), pd.Timestamp("2025-12-31"))
    assert (out["VersionNumber"] > 1).any()
    history = out.groupby("ProductID")[["EffectiveStartDate", "ListPrice", "UnitCost"]].agg(tuple).astype(str).sum(axis=1)
    first = base.set_index("ProductID")
    launch = [family_keys(first), first["ListPrice"], first["UnitCost"]]
    assert first.groupby(launch).ngroups < len(first) - 1000
    assert (history.reindex(first.index).groupby(launch).nunique() == 1).all()


# -- Attributes -------------------------------------------------------------

def test_colors_of_a_product_share_everything_but_demand(catalog, built):
    families = add_family_key(catalog).groupby("FamilyKey")
    assert (families.size() > 1).sum() > 1000
    for col in ("Material", "Style", "WeightKg", "LengthCm", "TargetGender", "AgeGroup", "SeasonalityProfile",
                "CountryOfOrigin", "CertificationType", "PackagingType", "FulfillmentType", "LeadTimeDays",
                "BrandTier", "WarrantyMonths", "DefectRateBase", "SupplierKey"):
        assert (families[col].nunique() == 1).all(), col
    same_price = families["ListPrice"].nunique() == 1
    assert (families["UnitCost"].nunique()[same_price] == 1).all()
    assert families["PopularityScore"].nunique().max() > 1
    assert "FamilyKey" not in built[1]["product"] and "FamilyKey" not in built[1]["product_profile"]


def test_gender_comes_from_whole_words_in_the_name(catalog):
    other = catalog[~catalog["Category"].isin(["Clothing & Apparel", "Health & Beauty"])]
    words = {"Male": r"\b(?:men|boys?)\b", "Female": r"\b(?:women|girls?)\b"}
    for gender, pattern in words.items():
        named = other["ProductName"].str.contains(pattern, case=False, regex=True)
        assert named.any()
        assert ((other["TargetGender"] == gender) == named).all()


def test_services_are_not_goods(catalog):
    services = catalog[catalog["Subcategory"] == "Computer Setup & Service"]
    assert len(services) > 0
    for col in ("ShippingClass", "FulfillmentType", "PackagingType", "Material"):
        assert (services[col] == "Service").all(), col
    for col in ("WeightKg", "VolumeCm3", "LeadTimeDays", "WarrantyMonths", "ReorderPointUnits", "SafetyStockUnits"):
        assert (services[col] == 0).all(), col
    assert (catalog["FulfillmentType"] == "Service").sum() == len(services)


def test_products_that_skip_the_warehouse_are_never_in_stock(catalog, tmp_path):
    demand = pd.DataFrame({"ProductKey": [1, 2, 3, 4, 5, 2], "QuantitySold": 1})
    assert _drop_not_stocked(demand, tmp_path) is demand
    pd.DataFrame({
        "ProductKey": [1, 2, 3, 4, 5], "FulfillmentType": ["Stocked", "Service", "3PL", "DropShip", "Digital"],
    }).to_parquet(tmp_path / "product_profile.parquet")
    assert _drop_not_stocked(demand, tmp_path)["ProductKey"].tolist() == [1, 3]

    stocked = catalog["FulfillmentType"].isin(["Stocked", "3PL"])
    assert 0.8 < stocked.mean() < 0.95
    for col in ("ReorderPointUnits", "SafetyStockUnits"):
        assert (catalog.loc[stocked, col] > 0).all() and (catalog.loc[~stocked, col] == 0).all(), col


def test_certifications_fit_the_product(catalog):
    by = catalog.groupby("CertificationType")["Category"].unique()
    assert set(by["FDA"]) == {"Food & Beverage", "Health & Beauty"}
    assert not {"Food & Beverage", "Clothing & Apparel"} & set(by["UL"])


def test_names_have_no_stray_spaces(built):
    for name in ("category", "subcategory", "product"):
        df = built[1][name]
        for col in df.select_dtypes(include=["object", "string"]):
            text = df[col].dropna().astype(str)
            assert (text == text.str.split().str.join(" ")).all(), (name, col)


# -- Suppliers --------------------------------------------------------------

def test_suppliers_fit_the_product_and_brand(catalog):
    assert (supplier_sectors(catalog["SupplierName"]) == catalog["Subcategory"].map(SUBCATEGORY_SECTOR)).all()
    assert set(catalog.loc[catalog["SupplierType"] == "PrivateLabel", "Brand"]) == {"Contoso"}
    per_brand = catalog.groupby("Brand")["SupplierKey"].nunique()
    assert per_brand.median() <= 4
    assert catalog["SupplierKey"].nunique() > 200


@pytest.mark.parametrize("n", [1, 3, 12])
def test_few_suppliers_still_cover_every_product(n):
    df = load_contoso_products(None, "contoso")
    names = np.full(len(df), "Laptops", dtype=object)
    names[:5] = "Not a known subcategory"
    suppliers = generate_suppliers_table(num_suppliers=n, start_key=50)
    keys = assign_suppliers_by_brand(df, suppliers, names, seed=1)
    assert set(keys) <= set(suppliers["SupplierKey"])


# -- Settings ---------------------------------------------------------------

def _config_file(tmp_path, **sections):
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for name, values in sections.items():
        cfg[name] = {**(cfg.get(name) or {}), **values}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.mark.parametrize("products, message", [
    ({"margin_range": [0.3, 0.3]}, "margin_range"),
    ({"margin_range": [0, 0.3]}, "margin_range"),
    ({"value_scale": -1}, "value_scale"),
    ({"value_scale": None}, "value_scale"),
    ({"price_range": [50, 10]}, "price_range"),
    ({"price_range": [1, float("nan")]}, "price_range"),
    ({"pricing": {"base": {"value_scale": 0}}}, "value_scale"),
    ({"pricing": {"base": {"max_unit_price": 0}}}, "max_unit_price"),
    ({"pricing": {"cost": {"min_margin_pct": 0.4, "max_margin_pct": 0.2}}}, "max_margin_pct"),
    ({"pricing": {"brand_normalization": True}}, "brand_normalization must be a mapping"),
])
def test_unusable_price_settings_stop_the_load(tmp_path, products, message):
    with pytest.raises(ConfigError, match=message):
        load_config(_config_file(tmp_path, products=products))


@pytest.mark.parametrize("sections, message", [
    ({"suppliers": {"num_supliers": 5}}, "num_supliers"),
    ({"suppliers": {"num_suppliers": 0}}, "at least 1"),
    ({"products": {"supplier_assignment": {"stratgy": "uniform"}}}, "stratgy"),
    ({"products": {"supplier_assignment": {"strategy": "by_bran"}}}, "by_brand"),
])
def test_misspelled_supplier_settings_stop_the_load(tmp_path, sections, message):
    path = _config_file(tmp_path, **sections)
    with pytest.raises(ValueError, match=message):
        load_config(path)
    load_config(path, lenient=True)  # datasets packaged before the check


def test_supplier_seed_override_is_used(tmp_path, monkeypatch):
    from src.versioning import version_store

    monkeypatch.setattr(version_store, "VERSION_DIR", tmp_path)
    cfg = load_config(_config_file(tmp_path, suppliers={"seed": 1, "override": {"seed": 5}}))
    run_suppliers(cfg, tmp_path)
    made = pd.read_parquet(tmp_path / "suppliers.parquet")
    assert made["SupplierName"].tolist() == generate_suppliers_table(seed=5)["SupplierName"].tolist()


def test_settings_that_pricing_overrules_are_named(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr("src.utils.logging_utils.warn", warnings.append)
    load_config(_config_file(tmp_path, products={}))
    assert warnings == []
    pricing = build_product_pricing({"price_range": [7, 70], "margin_range": [0.15, 0.45]})
    load_config(_config_file(tmp_path, products={"pricing": pricing}))
    assert len(warnings) == 1 and "products.price_range" in warnings[0] and "margin_range" not in warnings[0]


def test_written_settings_hold_prices_once():
    simple = {"value_scale": 1.5, "price_range": [2.0, 50.0]}
    products = {**simple, "pricing": build_product_pricing(simple)}
    drop_duplicate_pricing(products)
    assert products == simple
    custom = {"base": {"value_scale": 3.0}}
    products = {**simple, "pricing": custom}
    drop_duplicate_pricing(products)
    assert products == {"pricing": custom}


def test_web_yaml_editor_and_form_change_the_same_prices(monkeypatch):
    testclient = pytest.importorskip("starlette.testclient")
    import web.shared_state as state
    from web.api import app

    with state._cfg_lock:
        monkeypatch.setattr(state, "_cfg", state._base_config())
    client = testclient.TestClient(app, base_url="http://localhost")

    def edit(change):
        cfg = yaml.safe_load(client.get("/api/config/yaml").text)
        change(cfg["products"])
        assert client.post("/api/config/yaml", json={"yaml_text": yaml.safe_dump(cfg)}).status_code == 200

    edit(lambda p: p.update(price_range=[3, 333], margin_range=[0.11, 0.22]))
    form = client.get("/api/config").json()
    assert (form["minPrice"], form["maxPrice"], form["marginMin"], form["marginMax"]) == (3, 333, 0.11, 0.22)

    assert client.post("/api/config", json={"values": {"maxPrice": 444, "valueScale": 2}}).status_code == 200
    products = yaml.safe_load(client.get("/api/config/yaml").text)["products"]
    assert products["price_range"] == [3, 444] and products["value_scale"] == 2 and "pricing" not in products

    # A hand-written pricing block stays in charge, and the form still edits it.
    def custom(p):
        p["pricing"] = {**build_product_pricing(p), "base": {"value_scale": 1, "min_unit_price": 9, "max_unit_price": 99,
                                                             "rescale_to_range": True}}
    edit(custom)
    client.post("/api/config", json={"values": {"minPrice": 8}})
    products = yaml.safe_load(client.get("/api/config/yaml").text)["products"]
    assert products["pricing"]["base"]["min_unit_price"] == 8 and "price_range" not in products
