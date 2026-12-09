from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.dimensions.stores.generator import GeoContext, generate_store_table
from src.dimensions.stores.lifecycle import backfill_close_reason
from src.dimensions.warehouses.generator import _add_operating_targets
from src.utils.static_schemas import STATIC_SCHEMAS


_DECORATIVE_STORE_COLUMNS = {
    "AvgTransactionValue",
    "CustomerSatisfactionScore",
    "InventoryTurnoverTarget",
    "LastAuditScore",
    "ShrinkageRatePct",
}


def test_store_dimension_drops_disconnected_analytical_columns() -> None:
    stores = generate_store_table(
        geo=GeoContext(geo_keys=np.arange(1, 11, dtype=np.int64)),
        num_stores=50,
        seed=17,
    )

    assert not (_DECORATIVE_STORE_COLUMNS & set(stores.columns))
    assert "SuccessorStoreKey" in stores.columns
    assert not (_DECORATIVE_STORE_COLUMNS & dict(STATIC_SCHEMAS["Stores"]).keys())


def test_close_reasons_require_supporting_business_attributes() -> None:
    n_closed = 400
    close_dates = pd.to_datetime(["2024-06-30"] * n_closed)
    closed = pd.DataFrame({
        "StoreKey": np.arange(1, n_closed + 1, dtype=np.int32),
        "StoreType": ["Supermarket"] * n_closed,
        "GeographyKey": np.resize([1, 2, 3], n_closed),
        "StoreRegionId": np.ones(n_closed, dtype=np.int32),
        "Status": ["Closed"] * n_closed,
        "RevenueClass": np.resize(np.array(["A", "C"], dtype=object), n_closed),
        "OwnershipType": np.resize(
            np.array(["Corporate", "Leased", "Franchise", "Corporate", "Corporate"], dtype=object),
            n_closed,
        ),
        "OpeningDate": pd.to_datetime(["2020-01-01"] * n_closed),
        "ClosingDate": close_dates,
        "RenovationStartDate": pd.NaT,
        "RenovationEndDate": pd.NaT,
    })
    successors = pd.DataFrame({
        "StoreKey": np.arange(1_001, 1_021, dtype=np.int32),
        "StoreType": ["Supermarket"] * 20,
        "GeographyKey": np.resize([1, 2], 20),
        "StoreRegionId": np.ones(20, dtype=np.int32),
        "Status": ["Open"] * 20,
        "RevenueClass": ["B"] * 20,
        "OwnershipType": ["Corporate"] * 20,
        "OpeningDate": pd.to_datetime(["2024-05-01"] * 20),
        "ClosingDate": pd.NaT,
        "RenovationStartDate": pd.NaT,
        "RenovationEndDate": pd.NaT,
    })
    stores = pd.concat([closed, successors], ignore_index=True)

    backfill_close_reason(stores, np.random.default_rng(23))

    closed_out = stores[stores["Status"] == "Closed"]
    assert set(closed_out["CloseReason"]) == {
        "Low Sales",
        "Lease Ended",
        "Restructuring",
        "Franchise Ended",
        "Moved Location",
    }
    assert closed_out.loc[
        closed_out["CloseReason"] == "Low Sales", "RevenueClass"
    ].eq("C").all()
    assert closed_out.loc[
        closed_out["CloseReason"] == "Lease Ended", "OwnershipType"
    ].eq("Leased").all()
    assert closed_out.loc[
        closed_out["CloseReason"] == "Franchise Ended", "OwnershipType"
    ].eq("Franchise").all()

    # The replacement is in the same city, and replaces one store only.
    moved = closed_out[closed_out["CloseReason"] == "Moved Location"]
    by_key = stores.set_index("StoreKey")
    new = by_key.loc[moved["SuccessorStoreKey"].astype(int)]
    assert new["GeographyKey"].tolist() == moved["GeographyKey"].tolist()
    assert moved["SuccessorStoreKey"].is_unique
    assert closed_out.loc[
        closed_out["CloseReason"] != "Moved Location", "SuccessorStoreKey"
    ].isna().all()


def test_warehouse_targets_are_explicit_and_audit_drives_shrinkage() -> None:
    warehouses = pd.DataFrame({
        "WarehouseType": ["Distribution Center"] * 2_000,
    })
    enriched = _add_operating_targets(warehouses, np.random.default_rng(31))

    assert enriched["TargetInventoryTurnover"].between(4.5, 7.5).all()
    assert enriched["LastAuditScore"].between(65, 100).all()
    assert enriched["TargetShrinkageRatePct"].ge(0).all()
    assert enriched["LastAuditScore"].rank().corr(
        enriched["TargetShrinkageRatePct"].rank()
    ) < -0.95


def test_all_active_powerbi_models_publish_store_warehouse_contract() -> None:
    templates = Path(__file__).parents[1] / "samples" / "powerbi" / "templates"
    store_files = [
        path
        for path in templates.rglob("Store.tmdl")
        if "definition" in path.parts and "tables" in path.parts
    ]
    warehouse_files = [
        path
        for path in templates.rglob("Warehouse.tmdl")
        if "definition" in path.parts and "tables" in path.parts
    ]
    inventory_files = [
        path
        for path in templates.rglob("Inventory.tmdl")
        if "definition" in path.parts and "tables" in path.parts
    ]

    assert len(store_files) == len(warehouse_files) == len(inventory_files) == 6
    for path in store_files:
        text = path.read_text(encoding="utf-8")
        assert "SuccessorStoreKey" in text
        assert not (_DECORATIVE_STORE_COLUMNS & set(text.split()))
    for path in warehouse_files:
        text = path.read_text(encoding="utf-8")
        for column in (
            "TargetInventoryTurnover",
            "LastAuditScore",
            "TargetShrinkageRatePct",
        ):
            assert column in text
    for path in inventory_files:
        assert "ShrinkageQuantity" in path.read_text(encoding="utf-8")


def test_warehouses_serving_more_stores_aim_for_higher_turnover() -> None:
    n = 400
    warehouses = pd.DataFrame({"WarehouseType": ["Regional Hub"] * n})
    served = np.arange(n, dtype=np.float64) % 25 + 1
    enriched = _add_operating_targets(warehouses, np.random.default_rng(5), served)
    turnover = enriched["TargetInventoryTurnover"]
    assert turnover.between(3.5, 6.0).all()
    assert turnover.corr(pd.Series(served)) > 0.5
