"""Tests for src.dimensions.warehouses.generator."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.exceptions import DimensionError


@pytest.fixture()
def geography_parquet(tmp_path):
    """Write a small geography.parquet for warehouse tests."""
    geo = pd.DataFrame({
        "GeographyKey": np.arange(1, 11, dtype=np.int64),
        "Country": ["United States"] * 5 + ["United Kingdom"] * 3 + ["Australia", "New Zealand"],
        "State": [
            "New York", "California", "Texas", "Florida", "Illinois",
            "England", "Scotland", "Wales",
            "New South Wales", "Auckland",
        ],
    })
    geo.to_parquet(tmp_path / "geography.parquet", index=False)
    return geo


@pytest.fixture()
def small_stores_for_warehouses(geography_parquet):
    """Minimal stores DataFrame with required columns."""
    rng = np.random.default_rng(42)
    n = 30
    geo_keys = geography_parquet["GeographyKey"].to_numpy()
    return pd.DataFrame({
        "StoreKey": np.arange(1, n + 1, dtype=np.int64),
        "GeographyKey": rng.choice(geo_keys, size=n),
        "StoreZone": rng.choice(["North America", "Europe", "Asia Pacific"], size=n),
    })


class TestGreedyGroup:
    def test_large_items_stand_alone(self):
        from src.dimensions.warehouses.generator import _greedy_group
        items = [("A", 20), ("B", 15), ("C", 3)]
        groups = _greedy_group(items, threshold=10)
        assert groups[0] == ["A"]
        # Too few for a group of their own, so they join the smallest one.
        assert groups[1:] == [["B", "C"]]

    def test_small_items_merged(self):
        from src.dimensions.warehouses.generator import _greedy_group
        items = [("A", 3), ("B", 4), ("C", 5)]
        groups = _greedy_group(items, threshold=10)
        assert len(groups) >= 1
        total = sum(len(g) for g in groups)
        assert total == 3

    def test_empty_input(self):
        from src.dimensions.warehouses.generator import _greedy_group
        assert _greedy_group([], threshold=10) == []


class TestUsRegionLabel:
    def test_single_region(self):
        from src.dimensions.warehouses.generator import _us_region_label
        label = _us_region_label(["New York", "Massachusetts"])
        assert isinstance(label, str)
        assert len(label) > 0

    def test_multiple_regions(self):
        from src.dimensions.warehouses.generator import _us_region_label
        label = _us_region_label(["New York", "California", "Texas"])
        assert "&" in label or len(label) > 0


class TestGenerateWarehouseTable:
    def test_basic_output(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        wh_df, store_map = generate_warehouse_table(
            small_stores_for_warehouses, tmp_path, seed=42,
        )
        assert isinstance(wh_df, pd.DataFrame)
        assert isinstance(store_map, dict)
        assert len(wh_df) > 0

    def test_expected_columns(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        wh_df, _ = generate_warehouse_table(
            small_stores_for_warehouses, tmp_path, seed=42,
        )
        expected = {"WarehouseKey", "WarehouseName", "WarehouseType", "Zone",
                    "Country", "Territory", "GeographyKey", "Capacity", "SquareFootage"}
        assert expected.issubset(set(wh_df.columns))

    def test_warehouse_key_unique(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        wh_df, _ = generate_warehouse_table(
            small_stores_for_warehouses, tmp_path, seed=42,
        )
        assert wh_df["WarehouseKey"].is_unique

    def test_all_stores_mapped(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        from src.defaults import ONLINE_STORE_KEY_BASE
        stores = small_stores_for_warehouses
        _, store_map = generate_warehouse_table(stores, tmp_path, seed=42)
        physical_keys = stores[stores["StoreKey"] < ONLINE_STORE_KEY_BASE]["StoreKey"].astype(int)
        for sk in physical_keys:
            assert sk in store_map, f"StoreKey {sk} not mapped to a warehouse"

    def test_determinism(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        wh1, m1 = generate_warehouse_table(small_stores_for_warehouses, tmp_path, seed=99)
        wh2, m2 = generate_warehouse_table(small_stores_for_warehouses, tmp_path, seed=99)
        pd.testing.assert_frame_equal(wh1, wh2)
        assert m1 == m2

    def test_missing_store_zone_raises(self, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        stores = pd.DataFrame({
            "StoreKey": [1, 2, 3],
            "GeographyKey": [1, 2, 3],
        })
        with pytest.raises(DimensionError, match="StoreZone"):
            generate_warehouse_table(stores, tmp_path, seed=42)

    def test_capacity_positive(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        wh_df, _ = generate_warehouse_table(
            small_stores_for_warehouses, tmp_path, seed=42,
        )
        assert (wh_df["Capacity"] > 0).all()
        assert (wh_df["SquareFootage"] > 0).all()

    def test_capacity_realistic_ranges(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        wh_df, _ = generate_warehouse_table(
            small_stores_for_warehouses, tmp_path, seed=42,
        )
        # Warehouses should have reasonable capacity and square footage
        assert (wh_df["Capacity"] <= 500_000).all()
        assert (wh_df["SquareFootage"] >= 1_000).all()
        assert (wh_df["SquareFootage"] <= 2_000_000).all()

    def test_warehouse_type_present(self, small_stores_for_warehouses, tmp_path, geography_parquet):
        from src.dimensions.warehouses.generator import generate_warehouse_table
        wh_df, _ = generate_warehouse_table(
            small_stores_for_warehouses, tmp_path, seed=42,
        )
        assert "WarehouseType" in wh_df.columns
        # At least one type should be assigned
        assert wh_df["WarehouseType"].notna().all()

    @staticmethod
    def _join_canada(tmp_path, us_stores, canada_stores=3, **position):
        """US stores in different states, and a few in one Canadian city."""
        from src.dimensions.warehouses.generator import generate_warehouse_table
        states = ["California", "Texas", "Illinois", "Florida", "New York", "Ohio"]
        pd.DataFrame({
            "GeographyKey": range(1, 8),
            "Country": ["United States"] * 6 + ["Canada"],
            "State": [*states, "Ontario"], **position,
        }).to_parquet(tmp_path / "geography.parquet", index=False)
        geo = [i % 6 + 1 for i in range(us_stores)] + [7] * canada_stores
        stores = pd.DataFrame({
            "StoreKey": range(1, len(geo) + 1), "GeographyKey": geo, "StoreZone": "Americas",
        })
        return generate_warehouse_table(stores, tmp_path, seed=1)

    def test_stores_of_another_country_do_not_move_a_warehouse(self, tmp_path):
        table, served = self._join_canada(tmp_path, us_stores=6)
        row = table.iloc[0]
        assert row["WarehouseName"].startswith("United States ")
        assert (row["Country"], row["Territory"]) == ("United States", "United States, Canada")
        assert len(served) == 9 and set(served.values()) == {1}

    def test_territory_keeps_states_and_countries_apart(self, tmp_path):
        table, _ = self._join_canada(tmp_path, us_stores=18, canada_stores=4)
        assert table["Territory"].iloc[0] == (
            "United States: California, Florida, Illinois, New York, Ohio, Texas; Canada"
        )

    def test_without_positions_the_smallest_warehouse_takes_them(self):
        from src.dimensions.warehouses.generator import _nearest, _Plan

        def stores(first, n, **position):
            return pd.DataFrame({
                "StoreKey": range(first, first + n), "GeographyKey": first, **position,
            })

        def plans(*positions):
            return [
                _Plan(stores(100 * i, n, **at), "Europe", name, name)
                for i, (name, n, at) in enumerate(
                    zip(("Large", "Small"), (9, 5), positions), start=1,
                )
            ]

        zero = {"Latitude": 0.0, "Longitude": 0.0}
        assert _nearest(plans({}, {}), stores(1, 2)).name == "Small"
        assert _nearest(plans(zero, zero), stores(1, 2, **zero)).name == "Small"
        north, south = {"Latitude": 60.0, "Longitude": 10.0}, {"Latitude": 40.0, "Longitude": 10.0}
        assert _nearest(plans(north, south), stores(1, 2, Latitude=55.0, Longitude=12.0)).name == "Large"

    def test_warehouse_names_unique_large_us(self, tmp_path):
        """Regression: many US stores split into multiple same-region state
        groups that previously collapsed to identical "US <region> <type>"
        names. Names are a BI grouping key and must be unique."""
        from src.dimensions.warehouses.generator import generate_warehouse_table
        west = ["California", "Washington", "Oregon", "Arizona",
                "Colorado", "Nevada", "Utah"]  # all map to US region "West"
        geo = pd.DataFrame({
            "GeographyKey": np.arange(1, len(west) + 1, dtype=np.int64),
            "Country": ["United States"] * len(west),
            "State": west,
        })
        geo.to_parquet(tmp_path / "geography.parquet", index=False)
        # 20 stores per state (>= min_stores_per_warehouse) -> each state
        # stands alone as its own "US West <type>" warehouse.
        rows = []
        sk = 1
        for gk in range(1, len(west) + 1):
            for _ in range(20):
                rows.append((sk, gk))
                sk += 1
        stores = pd.DataFrame(rows, columns=["StoreKey", "GeographyKey"])
        stores["StoreKey"] = stores["StoreKey"].astype(np.int64)
        stores["StoreZone"] = "North America"
        wh_df, _ = generate_warehouse_table(stores, tmp_path, seed=42)
        us = wh_df[wh_df["Country"] == "United States"]
        assert len(us) > 1, "expected the US to split into multiple warehouses"
        assert wh_df["WarehouseName"].is_unique
