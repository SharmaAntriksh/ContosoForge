"""Warehouse dimension generator.

Allocates warehouses proportionally to store density using a three-tier
approach based on configurable thresholds:

  - **Large countries** (stores > min_stores_per_warehouse): split into
    sub-national warehouses grouped by state (US states by region).
  - **Medium countries** (between thresholds): one warehouse each.
  - **Small countries** (stores < min_stores_for_own_warehouse): merged
    into shared zone-level regional hubs. If they have too few stores even
    together, the nearest warehouse of the zone serves them.
  - **Online**: a dedicated online fulfillment warehouse.

A warehouse stands in the city where most of its stores are, so its Country is
that city's. Small countries that join it do not move it. Floor space grows with
all the stores it serves, and capacity with floor space.

Output columns:
  WarehouseKey, WarehouseName, WarehouseType, Zone, Country, Territory,
  GeographyKey, Capacity, SquareFootage
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.defaults import (
    ONLINE_WAREHOUSE_KEY,
    US_REGION_ORDER,
    US_STATE_REGIONS,
    WAREHOUSE_CAPACITY_PER_SQFT_RANGE,
    WAREHOUSE_ONLINE_SQFT_RANGE,
    WAREHOUSE_SHRINKAGE_AUDIT_PENALTY_PCT,
    WAREHOUSE_SHRINKAGE_BASE_PCT,
    WAREHOUSE_SHRINKAGE_BASE_PCT_DEFAULT,
    WAREHOUSE_SQFT_BASE,
    WAREHOUSE_SQFT_PER_STORE,
    WAREHOUSE_TURNOVER_TARGET_DEFAULT,
    WAREHOUSE_TURNOVER_SIZE_WEIGHT,
    WAREHOUSE_TURNOVER_TARGET_RANGES,
    WAREHOUSE_TYPES,
    WAREHOUSE_TYPES_P,
    is_online_store_key,
    is_physical_store_key,
)
from src.exceptions import DimensionError
from src.utils.logging_utils import info


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rep_geo_key(geo_series: pd.Series) -> int:
    """Most common GeographyKey in the group, or 0 if empty."""
    if geo_series.empty:
        return 0
    return int(geo_series.astype(np.int64).mode().iloc[0])


def _add_operating_targets(
    warehouses: pd.DataFrame,
    rng: np.random.Generator,
    stores_served: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Add inventory targets at the warehouse grain where they are consumed.

    A warehouse that serves more stores sells more of each item and aims for a
    higher turnover within the range of its type.
    """
    out = warehouses.copy()
    warehouse_type = out["WarehouseType"].astype(str)
    if stores_served is None:
        size = np.full(len(out), 0.5)
    else:
        size = pd.Series(np.asarray(stores_served, dtype=np.float64)).rank(pct=True).to_numpy()
    turnover = np.zeros(len(out), dtype=np.float64)
    for value in warehouse_type.unique():
        mask = warehouse_type.eq(value).to_numpy()
        low, high = WAREHOUSE_TURNOVER_TARGET_RANGES.get(
            value,
            WAREHOUSE_TURNOVER_TARGET_DEFAULT,
        )
        position = (
            WAREHOUSE_TURNOVER_SIZE_WEIGHT * size[mask]
            + (1.0 - WAREHOUSE_TURNOVER_SIZE_WEIGHT) * rng.uniform(0.0, 1.0, int(mask.sum()))
        )
        turnover[mask] = low + (high - low) * position

    # Higher audit scores imply stronger controls and therefore lower target
    # shrinkage. This target is consumed by the inventory engine rather than
    # presented as an observed loss rate.
    audit = np.rint(65.0 + 35.0 * rng.beta(5.0, 2.0, size=len(out))).astype(np.int32)
    base_shrinkage = warehouse_type.map(
        lambda value: WAREHOUSE_SHRINKAGE_BASE_PCT.get(
            value,
            WAREHOUSE_SHRINKAGE_BASE_PCT_DEFAULT,
        )
    ).to_numpy(dtype=np.float64)
    shrinkage = base_shrinkage + (
        (100.0 - audit.astype(np.float64))
        * WAREHOUSE_SHRINKAGE_AUDIT_PENALTY_PCT
    )

    out["TargetInventoryTurnover"] = np.round(turnover, 1)
    out["LastAuditScore"] = audit
    out["TargetShrinkageRatePct"] = np.round(shrinkage, 2)
    return out


def _enrich_with_geography(
    stores_df: pd.DataFrame,
    parquet_dims: Path,
) -> pd.DataFrame:
    """Join stores to geography to get Country, State and position per store."""
    geo_path = parquet_dims / "geography.parquet"
    if not geo_path.exists():
        raise FileNotFoundError(f"Missing geography parquet: {geo_path}")

    required = ["GeographyKey", "Country", "State"]
    geo_all = pd.read_parquet(str(geo_path))
    missing = [c for c in required if c not in geo_all.columns]
    if missing:
        raise DimensionError(
            f"geography.parquet is missing column(s) required for warehouse "
            f"geography enrichment: {missing}. Present: {sorted(geo_all.columns)}."
        )

    geo = geo_all[required + [c for c in ("Latitude", "Longitude") if c in geo_all.columns]]
    merged = stores_df.merge(geo, on="GeographyKey", how="left")
    merged["Country"] = merged["Country"].astype(str).fillna("Unknown")
    merged["State"] = merged["State"].astype(str).fillna("Unknown")
    return merged


_WTYPE_ABBREV = {
    "Distribution Center": "DC",
    "Regional Hub": "Hub",
    "Fulfillment Center": "FC",
}


def _us_region_label(states: List[str]) -> str:
    """Compact US region label from state list (e.g. 'Northeast', 'South & West')."""
    return " & ".join(sorted({US_STATE_REGIONS.get(s, s) for s in states}))


def _greedy_group(
    items: List[Tuple[str, int]],
    threshold: int,
) -> List[List[str]]:
    """Greedy-group named items by count until each group reaches threshold.

    Items with count >= threshold start a group of their own. Remaining items
    are accumulated into groups; a last group below the threshold joins the
    smallest other one, so only a lone group can be under-threshold.

    Args:
        items: list of (name, count) sorted descending by count.
        threshold: minimum count per group.

    Returns:
        List of groups, where each group is a list of names.
    """
    groups: List[List[str]] = []
    counts: List[int] = []
    current_group: List[str] = []
    current_count = 0

    for name, count in items:
        current = [name] if count >= threshold else current_group + [name]
        total = count if count >= threshold else current_count + count
        if total >= threshold:
            groups.append(current)
            counts.append(total)
        if count < threshold:
            current_group, current_count = ([], 0) if total >= threshold else (current, total)

    if current_group and groups:
        groups[counts.index(min(counts))] += current_group
    elif current_group:
        groups.append(current_group)

    return groups


def _group_us_states(state_counts: Dict[str, int], threshold: int) -> List[List[str]]:
    """Group US states within regions; a region below threshold joins a neighbour."""
    blocks: List[List[str]] = []
    for region in US_REGION_ORDER:
        states = [s for s in state_counts if US_STATE_REGIONS.get(s) == region]
        if states:
            blocks.append(states)
    for state in state_counts:
        if state not in US_STATE_REGIONS:
            blocks.append([state])

    def size(block: List[str]) -> int:
        return sum(state_counts[s] for s in block)

    while len(blocks) > 1 and min(map(size, blocks)) < threshold:
        i = min(range(len(blocks)), key=lambda j: size(blocks[j]))
        neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(blocks)]
        j = min(neighbours, key=lambda k: size(blocks[k]))
        blocks[min(i, j)] = blocks[min(i, j)] + blocks[max(i, j)]
        del blocks[max(i, j)]

    return [
        group
        for block in blocks
        for group in _greedy_group(
            sorted(((s, state_counts[s]) for s in block), key=lambda x: (-x[1], x[0])),
            threshold,
        )
    ]


# ---------------------------------------------------------------------------
# Allocation tiers
# ---------------------------------------------------------------------------

@dataclass
class _Plan:
    """Stores served by one warehouse; ``name`` still lacks the warehouse type.

    ``joined`` holds the StoreKeys of small countries that the warehouse also
    serves. They count for its size, not for its location.
    """
    stores: pd.DataFrame
    zone: str
    name: str
    territory: str
    number: int | None = None
    joined: List[int] = field(default_factory=list)

    @property
    def store_keys(self) -> List[int]:
        return [*self.stores["StoreKey"].astype(int), *self.joined]

    def join(self, stores: pd.DataFrame, country: str) -> None:
        self.joined.extend(stores["StoreKey"].astype(int))
        # "United States: California, Texas; Canada" keeps states and countries apart.
        self.territory += f"{';' if ':' in self.territory else ','} {country}"


def _plan_large(enriched: pd.DataFrame, country: str, min_stores_per_wh: int) -> List[_Plan]:
    """Split a large country into sub-national warehouses grouped by state."""
    stores = enriched[enriched["Country"] == country]
    counts = sorted(stores.groupby("State").size().items(), key=lambda x: (-x[1], x[0]))
    is_us = country == "United States"
    groups = (
        _group_us_states(dict(counts), min_stores_per_wh) if is_us
        else _greedy_group(counts, min_stores_per_wh)
    )
    return [
        _Plan(
            stores=stores[stores["State"].isin(states)],
            zone=stores["StoreZone"].iloc[0],
            name=f"US {_us_region_label(states)}" if is_us and len(groups) > 1 else country,
            territory=f"{country}: {', '.join(sorted(states))}",
            number=None if is_us or len(groups) == 1 else i,
        )
        for i, states in enumerate(groups, 1)
    ]


def _plan_small(
    enriched: pd.DataFrame,
    countries: List[str],
    zone: str,
    min_stores_for_own_warehouse: int,
) -> List[_Plan]:
    """Merge small countries in the same zone into shared regional hubs."""
    counts = sorted(
        ((c, int((enriched["Country"] == c).sum())) for c in countries),
        key=lambda x: (-x[1], x[0]),
    )
    plans: List[_Plan] = []
    groups = _greedy_group(counts, min_stores_for_own_warehouse)
    shared = sum(len(group) > 1 for group in groups)
    number = 0
    for group in groups:
        alone = len(group) == 1
        number += not alone
        plans.append(_Plan(
            stores=enriched[enriched["Country"].isin(group)],
            zone=zone,
            name=group[0] if alone else zone,
            territory=", ".join(sorted(group)),
            number=None if alone or shared == 1 else number,
        ))
    return plans


def _nearest(plans: List[_Plan], stores: pd.DataFrame) -> _Plan:
    """The warehouse whose city is closest to these stores (else the smallest)."""
    def city(frame: pd.DataFrame) -> np.ndarray:
        row = frame[frame["GeographyKey"] == _rep_geo_key(frame["GeographyKey"])].iloc[0]
        return np.radians([float(row["Latitude"]), float(row["Longitude"])])

    # Without the geography master file, every position is 0.
    position = [c for c in ("Latitude", "Longitude") if c in stores.columns]
    if len(position) < 2 or not stores[position].fillna(0).to_numpy().any():
        return min(plans, key=lambda p: len(p.store_keys))
    lat, lon = city(stores)

    def distance(plan: _Plan) -> float:
        lat2, lon2 = city(plan.stores)
        half = (
            np.sin((lat2 - lat) / 2) ** 2
            + np.cos(lat) * np.cos(lat2) * np.sin((lon2 - lon) / 2) ** 2
        )
        return round(float(half), 9)

    return min(plans, key=distance)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def generate_warehouse_table(
    stores_df: pd.DataFrame,
    parquet_dims: Path,
    seed: int = 42,
    min_stores_per_warehouse: int = 15,
    min_stores_for_own_warehouse: int = 5,
) -> Tuple[pd.DataFrame, Dict[int, int]]:
    """Generate warehouse dimension using demand-proportional allocation.

    Returns:
        (warehouses_df, store_to_warehouse)
        where store_to_warehouse maps StoreKey -> WarehouseKey.
    """
    rng = np.random.default_rng(seed)

    sk = stores_df["StoreKey"].astype(np.int64)
    physical = stores_df[is_physical_store_key(sk)].copy()
    online = stores_df[is_online_store_key(sk)].copy()

    if "StoreZone" not in physical.columns:
        raise DimensionError("stores.parquet missing StoreZone column")

    enriched = _enrich_with_geography(physical, parquet_dims)
    enriched["StoreZone"] = physical["StoreZone"].values

    # Classify countries by store count
    country_counts = enriched.groupby("Country").size()

    large = sorted(country_counts[country_counts > min_stores_per_warehouse].index)
    medium = sorted(
        country_counts[
            (country_counts >= min_stores_for_own_warehouse)
            & (country_counts <= min_stores_per_warehouse)
        ].index
    )
    small = sorted(
        country_counts[country_counts < min_stores_for_own_warehouse].index
    )

    plans: List[_Plan] = []
    for country in large:
        plans.extend(_plan_large(enriched, country, min_stores_per_warehouse))
    for country in medium:
        stores = enriched[enriched["Country"] == country]
        plans.append(_Plan(stores, stores["StoreZone"].iloc[0], country, country))

    # Small countries: merge within zone
    zone_smalls: Dict[str, List[str]] = {}
    for c in small:
        z = enriched[enriched["Country"] == c]["StoreZone"].iloc[0]
        zone_smalls.setdefault(z, []).append(c)

    for zone_name in sorted(zone_smalls):
        hubs = _plan_small(
            enriched, zone_smalls[zone_name], zone_name, min_stores_for_own_warehouse,
        )
        others = [p for p in plans if p.zone == zone_name]
        if others and len(hubs) == 1 and len(hubs[0].stores) < min_stores_for_own_warehouse:
            for country in sorted(zone_smalls[zone_name]):
                stores = enriched[enriched["Country"] == country]
                _nearest(others, stores).join(stores, country)
        else:
            plans.extend(hubs)

    all_rows: List[dict] = []
    all_store_to_wh: Dict[int, int] = {}
    country_by_geo = dict(zip(enriched["GeographyKey"], enriched["Country"]))
    density = WAREHOUSE_CAPACITY_PER_SQFT_RANGE

    def _size(square_feet: float) -> Tuple[np.int32, np.int32]:
        """(SquareFootage, Capacity) rounded to hundreds."""
        sqft = round(square_feet / 100) * 100
        return np.int32(sqft), np.int32(round(sqft * rng.uniform(*density) / 100) * 100)

    for wk, plan in enumerate(plans, 1):
        n_stores = len(plan.store_keys)
        wtype = rng.choice(WAREHOUSE_TYPES, p=WAREHOUSE_TYPES_P)
        rep_geo = _rep_geo_key(plan.stores["GeographyKey"])
        sqft, capacity = _size(
            (WAREHOUSE_SQFT_BASE + WAREHOUSE_SQFT_PER_STORE * n_stores) * rng.uniform(0.85, 1.15)
        )
        name = f"{plan.name} {_WTYPE_ABBREV[wtype]}"
        all_rows.append({
            "WarehouseKey": np.int32(wk),
            "WarehouseName": name if plan.number is None else f"{name} {plan.number}",
            "WarehouseType": wtype,
            "Zone": plan.zone,
            "Country": country_by_geo[rep_geo],
            "Territory": plan.territory,
            "GeographyKey": np.int32(rep_geo),
            "Capacity": capacity,
            "SquareFootage": sqft,
        })
        for s in plan.store_keys:
            all_store_to_wh[s] = wk
    wk = len(plans) + 1

    # Physical warehouse keys are allocated contiguously from 1; the online FC
    # below claims the reserved ONLINE_WAREHOUSE_KEY. On a large-enough store
    # estate the running counter can reach that reserved key and silently
    # collide (a duplicate WarehouseKey). `wk` is the next free key here, so the
    # highest physical key emitted is `wk - 1`; guard against overlap loudly.
    if wk > ONLINE_WAREHOUSE_KEY:
        raise DimensionError(
            f"Physical warehouse key allocation reached {wk - 1}, colliding with "
            f"the reserved online fulfillment key ONLINE_WAREHOUSE_KEY="
            f"{ONLINE_WAREHOUSE_KEY}. The store estate is too large for the "
            f"current key layout; raise ONLINE_WAREHOUSE_KEY above the physical "
            f"warehouse count."
        )

    # --- Online fulfillment warehouse ---
    # In the city with the most online stores, else next to the physical stores.
    online_geo = _rep_geo_key(
        online["GeographyKey"] if len(online) else enriched["GeographyKey"]
    )
    online_sqft, online_capacity = _size(rng.uniform(*WAREHOUSE_ONLINE_SQFT_RANGE))
    all_rows.append({
        "WarehouseKey": np.int32(ONLINE_WAREHOUSE_KEY),
        "WarehouseName": "Online FC",
        "WarehouseType": WAREHOUSE_TYPES[2],
        "Zone": "Online",
        "Country": "Global",
        "Territory": "Online",
        "GeographyKey": np.int32(online_geo),
        "Capacity": online_capacity,
        "SquareFootage": online_sqft,
    })
    for s in online["StoreKey"].astype(int):
        all_store_to_wh[s] = ONLINE_WAREHOUSE_KEY

    # Guarantee unique WarehouseName: large countries (e.g. the US) can split
    # into multiple state-group warehouses that collapse to the same
    # "{region} {type}" label, and a shared zone hub can repeat too. Names are
    # a natural grouping key in BI, so suffix any collision deterministically.
    _seen_names: Dict[str, int] = {}
    for row in all_rows:
        nm = row["WarehouseName"]
        if nm in _seen_names:
            _seen_names[nm] += 1
            row["WarehouseName"] = f"{nm} ({_seen_names[nm]})"
        else:
            _seen_names[nm] = 1

    # The online FC ships every online order: rank it in the middle.
    served = np.array([
        len(plan.store_keys) for plan in plans
    ] + [np.nan], dtype=np.float64)
    served[-1] = np.nanmedian(served[:-1]) if len(plans) else 1.0
    warehouses_df = _add_operating_targets(pd.DataFrame(all_rows), rng, served)
    n_physical = len(warehouses_df) - 1
    info(
        f"Warehouses: {n_physical} physical + 1 online = "
        f"{len(warehouses_df)} total, serving {len(all_store_to_wh)} stores"
    )

    return warehouses_df, all_store_to_wh


# ``run_warehouses`` lives in runner.py; re-exported here so
# ``warehouses.generator.run_warehouses`` keeps resolving for existing importers.
from src.dimensions.warehouses.runner import run_warehouses  # noqa: E402,F401
