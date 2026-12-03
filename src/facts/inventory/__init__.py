"""Inventory snapshot fact table generation.

Generates monthly or quarterly snapshots at the (ProductKey, WarehouseKey)
grain from the demand-driven model in ``demand_driven.py``: a causal forecast
of actual Sales demand, a service-level order-up-to policy and regional
pooling of slow stock.
"""
from __future__ import annotations

from .accumulator import InventoryAccumulator
from .micro_agg import micro_aggregate_inventory
from .runner import run_inventory_pipeline

__all__ = [
    "InventoryAccumulator",
    "micro_aggregate_inventory",
    "run_inventory_pipeline",
]
