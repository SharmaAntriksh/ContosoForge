"""Complaints accumulator — collects (CustomerKey, OrderNumber,
OrderLineNumber) triples streamed from sales worker chunks."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.exceptions import SalesError
from src.facts.shared.base_accumulator import (
    BaseAccumulator,
    days_to_ns,
    ns_to_days,
    smallest_int,
)

_KEY_COLUMNS = ("customer_key", "sales_order_number", "line_number", "channel_key")
_DATE_COLUMNS = ("order_date_ns", "delivery_date_ns", "due_date_ns")


class ComplaintsAccumulator(BaseAccumulator):
    """Collects customer-order-line triples across all sales chunks.

    *draws*, a float array indexed by CustomerKey holding each customer's
    complainer draw (see ``complainer_keep``), and *keep_lowest*, the most
    complainers there can be, limit the held order lines to the customers who
    can still be chosen: those among the *keep_lowest* lowest draws of the
    buyers seen so far. Complainers are the buyers with the lowest draws, and
    more buyers only push a customer's rank down, so a customer among the
    lowest at the end was among them whenever its lines arrived. Lines held
    earlier are dropped once their customer falls out of the lowest. The keys
    of all customers who bought anything are still recorded, because the
    number of complainers is a share of them.
    """

    # Merge the per-chunk customer keys once this many are pending.
    _MERGE_KEYS_AT = 2_000_000
    # Drop held lines that fell out of the lowest once the cutoff has fallen
    # below this share of the cutoff they were last checked against.
    _PRUNE_AT = 0.8

    def __init__(
        self,
        draws: Optional[np.ndarray] = None,
        keep_lowest: Optional[int] = None,
    ) -> None:
        super().__init__(validator_key="customer_key")
        if (draws is None) != (keep_lowest is None):
            raise SalesError("draws and keep_lowest are given together")
        self._draws = draws
        self._keep_lowest = keep_lowest
        self._lowest_draws = np.empty(0, dtype=np.float64)
        self._cutoff = np.inf
        self._pruned_at = np.inf
        self._customer_parts: List[np.ndarray] = []
        self._pending_keys = 0

    def _update_cutoff(self, keys: np.ndarray) -> None:
        """Add the draws of *keys* to the lowest seen and lower the cutoff.

        Versions of one person share a draw, so counting distinct draws
        counts persons. Until *keep_lowest* persons are seen, everyone is kept.
        """
        draws = self._draws
        seen = draws[keys[(keys >= 0) & (keys < len(draws))]]
        seen = seen[seen <= self._cutoff]
        seen = seen[np.isfinite(seen)]
        if seen.size == 0:
            return
        self._lowest_draws = np.union1d(self._lowest_draws, seen)[: self._keep_lowest]
        if len(self._lowest_draws) >= self._keep_lowest:
            self._cutoff = float(self._lowest_draws[-1])

    def _can_complain(self, keys: np.ndarray) -> np.ndarray:
        """Which rows' customers are still among the lowest draws seen.

        Keys outside *draws* are kept, so an unexpected key never loses data.
        """
        keys = np.asarray(keys, dtype=np.int64)
        inside = (keys >= 0) & (keys < len(self._draws))
        keep = ~inside
        keep[inside] = self._draws[keys[inside]] <= self._cutoff
        return keep

    def _prune(self) -> None:
        """Drop held lines whose customer can no longer be chosen."""
        parts = []
        for part in self._parts:
            keep = self._can_complain(part["customer_key"])
            if keep.all():
                parts.append(part)
            elif keep.any():
                parts.append({name: values[keep] for name, values in part.items()})
        self._parts = parts
        self._pruned_at = self._cutoff

    def add(self, micro: Optional[Dict[str, np.ndarray]]) -> None:
        if micro is None or len(micro.get(self._validator_key, [])) == 0:
            return
        keys = np.unique(np.asarray(micro["customer_key"], dtype=np.int64))
        self._customer_parts.append(keys)
        self._pending_keys += len(keys)
        merged = len(self._customer_parts[0]) if len(self._customer_parts) > 1 else 0
        if self._pending_keys >= max(self._MERGE_KEYS_AT, merged):
            self._customer_parts = [self.customer_keys()]
            self._pending_keys = 0
        if self._draws is not None:
            self._update_cutoff(keys)
            if self._cutoff < self._pruned_at * self._PRUNE_AT:
                self._prune()
            keep = self._can_complain(micro["customer_key"])
            if not keep.any():
                return
            if not keep.all():
                micro = {name: values[keep] for name, values in micro.items()}
        # Store each column in the smallest type that holds it: keys and line
        # numbers as the narrowest integer, whole-day dates as int32 days.
        # finalize() gives back exactly the int64 values the workers sent.
        compact = {}
        for name, values in micro.items():
            if name in _KEY_COLUMNS:
                values = smallest_int(values)
            elif name in _DATE_COLUMNS:
                values = ns_to_days(values)
            compact[name] = values
        super().add(compact)

    @property
    def has_data(self) -> bool:
        return len(self._customer_parts) > 0

    def release(self) -> None:
        """Drop the held lines and customer keys once they have been used."""
        super().release()
        self._customer_parts = []
        self._lowest_draws = np.empty(0, dtype=np.float64)
        self._cutoff = np.inf
        self._pruned_at = np.inf

    def customer_keys(self) -> np.ndarray:
        """Return the sorted keys of every customer seen in sales."""
        if not self._customer_parts:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(self._customer_parts))

    def finalize(self, customers: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Return deduplicated (CustomerKey, OrderNumber,
        OrderLineNumber) identities, their order, delivery and due dates,
        and their channel.

        *customers*, when given, limits the result to those CustomerKeys.
        Each chunk is filtered before anything is joined, so only their
        lines are ever copied.
        """
        parts = self._parts
        if customers is not None:
            wanted = np.asarray(customers, dtype=np.int64)
            parts = []
            for part in self._parts:
                keep = np.isin(part["customer_key"], wanted)
                if keep.any():
                    parts.append({
                        name: (values[keep] if isinstance(values, np.ndarray) else values)
                        for name, values in part.items()
                    })
        if not parts:
            return pd.DataFrame(
                columns=[
                    "CustomerKey", "OrderNumber", "OrderLineNumber",
                    "OrderDate", "DeliveryDate", "DueDate", "ChannelKey",
                ]
            )

        def ints(name):
            return np.concatenate([p[name] for p in parts]).astype(np.int64, copy=False)

        def dates(name, fallback=None):
            return np.concatenate([
                days_to_ns(p[name] if name in p else p[fallback]) for p in parts
            ])

        all_ck = ints("customer_key")
        all_so = ints("sales_order_number")
        all_ln = ints("line_number")
        all_order_ns = dates("order_date_ns")
        all_delivery_ns = dates("delivery_date_ns")
        all_due_ns = dates("due_date_ns", fallback="delivery_date_ns")
        all_channel = np.concatenate([
            p.get("channel_key", np.zeros(len(p["customer_key"]), dtype=np.int8))
            for p in parts
        ]).astype(np.int64, copy=False)

        # Each chunk already deduplicates per-chunk via micro_agg, and
        # OrderNumbers are unique across chunks (chunk_idx × stride),
        # so cross-chunk duplicates cannot occur.  Skip the expensive
        # drop_duplicates on the full concatenated array.
        #
        # Chunks arrive in whatever order the workers finish. Complaints pick
        # a customer's line by its position, so put the lines in key order.
        order = np.lexsort((all_ln, all_so, all_ck))
        return pd.DataFrame({
            "CustomerKey": all_ck[order],
            "OrderNumber": all_so[order],
            "OrderLineNumber": all_ln[order],
            "OrderDate": all_order_ns[order].astype("datetime64[ns]"),
            "DeliveryDate": all_delivery_ns[order].astype("datetime64[ns]"),
            "DueDate": all_due_ns[order].astype("datetime64[ns]"),
            "ChannelKey": all_channel[order],
        })
