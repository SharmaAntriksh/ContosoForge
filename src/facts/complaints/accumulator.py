"""Complaints accumulator — collects (CustomerKey, OrderNumber,
OrderLineNumber) triples streamed from sales worker chunks."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.facts.shared.base_accumulator import (
    BaseAccumulator,
    days_to_ns,
    ns_to_days,
    rows_to_keep,
    smallest_int,
)

_KEY_COLUMNS = ("customer_key", "sales_order_number", "line_number", "channel_key")
_DATE_COLUMNS = ("order_date_ns", "delivery_date_ns", "due_date_ns")


class ComplaintsAccumulator(BaseAccumulator):
    """Collects customer-order-line triples across all sales chunks.

    *keep_customers*, a boolean array indexed by CustomerKey, limits the held
    order lines to the customers who could be chosen to complain (see
    ``complainer_keep_mask``); every line would grow with the sales row count.
    The keys of all customers who bought anything are still recorded, because
    the number of complainers is a share of them.

    *draws*, a float array indexed by CustomerKey holding each customer's
    complainer draw, also keeps the lines of the customers with the lowest
    draws seen so far. Complainers are the buyers with the lowest draws, so
    however few customers buy, up to ``_KEEP_LOWEST`` complainers always have
    their lines: a customer among the lowest at the end was among the lowest
    whenever its lines arrived, since more buyers only push its rank down.
    """

    # Merge the per-chunk customer keys once this many are pending.
    _MERGE_KEYS_AT = 2_000_000
    # Keep the lines of at least this many lowest-draw customers.
    _KEEP_LOWEST = 1_000

    def __init__(
        self,
        keep_customers: Optional[np.ndarray] = None,
        draws: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(validator_key="customer_key")
        self._keep_customers = keep_customers
        self._draws = draws
        self._lowest_draws = np.empty(0, dtype=np.float64)
        self._customer_parts: List[np.ndarray] = []
        self._pending_keys = 0

    def _lowest_cutoff(self, keys: np.ndarray) -> float:
        """Add *keys* to the lowest draws seen; return the highest one kept.

        Versions of one person share a draw, so counting distinct draws
        counts persons. Until _KEEP_LOWEST persons are seen, everyone is kept.
        """
        draws = self._draws
        keys = keys[(keys >= 0) & (keys < len(draws))]
        seen = draws[keys]
        seen = seen[np.isfinite(seen)]
        self._lowest_draws = np.union1d(self._lowest_draws, seen)[: self._KEEP_LOWEST]
        if len(self._lowest_draws) < self._KEEP_LOWEST:
            return np.inf
        return float(self._lowest_draws[-1])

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
        keep = rows_to_keep(micro["customer_key"], self._keep_customers)
        if keep is not None and self._draws is not None:
            cutoff = self._lowest_cutoff(keys)
            row_keys = np.asarray(micro["customer_key"], dtype=np.int64)
            inside = (row_keys >= 0) & (row_keys < len(self._draws))
            keep[inside] |= self._draws[row_keys[inside]] <= cutoff
        if keep is not None:
            if not keep.any():
                return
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
