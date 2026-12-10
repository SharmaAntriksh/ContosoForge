"""Compiled versions of the product-choice hash loops, used when Numba is installed.

Each kernel gives exactly the values of the NumPy code it replaces in
``product_choice``: the same SplitMix64 hashes in unsigned 64-bit integers, the
same float64 products and the same truncation to integers. Numba is used
without fast-math, so no step is reordered or fused. The gain is that every
element is hashed in one pass, without the temporary arrays NumPy makes for
each step.

``AVAILABLE`` is False when Numba cannot be loaded; ``product_choice`` then
keeps its NumPy code, as it does when a first test call raises
``COMPILE_ERRORS``. The kernels do not check bounds: ``product_choice`` checks
every index it passes. Numba needs NumPy below 2.6 (numba 0.68).
"""
from __future__ import annotations

import numpy as np

from src.utils.hashing import GOLDEN, MIX_A, MIX_B, TWO_POW_53

try:
    from numba import njit
    from numba.core.errors import NumbaError
except (ImportError, OSError):  # not installed, or its compiler library fails to load
    njit = NumbaError = None

AVAILABLE = njit is not None
# What a kernel that Numba cannot compile or cache raises: Numba's own errors,
# LLVM's and a missing cache folder's (RuntimeError), and the cache files' (OSError).
COMPILE_ERRORS = (NumbaError, RuntimeError, OSError) if AVAILABLE else ()

if AVAILABLE:
    _GOLDEN = np.uint64(GOLDEN)
    _MIX_A = np.uint64(MIX_A)
    _MIX_B = np.uint64(MIX_B)
    _TWO_POW_53 = np.float64(TWO_POW_53)
    _S11 = np.uint64(11)
    _S27 = np.uint64(27)
    _S30 = np.uint64(30)
    _S31 = np.uint64(31)
    _S56 = np.uint64(56)

    @njit(cache=True, inline="always")
    def _mix(x):
        x = x ^ (x >> _S30)
        x = x * _MIX_A
        x = x ^ (x >> _S27)
        x = x * _MIX_B
        return x ^ (x >> _S31)

    @njit(cache=True, inline="always")
    def _u01(x):
        return np.float64(x >> _S11) / _TWO_POW_53

    @njit(cache=True)
    def taste_into(weight, customer, salt, factors):
        """``weight[i, j] *= taste of customer i for subcategory j``, in place."""
        n, k = weight.shape
        for i in range(n):
            key = _mix(np.uint64(customer[i]) * _GOLDEN ^ salt)
            for j in range(k):
                mixed = _mix(key ^ (np.uint64(j + 1) * _GOLDEN))
                weight[i, j] *= factors[np.int64(mixed >> _S56)]

    @njit(cache=True)
    def demand_into(weight, mass, row_of, customer, salt, factors):
        """``weight[i] = mass[row_of[i]] * taste of customer i``, as filling then scaling."""
        n, k = weight.shape
        for i in range(n):
            row = row_of[i]
            key = _mix(np.uint64(customer[i]) * _GOLDEN ^ salt)
            for j in range(k):
                mixed = _mix(key ^ (np.uint64(j + 1) * _GOLDEN))
                weight[i, j] = mass[row, j] * factors[np.int64(mixed >> _S56)]

    @njit(cache=True)
    def scale_rows_where_false(weight, rows, keep, factor):
        """``weight[rows[t], j] *= factor`` where ``keep[t, j]`` is False.

        Equal to multiplying by ``where(keep, 1.0, factor)``: times 1.0 changes no value.
        """
        k = weight.shape[1]
        for t in range(rows.size):
            r = rows[t]
            for j in range(k):
                if not keep[t, j]:
                    weight[r, j] *= factor

    @njit(cache=True)
    def scale_not_carried(weight, carries, store, factor):
        """``weight[i, j] *= factor`` where store ``store[i]`` does not carry ``j``."""
        n, k = weight.shape
        for i in range(n):
            s = store[i]
            for j in range(k):
                if not carries[s, j]:
                    weight[i, j] *= factor

    @njit(cache=True)
    def pick_rows(weight, rows, u, out):
        """Column drawn for each row ``rows[t]`` of ``weight``, written to ``out[t]``.

        Same as ``argmax(cumsum(w) > min(u, 1 - 1e-9) * total)``: the running sum
        adds left to right as ``cumsum`` does. Returns False when a row has no
        positive total.
        """
        k = weight.shape[1]
        top = 1.0 - 1e-9
        for t in range(rows.size):
            r = rows[t]
            total = 0.0
            for j in range(k):
                total += weight[r, j]
            if not total > 0.0:
                return False
            ut = u[t]
            threshold = (ut if ut < top else top) * total
            running = 0.0
            pick = 0
            for j in range(k):
                running += weight[r, j]
                if running > threshold:
                    pick = j
                    break
            out[t] = pick
        return True

    @njit(cache=True)
    def due_matrix(customer, cycle, month, salt_at, salt_due):
        """Bool [customer, subcategory]: whether this is a month to buy the item."""
        n, k = customer.size, cycle.size
        out = np.ones((n, k), dtype=np.bool_)
        for i in range(n):
            key = np.uint64(customer[i]) * _GOLDEN
            for j in range(k):
                length = cycle[j]
                if length <= 0:
                    continue
                at = month + np.int64(_u01(_mix(key ^ salt_at[j])) * np.float64(length))
                turn = at // length
                offset = at % length
                half = max(np.int64(1), length // 2)
                due = np.int64(
                    _u01(_mix(key ^ (np.uint64(turn) + salt_due[j]))) * np.float64(half)
                )
                out[i, j] = offset == due
        return out

    @njit(cache=True)
    def pick_in_groups(cums, offsets, rows, context, group, u, out):
        """Product row drawn within ``group[i]`` by the weights of ``context[i]``.

        ``cums[c]`` is the running weight of context ``c`` over ``rows``, with a
        leading 0. Same as ``_GroupedPick.__call__``: the point is
        ``cum[start] + min(u, 1 - 1e-9) * mass``, located by a right-side binary
        search over the whole running weight and kept within the group.
        """
        top = 1.0 - 1e-9
        size = cums.shape[1]
        for i in range(group.size):
            cum = cums[context[i]]
            g = group[i]
            lo = offsets[g]
            hi = offsets[g + 1] - 1
            start = cum[lo]
            mass = cum[offsets[g + 1]] - start
            ui = u[i]
            at = start + (top if ui > top else ui) * mass
            left, right = 0, size          # first index with cum > at
            while left < right:
                mid = (left + right) >> 1
                if cum[mid] > at:
                    right = mid
                else:
                    left = mid + 1
            pos = left - 1
            if pos < lo:
                pos = lo
            if pos > hi:
                pos = hi
            out[i] = rows[pos]
else:
    taste_into = None
    demand_into = None
    scale_rows_where_false = None
    scale_not_carried = None
    pick_rows = None
    due_matrix = None
    pick_in_groups = None
