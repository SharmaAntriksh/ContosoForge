"""Compiled pairing step of household matching, used when Numba is installed.

``pair_step`` gives exactly the pairs of ``households._pair_equal`` for one age
step: within each key, the r-th open seeker (in position order) is paired with
the r-th open pool member (in position order). The pool is sorted by key once
for all steps, so a step is one pass over the seekers instead of the sorts
NumPy does for every step.

``AVAILABLE`` is False when Numba cannot be loaded; ``households`` then keeps
its NumPy code, as it does when a first test call raises ``COMPILE_ERRORS``.
The kernel does not check bounds: ``households`` builds every index it passes.
Numba needs NumPy below 2.6 (numba 0.68).
"""
from __future__ import annotations

import numpy as np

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
    @njit(cache=True)
    def pair_step(seeker_key, step, seeker_open, bucket_key, bucket_start, bucket_end,
                  pool_sorted, pool_open, head, cursor, out_seeker, out_pool):
        """Pair open seekers with open pool members whose key is ``seeker_key + step``.

        ``pool_sorted`` lists pool positions by (key, position); bucket ``b`` holds
        key ``bucket_key[b]`` (sorted, unique) at ``bucket_start[b]:bucket_end[b]``.
        ``head[b]`` is where the bucket's open members start (members before it
        are all matched) and is moved forward here. ``cursor`` is scratch of the
        bucket count. Writes pairs in seeker position order to ``out_seeker`` /
        ``out_pool`` and returns how many. Pairs the caller rejects stay open.
        """
        n_buckets = bucket_key.size
        for b in range(n_buckets):
            cursor[b] = -1
        n = 0
        for i in range(seeker_key.size):
            if not seeker_open[i]:
                continue
            key = seeker_key[i] + step
            b = np.searchsorted(bucket_key, key)
            if b >= n_buckets or bucket_key[b] != key:
                continue
            c = cursor[b]
            end = bucket_end[b]
            if c < 0:
                # First seeker of this bucket in the step: matched members at the
                # front never reopen, so skip them for good.
                c = head[b]
                while c < end and not pool_open[pool_sorted[c]]:
                    c += 1
                head[b] = c
            while c < end and not pool_open[pool_sorted[c]]:
                c += 1
            if c < end:
                out_seeker[n] = i
                out_pool[n] = pool_sorted[c]
                n += 1
                c += 1
            cursor[b] = c
        return n
