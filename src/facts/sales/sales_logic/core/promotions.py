"""Promotion assignment: one promotion per order from the planned calendar.

Assigns a PromotionKey to each order from the promotions active on its order
date, channel, audience and category scope, with precedence tiers and
counter-based redemption draws.  Discount amounts are never computed
here — they live in the Promotions dimension and are joined at query time
via PromotionKey.
"""

from __future__ import annotations

import numpy as np

from src.defaults import PHYSICAL_CHANNELS, DIGITAL_CHANNELS
from src.exceptions import SalesError
from src.utils.hashing import hash_u01


# Counter-based salts: the planned assignment never draws from the chunk RNG.
PLANNED_PICK_SALT = 0x5EED_0FA1
PLANNED_REDEEM_SALT = 0x5EED_0FB2


def assign_planned_promotions(
    *,
    order_starts,
    order_numbers,
    order_dates,
    channel_keys,
    customer_keys,
    line_category,
    qty,
    promo_keys_all,
    promo_start_all,
    promo_end_all,
    promo_discount_pct_all,
    promo_tier,
    promo_redeem_prob,
    promo_min_units,
    promo_min_lines,
    promo_scope_ok=None,
    promo_channel_group=None,
    promo_country_id=None,
    store_country=None,
    promo_audience_group=None,
    promo_salience_all=None,
    precedence="tiers",
    customer_version_keys=None,
    customer_loyalty_tier_by_key=None,
    customer_start_day_by_key=None,
    customer_new_promo_end_by_key=None,
    no_discount_key=1,
    batch_orders=50_000,
):
    """Assign at most one promotion per order under the planned model.

    An order is eligible for a promotion when it is active on the order date,
    the channel, country and audience filters pass, the order
    conditions hold (units, lines), the customer redeems it (coupon-like
    types, hashed on ``(OrderNumber, PromotionKey)``) and at least one line is
    in the promotion's category scope. Among eligible promotions the order
    takes the highest precedence tier (``tiers``), the deepest offer
    (``deepest``) or any (``salience``), then a salience-weighted pick hashed
    on ``OrderNumber``. Every draw is counter-based, so the result is a pure
    function of the order and independent of chunk/worker layout.

    ``store_country`` is the country id of each line's store. A promotion with a
    ``promo_country_id`` of 0 or more applies only to stores of that country.

    ``customer_version_keys`` are the customer rows valid on the order date
    (default ``customer_keys``); the loyalty tier is read from them.

    Lines must be grouped by order (``order_starts`` marks line 1). Returns
    ``(keys, in_scope)``: the per-line PromotionKey (the order's key on every
    line) and a per-line mask that is False on lines outside the chosen
    promotion's scope (they keep the key and get no discount).
    """
    order_starts = np.asarray(order_starts, dtype=bool)
    n = int(order_starts.shape[0])
    keys = np.full(n, int(no_discount_key), dtype=np.int32)
    in_scope = np.ones(n, dtype=bool)
    if n == 0 or promo_keys_all is None or len(promo_keys_all) == 0:
        return keys, in_scope

    pk_all = np.asarray(promo_keys_all, dtype=np.int64)
    p_start = np.asarray(promo_start_all, dtype="datetime64[D]").astype(np.int64)
    p_end = np.asarray(promo_end_all, dtype="datetime64[D]").astype(np.int64)
    first = np.flatnonzero(order_starts)
    if first.size == 0 or first[0] != 0:
        raise SalesError("assign_planned_promotions: lines must start with an order's first line")
    bounds = np.r_[first, n]
    counts = np.diff(bounds)
    order_idx = np.repeat(np.arange(first.size), counts)

    day_line = np.asarray(order_dates, dtype="datetime64[D]").astype(np.int64)
    day = day_line[first]

    # Candidate promotions: real promotions active somewhere in this chunk.
    cand = np.flatnonzero(
        (pk_all != int(no_discount_key)) & (p_start <= day.max()) & (p_end >= day.min())
    )
    if cand.size == 0:
        return keys, in_scope

    P_key = pk_all[cand]
    P_start, P_end = p_start[cand], p_end[cand]
    P_tier = np.asarray(promo_tier, dtype=np.int16)[cand]
    P_redeem = np.asarray(promo_redeem_prob, dtype=np.float64)[cand]
    P_min_units = np.asarray(promo_min_units, dtype=np.float64)[cand]
    P_min_lines = np.asarray(promo_min_lines, dtype=np.int64)[cand]
    P_pct = (
        np.asarray(promo_discount_pct_all, dtype=np.float64)[cand]
        if promo_discount_pct_all is not None else np.zeros(cand.size, dtype=np.float64)
    )
    if promo_salience_all is not None and len(promo_salience_all) == len(pk_all):
        P_sal = np.asarray(promo_salience_all, dtype=np.float64)[cand]
        P_sal = np.where(np.isfinite(P_sal) & (P_sal > 0.0), P_sal, 1e-9)
    else:
        P_sal = np.ones(cand.size, dtype=np.float64)
    P_chan = (
        np.asarray(promo_channel_group, dtype=np.int8)[cand]
        if promo_channel_group is not None and len(promo_channel_group) == len(pk_all)
        else np.zeros(cand.size, dtype=np.int8)
    )
    P_aud = (
        np.asarray(promo_audience_group, dtype=np.int8)[cand]
        if promo_audience_group is not None and len(promo_audience_group) == len(pk_all)
        else np.zeros(cand.size, dtype=np.int8)
    )
    P_country = (
        np.asarray(promo_country_id, dtype=np.int64)[cand]
        if promo_country_id is not None and len(promo_country_id) == len(pk_all)
        else np.full(cand.size, -1, dtype=np.int64)
    )
    coupon = np.flatnonzero(P_redeem < 1.0)

    # Per-line scope: category x promotion matrix (all True when unscoped).
    cat = np.asarray(line_category, dtype=np.int64) if line_category is not None else None
    if promo_scope_ok is not None and cat is not None:
        scope_ok = np.asarray(promo_scope_ok, dtype=bool)[:, cand]
        safe_cat = np.where((cat >= 0) & (cat < scope_ok.shape[0]), cat, 0)
    else:
        scope_ok = None
        safe_cat = None

    # Order-level attributes.
    if channel_keys is not None:
        ch = np.asarray(channel_keys)[first]
        is_phys = np.isin(ch, PHYSICAL_CHANNELS)
        is_digi = np.isin(ch, DIGITAL_CHANNELS)
    else:
        is_phys = np.ones(first.size, dtype=bool)
        is_digi = np.ones(first.size, dtype=bool)
    country = (
        np.asarray(store_country, dtype=np.int64)[first]
        if store_country is not None else np.full(first.size, -1, dtype=np.int64)
    )
    ck = np.asarray(customer_keys, dtype=np.int64)[first] if customer_keys is not None else None
    loyal = np.zeros(first.size, dtype=bool)
    new = np.zeros(first.size, dtype=bool)
    if ck is not None and customer_loyalty_tier_by_key is not None:
        lt = np.asarray(customer_loyalty_tier_by_key, dtype=np.int32)
        vk = ck if customer_version_keys is None else np.asarray(customer_version_keys, dtype=np.int64)[first]
        ok = (vk >= 0) & (vk < len(lt))
        loyal[ok] = lt[vk[ok]] > 0
    if ck is not None and customer_start_day_by_key is not None and customer_new_promo_end_by_key is not None:
        st = np.asarray(customer_start_day_by_key, dtype=np.int64)
        en = np.asarray(customer_new_promo_end_by_key, dtype=np.int64)
        ok = (ck >= 0) & (ck < len(st)) & (ck < len(en))
        s_ = st[ck[ok]]
        new[ok] = (s_ != np.iinfo(np.int64).min) & (day[ok] >= s_) & (day[ok] <= en[ck[ok]])
    units = np.bincount(order_idx, weights=np.asarray(qty, dtype=np.float64), minlength=first.size)
    lines = counts.astype(np.int64)
    onum = np.asarray(order_numbers, dtype=np.int64)[first]

    for oa in range(0, first.size, int(batch_orders)):
        ob = min(oa + int(batch_orders), first.size)
        la, lb = int(bounds[oa]), int(bounds[ob])
        d = day[oa:ob, None]
        E = (d >= P_start) & (d <= P_end)
        E &= (P_chan == 0) | ((P_chan == 1) & is_phys[oa:ob, None]) | ((P_chan == 2) & is_digi[oa:ob, None])
        E &= (P_country == -1) | (P_country == country[oa:ob, None])
        E &= (P_aud == 0) | ((P_aud == 1) & loyal[oa:ob, None]) | ((P_aud == 2) & new[oa:ob, None])
        E &= units[oa:ob, None] >= P_min_units
        E &= lines[oa:ob, None] >= P_min_lines
        if scope_ok is not None:
            line_scope = scope_ok[safe_cat[la:lb]]
            E &= np.logical_or.reduceat(line_scope, first[oa:ob] - la, axis=0)
        else:
            line_scope = None
        if coupon.size:
            u = hash_u01(PLANNED_REDEEM_SALT, onum[oa:ob, None], P_key[None, coupon])
            E[:, coupon] &= u < P_redeem[coupon]
        if precedence == "tiers":
            best = np.where(E, P_tier, 0).max(axis=1, keepdims=True)
            E &= P_tier == best
        elif precedence == "deepest":
            best = np.where(E, P_pct, -1.0).max(axis=1, keepdims=True)
            E &= P_pct == best
        W = np.cumsum(np.where(E, P_sal, 0.0), axis=1)
        total = W[:, -1]
        u = hash_u01(PLANNED_PICK_SALT, onum[oa:ob]) * total
        idx = np.minimum((W <= u[:, None]).sum(axis=1), W.shape[1] - 1)
        has = total > 0
        line_idx = np.repeat(idx, counts[oa:ob])
        line_has = np.repeat(has, counts[oa:ob])
        keys[la:lb] = np.where(line_has, P_key[line_idx], int(no_discount_key)).astype(np.int32)
        if line_scope is not None:
            in_scope[la:lb] = ~line_has | line_scope[np.arange(lb - la), line_idx]
    return keys, in_scope
