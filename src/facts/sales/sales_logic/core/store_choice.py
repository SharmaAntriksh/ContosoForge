"""Which store an order is placed at, and through which channel.

People shop where they live. Everyone has a few usual stores, drawn once per
customer and city from the stores of their country (nearer and larger ones more
often). Moving to another city gives them new ones. Now and then someone tries
another store, and rarely someone buys abroad on a trip. Whoever needs something
their usual store does not carry goes to one nearby that does.

Every draw is a hash of the customer and the order date, so the result does not
depend on the chunk or the worker. Ordinary orders of one customer on one day go
to the same store. An order about a need can go to another one within reach: the
orders of a day can be in different chunks, so they do not know each other's
need. The channel is drawn per order.
"""
from __future__ import annotations

import numpy as np

from src.defaults import (
    ACCOUNT_CHANNELS,
    APP_CHANNEL,
    STORE_CHANNEL,
    TRIP_SHARE,
    USUAL_STORE_SHARES,
)
from src.exceptions import SalesError
from src.utils.hashing import hash_i64, hash_u01

_USUAL_SALT = np.uint64(0x570E000100000000)
_VISIT_SALT = np.uint64(0x570E000200000000)
_OTHER_SALT = np.uint64(0x570E000300000000)
_FALLBACK_SALT = np.uint64(0x570E000400000000)
_TRIP_SALT = np.uint64(0x570E000500000000)
_TRIP_STORE_SALT = np.uint64(0x570E000600000000)
_NEED_SALT = np.uint64(0x570E000700000000)


def stacked_cdf(weights: np.ndarray) -> np.ndarray:
    """Cumulative weights per row, with row ``i`` rising from ``i`` to ``i + 1``.

    One ``searchsorted`` then draws from a different distribution per element.
    Rows without weight stay at ``i``; callers must not draw from them.
    """
    w = np.asarray(weights, dtype=np.float64)
    cum = np.cumsum(w, axis=1)
    total = cum[:, -1:]
    cum = np.divide(cum, total, out=np.zeros_like(cum), where=total > 0)
    return (cum + np.arange(w.shape[0], dtype=np.float64)[:, None]).ravel()


def pick_stacked(cdf: np.ndarray, n_cols: int, rows: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Column drawn for each row of a :func:`stacked_cdf` with uniforms ``u``."""
    rows = np.asarray(rows, dtype=np.int64)
    at = rows + np.minimum(np.asarray(u, dtype=np.float64), 1.0 - 1e-9)
    col = np.searchsorted(cdf, at, side="right") - rows * n_cols
    return np.clip(col, 0, n_cols - 1)


def geography_on_date(customer_keys, epoch_days, State) -> np.ndarray:
    """GeographyKey where each customer lives on each day."""
    keys = np.asarray(customer_keys, dtype=np.int64)
    geo = np.asarray(State.customer_geo_key)[keys].astype(np.int64)
    if not State.customer_scd2_active or State.customer_scd2_geography is None:
        return geo
    pool = np.asarray(State.cust_key_to_pool_idx)[keys]
    known = pool >= 0
    starts = State.customer_scd2_starts[pool[known]]
    version = (starts <= np.asarray(epoch_days, dtype=np.int64)[known][:, None]).sum(axis=1) - 1
    version = np.clip(version, 0, starts.shape[1] - 1)
    geo[known] = State.customer_scd2_geography[pool[known], version]
    return geo


class _OpenStores:
    """Answers whether a store (by position) sells on a day of this month."""

    def __init__(self, State, month_stores):
        keys = np.asarray(State.store_keys, dtype=np.int64)
        self.n = keys.size
        self.in_month = np.isin(keys, np.asarray(month_stores, dtype=np.int64))

        def days(name, missing):
            values = getattr(State, name, None)
            if values is None:
                return np.full(self.n, missing, dtype=np.int64)
            return np.asarray(values)[keys].astype("datetime64[D]").astype(np.int64)

        far = np.iinfo(np.int64).max // 4
        self.opening = days("store_open_day", -far)
        self.closing = days("store_close_day", far)
        self.reno_start = days("store_reno_start_day", far)
        self.reno_end = days("store_reno_end_day", -far)

    def __call__(self, store, day) -> np.ndarray:
        return (
            self.in_month[store]
            & (self.opening[store] <= day) & (day < self.closing[store])
            # The renovation window is [start, end): the store reopens on the end day.
            & ~((self.reno_start[store] <= day) & (day < self.reno_end[store]))
        )


def _draw_open(is_open, weights, rows, day, customer, out, todo, salt) -> np.ndarray:
    """Fill ``out[todo]`` with stores open on the day, drawn from ``weights[rows]``.

    Returns the positions that found none.
    """
    month_weights = np.where(is_open.in_month, weights, 0.0)
    cdf = stacked_cdf(month_weights)
    usable = month_weights.sum(axis=1) > 0
    todo, hopeless = todo[usable[rows[todo]]], todo[~usable[rows[todo]]]
    for attempt in range(4):
        if todo.size == 0:
            return hopeless
        u = hash_u01(np.uint64(int(salt) + (attempt << 24)), customer[todo], day[todo])
        pick = pick_stacked(cdf, is_open.n, rows[todo], u)
        good = is_open(pick, day[todo])
        out[todo[good]] = pick[good]
        todo = todo[~good]
    # Few are left: draw from exactly the stores open on that day.
    all_stores = np.arange(is_open.n)
    failed = [hopeless]
    pairs, inverse = np.unique(
        np.column_stack((rows[todo], day[todo])), axis=0, return_inverse=True,
    )
    inverse = np.asarray(inverse).reshape(-1)
    for i, (row, d) in enumerate(pairs):
        members = todo[inverse == i]
        w = np.where(is_open(all_stores, d), weights[row], 0.0)[None, :]
        if w.sum() <= 0:
            failed.append(members)
            continue
        u = hash_u01(np.uint64(int(salt) + (4 << 24)), customer[members], day[members])
        out[members] = pick_stacked(stacked_cdf(w), is_open.n, np.zeros(members.size, np.int64), u)
    return np.concatenate(failed)


def choose_stores(State, customer_keys, epoch_days, geography, month_stores, need=None):
    """StoreKey per order, and whether the order was placed on a trip abroad.

    ``need`` is the position of the subcategory an order is about, -1 for none. A
    trip comes first: the caller drops the need of an order placed abroad.
    """
    customer = np.asarray(customer_keys, dtype=np.int64)
    day = np.asarray(epoch_days, dtype=np.int64)
    geo = np.asarray(geography, dtype=np.int64)
    home = np.asarray(State.store_home_weight, dtype=np.float64)
    if geo.size and (geo.min() < 0 or geo.max() >= home.shape[0]):
        raise SalesError("Customer GeographyKey is outside the store choice table")

    store_keys = np.asarray(State.store_keys, dtype=np.int64)
    is_open = _OpenStores(State, month_stores)
    out = np.full(customer.size, -1, dtype=np.int64)

    # Usual stores: fixed per customer and city. When one is closed, the visit
    # moves on to the next one.
    cdf = stacked_cdf(home)
    visit = hash_u01(_VISIT_SALT, customer, day)
    bounds = np.cumsum(USUAL_STORE_SHARES)
    slot = np.searchsorted(bounds, visit, side="right")   # 3 = any store within reach
    n_slots = len(USUAL_STORE_SHARES)
    home_id = hash_i64(_USUAL_SALT, customer, geo)
    for step in range(n_slots):
        todo = np.flatnonzero((out < 0) & (slot < n_slots))
        if todo.size == 0:
            break
        this = (slot[todo] + step) % n_slots
        pick = pick_stacked(cdf, is_open.n, geo[todo], hash_u01(_USUAL_SALT, home_id[todo], this))
        good = is_open(pick, day[todo])
        out[todo[good]] = pick[good]

    todo = np.flatnonzero(out < 0)
    todo = _draw_open(is_open, home, geo, day, customer, out, todo, _OTHER_SALT)
    if todo.size:
        backup = np.asarray(State.store_backup_weight, dtype=np.float64)
        todo = _draw_open(is_open, backup, geo, day, customer, out, todo, _FALLBACK_SALT)
    if todo.size:
        # No store at all is open that day. The salesperson step drops these
        # orders, with a warning.
        month_pos = np.flatnonzero(is_open.in_month)
        u = hash_u01(_FALLBACK_SALT, customer[todo], day[todo])
        out[todo] = month_pos[np.minimum((u * month_pos.size).astype(np.int64), month_pos.size - 1)]

    carries = State.store_carries_subcat
    need = np.full(customer.size, -1) if need is None else np.asarray(need, dtype=np.int64)
    if carries is not None:
        carries = np.asarray(carries)[store_keys]      # [store position, subcategory]
        todo = np.flatnonzero((need >= 0) & ~carries[out, np.maximum(need, 0)])
        if todo.size:
            usual = out.copy()
            pair = geo * carries.shape[1] + np.maximum(need, 0)
            used, row = np.unique(pair[todo], return_inverse=True)
            rows = np.zeros(customer.size, dtype=np.int64)
            rows[todo] = row
            weights = home[used // carries.shape[1]] * carries.T[used % carries.shape[1]]
            none_open = _draw_open(is_open, weights, rows, day, customer, out, todo, _NEED_SALT)
            out[none_open] = usual[none_open]

    # Trips: one destination per customer and month, in a store that people visit.
    abroad = hash_u01(_TRIP_SALT, customer, day) < TRIP_SHARE
    if State.customer_is_organization_by_key is not None:
        abroad &= np.asarray(State.customer_is_organization_by_key)[customer] == 0
    todo = np.flatnonzero(abroad)
    abroad[:] = False
    if todo.size:
        size = np.asarray(State.store_demand_weight, dtype=np.float64)[store_keys]
        size = np.where(np.asarray(State.store_is_online)[store_keys], 0.0, size) * is_open.in_month
        if size.sum() > 0:
            month = day[todo].astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
            pick = pick_stacked(
                stacked_cdf(size[None, :]), is_open.n, np.zeros(todo.size, np.int64),
                hash_u01(_TRIP_STORE_SALT, customer[todo], month),
            )
            country = np.asarray(State.store_to_country_id)[store_keys[pick]]
            good = is_open(pick, day[todo]) & (
                country != np.asarray(State.geo_to_country_id)[geo[todo]]
            )
            out[todo[good]] = pick[good]
            abroad[todo[good]] = True
    return store_keys[out].astype(np.int32), abroad


def choose_channels(State, store_per_order, customer_per_order, abroad, u) -> np.ndarray:
    """ChannelKey per order from the store's channels and the customer's profile.

    Online and Web need an online account, and MobileApp also the app. Customers
    who have them use those channels more, so the channel shares stay the same.
    """
    stores = np.asarray(store_per_order, dtype=np.int64)
    uniq, inverse = np.unique(stores, return_inverse=True)
    channels = [np.asarray(State.store_channel_keys[int(s)], dtype=np.int64) for s in uniq]
    width = max(int(c.max()) for c in channels) + 1
    table = np.zeros((uniq.size, width), dtype=np.float64)
    for i, (store, keys) in enumerate(zip(uniq, channels)):
        table[i, keys] = np.asarray(State.channel_prob_by_store[int(store)], dtype=np.float64)
    prob = table[inverse]

    access = State.customer_digital_access_by_key
    if access is not None:
        has = np.asarray(access)[np.asarray(customer_per_order, dtype=np.int64)]
        has_account, has_app = (has & 1) > 0, (has & 2) > 0
        account_share, app_share = State.digital_access_shares
        for channel in ACCOUNT_CHANNELS:
            if channel < width:
                allowed, share = (
                    (has_app, app_share) if channel == APP_CHANNEL else (has_account, account_share)
                )
                prob[:, channel] *= np.where(allowed, 1.0 / max(share, 0.05), 0.0)
        none_left = prob.sum(axis=1) <= 0
        if none_left.any():
            prob[none_left] = table[inverse[none_left]]

    out = pick_stacked(stacked_cdf(prob), width, np.arange(stores.size), u).astype(np.int16)
    out[np.asarray(abroad, dtype=bool)] = STORE_CHANNEL
    return out
