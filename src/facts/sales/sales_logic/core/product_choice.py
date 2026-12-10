"""Which products an order contains.

Some orders start from a need: a person replaces a television or a laptop every
few years. :func:`choose_needs` decides this before the store is chosen, because
people go to a store that sells what they need. A person has at most one such
order per month.

Each line then picks a subcategory and a product in it, always within what the
store carries and the channel can sell:

- The subcategory follows its share of demand, the season where the customer
  lives, the customer's own lasting taste, and income or industry.
- Lines after the first often come from a subcategory that goes with the first one.
- Within the subcategory, popular products sell most. Products made for the
  customer's gender are preferred, higher incomes lean to dearer products, and
  for everyday goods people often take one of their usual products again.
- No product appears twice in an order.

Every draw is a hash of the order line or of the customer, so the result does
not depend on the chunk, the worker or the batch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from src.defaults import GENDER_PREFERENCE, SEASONALITY_MONTH_FACTORS, SEASONS_BY_HEMISPHERE
from src.exceptions import SalesError
from src.utils.hashing import GOLDEN, hash_i64, hash_u01, splitmix64
from src.utils.logging_utils import warn

from ..weights import normal_ppf

# Compiled loops of ``_product_kernels`` when Numba is installed; they give
# exactly the NumPy values. None until first needed, so only the processes that
# pick products pay for importing Numba. Tests set it to True or False.
_USE_KERNELS: Optional[bool] = None


def _kernels():
    """The compiled kernels module, or None to use the NumPy code."""
    global _USE_KERNELS
    if _USE_KERNELS is None:
        _USE_KERNELS = _load_kernels()
    if not _USE_KERNELS:
        return None
    from . import _product_kernels
    return _product_kernels


def _load_kernels() -> bool:
    """Whether the compiled kernels work here, checked once per process.

    Numba compiles a kernel at its first call, so one that loads can still fail
    then (a broken compiler library, or no folder to cache in). Each kernel is
    called here once on one row, with the argument types used below; if that
    fails, the NumPy code is used. Only this test call is guarded: errors on
    real data still raise.
    """
    try:
        from . import _product_kernels
    except RuntimeError as exc:   # Numba loaded but found no folder to cache kernels in
        warn(f"Compiled product picking unavailable, using NumPy: {exc}")
        return False
    if not _product_kernels.AVAILABLE:
        return False
    try:
        _compile_kernels(_product_kernels)
    except _product_kernels.COMPILE_ERRORS as exc:
        warn(f"Compiled product picking unavailable, using NumPy: {exc}")
        return False
    return True


def _compile_kernels(kernels) -> None:
    """Call every kernel once on one row, with the argument types the code below passes."""
    weight = np.ones((1, 1))
    key = np.zeros(1, dtype=np.int64)
    flags = np.ones((1, 1), dtype=bool)
    draw = np.zeros(1)
    out = np.empty(1, dtype=np.int64)
    kernels.taste_into(weight, key, _TASTE_SALT, _TASTE_FACTORS)
    kernels.demand_into(weight, np.ones((1, 1)), key, key, _TASTE_SALT, _TASTE_FACTORS)
    kernels.due_matrix(key, np.ones(1, dtype=np.int64), 0, *_cycle_salts(1))
    kernels.scale_rows_where_false(weight, key, flags, _TOO_SOON)
    kernels.scale_not_carried(weight, flags, key, _NOT_CARRIED)
    # Workers get the store assortment as a read-only shared array, which Numba
    # compiles as a type of its own.
    shared_flags = flags.copy()
    shared_flags.flags.writeable = False
    kernels.scale_not_carried(weight, shared_flags, key, _NOT_CARRIED)
    kernels.pick_rows(weight, key, draw, out)
    kernels.pick_in_groups(np.array([[0.0, 1.0]]), np.array([0, 1], dtype=np.int64),
                           key, key, key, draw, out)


def _valid_rows(index: np.ndarray, size: int, what: str) -> np.ndarray:
    """``index`` as int64 rows in ``[0, size)``, wrapping negatives as NumPy does.

    The compiled kernels do not check bounds, so an index NumPy would refuse
    must fail here instead of reading other memory.
    """
    index = np.asarray(index, dtype=np.int64)
    if index.size == 0:
        return index
    low, high = int(index.min()), int(index.max())
    if low < -size or high >= size:
        raise SalesError(f"{what} is outside the {size} rows it indexes")
    return np.where(index < 0, index + size, index) if low < 0 else index


def _same_shape(got: tuple, expected: tuple, what: str) -> None:
    if tuple(got) != tuple(expected):
        raise SalesError(f"{what} has shape {tuple(got)}, expected {tuple(expected)}")

_SUBCATEGORY_SALT = np.uint64(0x9D0D000100000000)
_PRODUCT_SALT = np.uint64(0x9D0D000200000000)
_BASKET_SALT = np.uint64(0x9D0D000300000000)
_REPEAT_SALT = np.uint64(0x9D0D000400000000)
_USUAL_SALT = np.uint64(0x9D0D000500000000)
_INCOME_SALT = np.uint64(0x9D0D000600000000)
_TASTE_SALT = np.uint64(0x9D0D000700000000)
_CYCLE_SALT = np.uint64(0x9D0D000800000000)
_NEED_SALT = np.uint64(0x9D0D000900000000)

# Numeric SeasonalityProfile codes used by the product pool.
SEASON_CODES = {"Holiday": 1, "Winter": 2, "Summer": 3, "BackToSchool": 4, "Spring": 5}

# Spread of personal taste between subcategories (sigma of a lognormal, mean 1).
_TASTE_SIGMA = 0.7
_TASTE_FACTORS = np.exp(
    _TASTE_SIGMA * normal_ppf((np.arange(256) + 0.5) / 256.0) - 0.5 * _TASTE_SIGMA ** 2
)
# Weight left for what should not be chosen. It only matters when an order has
# nothing better: first an item before its time, then one the store does not carry.
_TOO_SOON = 1e-6
_NOT_CARRIED = 1e-12
# How often a repeat purchase is the first of the two usual products.
_FIRST_USUAL_SHARE = 0.65
_MAX_REDRAWS = 6
_BATCH_ORDERS = 20_000


def season_factors(season: np.ndarray, calendar_month: int, south: bool) -> np.ndarray:
    """Demand factor per product for a calendar month (1-12) and hemisphere."""
    out = np.ones(len(season), dtype=np.float64)
    for name, code in SEASON_CODES.items():
        month = calendar_month - 1
        if south and name in SEASONS_BY_HEMISPHERE:
            month = (month + 6) % 12
        out[season == code] = SEASONALITY_MONTH_FACTORS[name][month]
    return out


class _GroupedPick:
    """Weighted draw of a product within a given subcategory."""

    def __init__(self, rows: np.ndarray, offsets: np.ndarray, weight: np.ndarray):
        self.rows, self.offsets = rows, offsets
        self.cum = np.concatenate(([0.0], np.cumsum(weight[rows], dtype=np.float64)))
        self.mass = self.cum[offsets[1:]] - self.cum[offsets[:-1]]

    def __call__(self, group: np.ndarray, u: np.ndarray) -> np.ndarray:
        at = self.cum[self.offsets[group]] + np.minimum(u, 1.0 - 1e-9) * self.mass[group]
        pos = np.searchsorted(self.cum, at, side="right") - 1
        return self.rows[np.clip(pos, self.offsets[group], self.offsets[group + 1] - 1)]


class ProductTables:
    """Product weights per context for one month, plus the usual products.

    A context is (channel group, hemisphere, gender). Contexts are built when
    first needed. Everything depends only on the worker's read-only State and
    the month, so a worker can reuse the tables for the same month.
    """

    def __init__(self, State):
        self.State = State
        pos = np.asarray(State.product_subcat_pos, dtype=np.int64)
        self.n_subcats = int(np.asarray(State.subcat_cycle_months).size)
        self.rows = np.argsort(pos, kind="stable")
        self.offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(pos, minlength=self.n_subcats))),
        ).astype(np.int64)
        target = State.product_target_gender
        self.target = None if target is None else np.asarray(target)
        self.usual: dict = {}
        self.month: Optional[int] = None
        self.contexts: dict = {}
        self.weights: dict = {}
        self.build_weights: Optional[Callable[[bool], np.ndarray]] = None

    def for_month(self, month: int, build_weights: Callable[[bool], np.ndarray]) -> None:
        """Switch to ``month``; ``build_weights(south)`` gives its product weights.

        Weights are built when a hemisphere first needs them, and only those of
        one month are kept.
        """
        if self.month != month:
            self.month, self.contexts, self.weights = month, {}, {}
        self.build_weights = build_weights

    def _gender_factor(self, gender: int) -> np.ndarray | float:
        if self.target is None or gender == 0:
            return 1.0
        other = 3 - gender
        return np.where(
            self.target == gender, GENDER_PREFERENCE["own"],
            np.where(self.target == other, GENDER_PREFERENCE["other"], 1.0),
        )

    def context(self, group: int, south: int, gender: int) -> _GroupedPick:
        key = (group, south, gender)
        if key not in self.contexts:
            if south not in self.weights:
                self.weights[south] = self.build_weights(bool(south))
            weight = self.weights[south] * self._gender_factor(gender)
            eligible = self.State.product_channel_eligible
            if eligible is not None:
                can_sell = np.asarray(eligible)[:, group] == 1
                if can_sell.any():
                    weight = np.where(can_sell, weight, 0.0)
            self.contexts[key] = _GroupedPick(self.rows, self.offsets, weight)
        return self.contexts[key]

    def usual_products(self, gender: int) -> _GroupedPick:
        """Draws that ignore the month, so a customer's usual product stays the same."""
        if gender not in self.usual:
            weight = np.asarray(self.State.product_base_weight) * self._gender_factor(gender)
            self.usual[gender] = _GroupedPick(self.rows, self.offsets, weight)
        return self.usual[gender]


@dataclass(frozen=True)
class Buyers:
    """One entry per order: who orders, where and through which channel group."""

    customer: np.ndarray        # CustomerKey
    store: np.ndarray           # StoreKey
    channel_group: np.ndarray   # 0 store, 1 online, 2 marketplace, 3 business
    south: np.ndarray           # bool, southern hemisphere
    gender: np.ndarray          # 0 neutral, 1 male, 2 female
    is_org: np.ndarray          # bool
    income: np.ndarray          # income rank in [-1, 1], 0 for organizations
    org_categories: np.ndarray  # bit mask of preferred CategoryKeys
    lines: np.ndarray           # number of lines
    main: np.ndarray            # bool, the one order of this customer and month that can hold a need
    need: np.ndarray            # position of the needed subcategory, -1 = none

    def part(self, index) -> "Buyers":
        return Buyers(**{name: getattr(self, name)[index] for name in self.__dataclass_fields__})


def _salt(base: np.uint64, step: int) -> np.uint64:
    """Independent draw ``step`` of one stage (far enough apart for any second key)."""
    return np.uint64(int(base) + (int(step) << 20))


def _taste(customer: np.ndarray, n_subcats: int) -> np.ndarray:
    """Lasting preference [order, subcategory] of each customer, mean 1."""
    key = splitmix64(customer.astype(np.uint64) * GOLDEN ^ _TASTE_SALT)[:, None]
    mixed = splitmix64(key ^ (np.arange(1, n_subcats + 1, dtype=np.uint64) * GOLDEN)[None, :])
    return _TASTE_FACTORS[(mixed >> np.uint64(56)).astype(np.int64)]


def _apply_taste(weight: np.ndarray, customer: np.ndarray) -> None:
    """Multiply ``weight`` [order, subcategory] by each customer's taste, in place."""
    kernels = _kernels()
    if kernels is not None:
        kernels.taste_into(
            weight, np.asarray(customer, dtype=np.int64), _TASTE_SALT, _TASTE_FACTORS,
        )
    else:
        weight *= _taste(customer, weight.shape[1])


def _cycle_salts(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Salts of the two due-month draws of each subcategory."""
    at = [_salt(_CYCLE_SALT, 2 * j) for j in range(k)]
    return np.array(at, dtype=np.uint64), np.array([_salt(s, 1) for s in at], dtype=np.uint64)


def replacement_due(customer: np.ndarray, cycle: np.ndarray, month: int) -> np.ndarray:
    """Bool [customer, subcategory]: whether this is a month to buy the item.

    Items with a cycle are due in one month per cycle. The month lies in the first
    half of the cycle, so two purchases are at least half a cycle apart.
    ``month`` counts from 1970, so another start or end date changes nothing.
    """
    kernels = _kernels()
    if kernels is not None:
        salt_at, salt_due = _cycle_salts(cycle.size)
        return kernels.due_matrix(
            np.asarray(customer, dtype=np.int64), np.asarray(cycle, dtype=np.int64),
            int(month), salt_at, salt_due,
        )
    out = np.ones((customer.size, cycle.size), dtype=bool)
    for k in np.flatnonzero(cycle > 0):
        length = int(cycle[k])
        salt = _salt(_CYCLE_SALT, 2 * int(k))
        at = month + (hash_u01(salt, customer) * length).astype(np.int64)
        turn, offset = at // length, at % length
        due = (hash_u01(_salt(salt, 1), customer, turn) * max(1, length // 2)).astype(np.int64)
        out[:, k] = offset == due
    return out


def choose_needs(
    tables: ProductTables,
    buyers: Buyers,
    order_numbers: np.ndarray,
    month_index: int,
    *,
    orders_per_customer: float,
    income_strength: float,
) -> np.ndarray:
    """Subcategory that each order is about, or -1 for ordinary shopping.

    The chance of a need adds up to the normal share of the subcategory: it is
    concentrated in the month in which the item is due and in the one order per
    customer and month that can hold it (one of ``orders_per_customer``).
    """
    cycle = np.asarray(tables.State.subcat_cycle_months, dtype=np.int64)
    need = np.full(buyers.customer.size, -1, dtype=np.int64)
    able = np.flatnonzero(buyers.main & ~buyers.is_org)
    if not (cycle > 0).any():
        return need
    for start in range(0, able.size, _BATCH_ORDERS):
        at = able[start:start + _BATCH_ORDERS]
        part = buyers.part(at)
        weight, _ = _demand(tables, part, income_strength, 0.0)
        chance = weight / weight.sum(axis=1, keepdims=True) * part.lines[:, None]
        chance *= cycle * orders_per_customer
        chance *= replacement_due(part.customer, cycle, month_index)
        total = chance.sum(axis=1)
        order = np.asarray(order_numbers, dtype=np.int64)[at]
        has = np.flatnonzero(hash_u01(_NEED_SALT, order) < total)
        if has.size:
            need[at[has]] = _pick_rows(chance[has], hash_u01(_salt(_NEED_SALT, 1), order[has]))
    return need


def _demand(tables, buyers, income_strength, org_strength):
    """Weight [order, subcategory] in this month, and the context of each order."""
    State = tables.State
    n, k = buyers.customer.size, tables.n_subcats
    weight = np.empty((n, k), dtype=np.float64)
    context = buyers.channel_group * 6 + buyers.south * 3 + buyers.gender
    kernels = _kernels()
    if kernels is not None:
        contexts, row_of = np.unique(context, return_inverse=True)
        mass = np.stack([
            tables.context(int(c) // 6, int(c) % 6 // 3, int(c) % 3).mass for c in contexts
        ]) if contexts.size else np.empty((0, k), dtype=np.float64)
        _same_shape(mass.shape[1:], (k,), "Subcategory demand")
        kernels.demand_into(
            weight, mass, row_of.astype(np.int64, copy=False),
            np.asarray(buyers.customer, dtype=np.int64), _TASTE_SALT, _TASTE_FACTORS,
        )
    else:
        for c in np.unique(context):
            pick = tables.context(int(c) // 6, int(c) % 6 // 3, int(c) % 3)
            weight[context == c] = pick.mass
        _apply_taste(weight, buyers.customer)

    if income_strength > 0:
        level = np.asarray(State.subcat_price_level, dtype=np.float64)
        # Incomes take a few hundred values: exp once per value gives the same
        # numbers as exp per order.
        incomes, income_row = np.unique(buyers.income, return_inverse=True)
        weight *= np.exp(income_strength * incomes[:, None] * level[None, :])[income_row]

    if org_strength > 0 and buyers.is_org.any():
        org = np.flatnonzero(buyers.is_org)
        category = np.asarray(State.subcat_category, dtype=np.int64)
        known = (category >= 1) & (category <= 32)
        bit = np.where(known, np.uint64(1) << np.maximum(category - 1, 0).astype(np.uint64), np.uint64(0))
        wanted = (buyers.org_categories[org].astype(np.uint64)[:, None] & bit[None, :]) != 0
        weight[org] *= np.where(wanted, np.exp(org_strength), 1.0)

    return weight, context


def _pick_rows(weight: np.ndarray, u: np.ndarray, rows: Optional[np.ndarray] = None) -> np.ndarray:
    """Column drawn per row of a weight matrix (or per row in ``rows``); every row needs some weight."""
    kernels = _kernels()
    if kernels is not None:
        if rows is None:
            rows = np.arange(weight.shape[0], dtype=np.int64)
        rows = _valid_rows(rows, weight.shape[0], "Order row")
        u = np.asarray(u, dtype=np.float64)
        _same_shape(u.shape, rows.shape, "Draws")
        out = np.empty(rows.size, dtype=np.int64)
        if not kernels.pick_rows(weight, rows, u, out):
            raise SalesError("An order has no product it can contain")
        return out
    if rows is not None:
        weight = weight[rows]
    cum = np.cumsum(weight, axis=1)
    total = cum[:, -1]
    if np.any(~(total > 0)):
        raise SalesError("An order has no product it can contain")
    return np.argmax(cum > (np.minimum(u, 1.0 - 1e-9) * total)[:, None], axis=1)


def _product_in(tables, context, subcat, u) -> np.ndarray:
    out = np.empty(subcat.size, dtype=np.int64)
    kernels = _kernels()
    group = np.asarray(subcat, dtype=np.int64)
    # Subcategories outside [0, n) go to the NumPy code, which indexes them as
    # it always has (or raises); the kernel would not match it there.
    if (
        kernels is not None and group.size
        and group.min() >= 0 and group.max() < tables.n_subcats
    ):
        contexts, row_of = np.unique(context, return_inverse=True)
        cums = np.stack([
            tables.context(int(c) // 6, int(c) % 6 // 3, int(c) % 3).cum for c in contexts
        ])
        _same_shape(cums.shape[1:], (tables.rows.size + 1,), "Product weights")
        u = np.asarray(u, dtype=np.float64)
        _same_shape(u.shape, group.shape, "Draws")
        kernels.pick_in_groups(
            cums, tables.offsets, tables.rows, row_of.astype(np.int64, copy=False), group, u, out,
        )
        return out
    for c in np.unique(context):
        at = np.flatnonzero(context == c)
        pick = tables.context(int(c) // 6, int(c) % 6 // 3, int(c) % 3)
        out[at] = pick(subcat[at], u[at])
    return out


def _usual_product(tables, buyers, subcat, order, line) -> np.ndarray:
    """One of the customer's two usual products in the subcategory, or -1."""
    State = tables.State
    out = np.full(subcat.size, -1, dtype=np.int64)
    share = np.asarray(State.subcat_repeat, dtype=np.float64)[subcat]
    todo = np.flatnonzero(hash_u01(_REPEAT_SALT, order, line) < share)
    if todo.size == 0:
        return out
    which = (hash_u01(_salt(_REPEAT_SALT, 1), order[todo], line[todo]) >= _FIRST_USUAL_SHARE)
    u = hash_u01(
        _USUAL_SALT, hash_i64(_USUAL_SALT, buyers.customer[todo], subcat[todo]), which.astype(np.int64),
    )
    for gender in np.unique(buyers.gender[todo]):
        at = buyers.gender[todo] == gender
        out[todo[at]] = tables.usual_products(int(gender))(subcat[todo[at]], u[at])
    eligible = State.product_channel_eligible
    if eligible is not None:
        sold = np.asarray(eligible)[out[todo], buyers.channel_group[todo]] == 1
        out[todo[~sold]] = -1
    return out


def _last_resort(tables, context, weight, subcat, earlier) -> tuple[int, int]:
    """Best product not yet in the order, for an order that keeps drawing the same ones."""
    pick = tables.context(int(context) // 6, int(context) % 6 // 3, int(context) % 3)
    product_weight = np.empty(pick.rows.size, dtype=np.float64)
    product_weight[pick.rows] = np.diff(pick.cum)
    pos = np.asarray(tables.State.product_subcat_pos, dtype=np.int64)
    mass = np.maximum(pick.mass, 1e-300)
    score = product_weight / mass[pos] * weight[pos]
    score[earlier[earlier >= 0]] = 0.0
    best = int(np.argmax(score))
    if score[best] <= 0.0:     # fewer products than lines
        return int(earlier[0]), int(subcat)
    return best, int(pos[best])


def _choose_batch(tables, buyers, order, month_index, *, basket, income_strength, org_strength):
    State = tables.State
    n = buyers.customer.size
    weight, context = _demand(tables, buyers, income_strength, org_strength)
    cycle_months = np.asarray(State.subcat_cycle_months, dtype=np.int64)
    cycle = cycle_months > 0
    person = np.flatnonzero(~buyers.is_org)
    if person.size and cycle.any():
        due = replacement_due(buyers.customer[person], cycle_months, month_index)
        due &= buyers.main[person, None] | ~cycle
        kernels = _kernels()
        if kernels is not None:
            _same_shape(due.shape, (person.size, weight.shape[1]), "Due months")
            kernels.scale_rows_where_false(weight, person, due, _TOO_SOON)
        else:
            weight[person] *= np.where(due, 1.0, _TOO_SOON)
    need = buyers.need.copy()
    if State.store_carries_subcat is not None:
        carries = np.asarray(State.store_carries_subcat)
        store = np.asarray(buyers.store, dtype=np.int64)
        kernels = _kernels()
        if kernels is not None:
            _same_shape(carries.shape[1:], weight.shape[1:], "Store assortment")
            kernels.scale_not_carried(
                weight, carries, _valid_rows(store, carries.shape[0], "StoreKey"), _NOT_CARRIED,
            )
        else:
            weight *= np.where(carries[store], 1.0, _NOT_CARRIED)
        need[~carries[store, np.maximum(need, 0)]] = -1
    need[weight[np.arange(n), np.maximum(need, 0)] <= 0] = -1
    companions = np.asarray(State.subcat_companions)
    price_rank = np.asarray(State.product_price_rank, dtype=np.float64)
    chosen = np.full((n, int(buyers.lines.max())), -1, dtype=np.int64)
    first = np.zeros(n, dtype=np.int64)

    for step in range(chosen.shape[1]):
        at = np.flatnonzero(buyers.lines > step)
        who = buyers.part(at)
        line = np.full(at.size, step + 1, dtype=np.int64)
        number = order[at]
        u_subcat = hash_u01(_SUBCATEGORY_SALT, number, line)
        subcat = _pick_rows(weight, u_subcat, rows=at)
        if step > 0 and basket > 0:
            together = np.flatnonzero(hash_u01(_BASKET_SALT, number, line) < basket)
            w = weight[at[together]]
            matching = w * companions[first[at[together]]]
            # Keep to matching products only when the store has some.
            some = matching.sum(axis=1) > w.sum(axis=1) * _TOO_SOON * 10
            rows = together[some]
            if rows.size:
                subcat[rows] = _pick_rows(matching[some], u_subcat[rows])
        if step == 0:
            subcat = np.where(need >= 0, need, subcat)
        product = _usual_product(tables, who, subcat, number, line)
        free = np.flatnonzero(product < 0)
        product[free] = _product_in(
            tables, context[at[free]], subcat[free],
            hash_u01(_PRODUCT_SALT, number[free], line[free]),
        )
        if income_strength > 0:
            # Compare with a second product of the subcategory: the one whose
            # price fits the income better can replace the first.
            other = _product_in(
                tables, context[at[free]], subcat[free],
                hash_u01(_INCOME_SALT, number[free], line[free]),
            )
            gain = income_strength * who.income[free] * (
                price_rank[other] - price_rank[product[free]]
            )
            switch = hash_u01(_salt(_INCOME_SALT, 1), number[free], line[free]) < np.tanh(
                np.maximum(gain, 0.0)
            )
            product[free[switch]] = other[switch]

        # No product twice in an order.
        if step > 0:
            for redraw in range(1, _MAX_REDRAWS + 1):
                twice = np.flatnonzero((chosen[at, :step] == product[:, None]).any(axis=1))
                if twice.size == 0:
                    break
                if redraw > 2:
                    subcat[twice] = _pick_rows(
                        weight[at[twice]],
                        hash_u01(_salt(_SUBCATEGORY_SALT, redraw), number[twice], line[twice]),
                    )
                product[twice] = _product_in(
                    tables, context[at[twice]], subcat[twice],
                    hash_u01(_salt(_PRODUCT_SALT, redraw), number[twice], line[twice]),
                )
            for i in np.flatnonzero((chosen[at, :step] == product[:, None]).any(axis=1)):
                product[i], subcat[i] = _last_resort(
                    tables, context[at[i]], weight[at[i]], subcat[i], chosen[at[i], :step],
                )
        else:
            first[at] = subcat

        chosen[at, step] = product
        # One fridge or laptop per order is enough.
        done = cycle[subcat]
        weight[at[done], subcat[done]] *= _TOO_SOON
    return chosen


def choose_products(
    tables: ProductTables,
    buyers: Buyers,
    order_numbers: np.ndarray,
    month_index: int,
    *,
    basket: float,
    income_strength: float,
    org_strength: float,
) -> np.ndarray:
    """Product row per line, with the lines of each order next to each other."""
    parts = []
    for start in range(0, buyers.customer.size, _BATCH_ORDERS):
        index = slice(start, start + _BATCH_ORDERS)
        part = buyers.part(index)
        chosen = _choose_batch(
            tables, part, np.asarray(order_numbers, dtype=np.int64)[index], month_index,
            basket=basket, income_strength=income_strength, org_strength=org_strength,
        )
        parts.append(chosen[np.arange(chosen.shape[1])[None, :] < part.lines[:, None]])
    return np.concatenate(parts).astype(np.int32)
