"""Household assignment for customer dimension.

Partners and grown children are matched by country and age with vectorized
numpy operations, without a Python loop over people, so it scales past 1M.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from src.defaults import (
    CUSTOMER_HOUSEHOLD_HEAD_MIN_AGE as _HEAD_MIN_AGE,
    CUSTOMER_HOUSEHOLD_SPOUSE_MAX_AGE_GAP as _SPOUSE_MAX_AGE_GAP,
    CUSTOMER_HOUSEHOLD_SPOUSE_MIN_AGE as _SPOUSE_MIN_AGE,
    CUSTOMER_HOUSEHOLD_DEPENDENT_MIN_AGE_GAP as _DEPENDENT_MIN_AGE_GAP,
    CUSTOMER_HOUSEHOLD_DEPENDENT_MAX_AGE as _DEPENDENT_MAX_AGE,
    CUSTOMER_HOUSEHOLD_DEPENDENT_HOME_SHARE as _DEPENDENT_HOME_SHARE,
    CUSTOMER_HOUSEHOLD_SPOUSE_AGE_GAP as _SPOUSE_AGE_GAP,
    CUSTOMER_HOUSEHOLD_SPOUSE_TYPICAL_GAP_LIMIT as _SPOUSE_TYPICAL_GAP_LIMIT,
    CUSTOMER_HOUSEHOLD_MOTHER_AGE_AT_BIRTH as _MOTHER_AGE_AT_BIRTH,
    CUSTOMER_SHARED_LAST_NAME_RATE as _SHARED_LAST_NAME_RATE,
    CUSTOMER_SHARED_LAST_NAME_RATE_BY_COUNTRY as _SHARED_LAST_NAME_RATE_BY_COUNTRY,
)
from src.dimensions.customers.scd2 import children_that_fit
from src.utils.name_pools import fit_last_name

# Integer keys combine group, age and a running number: room for ages of -50 to
# 205 (wanted ages can overshoot) and 2^32 people of one age in one group.
_AGE_OFFSET = 50
_AGE_SPAN = 256
_KEY_SPAN = 1 << 32


def _pair_equal(left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pair entries of two integer key arrays that are equal, each used once.

    Within a key, the first on the left is paired with the first on the right,
    and so on. Returns positions into ``left`` and ``right``.
    """
    def numbered(keys):
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        first = np.r_[True, ordered[1:] != ordered[:-1]] if len(keys) else np.zeros(0, dtype=bool)
        start = np.maximum.accumulate(np.where(first, np.arange(len(keys)), 0))
        return order, ordered * _KEY_SPAN + (np.arange(len(keys)) - start)

    left_order, left_keys = numbered(left.astype(np.int64))
    right_order, right_keys = numbered(right.astype(np.int64))
    _, i, j = np.intersect1d(left_keys, right_keys, assume_unique=True, return_indices=True)
    return left_order[i], right_order[j]


def _match_by_age(seekers, wanted_age, seeker_group, pool, pool_age, pool_group, steps, allowed):
    """Match each seeker to one pool member of the same group, near the wanted age.

    Goes through the age differences in ``steps`` one by one, so the closest ages
    are paired first. ``allowed(seeker, member)`` can refuse pairs; both stay
    available for the next step. Returns matched seeker and pool positions.
    """
    seeker_at = np.arange(len(seekers))
    pool_at = np.arange(len(pool))
    out_seeker, out_pool = [], []
    for step in steps:
        if not len(seeker_at) or not len(pool_at):
            break
        left, right = _pair_equal(
            seeker_group[seeker_at] * _AGE_SPAN + wanted_age[seeker_at] + step + _AGE_OFFSET,
            pool_group[pool_at] * _AGE_SPAN + pool_age[pool_at] + _AGE_OFFSET,
        )
        ok = allowed(seeker_at[left], pool_at[right])
        left, right = left[ok], right[ok]
        out_seeker.append(seeker_at[left])
        out_pool.append(pool_at[right])
        seeker_at = np.delete(seeker_at, left)
        pool_at = np.delete(pool_at, right)
    if not out_seeker:
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    return np.concatenate(out_seeker), np.concatenate(out_pool)


def _age_steps(limit: int) -> list:
    """0, 1, -1, 2, -2, ... up to the limit."""
    return [0] + [sign * n for n in range(1, limit + 1) for sign in (1, -1)]


def _match_spouses(rng, heads, available, gender, ages, married, country):
    """Return (head, spouse) index pairs.

    Husbands are a few years older on average. A partner comes from the same
    country, and from people already drawn as married before single ones. Only
    when a country runs out of partners does one move in from elsewhere.
    """
    mean, spread = _SPOUSE_AGE_GAP
    gap = np.clip(np.rint(rng.normal(mean, spread, size=len(heads))), -_SPOUSE_TYPICAL_GAP_LIMIT,
                  _SPOUSE_TYPICAL_GAP_LIMIT).astype(np.int64)
    male_head = gender[heads] == "Male"
    wanted = np.maximum(ages[heads] + np.where(male_head, -gap, gap), _SPOUSE_MIN_AGE)
    pairs = []
    candidates = available & (ages >= _SPOUSE_MIN_AGE)
    open_heads = np.ones(len(heads), dtype=bool)
    wide = _SPOUSE_MAX_AGE_GAP + _SPOUSE_TYPICAL_GAP_LIMIT
    for same_country, only_married, limit in ((True, True, 3), (True, False, 3), (True, False, wide),
                                              (False, False, wide)):
        h = np.flatnonzero(open_heads)
        # Random order decides who is picked among people of the same age.
        pool = rng.permutation(np.flatnonzero(candidates & (married | (not only_married))))
        if not len(h) or not len(pool):
            continue
        place = country if same_country else np.zeros_like(country)
        ha = heads[h]
        left, right = _match_by_age(
            ha, wanted[h], place[ha] * 2 + male_head[h],
            pool, ages[pool], place[pool] * 2 + (gender[pool] == "Female"),
            _age_steps(limit),
            lambda i, j: np.abs(ages[ha[i]] - ages[pool[j]]) <= _SPOUSE_MAX_AGE_GAP,
        )
        pairs.append((ha[left], pool[right]))
        open_heads[h[left]] = False
        candidates[pool[right]] = False
    if not pairs:
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    return np.concatenate([x for x, _ in pairs]), np.concatenate([y for _, y in pairs])


def _match_dependents(rng, heads, spouse_of, available, gender, ages, marital_status,
                      children, country, household_pct):
    """Return (head, dependent) index pairs: grown children living with parents.

    Each young adult looks for a mother of a plausible age, in the same country,
    in a family that has a child to place.
    """
    pool = np.flatnonzero(available & (ages <= _DEPENDENT_MAX_AGE) & (children == 0)
                          & (marital_status != "Married"))
    share = max(_DEPENDENT_HOME_SHARE, household_pct)
    pool = pool[rng.random(len(pool)) < share]
    slots = rng.permutation(np.repeat(heads, children[heads]))
    if not len(pool) or not len(slots):
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    partner = np.where(spouse_of[slots] >= 0, spouse_of[slots], slots)
    mother = np.where(gender[slots] == "Female", slots, partner)
    youngest_parent = np.minimum(ages[slots], ages[partner])
    mean, spread, low, high = _MOTHER_AGE_AT_BIRTH
    at_birth = np.clip(np.rint(rng.normal(mean, spread, size=len(pool))), low, high).astype(np.int64)
    who, slot = _match_by_age(
        pool, ages[pool] + at_birth, country[pool],
        slots, ages[mother], country[slots],
        _age_steps(high - low),
        lambda i, j: ((youngest_parent[j] - ages[pool[i]] > _DEPENDENT_MIN_AGE_GAP)
                      & (ages[mother[j]] - ages[pool[i]] <= high)),
    )
    return slots[slot], pool[who]


def assign_households(
    rng: np.random.Generator,
    N: int,
    is_org: np.ndarray,
    geography_key: np.ndarray,
    gender: np.ndarray,
    ages_years: np.ndarray,
    marital_status: np.ndarray,
    children_raw: np.ndarray,
    household_pct: float,
    country: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assign HouseholdKey and HouseholdRole for all customers.

    Mutates *geography_key* in place so household members share the same
    geography, and *marital_status* in place so anyone matched as a Spouse is
    recorded as Married (heads are already drawn from the married pool).
    Families form within a country when ``country`` is given.

    Returns (HouseholdKey, HouseholdRole) arrays of length N.
    """
    household_key = np.zeros(N, dtype="int64")
    original_geography = geography_key.copy()
    original_marital = marital_status.copy()
    household_role = np.empty(N, dtype=object)
    household_role[:] = None

    person_mask = ~is_org
    person_idx = np.where(person_mask)[0]
    n_person = len(person_idx)

    if n_person == 0:
        household_key[:] = np.arange(1, N + 1)
        return household_key, household_role

    married_mask = (marital_status[person_idx] == "Married") & (ages_years[person_idx] >= _HEAD_MIN_AGE)
    married_idx = person_idx[married_mask]

    # Public setting counts *people*, including heads. Reserve roughly half
    # for heads, then fill partners/dependents within the participation budget.
    target_members = min(n_person, max(0, int(round(n_person * household_pct))))
    n_target_heads = target_members // 2
    n_heads = min(n_target_heads, len(married_idx))

    if n_heads == 0:
        household_key[:] = np.arange(1, N + 1)
        household_role[person_mask] = "Head"
        return household_key, household_role

    head_indices = rng.choice(married_idx, size=n_heads, replace=False)
    ages = ages_years.astype(np.int64)
    children = np.where(is_org, 0, children_raw).astype(np.int64)
    if country is None:
        country_code = np.zeros(N, dtype=np.int64)
    else:
        # Sorted names, so the codes do not depend on the order of customers.
        country_code = np.unique(np.asarray(country).astype(str), return_inverse=True)[1].astype(np.int64)

    # Assign household IDs to all heads upfront
    household_key[head_indices] = np.arange(1, n_heads + 1)
    household_role[head_indices] = "Head"
    available = person_mask.copy()
    available[head_indices] = False

    spouse_heads, spouses = _match_spouses(
        rng, head_indices, available, gender, ages, marital_status == "Married", country_code)
    household_key[spouses] = household_key[spouse_heads]
    household_role[spouses] = "Spouse"
    geography_key[spouses] = geography_key[spouse_heads]
    # A matched spouse is married by definition; write the role back to the
    # demographic attribute so MaritalStatus stays consistent with the role.
    marital_status[spouses] = "Married"
    available[spouses] = False
    spouse_of = np.full(N, -1, dtype=np.int64)
    spouse_of[spouse_heads] = spouses

    dependent_heads, dependents = _match_dependents(
        rng, head_indices, spouse_of, available, gender, ages, marital_status,
        children, country_code, household_pct)
    household_key[dependents] = household_key[dependent_heads]
    household_role[dependents] = "Dependent"
    geography_key[dependents] = geography_key[dependent_heads]

    # Retain a seeded selection of complete families within the people budget.
    # When trimming the final family, retain its head and partner first. This
    # preserves a mix of couples and adult dependents rather than filling the
    # entire budget with pairs before any dependents can be represented.
    counts = np.bincount(household_key, minlength=n_heads + 1)
    candidates = rng.permutation(np.flatnonzero(counts[1:] > 1) + 1)
    keep = np.zeros(N, dtype=bool)
    remaining = target_members
    # Group positions once; repeated full-population scans would be quadratic.
    order = np.argsort(household_key, kind="stable")
    starts = np.cumsum(np.r_[0, counts[:-1]])
    for hh in candidates:
        if remaining < 2:
            break
        positions = order[starts[hh]:starts[hh] + counts[hh]]
        ranks = np.where(household_role[positions] == "Head", 0,
                         np.where(household_role[positions] == "Spouse", 1, 2))
        positions = positions[np.argsort(ranks, kind="stable")]
        chosen = positions[:remaining]
        keep[chosen] = True
        remaining -= len(chosen)
    household_key[~keep] = 0
    household_role[~keep] = None
    geography_key[~keep] = original_geography[~keep]
    marital_status[~keep] = original_marital[~keep]

    # --- Assign solo households ---
    hh_id = n_heads
    unassigned = np.where(household_key == 0)[0]
    household_key[unassigned] = np.arange(hh_id + 1, hh_id + 1 + len(unassigned))
    solo_persons = unassigned[person_mask[unassigned]]
    household_role[solo_persons] = "Head"
    # Org customers are standalone — None is the convention for org rows
    # (consistent with MaritalStatus, Education, Occupation for orgs)

    return household_key, household_role


def share_family_details(rng, household_key, household_role, gender, country,
                         last_name, children, home_ownership, ages) -> np.ndarray:
    """Give family members the details they have in common, in place.

    Partners have the same number of children, no more than fits the age of the
    younger one (but at least the grown children at home), everyone lives in the head's
    owned or rented home, most partners share a last name (by country custom),
    and children carry their father's name, or the head's when he is no customer.
    Returns a mask of the people whose last name changed.
    """
    before = last_name.copy()
    moved, head_of = head_indices_for_members(household_key, household_role)
    members = np.flatnonzero(moved)
    home_ownership[members] = home_ownership[head_of]

    is_spouse = household_role[members] == "Spouse"
    spouses, heads = members[is_spouse], head_of[is_spouse]
    at_home = np.bincount(household_key[members[~is_spouse]], minlength=int(household_key.max()) + 1)
    fits = children_that_fit(np.minimum(ages[spouses], ages[heads]))
    children[heads] = np.minimum(children[heads], np.maximum(fits, at_home[household_key[heads]]))
    children[spouses] = children[heads]
    rate = np.array([_SHARED_LAST_NAME_RATE_BY_COUNTRY.get(c, _SHARED_LAST_NAME_RATE)
                     for c in country[heads]], dtype=np.float64)
    shares = rng.random(len(spouses)) < rate
    for spouse, head in zip(spouses[shares], heads[shares]):
        last_name[spouse] = fit_last_name(last_name[head], gender[spouse])

    # Dependents follow after the couples, whose names are settled by now.
    father_of = dict(zip(heads[gender[spouses] == "Male"], spouses[gender[spouses] == "Male"]))
    for child, head in zip(members[~is_spouse], head_of[~is_spouse]):
        last_name[child] = fit_last_name(last_name[father_of.get(head, head)], gender[child])
    return last_name != before


def head_indices_for_members(
    household_key: np.ndarray,
    household_role: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (moved_mask, head_of_moved) for spouse/dependent members.

    ``moved_mask`` is a bool array of length N (True for members that need
    the head's address).  ``head_of_moved`` is an int index array mapping
    each True position to its household head's position.
    """
    moved = (household_role == "Spouse") | (household_role == "Dependent")
    if not moved.any():
        return moved, np.empty(0, dtype=np.intp)
    head_mask = household_role == "Head"
    hk_to_head = np.empty(int(household_key.max()) + 1, dtype=np.intp)
    hk_to_head[household_key[head_mask]] = np.where(head_mask)[0]
    return moved, hk_to_head[household_key[moved]]
