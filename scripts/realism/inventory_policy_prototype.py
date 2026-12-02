"""Prototype replenishment policies on a run's replayed demand (roadmap Phase 3a).

Usage (from the repo root):
    python scripts/realism/inventory_policy_prototype.py --build --set defaults.seed=42 --label full_catalog --out-dir docs/realism/results
    python scripts/realism/inventory_policy_prototype.py --run-dir <isolated run> --label <label> --out-dir <dir>
    python scripts/realism/inventory_policy_prototype.py ... --only M1 M2

Evidence for the inventory design document, not generator code. The run's
published InventorySnapshot is turned back into (product, warehouse, month)
demand, exactly as in ``inventory_ablation.py``. ``L0`` replays it through the
unmodified legacy engine; every ``M*`` variant simulates a candidate
demand-driven policy over the same pairs and months:

* causal forecast: only demand up to month t informs the order placed at the
  end of month t. Smooth pairs use simple exponential smoothing; intermittent
  and lumpy pairs (Syntetos-Boylan classes from the history so far) use
  Croston-SBA or TSB. A popularity prior is blended in with credibility
  n / (n + k) while history is short.
* safety stock: negative-binomial quantile of protection-interval demand for
  slow pairs (mean <= 30 units over the interval), normal approximation
  otherwise; the variance-to-mean ratio is learned per pair from its history
  and shrunk toward the pooled ratio; cycle service level by ABC class.
* reorder point = protection-interval demand at the service level minus one
  review period of expected demand; order-up-to = the service-level quantile.
* case packs: always round up (legacy rule), only when a case is at most k
  weeks of forecast demand, a minimum order of min(case, k weeks), or never.
* lead time: LeadTimeDays / 30.44 months, arriving one month later with
  probability equal to the fractional part (legacy rounds to whole months).
* order outcomes: on time, one period late or missed, from counter-based
  draws keyed on (pair, month), so results do not depend on partitioning.

Simplifications: no shrinkage; the pair set, activation month and ABC classes
are the legacy ones (themselves chosen with full-horizon demand); the prior's
chain volume and warehouse shares use realized totals as a stand-in for the
configuration-derived expectation. Writes
<out-dir>/inventory_policy_prototype_<label>.csv (one row per variant) and
<out-dir>/inventory_policy_prototype_<label>_years.csv.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    check_work_dir, default_work_root, packaged_run, parse_sets, remove_run_dir, run_isolated,
)
from scripts.realism.inventory_ablation import (  # noqa: E402
    DAYS_PER_MONTH, demand_from_snapshot, replay_config,
)
from src.facts.inventory.engine import _load_product_attrs, compute_inventory_snapshots  # noqa: E402
from src.utils.hashing import hash_u01  # noqa: E402

WEEKS_PER_MONTH = 52.1775 / 12
POISSON_MAX_MEAN = 30.0
# Syntetos-Boylan cut-offs: average demand interval and squared CV of sizes.
ADI_CUT, CV2_CUT = 1.32, 0.49
# Sales-side seasonality boosts (src/facts/sales/sales_logic/chunk_builder.py).
SALES_SEASON_BOOST = {
    "Holiday": {11: 0.8, 12: 1.0, 1: 0.3, 10: 0.4},
    "Winter": {11: 0.5, 12: 0.5, 1: 0.5, 2: 0.4},
    "Summer": {6: 0.5, 7: 0.5, 8: 0.4, 5: 0.3},
    "BackToSchool": {7: 0.4, 8: 0.7, 9: 0.4},
    "Spring": {3: 0.4, 4: 0.5, 5: 0.4},
}
SALT_OUTCOME, SALT_ARRIVAL = 0x1A7E, 0x2B8F
# Continent of each warehouse country in the checked-in configuration (pool_by=product_continent).
CONTINENT = {
    "Australia": "Oceania", "China": "Asia", "India": "Asia", "Japan": "Asia",
    "United States": "North America", "Canada": "North America",
    "France": "Europe", "Ireland": "Europe", "United Kingdom": "Europe", "Austria": "Europe",
    "Italy": "Europe", "Netherlands": "Europe", "Germany": "Europe", "Spain": "Europe", "Global": "Global",
}


@dataclass(frozen=True)
class Policy:
    name: str
    forecast: str = "auto"          # auto (SES smooth / SBA intermittent) | ses | tsb_auto
    alpha: float = 0.2
    prior_k: float = 3.0            # credibility weight n / (n + k)
    service: tuple = (("A", 0.97), ("B", 0.95), ("C", 0.90))
    safety_stock: bool = True
    case_rule: str = "weeks:8"      # always | never | weeks:<k> | moq:<k>
    lead_time: str = "fractional"   # fractional | legacy
    outcomes: tuple = (0.90, 0.08)  # (on time, one period late); rest missed
    seasonality: bool = True
    demand_dist: str = "nb"         # nb (dispersion learned per pair) | poisson
    consolidate: float = 0.0        # > 0: pool pairs selling under this many units a month at one hub
    pool_by: str = "product"        # product (one hub per product) | product_country | product_continent


def nb_ppf(p: np.ndarray, mean: np.ndarray, disp: np.ndarray, kmax: int = 600) -> np.ndarray:
    """Smallest k with P(X <= k) >= p for a negative binomial with the given mean
    and variance-to-mean ratio ``disp`` (> 1); Poisson where disp <= 1."""
    mean = np.asarray(mean, dtype=np.float64)
    p = np.broadcast_to(np.asarray(p, dtype=np.float64), mean.shape)
    disp = np.maximum(np.asarray(disp, dtype=np.float64), 1.0 + 1e-6)
    r = mean / (disp - 1.0)
    q = 1.0 - 1.0 / disp                       # failure probability per trial
    pmf = np.exp(r * np.log(1.0 / disp))
    cdf = pmf.copy()
    out = np.where(cdf >= p, 0, -1)
    for k in range(1, kmax + 1):
        pmf = pmf * (k - 1 + r) / k * q
        cdf = cdf + pmf
        out = np.where((out < 0) & (cdf >= p), k, out)
        if (out >= 0).all():
            break
    return np.where(out < 0, kmax, out)


def poisson_ppf(p: np.ndarray, lam: np.ndarray, kmax: int = 120) -> np.ndarray:
    """Smallest k with P(X <= k) >= p for X ~ Poisson(lam), vectorized (lam <= ~60)."""
    p = np.broadcast_to(np.asarray(p, dtype=np.float64), lam.shape)
    pmf = np.exp(-lam)
    cdf = pmf.copy()
    out = np.where(cdf >= p, 0, -1)
    for k in range(1, kmax + 1):
        pmf = pmf * lam / k
        cdf = cdf + pmf
        out = np.where((out < 0) & (cdf >= p), k, out)
        if (out >= 0).all():
            break
    return np.where(out < 0, kmax, out)


def round_order(qty: np.ndarray, case: np.ndarray, mu: np.ndarray, rule: str) -> np.ndarray:
    """Apply a case-pack rule to non-negative order quantities (eaches)."""
    qty = np.maximum(qty, 0).astype(np.int64)
    cases = (np.ceil(qty / case) * case).astype(np.int64)
    if rule == "always":
        out = cases
    elif rule == "never":
        out = qty
    else:
        kind, k = rule.split(":")
        k_weeks = mu * float(k) / WEEKS_PER_MONTH
        if kind == "weeks":
            out = np.where(case <= k_weeks, cases, qty)
        elif kind == "moq":
            out = np.maximum(qty, np.minimum(case, np.ceil(k_weeks))).astype(np.int64)
        else:
            raise ValueError(rule)
    return np.where(qty > 0, out, 0)


def seasonal_index(profiles: np.ndarray) -> np.ndarray:
    """(13, n_pairs) multiplicative index by calendar month, mean 1 over the year."""
    table = np.ones((13, len(profiles)))
    for name, boosts in SALES_SEASON_BOOST.items():
        mask = profiles == name
        if not mask.any():
            continue
        raw = np.array([1.0 + boosts.get(m, 0.0) for m in range(1, 13)])
        table[1:, mask] = (raw / raw.mean())[:, None]
    return table


def simulate(policy: Policy, D: np.ndarray, first: np.ndarray, months: np.ndarray, attrs: dict) -> dict:
    """Run one policy; returns per-cell output matrices (pairs x months)."""
    n, T = D.shape
    lead_days = attrs["lead_days"].astype(np.float64)
    if policy.lead_time == "fractional":
        L = lead_days / DAYS_PER_MONTH
    else:
        L = np.maximum(1, np.round(lead_days / 30.0))
    R = 1.0
    P = L + R
    case = np.maximum(attrs["case"], 1).astype(np.int64)
    svc = np.full(n, 0.95)
    for cls, level in policy.service:
        svc[attrs["abc"] == cls] = level
    z = np.array([statistics.NormalDist().inv_cdf(s) for s in svc])
    season = seasonal_index(attrs["season"]) if policy.seasonality else np.ones((13, n))
    prior = attrs["prior"]
    pair_key = attrs["pair_key"]

    on_hand = np.zeros(n)
    on_order = np.zeros(n)
    arrivals = np.zeros((n, T + 4))
    level = np.zeros(n)          # SES level
    mad = np.zeros(n)            # smoothed absolute error
    cz = np.zeros(n)             # Croston size
    cp = np.ones(n)              # Croston interval
    since = np.ones(n)           # months since last demand
    tprob = np.zeros(n)          # TSB demand probability
    nobs = np.zeros(n)
    nz = np.zeros(n)
    s1 = np.zeros(n)             # sum of non-zero sizes
    s2 = np.zeros(n)             # sum of squared non-zero sizes
    sd1 = np.zeros(n)            # sum of deseasonalized monthly demand (incl. zeros)
    sd2 = np.zeros(n)            # sum of its squares
    disp = np.full(n, 3.0)       # variance-to-mean ratio of monthly demand
    DISP_K0 = 6.0                # months of pooled dispersion in the blend

    out = {k: np.zeros((n, T)) for k in ("on_hand", "on_order", "short", "flag", "ordered", "received")}

    def protection_demand(mu, t):
        """Expected demand over (t, t + P], seasonally indexed."""
        if not policy.seasonality:
            return mu * P
        m1 = (months[t] % 12) + 1
        m2 = (m1 % 12) + 1
        m3 = (m2 % 12) + 1
        return mu * (season[m1] + season[m2] * np.clip(P - 1.0, 0, 1) + season[m3] * np.clip(P - 2.0, 0, 1))

    def policy_levels(mu, t):
        lam = protection_demand(mu, t)
        if policy.demand_dist == "nb":
            sigma = np.sqrt(lam * disp)
        else:
            sigma = 1.25 * mad * np.sqrt(P)
        slow = lam <= POISSON_MAX_MEAN
        S = np.empty(n)
        if policy.safety_stock:
            if policy.demand_dist == "nb":
                S[slow] = nb_ppf(svc[slow], lam[slow], disp[slow])
            else:
                S[slow] = poisson_ppf(svc[slow], lam[slow])
            S[~slow] = np.ceil(lam[~slow] + z[~slow] * sigma[~slow])
        else:
            S = np.ceil(lam)
        rop = np.maximum(S - np.ceil(mu * R), 0)
        return S, rop

    for t in range(T):
        active = first <= t
        newly = first == t
        if newly.any():
            # Opening balance: order-up-to level from the prior alone.
            level[newly] = prior[newly]
            mad[newly] = np.sqrt(np.maximum(prior[newly], 0.25))
            cz[newly] = np.maximum(prior[newly], 1.0)
            tprob[newly] = np.minimum(prior[newly], 1.0)
            S0, _ = policy_levels(prior, t)
            on_hand[newly] = S0[newly]

        rec = arrivals[:, t] * active
        on_hand += rec
        on_order = np.maximum(on_order - rec, 0)
        d = D[:, t] * active
        short = np.maximum(d - on_hand, 0)
        on_hand = np.maximum(on_hand - d, 0)

        # Causal forecast update with this month's demand, deseasonalized so the
        # seasonal index is applied once, to the protection interval.
        a = policy.alpha
        d = d / season[months[t]]
        err = np.abs(d - np.where(nobs > 0, level, prior))
        mad = np.where(active, a * err + (1 - a) * mad, mad)
        level = np.where(active, a * d + (1 - a) * level, level)
        pos = active & (d > 0)
        cz = np.where(pos, a * d + (1 - a) * cz, cz)
        cp = np.where(pos, a * since + (1 - a) * cp, cp)
        since = np.where(pos, 1, np.where(active, since + 1, since))
        tprob = np.where(active, a * (d > 0) + (1 - a) * tprob, tprob)
        nobs += active
        nz += pos
        s1 += np.where(pos, d, 0)
        s2 += np.where(pos, d * d, 0)
        sd1 += np.where(active, d, 0)
        sd2 += np.where(active, d * d, 0)
        m_hat = sd1 / np.maximum(nobs, 1)
        v_hat = np.maximum(sd2 / np.maximum(nobs, 1) - m_hat ** 2, 0)
        ok = nobs >= 3
        pooled = float(v_hat[ok].sum() / max(m_hat[ok].sum(), 1e-9)) if ok.any() else 3.0
        d_pair = np.where(m_hat > 0, v_hat / np.maximum(m_hat, 1e-9), pooled)
        disp = np.clip((nobs * d_pair + DISP_K0 * pooled) / (nobs + DISP_K0), 1.0, 20.0)

        adi = np.where(nz > 0, nobs / np.maximum(nz, 1), np.inf)
        intermittent = adi > ADI_CUT
        sba = (1 - a / 2) * cz / np.maximum(cp, 1e-9)
        tsb = tprob * cz
        if policy.forecast == "ses":
            fc = level
        elif policy.forecast == "tsb_auto":
            fc = np.where(intermittent, tsb, level)
        else:
            fc = np.where(intermittent, sba, level)
        w = nobs / (nobs + policy.prior_k)
        mu = np.maximum(w * fc + (1 - w) * prior, 0.0)

        S, rop = policy_levels(mu, t)
        position = on_hand + on_order
        flag = active & (position <= rop)
        qty = round_order(np.where(flag, S - position, 0), case, mu, policy.case_rule)

        u = hash_u01(SALT_OUTCOME, pair_key, np.full(n, t))
        on_time, late = policy.outcomes
        missed = u >= on_time + late
        delay = np.where(u >= on_time, 1, 0)
        frac = L - np.floor(L)
        extra = (hash_u01(SALT_ARRIVAL, pair_key, np.full(n, t)) < frac).astype(int)
        offset = (np.maximum(1, np.floor(L).astype(int) + 1) if policy.lead_time == "fractional"
                  else L.astype(int)) + extra * (policy.lead_time == "fractional") + delay
        placed = np.where(missed, 0, qty)
        idx = np.flatnonzero(placed > 0)
        tgt = t + offset[idx]
        keep = tgt < arrivals.shape[1]
        np.add.at(arrivals, (idx[keep], tgt[keep]), placed[idx][keep])
        on_order += placed

        out["on_hand"][:, t] = on_hand * active
        out["on_order"][:, t] = on_order * active
        out["short"][:, t] = short
        out["flag"][:, t] = flag
        out["ordered"][:, t] = placed
        out["received"][:, t] = rec
    out["active"] = np.arange(T)[None, :] >= first[:, None]
    seen = nobs > 0
    mean_size = s1 / np.maximum(nz, 1)
    cv2 = np.where(nz > 1, (s2 / np.maximum(nz, 1) - mean_size ** 2) / np.maximum(mean_size ** 2, 1e-9), 0)
    lumpy_or_erratic = cv2 > CV2_CUT
    out["class_shares"] = {
        "smooth": float((~intermittent & ~lumpy_or_erratic)[seen].mean()),
        "erratic": float((~intermittent & lumpy_or_erratic)[seen].mean()),
        "intermittent": float((intermittent & ~lumpy_or_erratic)[seen].mean()),
        "lumpy": float((intermittent & lumpy_or_erratic)[seen].mean()),
    }
    out["pairs_below_one_case_a_year"] = float((mu * 12 < case).mean())
    return out


def metrics(out: dict, D: np.ndarray, first: np.ndarray, years: np.ndarray, attrs: dict) -> tuple[dict, pd.DataFrame]:
    act = out["active"]
    oh, sold = out["on_hand"][act], D[act]
    agg_cov = oh.sum() / (sold.sum() / DAYS_PER_MONTH)
    pair_d = np.where(act, D, 0).sum(1) / act.sum(1)
    pair_q = np.where(act, out["on_hand"], 0).sum(1) / act.sum(1)
    pair_cov = pair_q / np.maximum(pair_d / DAYS_PER_MONTH, 1e-9)
    after_first = act & (np.arange(D.shape[1])[None, :] > first[:, None])
    months_active = act.sum()
    by_year = pd.DataFrame({
        "Year": np.broadcast_to(years, D.shape)[act], "on_hand": oh, "sold": sold,
    }).groupby("Year").sum()
    by_year["cov_days"] = by_year.on_hand / (by_year.sold / DAYS_PER_MONTH)
    slow = pair_d < 1
    return {
        "rows": int(months_active),
        "agg_cov_days": float(agg_cov),
        "cov_target_ratio": float(agg_cov / attrs["target_days_ref"][0]),
        "median_pair_cov_days": float(np.median(pair_cov)),
        "median_cov_slow_pairs_days": float(np.median(pair_cov[slow])) if slow.any() else float("nan"),
        "stockout_rate": float((out["short"][act] > 0).mean()),
        "stockout_rate_after_first_month": float((out["short"][after_first] > 0).mean()),
        "unit_fill_rate": float(1 - out["short"][act].sum() / sold.sum()),
        "reorder_flag_rate": float(out["flag"][act].mean()),
        "order_rate": float((out["ordered"][act] > 0).mean()),
        "receipts_per_pair_year": float((out["received"][act] > 0).sum() / (months_active / 12)),
        "cov_year_range_days": float(by_year.cov_days.max() - by_year.cov_days.min()),
        **{f"class_{k}": v for k, v in out["class_shares"].items()},
        "pairs_below_one_case_a_year": out["pairs_below_one_case_a_year"],
    }, by_year.reset_index()[["Year", "cov_days"]]


def legacy_metrics(snap: pd.DataFrame, target_days_ref: float) -> tuple[dict, pd.DataFrame]:
    s = snap.assign(SnapshotDate=pd.to_datetime(snap.SnapshotDate))
    agg = s.QuantityOnHand.sum() / (s.QuantitySold.sum() / DAYS_PER_MONTH)
    pair = s.groupby(["ProductKey", "WarehouseKey"]).agg(q=("QuantityOnHand", "mean"), d=("QuantitySold", "mean"))
    cov = pair.q / (pair.d / DAYS_PER_MONTH)
    yr = s.assign(Year=s.SnapshotDate.dt.year).groupby("Year")[["QuantityOnHand", "QuantitySold"]].sum()
    yr["cov_days"] = yr.QuantityOnHand / (yr.QuantitySold / DAYS_PER_MONTH)
    first = s.groupby(["ProductKey", "WarehouseKey"]).SnapshotDate.transform("min")
    stock = s.StockoutFlag.astype(bool)
    return {
        "rows": int(len(s)),
        "agg_cov_days": float(agg),
        "cov_target_ratio": float(agg / target_days_ref),
        "median_pair_cov_days": float(cov.median()),
        "median_cov_slow_pairs_days": float(cov[pair.d < 1].median()),
        "stockout_rate": float(stock.mean()),
        "stockout_rate_after_first_month": float(stock[s.SnapshotDate > first].mean()),
        "unit_fill_rate": float("nan"),
        "reorder_flag_rate": float(s.ReorderFlag.astype(bool).mean()),
        "order_rate": float("nan"),
        "receipts_per_pair_year": float((s.QuantityReceived > 0).sum() / (len(s) / 12)),
        "cov_year_range_days": float(yr.cov_days.max() - yr.cov_days.min()),
    }, yr.reset_index()[["Year", "cov_days"]]


BASE = Policy("M1 base: auto forecast, NB safety stock, case <= 8 weeks, fractional lead, outcomes")
POLICIES = [
    BASE,
    dataclasses.replace(BASE, name="M2 case always (legacy rounding)", case_rule="always"),
    dataclasses.replace(BASE, name="M3 case never (eaches)", case_rule="never"),
    dataclasses.replace(BASE, name="M4 case <= 4 weeks", case_rule="weeks:4"),
    dataclasses.replace(BASE, name="M5 case <= 13 weeks", case_rule="weeks:13"),
    dataclasses.replace(BASE, name="M6 minimum order min(case, 8 weeks)", case_rule="moq:8"),
    dataclasses.replace(BASE, name="M7 SES for every pair", forecast="ses"),
    dataclasses.replace(BASE, name="M8 TSB for intermittent pairs", forecast="tsb_auto"),
    dataclasses.replace(BASE, name="M9 no safety stock", safety_stock=False),
    dataclasses.replace(BASE, name="M10 service 0.99 / 0.98 / 0.95", service=(("A", 0.99), ("B", 0.98), ("C", 0.95))),
    dataclasses.replace(BASE, name="M11 no seasonality", seasonality=False),
    dataclasses.replace(BASE, name="M12 legacy whole-month lead time", lead_time="legacy"),
    dataclasses.replace(BASE, name="M13 legacy compliance (35% missed)", outcomes=(0.65, 0.0)),
    dataclasses.replace(BASE, name="M14 every order on time", outcomes=(1.0, 0.0)),
    dataclasses.replace(BASE, name="M15 Poisson safety stock", demand_dist="poisson"),
    dataclasses.replace(BASE, name="M16 service 0.93 / 0.90 / 0.85", service=(("A", 0.93), ("B", 0.90), ("C", 0.85))),
    dataclasses.replace(BASE, name="C1 M1 + pool pairs under 1 unit/month at a hub", consolidate=1.0),
    dataclasses.replace(BASE, name="C2 M1 + pool pairs under 3 units/month at a hub", consolidate=3.0),
    dataclasses.replace(BASE, name="C3 C1 with service 0.93 / 0.90 / 0.85", consolidate=1.0,
                        service=(("A", 0.93), ("B", 0.90), ("C", 0.85))),
    dataclasses.replace(BASE, name="C4 M1 + pool pairs under 1 unit/month within each country", consolidate=1.0,
                        pool_by="product_country"),
    dataclasses.replace(BASE, name="C5 M1 + pool pairs under 1 unit/month within each continent", consolidate=1.0,
                        pool_by="product_continent"),
]


def load_run(run_dir: Path):
    import yaml

    final = packaged_run(run_dir)
    dims = run_dir / "dims"
    inv = pd.read_parquet(final / "facts" / "inventory_snapshot.parquet")
    demand = demand_from_snapshot(inv)
    run_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    return final, dims, inv, demand, run_cfg


def build_inputs(inv: pd.DataFrame, dims: Path):
    s = inv.assign(SnapshotDate=pd.to_datetime(inv.SnapshotDate))
    cal = pd.Index(sorted(s.SnapshotDate.unique()))
    pairs = s[["ProductKey", "WarehouseKey"]].drop_duplicates().sort_values(["ProductKey", "WarehouseKey"])
    pairs = pairs.reset_index(drop=True)
    pidx = pd.MultiIndex.from_frame(pairs)
    r = pidx.get_indexer(pd.MultiIndex.from_frame(s[["ProductKey", "WarehouseKey"]]))
    c = cal.get_indexer(s.SnapshotDate)
    D = np.zeros((len(pairs), len(cal)))
    D[r, c] = s.QuantitySold.to_numpy()
    first = np.full(len(pairs), len(cal))
    np.minimum.at(first, r, c)

    prof = pd.read_parquet(dims / "product_profile.parquet",
                           columns=["ProductKey", "LeadTimeDays", "CasePackQty", "ABCClassification",
                                    "SeasonalityProfile", "PopularityScore"]).set_index("ProductKey")
    wh = pd.read_parquet(dims / "warehouses.parquet", columns=["WarehouseKey", "TargetInventoryTurnover", "Country"])
    p = prof.reindex(pairs.ProductKey)
    # Prior: chain monthly units x product popularity share x warehouse share.
    chain_units = s.QuantitySold.sum() / len(cal)
    pop_share = (prof.PopularityScore / prof.PopularityScore.sum()).reindex(pairs.ProductKey).to_numpy()
    wh_units = s.groupby("WarehouseKey").QuantitySold.sum()
    wh_share = (wh_units / wh_units.sum()).reindex(pairs.WarehouseKey).to_numpy()
    attrs = {
        "lead_days": p.LeadTimeDays.fillna(14).to_numpy(),
        "case": p.CasePackQty.fillna(1).to_numpy(),
        "abc": p.ABCClassification.fillna("B").astype(str).to_numpy(),
        "season": p.SeasonalityProfile.fillna("None").astype(str).to_numpy(),
        "prior": chain_units * pop_share * wh_share,
        "pair_key": (pairs.ProductKey.to_numpy(np.int64) * 100_000 + pairs.WarehouseKey.to_numpy(np.int64)),
        "turnover": wh.set_index("WarehouseKey").TargetInventoryTurnover.reindex(pairs.WarehouseKey).to_numpy(),
        "country": wh.set_index("WarehouseKey").Country.reindex(pairs.WarehouseKey).fillna("?").astype(str).to_numpy(),
        # Median warehouse unit target in days, as in docs/realism/bands_provisional.yaml.
        "target_days_ref": np.full(len(pairs), 365.25 / wh.TargetInventoryTurnover.median()),
    }
    return D, first, cal.month.to_numpy(), cal.year.to_numpy(), attrs


def consolidate_slow_pairs(D: np.ndarray, first: np.ndarray, attrs: dict, threshold: float,
                           pool_by: str = "product"):
    """Pool each product's pairs selling under *threshold* units a month into one
    hub row (its highest-demand slow pair); faster pairs are unchanged.

    The slow/fast split and the hub use full-horizon demand: an approximation of
    a stocking rule that the model would apply causally.
    """
    T = D.shape[1]
    act = np.arange(T)[None, :] >= first[:, None]
    mean = np.where(act, D, 0).sum(1) / np.maximum(act.sum(1), 1)
    pk = attrs["pair_key"] // 100_000
    slow = mean < threshold
    fast_idx = np.flatnonzero(~slow)
    if pool_by == "product":
        group_key = pk.astype(str)
    elif pool_by == "product_country":
        group_key = pk.astype(str) + "|" + attrs["country"]
    else:
        continent = np.array([CONTINENT.get(c, c) for c in attrs["country"]])
        group_key = pk.astype(str) + "|" + continent
    s = pd.DataFrame({"row": np.flatnonzero(slow), "pk": group_key[slow], "total": D[slow].sum(1)})
    hub_rows = s.loc[s.groupby("pk").total.idxmax(), ["pk", "row"]].set_index("pk").row
    group = s.pk.map({k: i for i, k in enumerate(hub_rows.index)}).to_numpy()
    n_hub = len(hub_rows)
    D_hub = np.zeros((n_hub, T))
    np.add.at(D_hub, group, D[s.row.to_numpy()])
    first_hub = np.full(n_hub, T)
    np.minimum.at(first_hub, group, first[s.row.to_numpy()])
    prior_hub = np.zeros(n_hub)
    np.add.at(prior_hub, group, attrs["prior"][s.row.to_numpy()])
    hub = hub_rows.to_numpy()
    rows = np.concatenate([fast_idx, hub])
    new_attrs = {k: v[rows].copy() for k, v in attrs.items()}
    new_attrs["prior"][len(fast_idx):] = prior_hub
    return (np.vstack([D[fast_idx], D_hub]), np.concatenate([first[fast_idx], first_hub]), new_attrs,
            {"pairs": int(len(rows)), "pooled_pairs": int(slow.sum())})


def run_prototype(run_dir: Path, label: str, out_dir: Path, only: list[str] | None) -> pd.DataFrame:
    final, dims, inv, demand, run_cfg = load_run(run_dir)
    D, first, months, years, attrs = build_inputs(inv, dims)
    rows, year_frames = [], []
    if not only or "L0" in only:
        t0 = time.time()
        icfg = replay_config(run_cfg)
        prof = _load_product_attrs(dims)
        snap = compute_inventory_snapshots(demand, dims, icfg,
                                           product_attrs_arrays={c: prof[c].to_numpy(copy=True) for c in prof.columns})
        m, yr = legacy_metrics(snap, float(attrs["target_days_ref"][0]))
        rows.append({"label": label, "variant": "L0 legacy engine replay", "pairs": int(len(D)), "pooled_pairs": 0,
                     **m, "secs": round(time.time() - t0, 1)})
        year_frames.append(yr.assign(label=label, variant="L0"))
    pooled_inputs: dict = {}
    for pol in POLICIES:
        code = pol.name.split()[0]
        if only and code not in only:
            continue
        t0 = time.time()
        if pol.consolidate > 0:
            key = (pol.consolidate, pol.pool_by)
            if key not in pooled_inputs:
                pooled_inputs[key] = consolidate_slow_pairs(D, first, attrs, pol.consolidate, pol.pool_by)
            Dv, fv, av, extra = pooled_inputs[key]
        else:
            Dv, fv, av, extra = D, first, attrs, {"pairs": int(len(D)), "pooled_pairs": 0}
        out = simulate(pol, Dv, fv, months, av)
        m, yr = metrics(out, Dv, fv, years, av)
        rows.append({"label": label, "variant": pol.name, **extra, **m, "secs": round(time.time() - t0, 1)})
        year_frames.append(yr.assign(label=label, variant=code))
        print(f"{label}: {pol.name}: coverage {m['agg_cov_days']:.0f} d, stockouts {m['stockout_rate']:.3f}", flush=True)
    result = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / f"inventory_policy_prototype_{label}.csv", index=False, lineterminator="\n")
    pd.concat(year_frames).to_csv(out_dir / f"inventory_policy_prototype_{label}_years.csv", index=False,
                                  lineterminator="\n")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path)
    src.add_argument("--build", action="store_true", help="build an isolated run first")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="variant codes, e.g. L0 M1 M2")
    ap.add_argument("--keep-run", action="store_true")
    ap.add_argument("--work-root", type=Path, default=default_work_root())
    args = ap.parse_args(argv)
    if args.build:
        run_dir = check_work_dir(args.work_root) / f"inventory_policy_{args.label}"
        if run_isolated(run_dir, parse_sets(args.set) or {"defaults.seed": 42}) != 0:
            raise SystemExit("isolated run failed")
    else:
        run_dir = check_work_dir(args.run_dir)
    result = run_prototype(run_dir, args.label, args.out_dir, args.only)
    cols = ["variant", "agg_cov_days", "cov_target_ratio", "stockout_rate", "reorder_flag_rate", "order_rate"]
    print(result[cols].round(3).to_string(index=False))
    if args.build and not args.keep_run:
        remove_run_dir(run_dir)
    print(json.dumps({"run_dir": str(run_dir), "kept": bool(args.keep_run or not args.build)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
