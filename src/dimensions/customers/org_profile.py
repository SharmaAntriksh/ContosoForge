"""OrganizationProfile dimension generation for org-type customers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.exceptions import ValidationError
from src.utils.name_pools import PeopleNamePools, assign_person_names, org_domain_label
from src.defaults import (
    CUSTOMER_INCOME_REGION_MULT as _REGION_MULT,
    CUSTOMER_INCOME_REGION_MULT_DEFAULT as _REGION_MULT_DEFAULT,
    CUSTOMER_ORG_CREDIT_CUTS as _ORG_CREDIT_CUTS,
    CUSTOMER_ORG_FOREIGN_HQ_COUNTRIES as _ORG_FOREIGN_HQ_COUNTRIES,
    CUSTOMER_ORG_FOREIGN_HQ_RATE as _ORG_FOREIGN_HQ_RATE,
    CUSTOMER_ORG_REVENUE_PER_EMPLOYEE as _ORG_REVENUE_PER_EMPLOYEE,
)
from src.dimensions.customers.helpers import generate_street_lines

# ---------------------------------------------------------
# OrganizationProfile constants
# ---------------------------------------------------------
_ORG_INDUSTRY_LABELS = np.array([
    "Technology", "Healthcare", "Manufacturing", "Retail", "Finance",
    "Education", "Logistics", "Construction", "Energy", "Media",
])
_ORG_INDUSTRY_PROBS = np.array([
    0.18, 0.14, 0.13, 0.12, 0.11, 0.09, 0.08, 0.06, 0.05, 0.04,
])

_ORG_SIZE_LABELS = np.array(["Startup", "Small", "Medium", "Large", "Enterprise"])
_ORG_SIZE_EMPLOYEE_RANGES = {
    "Startup":    (5, 50),
    "Small":      (50, 250),
    "Medium":     (250, 1000),
    "Large":      (1000, 10000),
    "Enterprise": (10000, 50000),
}

_ORG_SIZE_PROBS = np.array([0.20, 0.30, 0.25, 0.15, 0.10])

# Import-time validation for local probability arrays
for _pname, _parr in [
    ("_ORG_INDUSTRY_PROBS", _ORG_INDUSTRY_PROBS),
    ("_ORG_SIZE_PROBS", _ORG_SIZE_PROBS),
]:
    if abs(float(_parr.sum()) - 1.0) > 1e-6:
        raise ValidationError(f"org_profile.{_pname} sums to {float(_parr.sum())}, expected 1.0")
del _pname, _parr

_ORG_CONTACT_ROLES = np.array([
    "Procurement Manager", "CFO", "Operations Director", "Owner",
    "VP of Purchasing", "Supply Chain Manager", "General Manager",
])

_ORG_PROCUREMENT_CYCLE = np.array(["Monthly", "Quarterly", "Annual"])
_ORG_CONTRACT_TYPE = np.array(["Spot", "Annual", "Multi-Year"])
# Best first; a high credit score earns the first rating.
_ORG_CREDIT_RATINGS = np.array(["AAA", "AA", "A", "BBB", "BB", "B"])
_ORG_PAYMENT_TERMS = np.array(["Net30", "Net60", "Net90", "Prepaid"])
_ORG_SHIPPING_METHODS = np.array(["Standard", "Express", "Freight", "White Glove"])
_ORG_ESG_RATINGS = np.array(["A", "B", "C", "D", "Unrated"])
_ORG_SATISFACTION_TIERS = np.array(["Bronze", "Silver", "Gold", "Platinum"])  # worst first


def generate_org_profile(
    rng: np.random.Generator,
    customer_key: np.ndarray,
    is_org: np.ndarray,
    org_name: np.ndarray,
    region: np.ndarray,
    customer_start_date: np.ndarray,
    churn_bias: np.ndarray,
    people_pools: PeopleNamePools,
    end_date: pd.Timestamp,
    country: np.ndarray,
    churn_ref: float,
    seed: int,
) -> pd.DataFrame:
    """Generate OrganizationProfile for org-type customers only.

    ``country`` is each customer's country. ``churn_ref`` is the churn bias that
    counts as fully at risk; it is fixed, so one extreme company does not move
    the satisfaction of all others.
    """
    org_idx = np.where(is_org)[0]
    M = len(org_idx)
    if M == 0:
        return pd.DataFrame()

    org_keys = customer_key[org_idx]
    org_region = region[org_idx]
    org_names = org_name[org_idx]
    org_start = customer_start_date[org_idx]
    org_churn = churn_bias[org_idx]
    org_country = np.asarray(country, dtype=object)[org_idx]

    Industry = rng.choice(_ORG_INDUSTRY_LABELS, size=M, p=_ORG_INDUSTRY_PROBS)
    CompanySize = rng.choice(_ORG_SIZE_LABELS, size=M, p=_ORG_SIZE_PROBS)

    NumberOfEmployees = np.zeros(M, dtype="int64")
    for label, (lo, hi) in _ORG_SIZE_EMPLOYEE_RANGES.items():
        mask = CompanySize == label
        n = int(mask.sum())
        if n:
            NumberOfEmployees[mask] = rng.integers(lo, hi, size=n)

    median, sigma = _ORG_REVENUE_PER_EMPLOYEE
    region_mult = np.array([_REGION_MULT.get(r, _REGION_MULT_DEFAULT) for r in org_region])
    AnnualRevenue = NumberOfEmployees * median * region_mult * rng.lognormal(0.0, sigma, size=M)
    AnnualRevenue = np.round(AnnualRevenue / 10_000) * 10_000

    size_order = {"Startup": 0, "Small": 1, "Medium": 2, "Large": 3, "Enterprise": 4}
    size_num = np.array([size_order.get(s, 1) for s in CompanySize], dtype="float64")

    current_year = end_date.year
    founded_base = current_year - (size_num * 8 + rng.integers(1, 15, size=M)).astype(int)
    # A company exists for at least a year before it becomes a customer.
    start_year = pd.DatetimeIndex(org_start).year.to_numpy()
    FoundedYear = np.minimum(np.clip(founded_base, 1960, current_year - 1), start_year - 1)

    is_large = (CompanySize == "Large") | (CompanySize == "Enterprise")
    IsPubliclyTraded = is_large & (rng.random(M) < 0.25)

    # Two different candidates, so that a company never draws its own country.
    n_hq = len(_ORG_FOREIGN_HQ_COUNTRIES)
    pick = rng.integers(0, n_hq, size=M)
    abroad = _ORG_FOREIGN_HQ_COUNTRIES[pick]
    abroad = np.where(abroad == org_country,
                      _ORG_FOREIGN_HQ_COUNTRIES[(pick + rng.integers(1, n_hq, size=M)) % n_hq], abroad)
    HeadquarterCountry = np.where(
        is_large & (rng.random(M) < _ORG_FOREIGN_HQ_RATE), abroad, org_country)

    # Short, brand-like domain (first word of the org name + the org's key for
    # uniqueness), shared by the website and domain so they match the org's email
    # address (built the same way in build_email_addresses).
    org_domains = np.array(
        [org_domain_label(str(n)) + str(int(k)) + ".com"
         for n, k in zip(org_names, org_keys)],
        dtype=object,
    )
    Website = np.array(["www." + d for d in org_domains], dtype=object)
    OrgDomain = org_domains

    # Street line only — the HQ city/state are no longer embedded in the address
    # string (HeadquarterCountry carries the location; consistent with the
    # street-only person addresses).
    OrgAddress = generate_street_lines(rng, M, "company")

    contact_first, contact_last, _ = assign_person_names(
        keys=org_keys, region=org_region, gender=rng.choice(np.array(["Male", "Female"], dtype=object), size=M),
        is_org=None, pools=people_pools, seed=seed, country=org_country,
    )
    PrimaryContactName = contact_first + " " + contact_last
    PrimaryContactRole = rng.choice(_ORG_CONTACT_ROLES, size=M)

    NumberOfLocations = np.ones(M, dtype="int64")
    for label, mult in [("Small", 2), ("Medium", 5), ("Large", 20), ("Enterprise", 100)]:
        mask = CompanySize == label
        n = int(mask.sum())
        if n:
            NumberOfLocations[mask] = np.clip(rng.integers(1, mult + 1, size=n), 1, 500)

    proc_probs_by_size = {
        "Startup":    np.array([0.50, 0.35, 0.15]),
        "Small":      np.array([0.40, 0.40, 0.20]),
        "Medium":     np.array([0.25, 0.45, 0.30]),
        "Large":      np.array([0.15, 0.40, 0.45]),
        "Enterprise": np.array([0.10, 0.35, 0.55]),
    }
    ProcurementCycle = np.empty(M, dtype=object)
    for label, probs in proc_probs_by_size.items():
        mask = CompanySize == label
        n = int(mask.sum())
        if n:
            ProcurementCycle[mask] = rng.choice(_ORG_PROCUREMENT_CYCLE, size=n, p=probs)

    contract_probs_by_size = {
        "Startup":    np.array([0.60, 0.30, 0.10]),
        "Small":      np.array([0.40, 0.40, 0.20]),
        "Medium":     np.array([0.25, 0.40, 0.35]),
        "Large":      np.array([0.15, 0.35, 0.50]),
        "Enterprise": np.array([0.10, 0.25, 0.65]),
    }
    ContractType = np.empty(M, dtype=object)
    for label, probs in contract_probs_by_size.items():
        mask = CompanySize == label
        n = int(mask.sum())
        if n:
            ContractType[mask] = rng.choice(_ORG_CONTRACT_TYPE, size=n, p=probs)

    # Larger and older companies are the safer ones, with a personal part.
    credit_score = (
        0.25 * (np.log(AnnualRevenue) - 17.5)
        + 0.03 * (current_year - FoundedYear - 22)
        + rng.normal(0, 0.6, size=M)
    )
    CreditRating = _ORG_CREDIT_RATINGS[np.searchsorted(-_ORG_CREDIT_CUTS, -credit_score)]

    pay_probs_by_size = {
        "Startup":    np.array([0.50, 0.20, 0.05, 0.25]),
        "Small":      np.array([0.40, 0.30, 0.15, 0.15]),
        "Medium":     np.array([0.30, 0.35, 0.25, 0.10]),
        "Large":      np.array([0.20, 0.30, 0.40, 0.10]),
        "Enterprise": np.array([0.15, 0.25, 0.50, 0.10]),
    }
    PaymentTerms = np.empty(M, dtype=object)
    for label, probs in pay_probs_by_size.items():
        mask = CompanySize == label
        n = int(mask.sum())
        if n:
            PaymentTerms[mask] = rng.choice(_ORG_PAYMENT_TERMS, size=n, p=probs)

    ship_probs_by_size = {
        "Startup":    np.array([0.50, 0.30, 0.15, 0.05]),
        "Small":      np.array([0.35, 0.30, 0.25, 0.10]),
        "Medium":     np.array([0.20, 0.25, 0.35, 0.20]),
        "Large":      np.array([0.15, 0.20, 0.40, 0.25]),
        "Enterprise": np.array([0.10, 0.15, 0.40, 0.35]),
    }
    PreferredShippingMethod = np.empty(M, dtype=object)
    for label, probs in ship_probs_by_size.items():
        mask = CompanySize == label
        n = int(mask.sum())
        if n:
            PreferredShippingMethod[mask] = rng.choice(_ORG_SHIPPING_METHODS, size=n, p=probs)

    HasDedicatedAccountTeam = (is_large & (rng.random(M) < 0.45)) | (~is_large & (rng.random(M) < 0.08))

    EstimatedAvgOrderValueUSD = np.round(
        np.sqrt(AnnualRevenue) * rng.uniform(0.5, 2.0, size=M)
        + rng.exponential(500, size=M),
        2,
    )
    EstimatedAvgOrderValueUSD = np.clip(EstimatedAvgOrderValueUSD, 100, 500_000)

    revenue_rank = np.argsort(np.argsort(-AnnualRevenue, kind="stable"), kind="stable")
    top_10_pct = int(max(M * 0.10, 1))
    IsStrategicAccount = revenue_rank < top_10_pct

    start_ts = pd.to_datetime(org_start)
    delta = end_date - start_ts
    YearsAsCustomer = np.clip(
        (delta.days / 365.25).astype("float64"),
        0, 100,
    ).round(1)

    churn_norm_org = np.clip(org_churn / churn_ref, 0, 1)
    sat_score = 1.0 - churn_norm_org + rng.normal(0, 0.15, size=M)
    sat_idx = np.clip(
        (np.clip(sat_score, 0, 1) * len(_ORG_SATISFACTION_TIERS)).astype(int),
        0, len(_ORG_SATISFACTION_TIERS) - 1,
    )
    SatisfactionTier = _ORG_SATISFACTION_TIERS[sat_idx]

    HasExclusiveDeal = (IsStrategicAccount & (rng.random(M) < 0.35)) | (rng.random(M) < 0.03)

    esg_probs_by_size = {
        "Startup":    np.array([0.05, 0.10, 0.15, 0.10, 0.60]),
        "Small":      np.array([0.05, 0.15, 0.20, 0.15, 0.45]),
        "Medium":     np.array([0.10, 0.20, 0.25, 0.15, 0.30]),
        "Large":      np.array([0.15, 0.25, 0.25, 0.15, 0.20]),
        "Enterprise": np.array([0.20, 0.30, 0.20, 0.15, 0.15]),
    }
    ESGRating = np.empty(M, dtype=object)
    for label, probs in esg_probs_by_size.items():
        mask = CompanySize == label
        n = int(mask.sum())
        if n:
            ESGRating[mask] = rng.choice(_ORG_ESG_RATINGS, size=n, p=probs)

    return pd.DataFrame({
        "CustomerKey": org_keys,
        "Industry": Industry,
        "CompanySize": CompanySize,
        "AnnualRevenue": AnnualRevenue,
        "FoundedYear": pd.array(FoundedYear, dtype="Int32"),
        "IsPubliclyTraded": IsPubliclyTraded,
        "HeadquarterCountry": HeadquarterCountry,
        "Website": Website,
        "OrgDomain": OrgDomain,
        "OrgAddress": OrgAddress,
        "PrimaryContactName": PrimaryContactName,
        "PrimaryContactRole": PrimaryContactRole,
        "NumberOfEmployees": pd.array(NumberOfEmployees, dtype="Int32"),
        "NumberOfLocations": pd.array(NumberOfLocations, dtype="Int32"),
        "ProcurementCycle": ProcurementCycle,
        "ContractType": ContractType,
        "CreditRating": CreditRating,
        "PaymentTerms": PaymentTerms,
        "PreferredShippingMethod": PreferredShippingMethod,
        "HasDedicatedAccountTeam": HasDedicatedAccountTeam,
        "EstimatedAvgOrderValueUSD": EstimatedAvgOrderValueUSD,
        "IsStrategicAccount": IsStrategicAccount,
        "YearsAsCustomer": YearsAsCustomer,
        "SatisfactionTier": SatisfactionTier,
        "HasExclusiveDeal": HasExclusiveDeal,
        "ESGRating": ESGRating,
    })
