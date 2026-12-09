"""Centralized hardcoded constants for dimension and fact generators.

All domain constants that were previously scattered across individual
generator modules are collected here.  Grouped by domain so that
each generator can import only what it needs.

IMPORTANT: values must stay exactly in sync with what was previously
inline — changing a value here changes generation output.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, NamedTuple, Tuple

import numpy as np
import pandas as pd

from src.exceptions import ValidationError

# ---------------------------------------------------------------------------
# SCD2 sentinel date for IsCurrent=1 rows.
# NOTE: datetime64[ns] overflows at ~2262, so 9999-12-31 silently wraps to
# 1816-03-29.  Use 2099-12-31 as a safe far-future sentinel.
# ---------------------------------------------------------------------------
SCD2_END_OF_TIME = pd.Timestamp("2099-12-31")


# =================================================================
#  STORE_DEFAULTS
# =================================================================

STORE_TYPES = np.array(
    ["Supermarket", "Convenience", "Online", "Hypermarket"], dtype=object
)
STORE_STATUS = np.array(["Open", "Closed", "Renovating"], dtype=object)
# How much more likely a store is to close, by what could make it close. The
# same facts decide its CloseReason (stores/lifecycle.py).
STORE_CLOSE_WEIGHT_REVENUE_CLASS: dict[str, float] = {"A": 0.3, "B": 1.0, "C": 5.0}
STORE_CLOSE_WEIGHT_OWNERSHIP: dict[str, float] = {
    "Corporate": 0.5, "Franchise": 1.0, "Licensed": 1.0, "Leased": 3.0,
}
# Relative chance of each reason among the ones that fit the store.
# "Restructuring" is used only when no other reason fits.
STORE_CLOSE_REASON_WEIGHTS: dict[str, float] = {
    "Moved Location": 4.0, "Low Sales": 3.0, "Lease Ended": 3.0,
    "Franchise Ended": 1.0, "Restructuring": 1.0,
}
# A closed store can have moved to one that opened this many days before or
# after it closed.
STORE_MOVE_WINDOW_DAYS = 180

STORE_TYPES_P = np.array([0.50, 0.30, 0.10, 0.10], dtype=float)
STORE_STATUS_P = np.array([0.85, 0.10, 0.05], dtype=float)

# Minimum days a store must be *visibly* operating inside the data window
# (between max(OpeningDate, dataset_start) and min(ClosingDate, dataset_end)).
# A store with a shorter footprint is not worth capturing: with mid-window
# openings on, the opening window is capped so no store opens within this of the
# dataset end, and closing stores must run at least this long before closing
# (else they stay open). One year.
STORE_MIN_OPERATING_DAYS = 365

STORE_BRANDS = np.array(
    [
        "Northwind Market", "Contoso Mart", "Fabrikam Foods", "Woodgrove Grocers",
        "Adventure Works Retail", "Tailspin Superstores", "Wingtip Fresh", "Proseware Market",
        "CitySquare Grocers", "Harborview Market", "Summit Retail", "BlueSky Foods",
    ],
    dtype=object,
)

STORE_AREAS = np.array(
    [
        "Downtown", "Uptown", "Midtown", "Riverside", "Lakeside", "Hillcrest",
        "Old Town", "West End", "Eastside", "Northgate", "Southpark", "Harbor",
        "Airport", "Market District", "Central", "University",
    ],
    dtype=object,
)

STORE_MANAGER_FIRST = np.array(
    [
        "James","John","Robert","Michael","William","David","Richard","Joseph","Thomas","Charles",
        "Christopher","Daniel","Matthew","Anthony","Mark","Steven","Paul","Andrew","Joshua","Ryan",
        "Mary","Patricia","Jennifer","Linda","Elizabeth","Barbara","Susan","Jessica","Sarah","Karen",
        "Nancy","Lisa","Margaret","Sandra","Ashley","Kimberly","Emily","Donna","Michelle","Laura",
        "Alex","Jordan","Taylor","Casey","Morgan","Riley","Jamie","Avery","Cameron","Quinn",
    ],
    dtype=object,
)

STORE_MANAGER_LAST = np.array(
    [
        "Smith","Johnson","Williams","Brown","Jones","Miller","Davis","Wilson","Anderson","Thomas",
        "Taylor","Moore","Jackson","Martin","Lee","Perez","Thompson","White","Harris","Clark",
        "Lewis","Robinson","Walker","Young","Allen","King","Wright","Scott","Green","Baker",
        "Adams","Nelson","Hill","Campbell","Mitchell","Carter","Roberts","Turner","Phillips","Parker",
    ],
    dtype=object,
)

STORE_ONLINE_SUFFIX = np.array(
    ["Online", "Digital", "E-Commerce", "Web Store", "Direct"],
    dtype=object,
)

# StoreFormat — choices and probabilities keyed by StoreType
STORE_FORMATS: dict[str, tuple[list[str], list[float]]] = {
    "Online":      (["Digital"],                                   [1.00]),
    "Hypermarket": (["Flagship", "Standard"],                      [0.30, 0.70]),
    "Supermarket": (["Flagship", "Standard", "Express"],           [0.10, 0.60, 0.30]),
    "Convenience": (["Standard", "Express", "Drive-Thru"],         [0.10, 0.50, 0.40]),
}
STORE_DEFAULT_FORMATS: tuple[list[str], list[float]] = (["Standard", "Express"], [0.50, 0.50])

# OwnershipType — choices and probabilities keyed by StoreType
STORE_OWNERSHIP_TYPES: dict[str, tuple[list[str], list[float]]] = {
    "Online":      (["Corporate", "Licensed"],              [0.70, 0.30]),
    "Hypermarket": (["Corporate", "Franchise", "Licensed", "Leased"], [0.70, 0.15, 0.05, 0.10]),
    "Supermarket": (["Corporate", "Franchise", "Licensed", "Leased"], [0.45, 0.30, 0.10, 0.15]),
    "Convenience": (["Corporate", "Franchise", "Licensed", "Leased"], [0.25, 0.45, 0.15, 0.15]),
}
STORE_DEFAULT_OWNERSHIP: tuple[list[str], list[float]] = (
    ["Corporate", "Franchise", "Licensed", "Leased"], [0.45, 0.30, 0.10, 0.15],
)

STORE_REVENUE_CLASSES = np.array(["A", "B", "C"], dtype=object)
STORE_REVENUE_CLASSES_P = np.array([0.20, 0.60, 0.20], dtype=float)

# Physical footprint defaults by store type. Online stores are stamped to zero
# by the generator because they have no customer-facing physical location.
STORE_SQUARE_FOOTAGE_RANGES: Dict[str, Tuple[int, int]] = {
    "Convenience": (1_500, 5_000),
    "Supermarket": (15_000, 60_000),
    "Hypermarket": (80_000, 200_000),
}
STORE_SQUARE_FOOTAGE_DEFAULT: Tuple[int, int] = (5_000, 60_000)

# Store-type staffing ranges: (min_staff, max_staff) per store type.
# Used by stores.py to set EmployeeCount; employees.py reads that column directly.
STORE_STAFFING_RANGES: Dict[str, Tuple[int, int]] = {
    "Supermarket":  (8, 20),
    "Hypermarket":  (15, 40),
    "Convenience":  (2, 6),
}
# Fallback for store types not listed above
STORE_STAFFING_DEFAULT: Tuple[int, int] = (2, 6)

# Planned staffing is driven primarily by selling area, then adjusted for the
# operating model. Values are employees per 1,000 square feet and multiplicative
# policy factors; the final result is clipped to STORE_STAFFING_RANGES.
STORE_STAFFING_PER_1000_SQFT: Dict[str, float] = {
    "Convenience": 1.20,
    "Supermarket": 0.40,
    "Hypermarket": 0.20,
}
STORE_STAFFING_DENSITY_DEFAULT: float = 0.40
STORE_FORMAT_STAFFING_MULTIPLIER: Dict[str, float] = {
    "Flagship": 1.12,
    "Standard": 1.00,
    "Express": 0.85,
    "Drive-Thru": 1.05,
    "Digital": 1.00,
}
STORE_OWNERSHIP_STAFFING_MULTIPLIER: Dict[str, float] = {
    "Corporate": 1.08,
    "Franchise": 1.00,
    "Licensed": 0.92,
}

# Minimum EmployeeCount for a physical store: 1 store manager + >= 1
# salesperson. Sales emits EmployeeKey=-1 (an orphan FK that breaks the
# generated SQL FK constraints) for any (store, date) with no eligible
# salesperson, so this is a hard floor. The "+1 salesperson" pairs with the
# manager reservation (``EmployeeCount - 1`` staff) in employees/generator.py;
# if that reservation changes, update this floor in lockstep. Online stores
# are exempt (fixed at 1 — they get a dedicated online sales representative).
MIN_PHYSICAL_EMPLOYEE_COUNT: int = 2

# Online store key range — easily distinguishable from physical stores. Online
# StoreKeys are 10_001, 10_002, ...; is_online_store_key() is the predicate.
# (EmployeeKeys are now opaque surrogates — no band offsets to encode home store
# or tier; classify employees by the OrgLevel/OrgUnitType/StoreKey columns.)
ONLINE_STORE_KEY_BASE: int = 10_000
ONLINE_SALES_REP_ROLE: str = "Online Sales Representative"

def is_online_store_key(sk):
    """Online iff StoreKey > ONLINE_STORE_KEY_BASE (online keys start at BASE+1).

    Polymorphic: a scalar int yields a plain ``bool``; a pandas Series or numpy
    array yields an elementwise bool mask. Physical store keys are 1..N and
    ONLINE_STORE_KEY_BASE itself never occurs as a real StoreKey, so every
    ``<`` / ``<=`` / ``>`` / ``>=`` spelling agrees on the reachable domain.
    """
    return sk > ONLINE_STORE_KEY_BASE


def is_physical_store_key(sk):
    """Physical iff StoreKey <= ONLINE_STORE_KEY_BASE. Polymorphic (see above)."""
    return sk <= ONLINE_STORE_KEY_BASE

# Warehouse dimension
ONLINE_WAREHOUSE_KEY: int = 9_000      # Dedicated online fulfillment warehouse
WAREHOUSE_TYPES: Tuple[str, ...] = (
    "Distribution Center",
    "Regional Hub",
    "Fulfillment Center",
)
WAREHOUSE_TYPES_P: Tuple[float, ...] = (0.50, 0.30, 0.20)

# Floor space grows with the stores served; capacity (units) with floor space.
WAREHOUSE_SQFT_BASE: float = 40_000.0
WAREHOUSE_SQFT_PER_STORE: float = 6_000.0
WAREHOUSE_CAPACITY_PER_SQFT_RANGE: Tuple[float, float] = (0.90, 1.10)
WAREHOUSE_ONLINE_SQFT_RANGE: Tuple[float, float] = (200_000.0, 450_000.0)

# Warehouse operating targets live at the same grain as InventorySnapshot.
# Target turnover controls initial stock coverage in the inventory engine;
# audit score feeds the shrinkage target, which in turn drives emitted shrinkage.
# Unit turnover a general-merchandise chain reaches with a long tail of slow
# items. Within a range, warehouses that serve more stores aim higher: they
# sell more of each item.
WAREHOUSE_TURNOVER_TARGET_RANGES: Dict[str, Tuple[float, float]] = {
    "Distribution Center": (4.5, 7.5),
    "Regional Hub": (3.5, 6.0),
    "Fulfillment Center": (3.5, 6.5),
}
WAREHOUSE_TURNOVER_TARGET_DEFAULT: Tuple[float, float] = (3.5, 7.0)
WAREHOUSE_TURNOVER_SIZE_WEIGHT: float = 0.6
WAREHOUSE_SHRINKAGE_BASE_PCT: Dict[str, float] = {
    "Distribution Center": 0.70,
    "Regional Hub": 0.90,
    "Fulfillment Center": 0.45,
}
WAREHOUSE_SHRINKAGE_BASE_PCT_DEFAULT: float = 0.75
WAREHOUSE_SHRINKAGE_AUDIT_PENALTY_PCT: float = 0.035

# Sub-national region labels for warehouse naming (US states -> region name)
US_STATE_REGIONS: Dict[str, str] = {
    "California": "West", "Washington": "West", "Oregon": "West",
    "Arizona": "West", "Colorado": "West", "Nevada": "West", "Utah": "West",
    "New York": "Northeast", "Massachusetts": "Northeast",
    "Pennsylvania": "Northeast", "New Jersey": "Northeast",
    "Connecticut": "Northeast",
    "Texas": "South", "Florida": "South", "Georgia": "South",
    "Virginia": "South", "North Carolina": "South", "Tennessee": "South",
    "Illinois": "Midwest", "Ohio": "Midwest", "Michigan": "Midwest",
    "Minnesota": "Midwest", "Wisconsin": "Midwest", "Indiana": "Midwest",
}
# Each region borders the next one, so a warehouse can serve neighbours.
US_REGION_ORDER: Tuple[str, ...] = ("West", "South", "Midwest", "Northeast")

# Transfer share by CloseReason — higher for planned closures, lower for performance
STORE_CLOSE_TRANSFER_SHARE_BY_REASON: Dict[str, float] = {
    "Lease Ended": 0.80,
    "Moved Location": 0.90,
    "Restructuring": 0.60,
    "Low Sales": 0.40,
    "Franchise Ended": 0.30,
}

# StoreZone derived from ISO/currency code
STORE_ISO_TO_ZONE: dict[str, str] = {
    "USD": "Americas",    "CAD": "Americas",    "MXN": "Americas",    "BRL": "Americas",
    "ARS": "Americas",    "CLP": "Americas",    "COP": "Americas",    "PEN": "Americas",
    "GBP": "Europe",      "EUR": "Europe",      "CHF": "Europe",      "SEK": "Europe",
    "NOK": "Europe",      "DKK": "Europe",      "PLN": "Europe",      "CZK": "Europe",
    "HUF": "Europe",      "RON": "Europe",
    "INR": "South Asia",
    "AUD": "Asia Pacific", "NZD": "Asia Pacific", "CNY": "Asia Pacific", "JPY": "Asia Pacific",
    "HKD": "Asia Pacific", "SGD": "Asia Pacific", "KRW": "Asia Pacific", "TWD": "Asia Pacific",
    "THB": "Asia Pacific", "IDR": "Asia Pacific", "PHP": "Asia Pacific", "MYR": "Asia Pacific",
}

# Brand -> email domain
STORE_BRAND_DOMAINS: dict[str, str] = {
    "Northwind Market":       "northwindmarket.com",
    "Contoso Mart":           "contosomart.com",
    "Fabrikam Foods":         "fabrikamfoods.com",
    "Woodgrove Grocers":      "woodgrovegrocers.com",
    "Adventure Works Retail": "adventureworks.com",
    "Tailspin Superstores":   "tailspinstores.com",
    "Wingtip Fresh":          "wingtipfresh.com",
    "Proseware Market":       "prosewaremarket.com",
    "CitySquare Grocers":     "citysquaregrocers.com",
    "Harborview Market":      "harborviewmarket.com",
    "Summit Retail":          "summitretail.com",
    "BlueSky Foods":          "blueskyfoods.com",
}

# Store phone numbers by country: each # becomes a digit.
STORE_PHONE_FORMATS: dict[str, str] = {
    "Argentina": "+54 11 #### ####", "Australia": "+61 2 #### ####",
    "Austria": "+43 1 ### ####", "Belgium": "+32 2 ### ## ##",
    "Brazil": "+55 11 #### ####", "Canada": "+1 (555) ###-####",
    "Chile": "+56 2 #### ####", "China": "+86 10 #### ####",
    "Colombia": "+57 601 ### ####", "Denmark": "+45 3# ## ## ##",
    "Egypt": "+20 2 #### ####", "France": "+33 1 ## ## ## ##",
    "Germany": "+49 30 ### ####", "Hong Kong": "+852 2### ####",
    "India": "+91 22 #### ####", "Indonesia": "+62 21 #### ####",
    "Ireland": "+353 1 ### ####", "Italy": "+39 02 #### ####",
    "Japan": "+81 3 #### ####", "Malaysia": "+60 3 #### ####",
    "Mexico": "+52 55 #### ####", "Netherlands": "+31 20 ### ####",
    "New Zealand": "+64 9 ### ####", "Nigeria": "+234 1 ### ####",
    "Norway": "+47 2# ## ## ##", "Peru": "+51 1 ### ####",
    "Philippines": "+63 2 #### ####", "Poland": "+48 22 ### ## ##",
    "Portugal": "+351 21 ### ####", "Saudi Arabia": "+966 11 ### ####",
    "Singapore": "+65 6### ####", "South Africa": "+27 11 ### ####",
    "South Korea": "+82 2 #### ####", "Spain": "+34 91 ### ## ##",
    "Sweden": "+46 8 ### ## ##", "Switzerland": "+41 44 ### ## ##",
    "Taiwan": "+886 2 #### ####", "Thailand": "+66 2 ### ####",
    "United Arab Emirates": "+971 4 ### ####", "United Kingdom": "+44 20 #### ####",
    "United States": "+1 (555) ###-####",
}
# Used for countries without a format of their own.
STORE_PHONE_FORMAT_DEFAULT = "+1 (555) ###-####"


# =================================================================
#  EMPLOYEE_DEFAULTS
# =================================================================

# Gender distribution for employees (persons): Male / Female only.
# Threshold: u < female gives "Female", else "Male".
EMPLOYEE_GENDER_PROBS: Dict[str, float] = {
    "female": 0.5,
    "male": 0.5,
}
if abs(sum(EMPLOYEE_GENDER_PROBS.values()) - 1.0) > 1e-9:
    raise ValidationError(
        f"EMPLOYEE_GENDER_PROBS must sum to 1.0, got {sum(EMPLOYEE_GENDER_PROBS.values())}"
    )

# Part-time probability by role (Store Managers always full-time)
EMPLOYEE_PART_TIME_RATE_BY_ROLE: Dict[str, float] = {
    "Cashier": 0.45,
    "Sales Associate": 0.25,
    "Stock Associate": 0.15,
    "Customer Support": 0.10,
    "Fulfillment Associate": 0.10,
    "Store Manager": 0.0,
    "Online Sales Representative": 0.0,
}

# FTE values for part-time employees (chosen at hire)
EMPLOYEE_PART_TIME_FTE_VALUES = np.array([0.50, 0.75], dtype=np.float64)

# Mid-window opening ramp (stores.allow_mid_window_openings). When a store opens
# inside the data window, its roster ramps up around the opening date O rather
# than pre-existing: the manager arrives O - Uniform[lead_min, lead_max] days
# ahead to set the store up, the sales role is hired on opening day (so
# salesperson coverage holds from the store's first month), and the remaining
# staff trickle in over [O, O + ramp] days. Inert for the default (shifted)
# opening window, where every store opens before the data begins.
MID_WINDOW_MANAGER_LEAD_MIN_DAYS = 14
MID_WINDOW_MANAGER_LEAD_MAX_DAYS = 45
MID_WINDOW_STAFF_RAMP_DAYS = 60

# How long people had been with the company when the data begins: the mean of an
# exponential draw in years, by org level. Nobody joins a store before its opening
# team, which starts in the days before the store opens.
EMPLOYEE_TENURE_MEAN_YEARS: Dict[int, float] = {1: 10.0, 2: 10.0, 3: 8.0, 4: 8.0, 5: 6.0, 6: 3.0}
EMPLOYEE_TENURE_MAX_YEARS: float = 25.0
EMPLOYEE_OPENING_TEAM_LEAD_DAYS: Tuple[int, int] = (1, 21)
EMPLOYEE_MAX_AGE: int = 66

# A store may hold this share of staff more or fewer than planned (EmployeeCount)
# after transfers and closures, but always at least one person.
EMPLOYEE_STAFFING_SLACK: float = 0.15
# People kept from closed stores may add at most this share to the planned staff
# of a country's other stores. Less than the slack, so that others can still move.
EMPLOYEE_RETENTION_ROOM: float = 0.10

# Nobody changes store voluntarily with fewer days than this left to work. From
# 30 on, the time left includes a month end, so the monthly coverage check sees
# every move.
EMPLOYEE_MIN_DAYS_AFTER_TRANSFER: int = 30

# Base pay, in US dollars, scales with org level (executives out-earn staff).
# Salaried levels (1–5) have an annual salary; BaseRate is the hourly equivalent
# (annual / EMPLOYEE_ANNUAL_HOURS). Store staff (level 6) have an hourly BaseRate
# by role. The bands are for the United States and do not overlap between levels.
EMPLOYEE_ANNUAL_HOURS: float = 2080.0
EMPLOYEE_SALARY_BAND_BY_LEVEL: Dict[int, Tuple[float, float]] = {
    1: (460_000.0, 640_000.0),   # Chief Executive Officer
    2: (260_000.0, 340_000.0),   # VP Operations
    3: (155_000.0, 205_000.0),   # Regional Manager
    4: (112_000.0, 142_000.0),   # District Manager
    5: (70_000.0, 96_000.0),     # Store Manager
}
EMPLOYEE_ONLINE_REP_SALARY_BAND: Tuple[float, float] = (60_000.0, 72_000.0)  # level 5 too
EMPLOYEE_STAFF_HOURLY_BAND_BY_ROLE: Dict[str, Tuple[float, float]] = {
    "Cashier": (14.0, 18.5),
    "Stock Associate": (15.0, 20.0),
    "Fulfillment Associate": (16.0, 21.0),
    "Sales Associate": (16.0, 24.0),
    "Customer Support": (17.5, 25.0),
}
# Share of the position in the pay band that comes from years of service (the
# rest is personal), and the years after which it is complete.
EMPLOYEE_PAY_TENURE_SHARE: float = 0.5
EMPLOYEE_PAY_TENURE_YEARS: float = 8.0

# Pay compared with the United States. It applies in full to people in stores,
# partly to regional and district managers, and not to the head office.
EMPLOYEE_PAY_BY_COUNTRY: Dict[str, float] = {
    "United States": 1.00, "Canada": 0.82, "Mexico": 0.28,
    "Argentina": 0.25, "Brazil": 0.25, "Chile": 0.32, "Colombia": 0.22, "Peru": 0.22,
    "Switzerland": 1.20, "Norway": 1.00, "Denmark": 1.05, "Ireland": 0.85, "Sweden": 0.80,
    "Netherlands": 0.87, "Germany": 0.86, "Austria": 0.84, "Belgium": 0.84, "France": 0.80,
    "United Kingdom": 0.82, "Italy": 0.66, "Spain": 0.62, "Portugal": 0.45, "Poland": 0.44,
    "Australia": 0.95, "New Zealand": 0.78, "Japan": 0.58, "Singapore": 0.72, "Hong Kong": 0.62,
    "South Korea": 0.60, "Taiwan": 0.48, "China": 0.34, "Malaysia": 0.28, "Thailand": 0.24,
    "India": 0.18, "Indonesia": 0.18, "Philippines": 0.18, "United Arab Emirates": 0.60,
    "Saudi Arabia": 0.50, "South Africa": 0.28, "Egypt": 0.16, "Nigeria": 0.15,
}
EMPLOYEE_PAY_COUNTRY_DEFAULT: float = 0.40
EMPLOYEE_PAY_COUNTRY_EXPONENT: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.6, 4: 0.6, 5: 1.0, 6: 1.0}


def _validate_employee_comp_bands() -> None:
    """Within every country, the lowest pay of a level must exceed the highest
    pay of the level below it."""
    bands = {
        lvl: (lo / EMPLOYEE_ANNUAL_HOURS, hi / EMPLOYEE_ANNUAL_HOURS)
        for lvl, (lo, hi) in EMPLOYEE_SALARY_BAND_BY_LEVEL.items()
    }
    bands[5] = (EMPLOYEE_ONLINE_REP_SALARY_BAND[0] / EMPLOYEE_ANNUAL_HOURS, bands[5][1])
    staff = EMPLOYEE_STAFF_HOURLY_BAND_BY_ROLE.values()
    bands[6] = (min(lo for lo, _ in staff), max(hi for _, hi in staff))
    for country, factor in EMPLOYEE_PAY_BY_COUNTRY.items():
        for lvl in range(1, 6):
            low = bands[lvl][0] * factor ** EMPLOYEE_PAY_COUNTRY_EXPONENT[lvl]
            below = bands[lvl + 1][1] * factor ** EMPLOYEE_PAY_COUNTRY_EXPONENT[lvl + 1]
            if low <= below:
                raise ValidationError(
                    f"Employee pay in {country}: org level {lvl} (from {low:.2f}/hr) must "
                    f"exceed level {lvl + 1} (up to {below:.2f}/hr)."
                )


_validate_employee_comp_bands()

# Emergency contacts: the partner of most married people, otherwise a relative.
EMPLOYEE_CONTACT_PARTNER_RATE: float = 0.85
EMPLOYEE_CONTACT_RELATIVE_SAME_NAME_RATE: float = 0.75

# Termination reasons with weights
EMPLOYEE_TERMINATION_REASON_LABELS = np.array(
    ["Voluntary", "Involuntary", "Retirement", "Relocation"], dtype=object
)
EMPLOYEE_TERMINATION_REASON_PROBS = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)
if abs(EMPLOYEE_TERMINATION_REASON_PROBS.sum() - 1.0) > 1e-9:
    raise ValidationError(
        f"EMPLOYEE_TERMINATION_REASON_PROBS must sum to 1.0, got {EMPLOYEE_TERMINATION_REASON_PROBS.sum()}"
    )

# Causal transfer reasons emitted by the mobility engine. Unsupported narrative
# labels (seasonal support and performance) are deliberately not emitted until
# the generator has a temporary-return segment or a published performance signal.
EMPLOYEE_TRANSFER_REASON_LABELS = np.array(
    ["New Store Opening", "Backfill", "Employee Request"],
    dtype=object,
)
EMPLOYEE_NEW_STORE_TRANSFER_WINDOW_DAYS = 90


# =================================================================
#  CUSTOMER_DEFAULTS
# =================================================================

CUSTOMER_PERSONAL_EMAIL_DOMAINS = np.array(
    ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com"]
)

CUSTOMER_MARITAL_STATUS_LABELS = np.array(["Married", "Single"])
CUSTOMER_MARITAL_STATUS_PROBS = np.array([0.55, 0.45])

CUSTOMER_EDUCATION_LABELS = np.array(["High School", "Bachelors", "Masters", "PhD"])
CUSTOMER_EDUCATION_PROBS = np.array([0.20, 0.50, 0.25, 0.05])

CUSTOMER_OCCUPATION_LABELS = np.array(
    ["Professional", "Clerical", "Skilled", "Service", "Executive", "Student", "Retired", "Unemployed"]
)
# Base employment mix; non-employment states use the age-conditioned overlay.
CUSTOMER_OCCUPATION_PROBS = np.array([0.50, 0.20, 0.15, 0.10, 0.05, 0.0, 0.0, 0.0])

# Customer age (years), sampled from a triangular distribution: a broad
# working-age population peaking in the late 30s with a realistic, thinning
# senior tail to 85. The old uniform 18-70 both truncated the 70-85 segment
# (no seniors past 70) and over-flattened the age pyramid. Ages are converted
# to days with 365.25, so the stored day count and the /365.25 year bracketing
# stay consistent (the previous 18*365 / 70*365 constants disagreed with the
# 365.25 divisor used for bracketing).
CUSTOMER_AGE_MIN_YEARS = 18
CUSTOMER_AGE_MODE_YEARS = 38
CUSTOMER_AGE_MAX_YEARS = 85
CUSTOMER_INCOME_MIN = 20_000
# Absolute clip on the lognormal draw. Set well above the bulk so the
# high-earner tail (executives, senior professionals) survives instead of
# piling up at a 200K wall. income_norm is normalized against
# CUSTOMER_INCOME_NORM_REF (below), not this cap, so raising it does not
# distort the income_norm-derived fields (credit, loyalty, engagement).
CUSTOMER_INCOME_MAX = 600_000
CUSTOMER_MAX_CHILDREN = 5  # exclusive upper bound for rng.integers

# Maps the readable Gender label to the single-char GenderCode. Generation uses
# the readable internal labels (Male/Female for persons, Org for organizations)
# so name pools and household spouse-matching keep working; the final dimension
# keeps Gender readable AND emits a parallel GenderCode column (O = Organization).
# Applied at the generator's output boundary.
CUSTOMER_GENDER_CODE_MAP = {"Male": "M", "Female": "F", "Org": "O"}

# Per-channel marketing consent. A shared latent receptiveness (BASE) gates all
# three channels, so they are positively correlated; within a receptive customer,
# email is the most-granted channel, then SMS, then phone.
CUSTOMER_MARKETING_CONSENT_BASE = 0.65
CUSTOMER_CONSENT_EMAIL_RATE = 0.90
CUSTOMER_CONSENT_SMS_RATE = 0.55
CUSTOMER_CONSENT_CALL_RATE = 0.30

# Name fields. MiddleName is intentionally sparse (most records have no recorded
# middle name). Title/Salutation is gendered (Mr/Mrs/Ms); Dr needs the education.
CUSTOMER_MIDDLE_NAME_RATE = 0.35
CUSTOMER_TITLE_DR_RATE_BY_EDUCATION = {"PhD": 0.45, "Masters": 0.02}

# Engagement / behavioral choice distributions (CustomerProfile columns).
# ReferralSource of customers who came by referral ("None" for all others). These
# name a person, so Customers.ReferredByCustomerID can link to them.
CUSTOMER_PERSONAL_REFERRAL_SOURCES = ("Friend", "Family", "Colleague")
CUSTOMER_PERSONAL_REFERRAL_PROBS = np.array([0.50, 0.26, 0.24])
# Salt for the referral-link random stream. It is drawn from its own stream so
# adding referral links leaves every other customer column unchanged.
CUSTOMER_REFERRAL_STREAM_SALT = 0x5EF3
# Weighted draws that land on a referrer who had churned or moved away by the
# referee's start are redrawn up to this many times (fast path); any referee
# still unmatched then gets an exact draw over the customers who qualify.
CUSTOMER_REFERRAL_MAX_REDRAWS = 8

CUSTOMER_PAYMENT_METHOD_LABELS = np.array(
    ["Credit Card", "Debit Card", "Cash", "Digital Wallet", "Bank Transfer"]
)
CUSTOMER_PAYMENT_METHOD_PROBS = np.array([0.35, 0.25, 0.10, 0.20, 0.10])

CUSTOMER_DEVICE_PREF_LABELS = np.array(["Mobile", "Desktop", "Tablet"])
CUSTOMER_DEVICE_PROBS_YOUNG = np.array([0.60, 0.25, 0.15])
CUSTOMER_DEVICE_PROBS_OLD = np.array([0.25, 0.55, 0.20])

CUSTOMER_NEWSLETTER_FREQ_LABELS = np.array(["Weekly", "Monthly", "None"])
CUSTOMER_NEWSLETTER_FREQ_PROBS = np.array([0.30, 0.45, 0.25])

# Demand-weight lognormal sigma. Shared by the CustomerWeight draw and its
# normalization reference so they can't drift apart.
CUSTOMER_WEIGHT_SIGMA = 0.6

# AnnualSpendBucket cut points on the spend_score in [0, 1]. Fixed edges (like
# IncomeGroup / AgeGroup / ChurnRisk) rather than per-run quantiles, so a
# customer's tier is independent of which parallel chunk they were generated in.
# Calibrated to ~Low/Medium/High/VIP = 40/35/20/5 at the default config.
CUSTOMER_SPEND_BUCKET_EDGES = np.array([0.29, 0.42, 0.575])
CUSTOMER_SPEND_BUCKET_LABELS = np.array(["Low", "Medium", "High", "VIP"], dtype=object)

# Distance (km) to nearest store by urban/rural area: (low, high) uniform range.
CUSTOMER_DISTANCE_BY_AREA = {
    "Urban": (0.5, 5.0), "Suburban": (3.0, 15.0), "Rural": (10.0, 50.0),
}

# Loyalty score component weights
CUSTOMER_LOYALTY_W_WEIGHT = 0.55
CUSTOMER_LOYALTY_W_TEMP = 0.30
CUSTOMER_LOYALTY_W_INCOME = 0.15

# Income model: lognormal base by education, scaled by occupation
CUSTOMER_EDUCATION_INCOME_PARAMS = {
    "High School": (10.50, 0.40),   # median ~$36K
    "Bachelors":   (10.80, 0.38),   # median ~$49K
    "Masters":     (11.00, 0.35),   # median ~$60K
    "PhD":         (11.20, 0.32),   # median ~$73K
}

CUSTOMER_OCCUPATION_INCOME_MULT = {
    "Executive":    1.55,
    "Professional": 1.20,
    "Skilled":      1.00,
    "Clerical":     0.85,
    "Service":      0.75,
    "Student":      0.25,
    "Retired":      0.60,
    "Unemployed":   0.15,
}

# Age-conditioned status overlay: employed, student, retired, unemployed.
# Education further conditions student propensity in the generator.
CUSTOMER_WORK_STATUS_LABELS = np.array(["Employed", "Student", "Retired", "Unemployed"])
CUSTOMER_WORK_STATUS_PROBS_BY_AGE = [
    np.array([0.51, 0.42, 0.00, 0.07]),
    np.array([0.86, 0.07, 0.00, 0.07]),
    np.array([0.91, 0.02, 0.00, 0.07]),
    np.array([0.90, 0.01, 0.02, 0.07]),
    np.array([0.69, 0.01, 0.24, 0.06]),
    np.array([0.22, 0.01, 0.73, 0.04]),
]

CUSTOMER_LANGUAGE_BY_COUNTRY = {
    "United States": ["English", "English", "English", "Spanish"],
    "Canada": ["English", "English", "French"],
    "United Kingdom": ["English"], "Australia": ["English"],
    "Germany": ["German", "German", "English"],
    "France": ["French", "French", "English"],
    "Spain": ["Spanish", "Spanish", "English"],
    "Italy": ["Italian", "Italian", "English"],
    "Japan": ["Japanese", "Japanese", "English"],
    "China": ["Mandarin", "Mandarin", "English"],
    "India": ["Hindi", "English", "Hindi", "English"],
    "Netherlands": ["Dutch", "Dutch", "English"],
    "Sweden": ["Swedish", "Swedish", "English"],
    "Norway": ["Norwegian", "Norwegian", "English"],
    "Poland": ["Polish", "Polish", "English"],
    "Ireland": ["English", "English", "Irish"],
    "Switzerland": ["German", "French", "Italian", "English"],
    "Argentina": ["Spanish", "Spanish", "English"],
    "Austria": ["German", "German", "English"],
    "Belgium": ["Dutch", "French", "German", "English"],
    "Brazil": ["Portuguese", "Portuguese", "English"],
    "Chile": ["Spanish", "Spanish", "English"],
    "Colombia": ["Spanish", "Spanish", "English"],
    "Denmark": ["Danish", "Danish", "English"],
    "Egypt": ["Arabic", "Arabic", "English"],
    "Hong Kong": ["Cantonese", "Cantonese", "English"],
    "Indonesia": ["Indonesian", "Indonesian", "English"],
    "Malaysia": ["Malay", "English", "Mandarin"],
    "Mexico": ["Spanish", "Spanish", "English"],
    "New Zealand": ["English", "English", "Maori"],
    "Nigeria": ["English", "Yoruba", "Hausa", "Igbo"],
    "Peru": ["Spanish", "Spanish", "Quechua", "English"],
    "Philippines": ["Filipino", "Filipino", "English"],
    "Portugal": ["Portuguese", "Portuguese", "English"],
    "Saudi Arabia": ["Arabic", "Arabic", "English"],
    "Singapore": ["English", "Mandarin", "Malay", "Tamil"],
    "South Africa": ["English", "Zulu", "Xhosa", "Afrikaans"],
    "South Korea": ["Korean", "Korean", "English"],
    "Taiwan": ["Mandarin", "Mandarin", "English"],
    "Thailand": ["Thai", "Thai", "English"],
    "United Arab Emirates": ["Arabic", "English", "Hindi"],
}

# Languages that people's names come from, with their shares, for the lists in
# data/name_pools/people/names_by_language.csv. Countries left out (India among
# them) use the regional lists in the same folder.
NAME_LANGUAGES_BY_COUNTRY = {
    "United States": {"English": 0.85, "Spanish": 0.13, "Chinese": 0.02},
    "Canada": {"English": 0.74, "French": 0.21, "Chinese": 0.05},
    "United Kingdom": {"English": 1.0},
    "Ireland": {"Irish": 0.85, "English": 0.11, "Polish": 0.04},
    "Australia": {"English": 0.91, "Chinese": 0.05, "Italian": 0.04},
    "New Zealand": {"English": 1.0},
    "Germany": {"German": 1.0}, "Austria": {"German": 1.0},
    "Switzerland": {"German": 0.66, "French": 0.24, "Italian": 0.10},
    "France": {"French": 1.0},
    "Belgium": {"Dutch": 0.59, "French": 0.41},
    "Netherlands": {"Dutch": 1.0},
    "Italy": {"Italian": 1.0}, "Spain": {"Spanish": 1.0}, "Portugal": {"Portuguese": 1.0},
    "Poland": {"Polish": 1.0},
    "Sweden": {"Swedish": 1.0}, "Norway": {"Norwegian": 1.0}, "Denmark": {"Danish": 1.0},
    "Japan": {"Japanese": 1.0},
    "China": {"Chinese": 1.0}, "Taiwan": {"Chinese": 1.0}, "Hong Kong": {"Chinese": 1.0},
    "Argentina": {"Spanish": 1.0}, "Chile": {"Spanish": 1.0}, "Colombia": {"Spanish": 1.0},
    "Mexico": {"Spanish": 1.0}, "Peru": {"Spanish": 1.0},
    "Brazil": {"Portuguese": 1.0},
}
for _country, _mix in NAME_LANGUAGES_BY_COUNTRY.items():
    if abs(sum(_mix.values()) - 1.0) > 1e-6:
        raise ValidationError(f"NAME_LANGUAGES_BY_COUNTRY[{_country!r}] must sum to 1.0")
del _country, _mix

# Legal forms that end a company's name, by country of the customer.
NAME_LEGAL_FORMS_BY_COUNTRY = {
    "United States": ["Inc", "LLC", "Corp", "Co"], "Canada": ["Inc", "Ltd", "Corp"],
    "United Kingdom": ["Ltd", "Ltd", "PLC"], "Ireland": ["Ltd", "DAC", "PLC"],
    "Australia": ["Pty Ltd", "Pty Ltd", "Ltd"],
    "Germany": ["GmbH", "GmbH", "AG"], "Austria": ["GmbH", "GmbH", "AG"],
    "Switzerland": ["AG", "GmbH", "SA"], "France": ["SAS", "SARL", "SA"],
    "Belgium": ["BV", "NV", "SA"], "Netherlands": ["BV", "BV", "NV"],
    "Italy": ["Srl", "SpA"], "Spain": ["SL", "SA"], "Portugal": ["Lda", "SA"],
    "Poland": ["Sp. z o.o.", "SA"], "Sweden": ["AB"], "Norway": ["AS"], "Denmark": ["ApS", "A/S"],
    "India": ["Pvt Ltd", "Pvt Ltd", "Ltd"], "Japan": ["KK", "Co Ltd"], "China": ["Co Ltd"],
}

CUSTOMER_INCOME_ROUND_TO = 1_000

# Reference income used to normalize income_norm into [0, 1]. Kept at the old
# income cap so the income_norm distribution (and everything keyed off it:
# CreditScore, loyalty score, car ownership, digital/financial engagement)
# stays stable even though the absolute income clip is now much higher. High
# earners simply saturate income_norm at 1.0.
CUSTOMER_INCOME_NORM_REF = 200_000

# Experience / age premium applied on top of the education+occupation base, so
# a 22- and a 60-year-old with the same degree no longer draw identical income.
# Indexed by age bracket: 0=18-24, 1=25-34, 2=35-44, 3=45-54, 4=55-64, 5=65+.
# Rises through mid-career, then tapers toward retirement.
CUSTOMER_INCOME_AGE_MULT = np.array([0.55, 0.80, 1.00, 1.12, 1.05, 0.85])

# Regional purchasing-power multiplier so income differs across regions instead
# of every region carrying the same USD distribution. Keyed off the coarse
# Region code (IN/US/EU/AS); long-tail/unknown regions use the default.
CUSTOMER_INCOME_REGION_MULT = {"US": 1.00, "EU": 0.82, "AS": 0.60, "IN": 0.45}
CUSTOMER_INCOME_REGION_MULT_DEFAULT = 0.70

# Household dependents (18-24, recruited into a head's household) are students /
# early-career, so their income is capped at an entry-level ceiling rather than
# carrying an unrealistic full adult salary. Capping (not scaling) preserves the
# natural spread below the ceiling instead of collapsing every dependent onto
# the population income floor.
CUSTOMER_DEPENDENT_INCOME_CAP = 35_000

# Derived demographic columns
CUSTOMER_AGE_GROUP_EDGES = np.array([25, 35, 45, 55, 65])
CUSTOMER_AGE_GROUP_LABELS = np.array(
    ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"], dtype=object
)

CUSTOMER_INCOME_GROUP_EDGES = np.array([35_000, 65_000, 110_000])
CUSTOMER_INCOME_GROUP_LABELS = np.array(["Low", "Mid", "High", "Premium"], dtype=object)

CUSTOMER_HOME_OWNERSHIP_LABELS = np.array(["Rent", "Mortgage", "Own"])
CUSTOMER_HOME_OWNERSHIP_PROBS_BY_INCOME = {
    "Low":     np.array([0.65, 0.25, 0.10]),
    "Mid":     np.array([0.35, 0.45, 0.20]),
    "High":    np.array([0.15, 0.45, 0.40]),
    "Premium": np.array([0.08, 0.32, 0.60]),
}

CUSTOMER_CONTACT_METHOD_LABELS = np.array(["Email", "Phone", "SMS", "Mail"])
# Relative weights among the channels a customer agreed to (Mail needs no consent).
CUSTOMER_CONTACT_METHOD_PROBS = np.array([0.45, 0.20, 0.25, 0.10])
# Customers without any consent: share that wants no contact; the rest get Mail.
CUSTOMER_NO_CONSENT_CONTACT_NONE_RATE = 0.70

# Age-conditioned demographic tables
# Age bracket index: 0=18-24, 1=25-34, 2=35-44, 3=45-54, 4=55-64, 5=65+
CUSTOMER_MARITAL_PROBS_BY_AGE = [
    np.array([0.15, 0.85]),  # 18-24: mostly single
    np.array([0.45, 0.55]),  # 25-34
    np.array([0.65, 0.35]),  # 35-44
    np.array([0.60, 0.40]),  # 45-54
    np.array([0.55, 0.45]),  # 55-64
    np.array([0.45, 0.55]),  # 65+: widowed/divorced skew single
]

CUSTOMER_EDUCATION_PROBS_BY_AGE = [
    np.array([0.60, 0.36, 0.04, 0.00]),  # 18-24: mostly HS/Bachelors, too young for a PhD
    np.array([0.15, 0.55, 0.25, 0.05]),  # 25-34
    np.array([0.15, 0.45, 0.30, 0.10]),  # 35-44
    np.array([0.20, 0.45, 0.28, 0.07]),  # 45-54
    np.array([0.25, 0.45, 0.24, 0.06]),  # 55-64
    np.array([0.30, 0.45, 0.20, 0.05]),  # 65+
]

CUSTOMER_OCCUPATION_PROBS_BY_EDUCATION = {
    "High School":  np.array([0.15, 0.30, 0.30, 0.20, 0.05, 0.0, 0.0, 0.0]),
    "Bachelors":    np.array([0.50, 0.20, 0.15, 0.10, 0.05, 0.0, 0.0, 0.0]),
    "Masters":      np.array([0.50, 0.10, 0.10, 0.05, 0.25, 0.0, 0.0, 0.0]),
    "PhD":          np.array([0.55, 0.05, 0.05, 0.02, 0.33, 0.0, 0.0, 0.0]),
}

# Poisson lambda for TotalChildren by (marital_status, age_bracket)
CUSTOMER_CHILDREN_LAMBDA_BY_MARITAL_AGE = {
    ("Single", 0): 0.05, ("Single", 1): 0.25, ("Single", 2): 0.50,
    ("Single", 3): 0.60, ("Single", 4): 0.60, ("Single", 5): 0.50,
    ("Married", 0): 0.30, ("Married", 1): 1.20, ("Married", 2): 1.80,
    ("Married", 3): 2.10, ("Married", 4): 2.20, ("Married", 5): 2.20,
}

# Children fit the age of the younger partner, also when one is born later: one
# child for every so many years after the first age, so 1 at 22 and 2 at 24.
CUSTOMER_FIRST_CHILD_AGE = 19
CUSTOMER_YEARS_PER_CHILD = 2

# HomeOwnership age adjustment: [Rent, Mortgage, Own] shift per age bracket
CUSTOMER_HOME_OWNERSHIP_AGE_SHIFT = [
    np.array([0.20, -0.10, -0.10]),   # 18-24: shift toward Rent
    np.array([0.10, 0.00, -0.10]),    # 25-34
    np.array([0.00, 0.00, 0.00]),     # 35-44: neutral
    np.array([-0.05, 0.00, 0.05]),    # 45-54
    np.array([-0.10, -0.05, 0.15]),   # 55-64: shift toward Own
    np.array([-0.15, -0.05, 0.20]),   # 65+
]

# NumberOfCars: Poisson lambda by age bracket
CUSTOMER_CAR_LAMBDA_BY_AGE = np.array([0.3, 0.8, 1.2, 1.3, 1.2, 0.9])

# ----- Life events (customer history) -----
# Last age at which a person can have another child, or marries.
CUSTOMER_LAST_BIRTH_AGE = {"Female": 44, "Male": 49}
CUSTOMER_LAST_MARRIAGE_AGE = 75
# Divorce is rare from this age on.
CUSTOMER_LATE_DIVORCE_AGE = 60
# Occupations without a salary that could grow.
CUSTOMER_NO_CAREER_OCCUPATIONS = ("Student", "Retired", "Unemployed")

# ----- Household defaults -----
# Fraction of *individual* customers placed into multi-person households
CUSTOMER_HOUSEHOLD_PCT = 0.35

# Household role labels
CUSTOMER_HOUSEHOLD_ROLE_LABELS = np.array(
    ["Head", "Spouse", "Dependent", "Relative"], dtype=object
)

# Min age for a household head (years)
CUSTOMER_HOUSEHOLD_HEAD_MIN_AGE = 25

# Years a husband is older than his wife: mean and spread, and how far a drawn
# gap can go. The absolute maximum applies when the right age has run out.
CUSTOMER_HOUSEHOLD_SPOUSE_AGE_GAP = (2.5, 4.0)
CUSTOMER_HOUSEHOLD_SPOUSE_TYPICAL_GAP_LIMIT = 9
CUSTOMER_HOUSEHOLD_SPOUSE_MAX_AGE_GAP = 12

# Min age for a spouse (years)
CUSTOMER_HOUSEHOLD_SPOUSE_MIN_AGE = 21

# Min age gap between head/spouse and a dependent (years)
CUSTOMER_HOUSEHOLD_DEPENDENT_MIN_AGE_GAP = 18

# Max age for a dependent (years) — young adults still in household
CUSTOMER_HOUSEHOLD_DEPENDENT_MAX_AGE = 24

# Share of unmarried, childless customers of that age who live with their
# parents; a higher household_pct raises it.
CUSTOMER_HOUSEHOLD_DEPENDENT_HOME_SHARE = 0.5

# Mother's age when her child was born: mean, spread, lowest, highest
CUSTOMER_HOUSEHOLD_MOTHER_AGE_AT_BIRTH = (28, 5, 18, 42)

# Share of couples with one last name. Custom differs between countries.
CUSTOMER_SHARED_LAST_NAME_RATE = 0.85
CUSTOMER_SHARED_LAST_NAME_RATE_BY_COUNTRY = {
    "Belgium": 0.03, "China": 0.02, "Hong Kong": 0.10, "Italy": 0.05, "Spain": 0.02, "Taiwan": 0.05,
    "Argentina": 0.05, "Chile": 0.02, "Colombia": 0.05, "Mexico": 0.05, "Peru": 0.05,
    "Netherlands": 0.55, "Portugal": 0.50, "Denmark": 0.65, "Norway": 0.65, "Sweden": 0.70,
    "Japan": 0.97,
}

# ----- Company profile -----
# AnnualRevenue = employees x revenue per employee (USD, lognormal: median and
# spread). The median applies to the US; other regions scale it like incomes.
CUSTOMER_ORG_REVENUE_PER_EMPLOYEE = (170_000, 0.45)

# Cut points on the credit score for AAA, AA, A, BBB, BB and B, best first. They
# give about 3/10/22/30/22/13 percent of companies.
CUSTOMER_ORG_CREDIT_CUTS = np.array([2.10, 1.25, 0.37, -0.47, -1.18])

# Customers are local offices: the head office is in the customer's country,
# except for this share of Large and Enterprise companies.
CUSTOMER_ORG_FOREIGN_HQ_RATE = 0.20
CUSTOMER_ORG_FOREIGN_HQ_COUNTRIES = np.array([
    "United States", "Japan", "Germany", "United Kingdom", "France", "Switzerland",
    "Netherlands", "China",
], dtype=object)

CUSTOMER_ORG_EMAIL_PREFIXES = np.array([
    "info", "contact", "sales", "hello", "support",
    "admin", "office", "enquiries", "procurement", "orders",
])

# Phone formats keyed by region
CUSTOMER_PHONE_COUNTRY_CODES = {"US": "+1", "IN": "+91", "EU": "+44", "AS": "+81"}

# Address generation pools
CUSTOMER_STREET_NAMES = np.array([
    "Main", "Oak", "Cedar", "Maple", "Park", "Elm", "Pine", "Washington",
    "Lake", "Hill", "Sunset", "River", "Spring", "Church", "Market",
    "Forest", "Bridge", "Meadow", "Valley", "Highland", "Garden", "Willow",
    "Birch", "Chestnut", "Victoria", "Lincoln", "Franklin", "Commerce",
    "Industrial", "Technology", "Innovation", "Central", "Station",
], dtype=object)

CUSTOMER_STREET_TYPES = np.array([
    "St", "Ave", "Blvd", "Dr", "Ln", "Way", "Rd", "Ct", "Pl", "Cir",
], dtype=object)

# Unit at the end of a street address: share of addresses with one, and the
# labels used. Floors run to 20, other units are numbered like 4 or 1207.
CUSTOMER_ADDRESS_UNITS = {
    "home": (0.45, np.array(["Apt", "Apt", "Apt", "Unit", "#"], dtype=object)),
    "work": (0.60, np.array(["Suite", "Suite", "Fl", "Unit"], dtype=object)),
    "company": (0.55, np.array(["Suite", "Suite", "Floor", "Bldg"], dtype=object)),
}

# Customer Latitude/Longitude is anchored on the actual city centroid carried by
# the geography dimension, then spread by this much (degrees, ~16 km) so customers
# in the same city don't share identical coordinates.
CUSTOMER_CITY_LATLON_JITTER = 0.15

CUSTOMER_REGION_TIMEZONE = {
    "US": np.array(["America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles"]),
    "IN": np.array(["Asia/Kolkata"]),
    "EU": np.array(["Europe/London", "Europe/Paris", "Europe/Berlin", "Europe/Rome"]),
    "AS": np.array(["Asia/Tokyo", "Asia/Shanghai", "Asia/Singapore"]),
}

CUSTOMER_URBAN_RURAL_LABELS = np.array(["Urban", "Suburban", "Rural"])
CUSTOMER_URBAN_RURAL_PROBS = {
    "US": np.array([0.30, 0.50, 0.20]),
    "IN": np.array([0.45, 0.35, 0.20]),
    "EU": np.array([0.40, 0.40, 0.20]),
    "AS": np.array([0.55, 0.30, 0.15]),
}

# Per-country postal-code formats, keyed off the geography Country name. Values
# are either an int (number of numeric digits) or a string format key handled by
# the postal generators in customers/helpers.py. Unmapped countries use the
# numeric default. Currency-region bucketing is intentionally not used here so a
# German address gets a German postcode, not a UK one.
CUSTOMER_POSTCODE_FMT_BY_COUNTRY = {
    "United States": 5,
    "Canada": "ca",
    "United Kingdom": "uk",
    "Germany": 5, "France": 5, "Spain": 5, "Italy": 5,
    "Austria": 4, "Belgium": 4, "Switzerland": 4,
    "Denmark": 4, "Norway": 4, "Australia": 4,
    "Netherlands": "nl", "Poland": "pl", "Portugal": "pt",
    "Sweden": "se", "Ireland": "ie",
    "India": 6, "China": 6,
    "Japan": "jp",
}
CUSTOMER_POSTCODE_FMT_DEFAULT = 5

CUSTOMER_LANGUAGE_BY_REGION = {
    "US": np.array(["English", "Spanish", "English", "English", "English"]),
    "IN": np.array(["Hindi", "English", "Hindi", "English", "Hindi"]),
    "EU": np.array(["English", "French", "German", "English", "French"]),
    "AS": np.array(["Japanese", "Mandarin", "English", "Japanese", "Mandarin"]),
}


# =================================================================
#  PROMOTION_DEFAULTS
# =================================================================

PROMOTION_PROMO_TYPES: Dict[str, str] = {
    "Holiday": "Holiday Discount",
    "Seasonal": "Seasonal Discount",
    "Clearance": "Clearance",
    "Limited": "Limited Time",
    "Flash": "Flash Sale",
    "Volume": "Volume Discount",
    "Loyalty": "Loyalty Exclusive",
    "Bundle": "Bundle Deal",
    "NewCustomer": "New Customer",
    "NoDiscount": "No Discount",
}

PROMOTION_CATEGORIES = ["Store", "Online", "Region"]

class PromotionHoliday(NamedTuple):
    """One yearly holiday sale.

    ``anchor`` is the day of the holiday: ``MM-DD``, or ``black-friday``,
    ``easter`` or ``diwali``, which fall on another date each year. The sale runs
    from ``first`` to ``last`` days around it. ``channels`` are the channel scopes
    the sale can have, and ``country`` limits it to the stores of one country.
    """
    name: str
    anchor: str
    first: int
    last: int
    discount_min: float
    discount_max: float
    channels: Tuple[str, ...]
    country: str = "All"


# "Region" means every channel. The order sets each holiday's random draws.
PROMOTION_ALL_COUNTRIES = "All"
PROMOTION_HOLIDAYS: List[PromotionHoliday] = [
    PromotionHoliday("Black Friday", "black-friday", -4, 2, 0.25, 0.40, ("Region",)),
    PromotionHoliday("Cyber Monday", "black-friday", 3, 6, 0.20, 0.35, ("Online",)),
    PromotionHoliday("Christmas", "12-25", -15, 0, 0.15, 0.25, ("Region",)),
    PromotionHoliday("New Year", "01-01", -6, 4, 0.15, 0.30, ("Region", "Store")),
    PromotionHoliday("Back-to-School", "09-01", -62, 14, 0.10, 0.20, ("Region", "Store")),
    PromotionHoliday("Easter", "easter", -9, 1, 0.10, 0.20, ("Region", "Store")),
    PromotionHoliday("Diwali", "diwali", -21, 2, 0.10, 0.35, ("Region",), "India"),
]
# The deepest discount a promotion offers. Equal to ``max_pct_of_price`` in the
# checked-in models.yaml, the most that sales take off a line. With a lower setting,
# sales give less than the deepest promotions offer.
PROMOTION_MAX_DEPTH = 0.40

# Seasonal event -> its possible windows, each ((month, day), (month, day)).
# An event lies fully inside one window; a window may run into the next year.
# Events last up to PROMOTION_SEASON_MAX_DAYS after their first day.
PROMOTION_SEASON_MAX_DAYS = 44
PROMOTION_SEASON_WINDOWS: Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = {
    "Spring Event": [((3, 1), (5, 31))],
    "Summer Event": [((6, 1), (8, 31))],
    "Autumn Event": [((9, 1), (11, 20))],
    "Winter Event": [((12, 1), (2, 28))],
    "Mid-Season Event": [((4, 1), (5, 15)), ((9, 15), (10, 31))],
}

# Promotion calendar. Its tunable defaults (annual rates, programmes, holiday
# variation, scope) live on PromotionsConfig in
# src/engine/config/config_schema.py.
# Config key (promotions.annual_rates / programmes) -> PromotionTypeGroup.
PROMOTION_PLANNED_TYPE_GROUPS: Dict[str, str] = {
    "seasonal": "Seasonal",
    "clearance": "Clearance",
    "limited": "Limited",
    "flash": "Flash",
    "volume": "Volume",
    "loyalty": "Loyalty",
    "bundle": "Bundle",
    "new_customer": "NewCustomer",
}
# Precedence tiers for planned assignment: events > campaigns > targeted offers.
# Keyed by published PromotionType.
PROMOTION_PLANNED_TIERS: Dict[str, int] = {
    "Holiday Discount": 3,
    "Flash Sale": 3,
    "Seasonal Discount": 2,
    "Clearance": 2,
    "Limited Time": 2,
    "Volume Discount": 1,
    "Bundle Deal": 1,
    "Loyalty Exclusive": 1,
    "New Customer": 1,
}


# =================================================================
#  CURRENCY_DEFAULTS
# =================================================================

CURRENCY_NAME_MAP: Dict[str, str] = {
    "USD": "US Dollar",
    "EUR": "Euro",
    "INR": "Indian Rupee",
    "GBP": "British Pound",
    "AUD": "Australian Dollar",
    "CAD": "Canadian Dollar",
    "CNY": "Chinese Yuan",
    "JPY": "Japanese Yen",
    "NZD": "New Zealand Dollar",
    "CHF": "Swiss Franc",
    "SEK": "Swedish Krona",
    "NOK": "Norwegian Krone",
    "DKK": "Danish Krone",
    "PLN": "Polish Zloty",
    "SGD": "Singapore Dollar",
    "HKD": "Hong Kong Dollar",
    "KRW": "Korean Won",
    "ZAR": "South African Rand",
}

CURRENCY_BASE = "USD"

CURRENCY_DEFAULT_LIST: List[str] = [
    "CAD", "GBP", "EUR", "INR", "AUD", "CNY", "JPY",
    "NOK", "PLN", "SEK", "CHF", "DKK",
]

# Currencies kept at a fixed rate to another one. Their estimated future rates
# follow that currency instead of moving on their own.
CURRENCY_PEGS: Dict[str, str] = {"DKK": "EUR", "AED": "USD", "HKD": "USD"}

CURRENCY_SYMBOL_MAP: Dict[str, str] = {
    "USD": "$",
    "EUR": "€",
    "INR": "₹",
    "GBP": "£",
    "AUD": "A$",
    "CAD": "C$",
    "CNY": "¥",
    "JPY": "¥",
    "NZD": "NZ$",
    "CHF": "CHF",
    "SEK": "kr",
    "NOK": "kr",
    "DKK": "kr",
    "PLN": "zł",
    "SGD": "S$",
    "HKD": "HK$",
    "KRW": "₩",
    "ZAR": "R",
}

CURRENCY_DECIMAL_PLACES: Dict[str, int] = {
    "JPY": 0,
    "KRW": 0,
}
CURRENCY_DECIMAL_PLACES_DEFAULT = 2


# =================================================================
#  INVENTORY_DEFAULTS
# =================================================================

# Below this pair count, run single-process (overhead of spawning isn't worth it)
INVENTORY_PARALLEL_THRESHOLD = 50_000

# Demand by SeasonalityProfile: January to December, relative to a normal month.
# Sales weights product picks with it, and the demand-driven inventory model
# applies it to its forecasts.
SEASONALITY_MONTH_FACTORS: Dict[str, List[float]] = {
    "Holiday":      [0.70, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.85, 1.10, 2.00, 2.60],
    "Winter":       [1.75, 1.35, 0.85, 0.50, 0.35, 0.30, 0.30, 0.45, 0.95, 1.50, 1.90, 1.90],
    "Summer":       [0.30, 0.40, 0.70, 1.15, 1.60, 1.95, 2.00, 1.55, 0.80, 0.45, 0.30, 0.35],
    "BackToSchool": [0.95, 0.75, 0.70, 0.70, 0.70, 0.80, 1.60, 2.60, 1.70, 0.80, 0.65, 0.65],
    "Spring":       [0.65, 1.10, 1.70, 1.90, 1.60, 0.90, 0.70, 0.65, 0.75, 0.70, 0.65, 0.65],
}
# Seasons that follow the weather or the school year: six months later in the
# southern hemisphere. Holiday follows the calendar everywhere.
SEASONS_BY_HEMISPHERE: Tuple[str, ...] = ("Winter", "Summer", "BackToSchool", "Spring")


# =================================================================
#  SHOPPING BEHAVIOR (how people buy each kind of product)
# =================================================================

# Kind of product -> how it is bought:
#   extra_units: units on top of the first one on a line, on average
#   repeat: how often someone who buys this kind again takes one of their usual products
#   range: how early each store type lists it. A store carries the subcategories
#     with the highest values, up to its share in stores.assortment.coverage.
SHOPPING_KINDS: Dict[str, Dict[str, Any]] = {
    "staple":     {"extra_units": 1.60, "repeat": 0.55,
                   "range": {"Convenience": 1.00, "Supermarket": 1.00, "Hypermarket": 1.00}},
    "consumable": {"extra_units": 0.80, "repeat": 0.45,
                   "range": {"Convenience": 0.85, "Supermarket": 0.95, "Hypermarket": 1.00}},
    "small":      {"extra_units": 0.40, "repeat": 0.0,
                   "range": {"Convenience": 0.40, "Supermarket": 0.70, "Hypermarket": 0.90}},
    "apparel":    {"extra_units": 0.30, "repeat": 0.0,
                   "range": {"Convenience": 0.00, "Supermarket": 0.65, "Hypermarket": 0.95}},
    "device":     {"extra_units": 0.05, "repeat": 0.0,
                   "range": {"Convenience": 0.10, "Supermarket": 0.35, "Hypermarket": 0.75}},
    "download":   {"extra_units": 0.05, "repeat": 0.0,      # only sold through online channels
                   "range": {"Convenience": 0.30, "Supermarket": 0.80, "Hypermarket": 0.90}},
    "large":      {"extra_units": 0.02, "repeat": 0.0,
                   "range": {"Convenience": -1.0, "Supermarket": 0.00, "Hypermarket": 0.65}},
}
SHOPPING_KIND_DEFAULT = "small"
# models.quantity.base_poisson_lambda sets the extra units of everyday goods; the
# other kinds keep their proportion to them.
EVERYDAY_EXTRA_UNITS: float = SHOPPING_KINDS["staple"]["extra_units"]

# Share of all subcategories that a store of each type carries.
ASSORTMENT_COVERAGE: Dict[str, float] = {
    "Online": 1.0,
    "Hypermarket": 0.85,
    "Supermarket": 0.50,
    "Convenience": 0.25,
}

# Subcategory -> (kind, share of order lines in percent, months until a person
# replaces it; 0 = bought whenever needed). Shares are relative, so a smaller
# catalog keeps the proportions between the subcategories it has.
SUBCATEGORY_SHOPPING: Dict[str, Tuple[str, float, int]] = {
    # Audio
    "MP4&MP3": ("device", 0.4, 36),
    "Recorder": ("device", 0.2, 60),
    "Radio": ("device", 0.3, 60),
    "Recording Pen": ("device", 0.2, 48),
    "Headphones": ("device", 0.7, 24),
    "Bluetooth Headphones": ("device", 1.2, 24),
    "Speakers": ("device", 0.6, 48),
    "Audio Accessories": ("small", 0.9, 0),
    # TV and Video
    "Televisions": ("large", 0.9, 60),
    "VCD & DVD": ("device", 0.3, 60),
    "Home Theater System": ("large", 0.5, 72),
    "Car Video": ("device", 0.3, 60),
    "TV & Video Accessories": ("small", 1.0, 0),
    # Computers
    "Laptops": ("device", 1.2, 36),
    "Netbooks": ("device", 0.3, 36),
    "Desktops": ("device", 0.4, 48),
    "Monitors": ("device", 0.7, 48),
    "Projectors & Screens": ("device", 0.2, 72),
    "Printers, Scanners & Fax": ("device", 0.6, 48),
    "Computer Setup & Service": ("device", 0.4, 12),
    "Computers Accessories": ("small", 3.0, 0),
    # Cameras and camcorders
    "Digital Cameras": ("device", 0.5, 48),
    "Digital SLR Cameras": ("device", 0.3, 60),
    "Film Cameras": ("device", 0.2, 60),
    "Camcorders": ("device", 0.3, 60),
    "Cameras & Camcorders Accessories": ("small", 0.7, 0),
    # Cell phones
    "Home & Office Phones": ("device", 0.4, 48),
    "Touch Screen Phones": ("device", 0.9, 24),
    "Smart phones & PDAs": ("device", 1.2, 24),
    "Cell phones Accessories": ("small", 1.6, 0),
    # Music, Movies and Audio Books
    "Music CD": ("small", 1.0, 0),
    "Movie DVD": ("small", 1.4, 0),
    "Audio Books": ("small", 0.7, 0),
    # Games and Toys
    "Boxed Games": ("small", 1.5, 0),
    "Download Games": ("download", 1.6, 0),
    "Games Accessories": ("small", 1.4, 0),
    # Home Appliances
    "Washers & Dryers": ("large", 0.35, 96),
    "Refrigerators": ("large", 0.4, 96),
    "Microwaves": ("large", 0.5, 72),
    "Water Heaters": ("large", 0.15, 120),
    "Coffee Machines": ("device", 0.6, 48),
    "Lamps": ("small", 1.0, 0),
    "Air Conditioners": ("large", 0.3, 96),
    "Fans": ("device", 0.7, 36),
    # Clothing & Apparel
    "T-Shirts & Tops": ("apparel", 4.5, 0),
    "Pants & Jeans": ("apparel", 3.0, 0),
    "Jackets & Coats": ("apparel", 1.8, 0),
    "Dresses & Skirts": ("apparel", 2.0, 0),
    "Activewear": ("apparel", 2.5, 0),
    "Footwear": ("apparel", 2.8, 0),
    "Fashion Accessories": ("apparel", 2.4, 0),
    # Food & Beverage
    "Snacks & Confectionery": ("staple", 3.4, 0),
    "Beverages": ("staple", 3.6, 0),
    "Coffee & Tea": ("staple", 2.6, 0),
    "Canned & Packaged Goods": ("staple", 3.0, 0),
    "Condiments & Sauces": ("staple", 1.9, 0),
    "Frozen Foods": ("staple", 2.5, 0),
    # Health & Beauty
    "Skincare": ("consumable", 2.3, 0),
    "Haircare": ("consumable", 2.4, 0),
    "Vitamins & Supplements": ("consumable", 1.8, 0),
    "Fragrances": ("consumable", 0.9, 0),
    "Oral Care": ("consumable", 2.1, 0),
    # Home & Furniture
    "Living Room Furniture": ("large", 0.5, 84),
    "Bedroom Furniture": ("large", 0.4, 96),
    "Office Furniture": ("large", 0.4, 84),
    "Rugs & Carpets": ("large", 0.5, 60),
    "Home Décor": ("small", 1.9, 0),
    # Sports & Outdoors
    "Fitness Equipment": ("large", 0.6, 60),
    "Camping & Hiking": ("small", 1.0, 0),
    "Cycling": ("small", 0.9, 0),
    "Water Sports": ("small", 0.8, 0),
    "Team Sports": ("small", 1.2, 0),
    # Office & Stationery
    "Paper & Notebooks": ("consumable", 2.6, 0),
    "Writing Instruments": ("consumable", 2.2, 0),
    "Desk Organizers": ("small", 0.8, 0),
    "Bags & Cases": ("apparel", 1.3, 0),
    # Garden & Outdoor Living
    "Power Tools": ("device", 0.7, 48),
    "Hand Tools": ("small", 1.1, 0),
    "Outdoor Furniture": ("large", 0.35, 72),
    "Grills & BBQ": ("large", 0.3, 60),
    "Garden Care": ("small", 1.4, 0),
    # Automotive
    "Car Care & Cleaning": ("consumable", 1.2, 0),
    "Interior Accessories": ("small", 0.8, 0),
    "Car Electronics": ("device", 0.4, 48),
    "Tires & Parts": ("small", 0.9, 0),
}

# Subcategories that people buy together. The first product of an order decides
# which groups the next ones come from.
BASKET_GROUPS: Dict[str, Tuple[str, ...]] = {
    "computer": (
        "Laptops", "Netbooks", "Desktops", "Monitors", "Printers, Scanners & Fax",
        "Computer Setup & Service", "Computers Accessories",
    ),
    "home office": (
        "Office Furniture", "Desk Organizers", "Paper & Notebooks", "Writing Instruments",
        "Printers, Scanners & Fax", "Monitors", "Projectors & Screens", "Home & Office Phones",
    ),
    "school": ("Paper & Notebooks", "Writing Instruments", "Desk Organizers", "Bags & Cases"),
    "phone": (
        "Touch Screen Phones", "Smart phones & PDAs", "Cell phones Accessories",
        "Bluetooth Headphones",
    ),
    "music": (
        "MP4&MP3", "Recorder", "Radio", "Recording Pen", "Headphones", "Bluetooth Headphones",
        "Speakers", "Audio Accessories", "Music CD", "Audio Books",
    ),
    "home cinema": (
        "Televisions", "VCD & DVD", "Home Theater System", "TV & Video Accessories",
        "Movie DVD", "Projectors & Screens", "Speakers",
    ),
    "photo": (
        "Digital Cameras", "Digital SLR Cameras", "Film Cameras", "Camcorders",
        "Cameras & Camcorders Accessories",
    ),
    "gaming": ("Boxed Games", "Download Games", "Games Accessories"),
    "evening in": ("Music CD", "Movie DVD", "Audio Books", "Boxed Games", "Snacks & Confectionery"),
    "kitchen": ("Refrigerators", "Microwaves", "Coffee Machines"),
    "coffee": ("Coffee Machines", "Coffee & Tea", "Snacks & Confectionery"),
    "laundry and water": ("Washers & Dryers", "Water Heaters"),
    "cooling": ("Air Conditioners", "Fans"),
    "groceries": (
        "Snacks & Confectionery", "Beverages", "Coffee & Tea", "Canned & Packaged Goods",
        "Condiments & Sauces", "Frozen Foods",
    ),
    "body care": (
        "Skincare", "Haircare", "Vitamins & Supplements", "Fragrances", "Oral Care",
    ),
    "clothes": (
        "T-Shirts & Tops", "Pants & Jeans", "Jackets & Coats", "Dresses & Skirts",
        "Activewear", "Footwear", "Fashion Accessories",
    ),
    "sport": (
        "Fitness Equipment", "Activewear", "Footwear", "Team Sports", "Cycling",
    ),
    "outdoors": ("Camping & Hiking", "Water Sports", "Cycling", "Jackets & Coats"),
    "furnishing": (
        "Living Room Furniture", "Bedroom Furniture", "Rugs & Carpets", "Home Décor", "Lamps",
    ),
    "garden": ("Outdoor Furniture", "Grills & BBQ", "Garden Care", "Hand Tools"),
    "tools": ("Power Tools", "Hand Tools", "Garden Care"),
    "car": (
        "Car Care & Cleaning", "Interior Accessories", "Car Electronics", "Tires & Parts",
        "Car Video",
    ),
}

# How much steeper sales are than PopularityScore: a product with twice the
# score of another one sells 2 ** exponent times as much.
POPULARITY_SALES_EXPONENT: float = 2.5

# Preference for products made for a gender (ProductProfile.TargetGender). Both
# genders still buy across, for family and as gifts.
GENDER_PREFERENCE: Dict[str, float] = {"own": 1.7, "other": 0.3}

# Months between two price changes of a product -> share of products.
PRICE_CHANGE_INTERVALS: Dict[int, float] = {12: 0.65, 6: 0.35}

# Shipping classes that are delivered to the home, also when bought in a store.
HOME_DELIVERY_SHIPPING_CLASSES: Tuple[str, ...] = ("Freight", "Oversize")

# Shipping class of downloads: delivered at once, through every channel.
DOWNLOAD_SHIPPING_CLASS = "Digital"

# Channels where the customer takes the purchase along at once.
TAKE_AWAY_CHANNELS: Tuple[int, ...] = (1, 10)

# Channel of purchases in a store.
STORE_CHANNEL: int = 1

# Channels that need an online account (Online, Web, MobileApp), and the one
# that also needs the app.
ACCOUNT_CHANNELS: Tuple[int, ...] = (2, 6, 7)
APP_CHANNEL: int = 7

# How often a customer goes to the first, second and third usual store. The
# rest of the visits goes to any store within reach.
USUAL_STORE_SHARES: Tuple[float, ...] = (0.66, 0.20, 0.09)

# Share of shopping days that a person spends abroad.
TRIP_SHARE: float = 0.015

# Share of a seasonal subcategory that follows its season. The rest sells all year.
SEASONAL_PRODUCT_SHARES: Dict[str, float] = {
    "Winter": 0.85, "Summer": 0.85, "BackToSchool": 0.60, "Holiday": 0.60,
}

# Share of the other products that people mostly buy as gifts at the end of the year.
GIFT_PRODUCT_SHARE: float = 0.12

# Below this customer count, customer generation stays single-process
CUSTOMER_PARALLEL_THRESHOLD = 200_000

# Parallel customer chunking. The chunk COUNT must depend only on N (not on the
# worker count), so the per-chunk RNG streams — and therefore the generated
# customer population — stay identical no matter how many workers are used. The
# worker pool size adapts separately. Target ~50K rows/chunk, capped so very
# large N doesn't explode into thousands of tiny scratch files.
CUSTOMER_CHUNK_TARGET_ROWS = 50_000
CUSTOMER_MAX_PARALLEL_CHUNKS = 64

# Parallel SCD2 expansion. Above this many *changed* customers the version
# history is expanded with the multiprocessing pool; below it, a single serial
# pass. As with base chunking, the chunk COUNT is a function of the changed-row
# count only (target rows/chunk below, capped at CUSTOMER_MAX_PARALLEL_CHUNKS) —
# never the worker count — so the generated SCD2 history is identical across
# --workers. The pool SIZE still adapts to the available workers.
CUSTOMER_SCD2_PARALLEL_THRESHOLD = 10_000
CUSTOMER_SCD2_CHUNK_TARGET_ROWS = 5_000

# Below this eligible-customer count, subscriptions stay single-process
SUBSCRIPTION_PARALLEL_THRESHOLD = 200_000

# Below this count, product enrichment stays single-process
PRODUCT_PARALLEL_THRESHOLD = 50_000

# Below this estimated row count, wishlists stay single-process
WISHLIST_PARALLEL_THRESHOLD = 100_000

# Budget. The first budget year has no earlier actuals; it misses its sales by
# the miss of the next year's budget (actual / budget), held within this range.
# Without two whole years to compare, it misses by up to this scale times the
# +-2% budget jitter, so up to 10%.
BUDGET_FIRST_YEAR_MISS_RANGE: Tuple[float, float] = (0.6, 1.6)
BUDGET_ONE_YEAR_MISS_SCALE: float = 5.0

# Complaints. Severity (Low, Medium, High, Critical) and resolution (Replacement,
# Refund, Discount, Apology, Store Credit) depend on what the complaint is about:
# a defect or damage is serious and replaced, a billing error refunded, and a
# late delivery or poor service mostly answered with an apology or a voucher.
COMPLAINT_SEVERITY_LEVELS = ("Low", "Medium", "High", "Critical")
COMPLAINT_SEVERITY_BY_TYPE: dict[str, tuple[float, ...]] = {
    "Product Defect":     (0.15, 0.40, 0.33, 0.12),
    "Wrong Item":         (0.25, 0.45, 0.25, 0.05),
    "Late Delivery":      (0.30, 0.45, 0.20, 0.05),
    "Damaged In Transit": (0.15, 0.40, 0.33, 0.12),
    "Billing Error":      (0.20, 0.40, 0.28, 0.12),
    "Missing Parts":      (0.35, 0.45, 0.17, 0.03),
    "Service":            (0.35, 0.40, 0.20, 0.05),
}
COMPLAINT_RESOLUTION_TYPES = ("Replacement", "Refund", "Discount", "Apology", "Store Credit")
COMPLAINT_RESOLUTION_BY_TYPE: dict[str, tuple[float, ...]] = {
    "Product Defect":     (0.45, 0.30, 0.05, 0.05, 0.15),
    "Wrong Item":         (0.55, 0.25, 0.05, 0.05, 0.10),
    "Late Delivery":      (0.00, 0.15, 0.30, 0.35, 0.20),
    "Damaged In Transit": (0.50, 0.30, 0.05, 0.03, 0.12),
    "Billing Error":      (0.00, 0.70, 0.05, 0.15, 0.10),
    "Missing Parts":      (0.60, 0.10, 0.10, 0.05, 0.15),
    "Service":            (0.00, 0.05, 0.20, 0.55, 0.20),
}
# Serious complaints are answered sooner: days to resolve relative to Medium.
COMPLAINT_RESPONSE_SCALE_BY_SEVERITY = (1.3, 1.0, 0.8, 0.5)
# Where people complain. Buyers in a store or kiosk often go back to the store;
# others write or call, and rarely walk into a store about an online order.
COMPLAINT_CHANNELS = ("Email", "Phone", "In-Store", "Website", "Chat")
COMPLAINT_CHANNEL_PROBS_PHYSICAL = (0.20, 0.20, 0.40, 0.10, 0.10)
COMPLAINT_CHANNEL_PROBS_REMOTE = (0.35, 0.20, 0.05, 0.20, 0.20)
COMPLAINT_CHANNEL_PROBS_GENERAL = (0.30, 0.25, 0.15, 0.15, 0.15)
# Complaints not resolved within the usual time take this many times
# max_response_days at most.
COMPLAINT_SLOW_RESOLUTION_FACTOR = 6

# Parallel chunking for secondary facts (complaints, wishlists, inventory). As
# with customer chunking above, the chunk COUNT must depend only on the data, not
# on the host CPU / worker count, so the per-chunk RNG streams — and therefore the
# generated rows and surrogate keys — stay identical across machines. The pool
# SIZE still adapts to the available workers for speed.
FACT_MAX_PARALLEL_CHUNKS = 32

# Windows worker memory auto-cap (used in sales.py)
WORKER_OS_RESERVE_MB = 4_000   # MB reserved for OS + main process
WORKER_ESTIMATE_MB = 500       # MB estimated per sales worker process

# Sales peak-memory model (used by the in-flight RAM warning and the tune-path
# chunk cap in sales.py). Calibrated by measuring peak RSS of the whole process
# tree across real runs (chunk_size 0.5M-4M, workers 1-6); see
# scripts/measure_sales_memory.py. The tree peak is modeled as:
#     parent_base + workers * (worker_base + chunk_size * bytes_per_row)
# Measured values were ~290 MB parent intercept, ~383 MB per-worker base, and
# ~145 bytes/row in-flight; bytes/row carries a ~2x safety margin, the bases are
# rounded up modestly. The old model (chunk * 3072 bytes * workers, no bases)
# over-predicted the tree peak by 4-6x and produced spurious OOM warnings.
SALES_PARENT_BASE_MB = 350           # coordinator + final parquet/delta merge headroom
SALES_WORKER_BASE_MB = 400           # numpy/pandas/pyarrow imports + shared dimension pages, per worker
SALES_INFLIGHT_BYTES_PER_ROW = 300   # one in-flight chunk's row-level Arrow table + pricing/returns transients


# =================================================================
#  SALES CALENDAR AND BASKETS
# =================================================================
# How busy a day is compared with a normal day of the same month. These only move
# sales between the days of a month: month totals come from the trend.
# Around Black Friday, by days after it (3 = Cyber Monday).
SALES_BLACK_FRIDAY_LIFTS = {-4: 1.15, -3: 1.15, -2: 1.15, 0: 2.6, 1: 1.6, 2: 1.4, 3: 2.0}
# Christmas shopping rises from a normal day on 1 December to this on 23 December.
SALES_CHRISTMAS_PEAK_LIFT = 1.45
# By (month, day).
SALES_FIXED_DAY_LIFTS = {
    (12, 24): 0.9, (12, 25): 0.15, (12, 26): 1.1, (12, 27): 0.9, (12, 28): 0.9,
    (12, 29): 0.9, (12, 30): 0.9, (12, 31): 0.8, (1, 1): 0.25,
}

# Share of orders with 1 to 5 lines, and the share that has 6 or more when
# sales.max_lines_per_order allows it. Baskets are fuller in the holiday months.
SALES_BASKET_PROBS = np.array([0.55, 0.25, 0.10, 0.06, 0.04])
SALES_BASKET_TAIL = 0.03
SALES_HOLIDAY_BASKET_PROBS = np.array([0.50, 0.27, 0.12, 0.07, 0.04])
SALES_HOLIDAY_BASKET_TAIL = 0.04
SALES_HOLIDAY_BASKET_MONTHS = (11, 12)


# =================================================================
#  MODULE-LEVEL VALIDATION
# =================================================================

def _validate_probability_arrays() -> None:
    """Verify that all probability arrays in this module sum to ~1.0."""
    _PROB_ARRAYS = {
        "STORE_TYPES_P": STORE_TYPES_P,
        "STORE_STATUS_P": STORE_STATUS_P,
        "STORE_REVENUE_CLASSES_P": STORE_REVENUE_CLASSES_P,
        "CUSTOMER_MARITAL_STATUS_PROBS": CUSTOMER_MARITAL_STATUS_PROBS,
        "CUSTOMER_EDUCATION_PROBS": CUSTOMER_EDUCATION_PROBS,
        "CUSTOMER_OCCUPATION_PROBS": CUSTOMER_OCCUPATION_PROBS,
        "CUSTOMER_CONTACT_METHOD_PROBS": CUSTOMER_CONTACT_METHOD_PROBS,
        "CUSTOMER_PERSONAL_REFERRAL_PROBS": CUSTOMER_PERSONAL_REFERRAL_PROBS,
        "CUSTOMER_PAYMENT_METHOD_PROBS": CUSTOMER_PAYMENT_METHOD_PROBS,
        "CUSTOMER_DEVICE_PROBS_YOUNG": CUSTOMER_DEVICE_PROBS_YOUNG,
        "CUSTOMER_DEVICE_PROBS_OLD": CUSTOMER_DEVICE_PROBS_OLD,
        "CUSTOMER_NEWSLETTER_FREQ_PROBS": CUSTOMER_NEWSLETTER_FREQ_PROBS,
        "SALES_BASKET_PROBS": SALES_BASKET_PROBS,
        "SALES_HOLIDAY_BASKET_PROBS": SALES_HOLIDAY_BASKET_PROBS,
    }
    for name, table in (
        ("COMPLAINT_SEVERITY_BY_TYPE", COMPLAINT_SEVERITY_BY_TYPE),
        ("COMPLAINT_RESOLUTION_BY_TYPE", COMPLAINT_RESOLUTION_BY_TYPE),
    ):
        for key, row in table.items():
            _PROB_ARRAYS[f"{name}[{key!r}]"] = np.asarray(row, dtype=np.float64)
    for name in ("PHYSICAL", "REMOTE", "GENERAL"):
        _PROB_ARRAYS[f"COMPLAINT_CHANNEL_PROBS_{name}"] = np.asarray(
            globals()[f"COMPLAINT_CHANNEL_PROBS_{name}"], dtype=np.float64,
        )
    for name, arr in _PROB_ARRAYS.items():
        total = float(arr.sum())
        if abs(total - 1.0) > 1e-6:
            raise ValidationError(
                f"defaults.{name} probabilities sum to {total}, expected 1.0"
            )

    # Validate nested probability dicts (dict of arrays)
    _NESTED_PROB_DICTS = {
        "CUSTOMER_HOME_OWNERSHIP_PROBS_BY_INCOME": CUSTOMER_HOME_OWNERSHIP_PROBS_BY_INCOME,
        "CUSTOMER_OCCUPATION_PROBS_BY_EDUCATION": CUSTOMER_OCCUPATION_PROBS_BY_EDUCATION,
        "CUSTOMER_URBAN_RURAL_PROBS": CUSTOMER_URBAN_RURAL_PROBS,
    }
    for name, d in _NESTED_PROB_DICTS.items():
        for key, arr in d.items():
            total = float(arr.sum())
            if abs(total - 1.0) > 1e-6:
                raise ValidationError(
                    f"defaults.{name}[{key!r}] probabilities sum to {total}, expected 1.0"
                )

    # Validate lists of probability arrays
    _PROB_LISTS = {
        "CUSTOMER_WORK_STATUS_PROBS_BY_AGE": CUSTOMER_WORK_STATUS_PROBS_BY_AGE,
        "CUSTOMER_MARITAL_PROBS_BY_AGE": CUSTOMER_MARITAL_PROBS_BY_AGE,
        "CUSTOMER_EDUCATION_PROBS_BY_AGE": CUSTOMER_EDUCATION_PROBS_BY_AGE,
    }
    for name, lst in _PROB_LISTS.items():
        for i, arr in enumerate(lst):
            total = float(arr.sum())
            if abs(total - 1.0) > 1e-6:
                raise ValidationError(
                    f"defaults.{name}[{i}] probabilities sum to {total}, expected 1.0"
                )

    # Validate dict-of-tuple probability structures (choices, probs)
    _TUPLE_PROB_DICTS = {
        "STORE_FORMATS": STORE_FORMATS,
        "STORE_OWNERSHIP_TYPES": STORE_OWNERSHIP_TYPES,
    }
    for name, d in _TUPLE_PROB_DICTS.items():
        for key, (choices, probs) in d.items():
            total = float(sum(probs))
            if abs(total - 1.0) > 1e-6:
                raise ValidationError(
                    f"defaults.{name}[{key!r}] probabilities sum to {total}, expected 1.0"
                )
            if len(choices) != len(probs):
                raise ValidationError(
                    f"defaults.{name}[{key!r}] choices/probs length mismatch: {len(choices)} vs {len(probs)}"
                )

    # Validate PROMOTION_HOLIDAYS discount ranges and windows
    for h in PROMOTION_HOLIDAYS:
        if not 0 < h.discount_min <= h.discount_max <= PROMOTION_MAX_DEPTH:
            raise ValidationError(
                f"defaults.PROMOTION_HOLIDAYS[{h.name!r}] discount range "
                f"({h.discount_min}, {h.discount_max}) must rise within (0, {PROMOTION_MAX_DEPTH}]"
            )
        if h.first > h.last:
            raise ValidationError(f"defaults.PROMOTION_HOLIDAYS[{h.name!r}] ends before it starts")
        if not h.channels or not set(h.channels) <= set(PROMOTION_CATEGORIES):
            raise ValidationError(f"defaults.PROMOTION_HOLIDAYS[{h.name!r}] has unknown channels {h.channels}")

    # Validate that the longest seasonal event fits in every window
    for season, season_windows in PROMOTION_SEASON_WINDOWS.items():
        if not season_windows:
            raise ValidationError(f"defaults.PROMOTION_SEASON_WINDOWS[{season!r}] has no window")
        for (sm, sd), (em, ed) in season_windows:
            try:
                days = (date(2002 if em < sm else 2001, em, ed) - date(2001, sm, sd)).days
            except ValueError as exc:
                raise ValidationError(
                    f"defaults.PROMOTION_SEASON_WINDOWS[{season!r}] has an invalid date: {exc}"
                ) from exc
            if days < PROMOTION_SEASON_MAX_DAYS:
                raise ValidationError(
                    f"defaults.PROMOTION_SEASON_WINDOWS[{season!r}] needs a window of at least "
                    f"{PROMOTION_SEASON_MAX_DAYS} days, got {days}"
                )


# =================================================================
#  SALES CHANNEL DEFAULTS
# =================================================================
# Core channel keys (1-5) match lookups.py defaults.
# Used as fallback when channels.parquet is not available.
SALES_CHANNEL_CORE_KEYS = np.array([1, 2, 3, 4, 5], dtype=np.int32)
SALES_CHANNEL_CORE_KEYS.flags.writeable = False

# Channel classification arrays (used by sales pipeline correlation logic)
# Organization-industry affinities for the sales segment model. Values are
# Product CategoryKey tuples from the generated product_category dimension.
# Keeping this domain mapping centralized makes the preference interpretable and
# prevents the sales loader from carrying a second hard-coded industry taxonomy.
ORGANIZATION_INDUSTRY_CATEGORY_AFFINITY: dict[str, tuple[int, ...]] = {
    "technology": (3, 5, 14),
    "healthcare": (3, 11, 14),
    "retail": (3, 8, 14),
    "manufacturing": (3, 15, 16),
    "education": (2, 3, 14),
    "finance": (3, 5, 14),
    "logistics": (3, 5, 16),
    "construction": (14, 15, 16),
    "energy": (3, 15, 16),
    "media": (1, 2, 3, 4),
}
for _industry_name, _category_keys in ORGANIZATION_INDUSTRY_CATEGORY_AFFINITY.items():
    if not _category_keys or any(not 1 <= int(k) <= 32 for k in _category_keys):
        raise ValidationError(
            "defaults.ORGANIZATION_INDUSTRY_CATEGORY_AFFINITY contains an "
            f"invalid Product CategoryKey for {_industry_name!r}: {_category_keys}"
        )
del _industry_name, _category_keys

PHYSICAL_CHANNELS = np.array([1, 10], dtype=np.int16)             # Store, Kiosk
DIGITAL_CHANNELS = np.array([2, 3, 6, 7, 8], dtype=np.int16)     # Online, Marketplace, Web, MobileApp, Social
ALL_CHANNELS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int16)

# StoreType -> (valid_channel_keys, probability_weights)
STORE_TYPE_CHANNEL_MAP = {
    "Online":      (DIGITAL_CHANNELS, np.array([0.35, 0.10, 0.20, 0.25, 0.10], dtype=np.float64)),
    "Fulfillment": (DIGITAL_CHANNELS, np.array([0.35, 0.10, 0.20, 0.25, 0.10], dtype=np.float64)),
    "Retail":       (np.array([1, 2, 3, 5, 7, 10], dtype=np.int16),
                     np.array([0.50, 0.15, 0.05, 0.10, 0.10, 0.10], dtype=np.float64)),
    "Flagship":     (np.array([1, 2, 5, 7, 10], dtype=np.int16),
                     np.array([0.55, 0.15, 0.10, 0.10, 0.10], dtype=np.float64)),
    "Hypermarket":  (np.array([1, 2, 3, 5, 10], dtype=np.int16),
                     np.array([0.55, 0.15, 0.05, 0.10, 0.15], dtype=np.float64)),
    "Supermarket":  (np.array([1, 2, 5, 10], dtype=np.int16),
                     np.array([0.60, 0.15, 0.10, 0.15], dtype=np.float64)),
    "Convenience":  (np.array([1, 5, 10], dtype=np.int16),
                     np.array([0.70, 0.10, 0.20], dtype=np.float64)),
    "Outlet":       (np.array([1, 2, 5], dtype=np.int16),
                     np.array([0.65, 0.20, 0.15], dtype=np.float64)),
    "Warehouse":    (np.array([1, 2, 4, 9], dtype=np.int16),
                     np.array([0.30, 0.25, 0.25, 0.20], dtype=np.float64)),
}
DEFAULT_CHANNEL_MAP = (np.array([1, 2, 3, 5], dtype=np.int16),
                       np.array([0.40, 0.30, 0.15, 0.15], dtype=np.float64))

# Default channel fulfillment days (overridden at runtime from channels.parquet)
DEFAULT_CHANNEL_FULFILLMENT_DAYS = np.array(
    [0, 0, 3, 5, 7, 2, 3, 3, 5, 7, 0], dtype=np.int32,
)  # [Unknown, Store, Online, Marketplace, B2B, CallCenter, Web, MobileApp, SocialCommerce, PartnerReseller, Kiosk]

# Channel key -> product eligibility group index (0=store, 1=online, 2=marketplace, 3=b2b)
CHANNEL_TO_ELIG_GROUP = np.array([0, 0, 1, 2, 3, 1, 1, 1, 2, 3, 0], dtype=np.int8)
#                                 ^0 ^1 ^2 ^3 ^4 ^5 ^6 ^7 ^8 ^9 ^10

# Nanoseconds per day (used for datetime64[ns] arithmetic)
NS_PER_DAY: int = 86_400_000_000_000


# =================================================================
#  RETURN REASONS — single source of truth
#  (key, label, category, default_weight)
# =================================================================

RETURN_REASON_SHIPPING_DAMAGE_KEY = 2
RETURN_REASON_LATE_DELIVERY_KEY = 6
RETURN_REASON_OTHER_KEY = 8

RETURN_REASONS: tuple[tuple[int, str, str, float], ...] = (
    (1, "Defective",            "Quality",     0.20),
    (RETURN_REASON_SHIPPING_DAMAGE_KEY, "Damaged in shipping", "Logistics", 0.12),
    (3, "Wrong item",           "Fulfillment", 0.14),
    (4, "Not as described",     "Customer",    0.10),
    (5, "No longer needed",     "Customer",    0.14),
    (RETURN_REASON_LATE_DELIVERY_KEY, "Late delivery", "Logistics", 0.08),
    (7, "Better price found",   "Customer",    0.07),
    (RETURN_REASON_OTHER_KEY, "Other", "Other", 0.15),
)

RETURN_REASON_KEYS: tuple[int, ...] = tuple(r[0] for r in RETURN_REASONS)
RETURN_REASON_LABELS: dict[int, str] = {r[0]: r[1] for r in RETURN_REASONS}
RETURN_REASON_CATEGORIES: dict[int, str] = {r[0]: r[2] for r in RETURN_REASONS}
RETURN_REASON_DEFAULT_WEIGHTS: dict[int, float] = {r[0]: r[3] for r in RETURN_REASONS}
RETURN_REASON_QUALITY_KEYS: frozenset[int] = frozenset(
    r[0] for r in RETURN_REASONS if r[2] == "Quality"
)

_rr_weights = np.array([r[3] for r in RETURN_REASONS])
if abs(float(_rr_weights.sum()) - 1.0) > 1e-6:
    raise ValidationError(
        f"defaults.RETURN_REASONS weights sum to {_rr_weights.sum()}, expected 1.0"
    )
del _rr_weights

# Relative chance that a line is returned, by ChannelKey (index = key; 0 unknown).
# Items bought online come back about twice as often as items bought in a store,
# companies return little. The mix is rescaled so that returns.return_rate stays
# the share of all lines returned.
#                                 ? Store Onl  Mkt  B2B  Call Web  App  Soc  Part Kiosk
RETURN_RATE_BY_CHANNEL: Tuple[float, ...] = (1.0, 1.0, 2.0, 2.0, 0.6, 1.5, 2.0, 2.0, 2.3, 1.0, 1.0)
# Downloads can rarely be returned once they have been delivered.
RETURN_RATE_DOWNLOAD_FACTOR: float = 0.15
# Orders placed from 15 November to 24 December include gifts: they are returned
# a little more often, and this share of their returns waits until after
# Christmas, from 26 December over the next RETURN_GIFT_SPREAD_DAYS days.
RETURN_HOLIDAY_ORDER_WINDOW: Tuple[Tuple[int, int], Tuple[int, int]] = ((11, 15), (12, 24))
RETURN_HOLIDAY_RATE_FACTOR: float = 1.3
RETURN_GIFT_SHARE: float = 0.6
RETURN_GIFT_SPREAD_DAYS: int = 24

for _name, _vals in (
    ("RETURN_RATE_BY_CHANNEL", RETURN_RATE_BY_CHANNEL),
    ("RETURN_RATE_DOWNLOAD_FACTOR", (RETURN_RATE_DOWNLOAD_FACTOR,)),
    ("RETURN_HOLIDAY_RATE_FACTOR", (RETURN_HOLIDAY_RATE_FACTOR,)),
):
    if not all(np.isfinite(v) and v > 0 for v in _vals):
        raise ValidationError(f"defaults.{_name} must hold positive numbers, got {_vals}")
(_hw_m0, _hw_d0), (_hw_m1, _hw_d1) = RETURN_HOLIDAY_ORDER_WINDOW
if not (1 <= _hw_m0 <= 12 and 1 <= _hw_m1 <= 12 and 1 <= _hw_d0 <= 31 and 1 <= _hw_d1 <= 31
        and (_hw_m0, _hw_d0) <= (_hw_m1, _hw_d1) and _hw_m1 == 12 and _hw_d1 <= 25):
    raise ValidationError(
        "defaults.RETURN_HOLIDAY_ORDER_WINDOW must run from a (month, day) to a later "
        f"(month, day) in December up to the 25th of one year, got {RETURN_HOLIDAY_ORDER_WINDOW}"
    )
del _hw_m0, _hw_d0, _hw_m1, _hw_d1
if not 0.0 <= RETURN_GIFT_SHARE <= 1.0 or RETURN_GIFT_SPREAD_DAYS < 1:
    raise ValidationError("defaults.RETURN_GIFT_SHARE must lie in [0, 1] and RETURN_GIFT_SPREAD_DAYS be >= 1")
del _name, _vals


# =================================================================
#  PRODUCT TAXONOMY POLICY — descriptive planning attributes appended to
#  ProductCategory / ProductSubcategory (src/dimensions/products/taxonomy_policy.py).
#  No fact generator reads these values; they are targets and thresholds that
#  analysts compare against generated facts. Values are calibrated to the
#  generator's behavior (see docs/ANALYTICAL_SEMANTICS.md), not industry norms.
# =================================================================

PRODUCT_CATEGORY_ROLES: tuple[str, ...] = ("Destination", "Routine", "Occasional", "Convenience")
PRODUCT_MERCHANDISE_CLASSES: tuple[str, ...] = (
    "Electronics", "Home Durables", "Consumables", "Leisure & Hardlines",
    "Accessories", "Softlines", "Media & Games",
)

# CategoryKey -> (CategoryRole, TargetGrossMarginPct, MaxDiscountPct,
#                 InvestmentPoints, ReviewCycleDays)
PRODUCT_CATEGORY_POLICY: dict[int, tuple[str, float, float, int, int]] = {
    1:  ("Convenience", 0.26, 0.30,  40, 182),   # Audio
    2:  ("Destination", 0.25, 0.30,  50, 182),   # TV and Video
    3:  ("Destination", 0.24, 0.25, 120,  91),   # Computers
    4:  ("Occasional",  0.25, 0.30,  30, 182),   # Cameras and camcorders
    5:  ("Destination", 0.24, 0.25, 110,  91),   # Cell phones
    6:  ("Convenience", 0.28, 0.35,  10, 364),   # Music, Movies and Audio Books
    7:  ("Occasional",  0.26, 0.35,  30,  91),   # Games and Toys
    8:  ("Destination", 0.25, 0.30, 110, 182),   # Home Appliances
    9:  ("Routine",     0.28, 0.40,  90,  91),   # Clothing & Apparel
    10: ("Routine",     0.27, 0.20,  20, 182),   # Food & Beverage
    11: ("Routine",     0.28, 0.25,  35, 182),   # Health & Beauty
    12: ("Destination", 0.26, 0.30, 150, 364),   # Home & Furniture
    13: ("Occasional",  0.25, 0.35,  90, 182),   # Sports & Outdoors
    14: ("Routine",     0.27, 0.25,  15, 364),   # Office & Stationery
    15: ("Occasional",  0.25, 0.35,  80, 182),   # Garden & Outdoor Living
    16: ("Convenience", 0.26, 0.30,  20, 364),   # Automotive
}
PRODUCT_CATEGORY_INVESTMENT_POINTS_TOTAL = 1000

# SubcategoryKey -> (MerchandiseClass, StrategicPriorityScore,
#                    ReturnRateThresholdPct, NoSaleClearanceDays)
PRODUCT_SUBCATEGORY_POLICY: dict[int, tuple[str, float, float, int]] = {
    1:  ("Electronics",         3.5, 0.080, 30),   # MP4&MP3
    2:  ("Electronics",         3.0, 0.080, 30),   # Recorder
    3:  ("Electronics",         3.8, 0.080, 30),   # Radio
    4:  ("Electronics",         3.2, 0.080, 30),   # Recording Pen
    5:  ("Electronics",         6.5, 0.080, 30),   # Headphones
    6:  ("Electronics",         8.6, 0.080, 30),   # Bluetooth Headphones
    7:  ("Electronics",         6.2, 0.080, 30),   # Speakers
    8:  ("Accessories",         5.0, 0.080, 45),   # Audio Accessories
    9:  ("Electronics",         7.4, 0.125, 30),   # Televisions
    10: ("Electronics",         1.8, 0.080, 30),   # VCD & DVD
    11: ("Electronics",         5.6, 0.080, 30),   # Home Theater System
    13: ("Electronics",         3.5, 0.080, 30),   # Car Video
    14: ("Accessories",         4.6, 0.080, 45),   # TV & Video Accessories
    15: ("Electronics",         8.8, 0.080, 30),   # Laptops
    16: ("Electronics",         3.0, 0.080, 30),   # Netbooks
    17: ("Electronics",         5.4, 0.080, 30),   # Desktops
    18: ("Electronics",         6.6, 0.080, 30),   # Monitors
    19: ("Electronics",         5.0, 0.080, 30),   # Projectors & Screens
    20: ("Electronics",         4.2, 0.080, 30),   # Printers, Scanners & Fax
    21: ("Electronics",         6.8, 0.080, 30),   # Computer Setup & Service
    22: ("Accessories",         6.0, 0.080, 45),   # Computers Accessories
    23: ("Electronics",         4.4, 0.080, 30),   # Digital Cameras
    24: ("Electronics",         5.8, 0.080, 30),   # Digital SLR Cameras
    25: ("Electronics",         2.2, 0.080, 30),   # Film Cameras
    27: ("Electronics",         3.6, 0.080, 30),   # Camcorders
    28: ("Accessories",         4.6, 0.080, 45),   # Cameras & Camcorders Accessories
    29: ("Electronics",         2.8, 0.080, 60),   # Home & Office Phones
    31: ("Electronics",         6.4, 0.110, 21),   # Touch Screen Phones
    32: ("Electronics",         9.2, 0.110, 21),   # Smart phones & PDAs
    33: ("Accessories",         7.0, 0.080, 45),   # Cell phones Accessories
    34: ("Media & Games",       2.5, 0.075, 45),   # Music CD
    35: ("Media & Games",       2.6, 0.075, 45),   # Movie DVD
    36: ("Media & Games",       4.8, 0.075, 45),   # Audio Books
    38: ("Media & Games",       5.2, 0.075, 45),   # Boxed Games
    39: ("Media & Games",       7.8, 0.075, 90),   # Download Games
    40: ("Accessories",         6.2, 0.080, 45),   # Games Accessories
    41: ("Home Durables",       6.0, 0.125, 45),   # Washers & Dryers
    42: ("Home Durables",       6.4, 0.125, 45),   # Refrigerators
    43: ("Home Durables",       4.8, 0.080, 45),   # Microwaves
    44: ("Home Durables",       3.8, 0.125, 45),   # Water Heaters
    45: ("Home Durables",       6.6, 0.080, 45),   # Coffee Machines
    46: ("Home Durables",       4.0, 0.110, 45),   # Lamps
    47: ("Home Durables",       7.0, 0.125, 45),   # Air Conditioners
    48: ("Home Durables",       3.4, 0.080, 45),   # Fans
    49: ("Softlines",           5.5, 0.085, 30),   # T-Shirts & Tops
    50: ("Softlines",           5.0, 0.085, 30),   # Pants & Jeans
    51: ("Softlines",           6.0, 0.085, 30),   # Jackets & Coats
    52: ("Softlines",           5.8, 0.085, 30),   # Dresses & Skirts
    53: ("Softlines",           8.0, 0.085, 45),   # Activewear
    54: ("Softlines",           7.2, 0.085, 30),   # Footwear
    55: ("Accessories",         5.6, 0.085, 45),   # Fashion Accessories
    56: ("Consumables",         4.4, 0.075, 21),   # Snacks & Confectionery
    57: ("Consumables",         5.2, 0.075, 21),   # Beverages
    58: ("Consumables",         6.2, 0.075, 21),   # Coffee & Tea
    59: ("Consumables",         3.6, 0.075, 21),   # Canned & Packaged Goods
    60: ("Consumables",         3.2, 0.075, 21),   # Condiments & Sauces
    61: ("Consumables",         4.0, 0.075, 21),   # Frozen Foods
    62: ("Consumables",         8.0, 0.110, 21),   # Skincare
    63: ("Consumables",         5.4, 0.075, 21),   # Haircare
    64: ("Consumables",         7.6, 0.075, 45),   # Vitamins & Supplements
    65: ("Consumables",         6.8, 0.110, 45),   # Fragrances
    66: ("Consumables",         4.2, 0.075, 21),   # Oral Care
    67: ("Home Durables",       7.0, 0.125, 60),   # Living Room Furniture
    68: ("Home Durables",       6.4, 0.125, 60),   # Bedroom Furniture
    69: ("Home Durables",       5.8, 0.125, 60),   # Office Furniture
    70: ("Leisure & Hardlines", 3.8, 0.110, 45),   # Rugs & Carpets
    71: ("Leisure & Hardlines", 6.0, 0.110, 45),   # Home Decor
    72: ("Leisure & Hardlines", 8.4, 0.080, 45),   # Fitness Equipment
    73: ("Leisure & Hardlines", 7.4, 0.080, 45),   # Camping & Hiking
    74: ("Leisure & Hardlines", 7.2, 0.080, 45),   # Cycling
    75: ("Leisure & Hardlines", 5.0, 0.080, 45),   # Water Sports
    76: ("Leisure & Hardlines", 5.4, 0.080, 45),   # Team Sports
    77: ("Consumables",         2.4, 0.075, 21),   # Paper & Notebooks
    78: ("Leisure & Hardlines", 2.8, 0.075, 45),   # Writing Instruments
    79: ("Leisure & Hardlines", 3.4, 0.075, 45),   # Desk Organizers
    80: ("Accessories",         5.6, 0.080, 45),   # Bags & Cases
    81: ("Home Durables",       6.6, 0.080, 45),   # Power Tools
    82: ("Leisure & Hardlines", 4.4, 0.080, 45),   # Hand Tools
    83: ("Home Durables",       6.2, 0.125, 45),   # Outdoor Furniture
    84: ("Home Durables",       5.8, 0.125, 45),   # Grills & BBQ
    85: ("Consumables",         4.6, 0.080, 21),   # Garden Care
    86: ("Consumables",         3.0, 0.075, 21),   # Car Care & Cleaning
    87: ("Accessories",         4.0, 0.080, 45),   # Interior Accessories
    88: ("Electronics",         5.2, 0.080, 30),   # Car Electronics
    89: ("Leisure & Hardlines", 2.0, 0.080, 45),   # Tires & Parts
}

# TargetStockCoverageDays = round to TAXONOMY_COVERAGE_ROUND_DAYS of
#   class base + multiplier x median LeadTimeDays of the subcategory's catalog
#   products (class base alone when the subcategory has no products).
# Calibrated in Phase 6 (candidate K5, roadmap Phase 6)
# against the demand-driven inventory model: about half of stocked
# subcategory-Decembers sit over target.
TAXONOMY_COVERAGE_BASE_DAYS: dict[str, int] = {
    "Consumables": 105,
    "Softlines": 125,
    "Accessories": 125,
    "Media & Games": 125,
    "Electronics": 130,
    "Leisure & Hardlines": 130,
    "Home Durables": 145,
}
TAXONOMY_COVERAGE_LEAD_TIME_MULTIPLIER = 1
TAXONOMY_COVERAGE_ROUND_DAYS = 5

# TargetAssortmentSize = round(catalog ProductID count x
#   (TAXONOMY_ASSORTMENT_FACTOR_BASE + TAXONOMY_ASSORTMENT_FACTOR_PER_SCORE x score))
TAXONOMY_ASSORTMENT_FACTOR_BASE = 0.75
TAXONOMY_ASSORTMENT_FACTOR_PER_SCORE = 0.04


def _validate_product_taxonomy_policy() -> None:
    """Import-time checks for the taxonomy policy tables (fail loudly on bad edits)."""
    if set(PRODUCT_CATEGORY_POLICY) != set(range(1, 17)):
        raise ValidationError("defaults.PRODUCT_CATEGORY_POLICY must cover CategoryKey 1..16")
    points = 0
    for key, (role, target_gm, max_disc, pts, review) in PRODUCT_CATEGORY_POLICY.items():
        if role not in PRODUCT_CATEGORY_ROLES:
            raise ValidationError(f"PRODUCT_CATEGORY_POLICY[{key}]: unknown role {role!r}")
        if not 0.0 < target_gm < 1.0 or not 0.0 < max_disc < 0.5:
            raise ValidationError(f"PRODUCT_CATEGORY_POLICY[{key}]: rate out of range")
        if round(target_gm, 4) != target_gm or round(max_disc, 4) != max_disc:
            raise ValidationError(f"PRODUCT_CATEGORY_POLICY[{key}]: rates must have <= 4 decimals")
        if pts <= 0 or review <= 0:
            raise ValidationError(f"PRODUCT_CATEGORY_POLICY[{key}]: points and review days must be positive")
        points += pts
    if points != PRODUCT_CATEGORY_INVESTMENT_POINTS_TOTAL:
        raise ValidationError(
            f"PRODUCT_CATEGORY_POLICY InvestmentPoints sum to {points}, "
            f"expected {PRODUCT_CATEGORY_INVESTMENT_POINTS_TOTAL}"
        )
    if len(PRODUCT_SUBCATEGORY_POLICY) != 85:
        raise ValidationError("defaults.PRODUCT_SUBCATEGORY_POLICY must cover all 85 subcategories")
    for key, (cls, score, threshold, clearance) in PRODUCT_SUBCATEGORY_POLICY.items():
        if cls not in PRODUCT_MERCHANDISE_CLASSES:
            raise ValidationError(f"PRODUCT_SUBCATEGORY_POLICY[{key}]: unknown class {cls!r}")
        if not 1.0 <= score <= 10.0 or round(score, 1) != score:
            raise ValidationError(f"PRODUCT_SUBCATEGORY_POLICY[{key}]: score must be 1.0-10.0 with 1 dp")
        if not 0.0 < threshold < 1.0 or round(threshold, 4) != threshold:
            raise ValidationError(f"PRODUCT_SUBCATEGORY_POLICY[{key}]: invalid return threshold")
        if clearance <= 0:
            raise ValidationError(f"PRODUCT_SUBCATEGORY_POLICY[{key}]: clearance days must be positive")
    if set(TAXONOMY_COVERAGE_BASE_DAYS) != set(PRODUCT_MERCHANDISE_CLASSES):
        raise ValidationError("TAXONOMY_COVERAGE_BASE_DAYS must cover every merchandise class")


# =================================================================
# Supplier sectors and product certifications
# =================================================================

# FulfillmentType values that are sold but never held in a warehouse (suppliers
# ship drop-shipped orders). Such products have no inventory or reorder point.
NOT_STOCKED_FULFILLMENT = ("Digital", "DropShip", "Service")

PRODUCT_CERTIFICATIONS: tuple[str, ...] = ("CE", "UL", "ISO", "FDA")

# Supplier sector -> (certification odds in PRODUCT_CERTIFICATIONS order, subcategories).
# The rest of the odds is "None". Sector names appear in SupplierName.
SUPPLIER_SECTORS: dict[str, tuple[tuple[float, ...], tuple[str, ...]]] = {
    "Electronics": ((0.35, 0.30, 0.10, 0.0), (
        "MP4&MP3", "Recorder", "Radio", "Recording Pen", "Headphones", "Bluetooth Headphones",
        "Speakers", "Audio Accessories",
        "Televisions", "VCD & DVD", "Home Theater System", "Car Video", "TV & Video Accessories",
        "Laptops", "Netbooks", "Desktops", "Monitors", "Projectors & Screens",
        "Printers, Scanners & Fax", "Computer Setup & Service", "Computers Accessories",
        "Digital Cameras", "Digital SLR Cameras", "Film Cameras", "Camcorders",
        "Cameras & Camcorders Accessories",
        "Home & Office Phones", "Touch Screen Phones", "Smart phones & PDAs", "Cell phones Accessories",
    )),
    "Media": ((0.0, 0.0, 0.0, 0.0), ("Music CD", "Movie DVD", "Audio Books", "Download Games")),
    "Toys": ((0.50, 0.0, 0.10, 0.0), ("Boxed Games", "Games Accessories")),
    "Home": ((0.30, 0.45, 0.10, 0.0), (
        "Washers & Dryers", "Refrigerators", "Water Heaters", "Lamps", "Air Conditioners", "Fans",
    )),
    "Kitchen": ((0.30, 0.45, 0.10, 0.0), ("Microwaves", "Coffee Machines")),
    "Apparel": ((0.0, 0.0, 0.15, 0.0), (
        "T-Shirts & Tops", "Pants & Jeans", "Jackets & Coats", "Dresses & Skirts", "Activewear",
        "Footwear", "Fashion Accessories",
    )),
    "Foods": ((0.0, 0.0, 0.15, 0.60), (
        "Snacks & Confectionery", "Canned & Packaged Goods", "Condiments & Sauces", "Frozen Foods",
    )),
    "Beverages": ((0.0, 0.0, 0.15, 0.60), ("Beverages", "Coffee & Tea")),
    "Beauty": ((0.0, 0.0, 0.25, 0.35), ("Skincare", "Fragrances")),
    "Personal Care": ((0.0, 0.0, 0.20, 0.45), ("Haircare", "Oral Care")),
    "Pharma": ((0.0, 0.0, 0.15, 0.70), ("Vitamins & Supplements",)),
    "Furniture": ((0.05, 0.0, 0.25, 0.0), (
        "Living Room Furniture", "Bedroom Furniture", "Office Furniture", "Rugs & Carpets", "Home Décor",
    )),
    "Sports": ((0.25, 0.0, 0.15, 0.0), (
        "Fitness Equipment", "Camping & Hiking", "Cycling", "Water Sports", "Team Sports",
    )),
    "Stationery": ((0.05, 0.0, 0.20, 0.0), (
        "Paper & Notebooks", "Writing Instruments", "Desk Organizers", "Bags & Cases",
    )),
    "Garden": ((0.30, 0.20, 0.10, 0.0), (
        "Power Tools", "Hand Tools", "Outdoor Furniture", "Grills & BBQ", "Garden Care",
    )),
    "Automotive": ((0.25, 0.0, 0.35, 0.0), (
        "Car Care & Cleaning", "Interior Accessories", "Car Electronics", "Tires & Parts",
    )),
}

# Odds for a subcategory that no sector lists.
DEFAULT_CERTIFICATION_ODDS = (0.05, 0.0, 0.20, 0.0)

# Share of suppliers per sector; sectors with more brands get more suppliers.
SUPPLIER_SECTOR_WEIGHTS: dict[str, float] = {
    "Electronics": 0.24, "Media": 0.04, "Toys": 0.06, "Home": 0.06, "Kitchen": 0.04,
    "Apparel": 0.10, "Foods": 0.06, "Beverages": 0.04, "Beauty": 0.04, "Personal Care": 0.04,
    "Pharma": 0.03, "Furniture": 0.06, "Sports": 0.06, "Stationery": 0.05, "Garden": 0.04,
    "Automotive": 0.04,
}


def _validate_supplier_sectors() -> None:
    """Import-time checks for the supplier sector tables."""
    if set(SUPPLIER_SECTOR_WEIGHTS) != set(SUPPLIER_SECTORS) or abs(sum(SUPPLIER_SECTOR_WEIGHTS.values()) - 1.0) > 1e-9:
        raise ValidationError("defaults.SUPPLIER_SECTOR_WEIGHTS must cover every sector and sum to 1.0")
    names = [name for _, subcategories in SUPPLIER_SECTORS.values() for name in subcategories]
    if len(names) != len(set(names)):
        raise ValidationError("defaults.SUPPLIER_SECTORS lists a subcategory twice")
    for sector, (odds, _) in SUPPLIER_SECTORS.items():
        if len(odds) != len(PRODUCT_CERTIFICATIONS) or min(odds) < 0.0 or sum(odds) > 1.0:
            raise ValidationError(f"defaults.SUPPLIER_SECTORS[{sector!r}] has invalid certification odds {odds}")


_validate_product_taxonomy_policy()
_validate_supplier_sectors()
_validate_probability_arrays()
