"""Employee HR-column enrichment, identity-key validation, and integer casts.

``_enrich_employee_hr_columns`` adds the Contoso-like HR attributes (BirthDate,
MaritalStatus, contact info, compensation, vacation, status, department).
``_assert_identity_keys`` guards against silently coercing a corrupt NaN key to
0, and ``_finalize_employee_integer_cols`` forces the integer output dtypes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.exceptions import DimensionError
from src.defaults import (
    EMPLOYEE_ANNUAL_HOURS,
    EMPLOYEE_MAX_AGE,
    EMPLOYEE_ONLINE_REP_SALARY_BAND,
    EMPLOYEE_PAY_BY_COUNTRY,
    EMPLOYEE_PAY_COUNTRY_DEFAULT,
    EMPLOYEE_PAY_COUNTRY_EXPONENT,
    EMPLOYEE_PAY_TENURE_SHARE,
    EMPLOYEE_PAY_TENURE_YEARS,
    EMPLOYEE_SALARY_BAND_BY_LEVEL,
    EMPLOYEE_STAFF_HOURLY_BAND_BY_ROLE,
    EMPLOYEE_TERMINATION_REASON_LABELS,
    EMPLOYEE_TERMINATION_REASON_PROBS,
    ONLINE_SALES_REP_ROLE,
    STORE_MANAGER_FIRST,
)
from src.dimensions.employees.names import relative_names


def pay_countries(
    df: pd.DataFrame,
    stores: pd.DataFrame,
    country_by_geo: dict[int, str] | None,
) -> np.ndarray:
    """Country whose pay level applies to each employee.

    For district and regional managers that is the best-paid country of their
    area, so that they earn more than everyone who reports to them.
    """
    country = stores["GeographyKey"].map(
        lambda g: str((country_by_geo or {}).get(int(g), "")) if pd.notna(g) else ""
    )

    def best_paid(names: pd.Series) -> str:
        return min(names.unique(), key=lambda c: (
            -EMPLOYEE_PAY_BY_COUNTRY.get(c, EMPLOYEE_PAY_COUNTRY_DEFAULT), c,
        ))

    by_district = {int(k): best_paid(c) for k, c in country.groupby(stores["DistrictId"])}
    by_region = {int(k): best_paid(c) for k, c in country.groupby(stores["RegionId"])}

    def place(own: str, geo, district, region) -> str:
        if pd.notna(geo) or pd.isna(region):
            return own
        return by_district[int(district)] if pd.notna(district) else by_region[int(region)]

    return np.array([
        place(*row) for row in zip(
            df["_Country"], df["GeographyKey"], df["DistrictId"], df["RegionId"],
        )
    ], dtype=object)


def _enrich_employee_hr_columns(
    df: pd.DataFrame,
    rng: np.random.Generator,
    global_end: pd.Timestamp,
    email_domain: str = "contoso.com",
    primary_sales_role: str = "Sales Associate",
    people_pools=None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Adds Contoso-like HR columns.

    Assumes *df* already has: EmployeeKey, Title, OrgLevel, HireDate,
    TerminationDate, IsActive, and deterministic name columns. ``people_pools``
    supplies the names of emergency contacts.
    """
    n = len(df)
    if n == 0:
        return df

    hire = pd.to_datetime(df["HireDate"]).dt.normalize()
    org_level = df["OrgLevel"].astype(int).to_numpy()
    title = df["Title"].astype(str)

    # BirthDate: age-at-hire varies by level (staff younger, management older)
    age_mean = np.where(org_level >= 6, 27, np.where(org_level >= 5, 34, 42))
    ages = np.clip(rng.normal(loc=age_mean, scale=6.0, size=n), 18, 62).astype(int)
    # Nobody works past retirement age, however long ago they were hired.
    years_to_end = np.ceil((pd.Timestamp(global_end) - hire).dt.days.to_numpy() / 365.25).astype(int)
    ages = np.maximum(18, np.minimum(ages, EMPLOYEE_MAX_AGE - years_to_end))
    birth_year = hire.dt.year.to_numpy() - ages
    birth_month = rng.integers(1, 13, size=n)
    dim = (
        pd.to_datetime({"year": birth_year, "month": birth_month, "day": np.ones(n, dtype=int)})
        .dt.days_in_month.to_numpy()
    )
    birth_day = np.minimum((rng.random(n) * dim).astype(int) + 1, dim)
    df["BirthDate"] = pd.to_datetime(
        {"year": birth_year, "month": birth_month, "day": birth_day}
    ).dt.normalize()
    # Guarantee >= 18 years old at HireDate: birth_year is a whole-year
    # subtraction, so a row with age == 18 whose random (month, day) falls after
    # the hire's (month, day) would be only 17 at the hire date. Clamp such rows
    # to exactly 18-at-hire. Vectorized, NaT-safe, and consumes no RNG so every
    # subsequent random column stays byte-identical.
    _min_birth = hire - pd.DateOffset(years=18)
    df["BirthDate"] = df["BirthDate"].where(df["BirthDate"] <= _min_birth, _min_birth)

    is_married = rng.random(n) < np.clip((ages - 22) / 25.0, 0.05, 0.75)
    df["MaritalStatus"] = np.where(is_married, "M", "S").astype(object)

    # Email / Phone
    email_local = (
        df["FirstName"].str.lower().str.replace(r"[ ']", "", regex=True)
        + "."
        + df["LastName"].str.lower().str.replace(r"[ ']", "", regex=True)
        + "."
        + df["EmployeeKey"].astype("Int32").astype(str)
    )
    df["EmailAddress"] = (email_local + "@" + str(email_domain)).astype(str)

    phone_raw = rng.integers(0, 10, size=n * 10, dtype=np.uint8) + np.uint8(48)
    df["Phone"] = pd.Series(phone_raw.view("S10").astype("U10"), dtype="object")

    # Emergency contacts: the partner or a relative.
    if people_pools is not None:
        df["EmergencyContactName"] = relative_names(df, rng, people_pools, seed)
    else:
        pick = rng.integers(0, len(STORE_MANAGER_FIRST), size=n)
        own = STORE_MANAGER_FIRST[pick] == df["FirstName"].to_numpy(dtype=object)
        df["EmergencyContactName"] = (
            STORE_MANAGER_FIRST[(pick + own) % len(STORE_MANAGER_FIRST)] + " " + df["LastName"]
        )
    ec_raw = rng.integers(0, 10, size=n * 10, dtype=np.uint8) + np.uint8(48)
    df["EmergencyContactPhone"] = pd.Series(ec_raw.view("S10").astype("U10"), dtype="object")

    # Compensation in US dollars: BaseRate depends on org level, role, country and
    # years of service. Salaried levels (1–5) have an annual salary and BaseRate is
    # its hourly equivalent; store staff (level 6) have an hourly BaseRate. Within
    # a country, levels do not overlap (validated in defaults). See pay_countries
    # for managers of several countries.
    salaried = org_level <= 5
    df["SalariedFlag"] = salaried.astype(bool)
    df["PayFrequency"] = np.where(salaried, 1, 2).astype(np.int32)
    # Human-readable analytical contract for the legacy AdventureWorks-style
    # numeric code (1 = monthly, 2 = biweekly). Keep the code in the raw
    # operational table for compatibility, but publish this label in semantic
    # models and analytical SQL views.
    df["PayFrequencyLabel"] = np.where(
        salaried, "Monthly", "Biweekly",
    ).astype(object)

    def _band(lv: int, role: str) -> tuple[float, float]:
        if lv >= 6:
            return EMPLOYEE_STAFF_HOURLY_BAND_BY_ROLE.get(
                role, EMPLOYEE_STAFF_HOURLY_BAND_BY_ROLE["Sales Associate"],
            )
        lo, hi = (
            EMPLOYEE_ONLINE_REP_SALARY_BAND if role == ONLINE_SALES_REP_ROLE
            else EMPLOYEE_SALARY_BAND_BY_LEVEL.get(lv, EMPLOYEE_SALARY_BAND_BY_LEVEL[5])
        )
        return lo / EMPLOYEE_ANNUAL_HOURS, hi / EMPLOYEE_ANNUAL_HOURS

    band = np.array([_band(int(lv), t) for lv, t in zip(org_level, title)], dtype=np.float64)
    country = df["_PayCountry"] if "_PayCountry" in df.columns else ["United States"] * n
    local = np.array([
        EMPLOYEE_PAY_BY_COUNTRY.get(str(c), EMPLOYEE_PAY_COUNTRY_DEFAULT)
        ** EMPLOYEE_PAY_COUNTRY_EXPONENT.get(int(lv), 1.0)
        for c, lv in zip(country, org_level)
    ], dtype=np.float64)

    term = pd.to_datetime(df["TerminationDate"])
    tenure_end = term.where(term.notna(), global_end).dt.normalize()
    tenure_days = (tenure_end - hire).dt.days.clip(lower=0)
    service = np.minimum(tenure_days.to_numpy() / 365.0 / EMPLOYEE_PAY_TENURE_YEARS, 1.0)
    place = (
        (1.0 - EMPLOYEE_PAY_TENURE_SHARE) * rng.random(n) + EMPLOYEE_PAY_TENURE_SHARE * service
    )
    df["BaseRate"] = (
        (band[:, 0] + place * (band[:, 1] - band[:, 0])) * local
    ).round(2).astype(np.float64)

    # VacationHours: tenure-based. Accrual stops at termination — a terminated
    # employee (e.g. a store closure) does not keep banking vacation through the
    # end of the dataset window. Active employees accrue to global_end.
    fte = pd.to_numeric(
        df.get("FTE", pd.Series(1.0, index=df.index)), errors="coerce"
    ).fillna(1.0).clip(lower=0.0, upper=1.0).to_numpy(dtype=np.float64)
    base_vac = (
        np.where(salaried, 80, 40)
        + tenure_days / 365.0 * np.where(salaried, 6.0, 3.0)
    ) * fte
    df["VacationHours"] = np.clip(
        base_vac + rng.normal(0, 10, size=n) * fte, 0, 240,
    ).round(0).astype(np.int32)

    # Status
    df["Status"] = np.where(
        df["IsActive"].astype(int) == 1, "Active", "Terminated",
    ).astype(object)

    # TerminationReason (only for terminated employees)
    # Preserve reasons already set by store closures; assign a random reason for the rest
    term_mask = df["TerminationDate"].notna() & (df["IsActive"].astype(int) == 0)
    if "TerminationReason" not in df.columns:
        df["TerminationReason"] = pd.array([pd.NA] * len(df), dtype="object")
    needs_reason = term_mask & df["TerminationReason"].isna()
    n_needs = int(needs_reason.sum())
    if n_needs > 0:
        reasons = rng.choice(
            EMPLOYEE_TERMINATION_REASON_LABELS,
            size=n_needs,
            p=EMPLOYEE_TERMINATION_REASON_PROBS,
        )
        df.loc[needs_reason, "TerminationReason"] = reasons

    # IsSalesperson
    df["IsSalesperson"] = title.isin([primary_sales_role, ONLINE_SALES_REP_ROLE]).astype(bool)

    # DepartmentName
    dept = np.where(
        title.isin([primary_sales_role, "Store Manager"]),
        "Sales",
        np.where(
            title.isin([ONLINE_SALES_REP_ROLE]),
            "Online Sales",
            np.where(
                title.isin(["Cashier"]),
                "Store Operations",
                np.where(
                    title.isin(["Stock Associate"]),
                    "Inventory",
                    np.where(
                        title.isin(["Customer Support"]),
                        "Customer Service",
                        np.where(
                            title.isin(["Fulfillment Associate"]),
                            "Fulfillment",
                            "Corporate",
                        ),
                    ),
                ),
            ),
        ),
    )
    df["DepartmentName"] = pd.Series(dept, dtype="object")

    return df


def _assert_identity_keys(df: pd.DataFrame) -> None:
    """Raise on a NaN identity key rather than silently coercing it to 0.

    A null ``EmployeeKey`` or (for store-level rows) ``HomeStoreKey`` indicates
    upstream corruption; ``fillna(0)`` would hide it behind a duplicate 0 key
    and break every key-band decode and FK join. Corporate/region/district
    rows (``OrgUnitType != "Store"``) legitimately have no home store.
    """
    if df.empty:
        return
    ek = pd.to_numeric(df["EmployeeKey"], errors="coerce")
    if ek.isna().any():
        raise DimensionError(
            f"{int(ek.isna().sum())} employee row(s) have a null/non-numeric "
            "EmployeeKey; an identity key cannot be NaN (upstream corruption). "
            "Refusing to coerce to 0."
        )
    if "OrgUnitType" in df.columns and "HomeStoreKey" in df.columns:
        store_row = df["OrgUnitType"].astype(str) == "Store"
        bad_sk = store_row & pd.to_numeric(df["HomeStoreKey"], errors="coerce").isna()
        if bad_sk.any():
            raise DimensionError(
                f"{int(bad_sk.sum())} store-level employee row(s) have a "
                "null/non-numeric HomeStoreKey; a store employee must reference a "
                "concrete store. Refusing to coerce to 0."
            )


def _finalize_employee_integer_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Force specific columns to integer types in parquet output.

    Power BI / Power Query sometimes infers decimal types when a column
    contains nulls.  ParentEmployeeKey stays nullable for DAX ``PATH()``
    semantics; other columns use 0 for corporate-level rows.
    """
    if df.empty:
        return df

    def _to_int(col: str, dtype) -> None:
        if col not in df.columns:
            return
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(np.int32)
        s = pd.to_numeric(s, errors="coerce")
        df[col] = s.fillna(0).astype(dtype)

    _to_int("EmployeeKey", np.int32)
    if "ParentEmployeeKey" in df.columns:
        df["ParentEmployeeKey"] = pd.to_numeric(
            df["ParentEmployeeKey"], errors="coerce",
        ).astype("Int32")
    _to_int("OrgLevel", np.int32)
    _to_int("IsSalesperson", bool)
    _to_int("SalariedFlag", bool)
    _to_int("IsActive", bool)
    for col in ("RegionId", "DistrictId", "HomeStoreKey", "GeographyKey"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int32")
    _to_int("PayFrequency", np.int32)

    return df
