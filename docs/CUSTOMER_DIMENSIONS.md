# Customer identity, history and analytics

## Identity and random streams

Customers.CustomerID is the durable person/organization identity. CustomerKey
identifies a version. SCD2 intervals are inclusive, ordered, non-overlapping,
with exactly one current version per entity. Count entities using CustomerID
and join sales using CustomerKey. Geography, income, marital status, children, home
ownership and loyalty tier on Customers are historical attributes. Names, DOB,
gender, acquisition channel and lifecycle are entity attributes carried across
versions.

At 200,000 customers and above, population size determines the logical partitions
and their distinct random streams. One worker schedules the same partitions
serially. Below that threshold generation uses an unpartitioned stream. Changing
population size may change values. Seed precedence is customers.override.seed,
customers.seed, defaults.seed, then 42. With defaults.random enabled, the
coordinator resolves one run seed before deriving the worker seeds.

## Names, titles and contact details

People's names fit their country. `data/name_pools/people/names_by_language.csv`
holds first and last names for 14 languages, and `NAME_LANGUAGES_BY_COUNTRY` in
`src/defaults.py` gives the languages of each country with their shares (Canada:
English, French and some Chinese names). Countries that are not listed, such as
India, use the regional lists in the same folder. Employees and store managers
get their names the same way.

The title is Dr for 45% of people with a PhD and 2% with a Masters degree.
Everyone else is Mr, Mrs (married women) or Ms.

PreferredContactMethod is a channel the person agreed to: Email, SMS and Phone
need the matching consent flag, Mail needs none. Most people without any
consent have the value "None".

## Customers from before the data

Part of the customers exist when the data begins: 30% with the default trend, all
of them with `stagnation`. They joined in the years before it, so their
CustomerStartDate is earlier than defaults.dates.start, by up to 12 to 60 months
depending on the trend. The others join during the data. Nobody in the table left
before the data began.

With SCD2, history is recorded from the first day of the data. The first version of
an earlier customer starts on their CustomerStartDate and has no life events before
the data. `customers.first_year_pct` replaces the share of the trend.

## Companies

OrganizationProfile describes companies that could exist:

- FoundedYear is before the year the company became a customer.
- AnnualRevenue follows the number of employees, with a median of about USD
  170,000 per employee in the United States, scaled by region like incomes.
- CreditRating runs from AAA (best) down. Larger and older companies rate better.
- SatisfactionTier falls as the risk of losing the customer rises.
- HeadquarterCountry is the customer's own country, except for 20% of Large and
  Enterprise companies.
- The company name ends in a legal form of its country, such as GmbH or Pty Ltd.

## Profiles are end-of-window snapshots

CustomerProfile and OrganizationProfile include CustomerID and ProfileAsOfDate
(defaults.dates.end). They repeat each entity's snapshot once per CustomerKey,
keeping the existing one-to-one SQL/Power BI relationships lossless for historical
sales. Education, occupation, engagement and credit describe the end of the
window. Selecting a profile occupation or CurrentCity slices historical
purchases of entities with that end-window attribute. Use Customers.GeographyKey
for transaction-version geography.

Snapshot amounts, balances and responses are non-additive across versions.
Deduplicate CustomerID before aggregating. PBIP columns default to no automatic
summation. `src.tools.customer_analytics.aggregate_nps` deduplicates entities,
excludes missing responses, and returns percentage promoters (9–10) minus
percentage detractors (0–6). Scores 7–8 are passive. RecommendationScore stores
the individual 0–10 response used to calculate aggregate NPS.

CurrentCity and TimeZone use each entity's current geography, including on
profile rows linked to historical CustomerKeys. TimeZone conforms to
Geography.Timezone, falling back to UTC for missing metadata. Language sampling
uses country-specific pools with English as the fallback. Preferences can persist
after relocation. UrbanRural is a simulated settlement class, and
EstimatedStoreAccessDistanceKm samples a distance range based on that class.
PhoneNumber intentionally remains a synthetic 10-digit national display string
without an international prefix or a dialability claim. PostalCode follows the
country's format and is refreshed on moves.

## Households and personal events

household_pct targets the fraction of **individual people**, including heads,
partners and adult dependents, in multi-person households. Organizations are
standalone with null roles. Zero creates no multi-person households. Feasible
targets approach the rounded target within one person. Age and partner
constraints can make targets infeasible. Logs report requested and achieved
membership. NumberOfChildren describes the family, while registered dependent
rows represent adult customers only. Members can acquire accounts at different
times, so a household head may join the customer dataset after another member.

Households share geography, home address, postal code and coordinates. Couples
also share NumberOfChildren and HomeOwnership, and husbands are about 2.5 years
older on average. Whether a couple shares a last name depends on the country:
common in the United States or Japan, rare in Spain or China. Dependents are
unmarried, have no children, carry a parent's last name and are 18 to 24 years
old, with parents of a matching age. NumberOfChildren of a couple fits the age of
the younger partner, with at most one child at 22 and two at 24.

With SCD2, the life events of one member count for the family:

- A child is born to both partners. Women have children up to age 44, men up to 49.
- A move or home purchase by a partner counts for everyone in the household.
- Everyone who moves to another country gets a new WorkAddress of their own.
- A divorce ends the marriage of both. One partner moves out with a new
  HouseholdKey, and the other stays and becomes Head if needed.
- A dependent who moves or marries leaves with a new HouseholdKey. The person they
  marry need not be a customer. They rent their first home.

Those who stay keep their HouseholdKey. Nobody rejoins a household they left. A
partner who becomes a customer after such an event starts with its result, for
example as Divorced. Students, retired and unemployed people get no raises, and
nobody starts a marriage after age 75.

Every version differs from the one before it. scd2.max_versions caps the events
drawn per person. Events of other family members can take the total above this
cap. Personal history stops at CustomerEndDate, like sales and subscriptions: no
version starts after a customer left, also not when the rest of the family moves
later. The last version stays current with the details known when they left, so
household members compare only among those who are still customers on a day.

## Referral links

Customers.ReferredByCustomerID holds the CustomerID of the customer who referred
this one. It is set only for individuals whose CustomerProfile.ReferralSource
names a person (Friend, Family or Colleague), and it is the same on every SCD2
version of the referee. ReferralSource names a person exactly when the customer's
acquisition channel is Referral. It is null for organizations, for ReferralSource "None",
and when no earlier customer qualifies, such as the first customers in a country.

The referrer is an individual who became a customer strictly before the referee
and had not churned by the referee's CustomerStartDate. Every link therefore
points to an earlier start date, so the links form a forest of referral trees
with no cycles. A Family referral prefers a qualifying member of the referee's
household. Other referrals draw from the same country, weighted by
CustomerBaseWeight, so engaged customers refer more people. Household and country
are compared as of the referee's CustomerStartDate, so with SCD2 enabled a referrer
who had already moved away or left the household does not match. The links use
their own random stream, so they do not change any other column.

The link targets CustomerID, the durable entity key. CustomerID is not unique
when customers.scd2 is enabled, so the SQL bundle does not declare a foreign key,
and the Power BI model has no relationship for it. The PostgreSQL bundle indexes
the column. The SQL Server bundle does not; add an index there if you need one.

Walk a referral chain with a recursive CTE over current versions. In SQL Server:

```sql
WITH chain AS (
    SELECT CustomerID, ReferredByCustomerID, 0 AS Depth
    FROM Customers WHERE IsCurrent = 1 AND ReferredByCustomerID IS NULL
    UNION ALL
    SELECT c.CustomerID, c.ReferredByCustomerID, chain.Depth + 1
    FROM Customers AS c
    JOIN chain ON c.ReferredByCustomerID = chain.CustomerID
    WHERE c.IsCurrent = 1
)
SELECT Depth, COUNT(*) AS Customers FROM chain GROUP BY Depth ORDER BY Depth;
```

PostgreSQL needs the RECURSIVE keyword, and IsCurrent is a boolean there. This
version is for the default PascalCase import, which needs quoted names:

```sql
WITH RECURSIVE chain AS (
    SELECT "CustomerID", "ReferredByCustomerID", 0 AS depth
    FROM "Customers" WHERE "IsCurrent" AND "ReferredByCustomerID" IS NULL
    UNION ALL
    SELECT c."CustomerID", c."ReferredByCustomerID", chain.depth + 1
    FROM "Customers" AS c
    JOIN chain ON c."ReferredByCustomerID" = chain."CustomerID"
    WHERE c."IsCurrent"
)
SELECT depth, COUNT(*) AS customers FROM chain GROUP BY depth ORDER BY depth;
```

In DAX, `PATH ( Customer[CustomerID], Customer[ReferredByCustomerID] )` needs
CustomerID to be unique. That holds with SCD2 disabled (the default). With SCD2
enabled, build the path on a table with one row per CustomerID, such as the
current versions.

## Temporal profiles and demographics

Individuals must be adults at acquisition. Sampled DOB is bounded to the calendar
date 18 years before acquisition. Age bands, education, occupation, credit, risk,
tenure and simulated balances use dataset end. Long histories can therefore have
end-window ages above the original sampled age maximum. Occupation remains an
end-window attribute, while income and marital changes are versioned.
Age bands use completed calendar years. Feb 29 birthdays use Feb 28 in a
non-leap reference year, consistent with calendar-year DOB offsets.

Student, Retired and Unemployed states have age-conditioned probabilities,
education-conditioned student propensity and distinct income distributions.
Older people can remain employed. Non-employment income can fall below the
full-time salary floor. Dependent income uses an upper limit and can fall below
the full-time floor. IncomeGroup follows generated income.

LastWebVisitDate represents registered engagement in the last 180 days of the
eligible customer lifecycle. Wishlist pre-browse behavior has a separate
contract. MemberSinceDate falls
between acquisition and the earlier of churn/dataset end.

## Estimates and observed activity

These physical column renames distinguish estimates/simulation from observations.
Use this mapping when updating downstream reports.

| Previous name | New name | Meaning |
|---|---|---|
| DistanceToNearestStoreKm | EstimatedStoreAccessDistanceKm | Synthetic accessibility distance |
| AnnualSpendBucket | EstimatedAnnualSpendBucket | Spending propensity bucket |
| RewardPointsBalance | SimulatedRewardPointsBalance | Balance without a points ledger |
| AvgOrderFrequencyDays | EstimatedOrderFrequencyDays | Latent frequency estimate |
| CustomerLifetimeValue | EstimatedCustomerValueUSD | Heuristic value based on income, demand weight and tenure |
| NPS | RecommendationScore | Individual recommendation response |
| OrganizationProfile.AvgOrderValueUSD | EstimatedAvgOrderValueUSD | Synthetic order-value estimate |

Personal YearlyIncome, organization AnnualRevenue and both monetary estimates
use a common **USD-equivalent synthetic scale**, with regional purchasing-power
adjustments. IncomeGroup thresholds use the same scale. Reward balances use
points as their unit.

Run this command to create an observed customer activity summary.

```powershell
.venv/Scripts/python.exe scripts/customer_activity.py "<packaged dataset>" --start 2021-01-01 --as-of 2025-12-31 --output "<new summary>.parquet"
```

The tool reads CSV, Parquet or Delta flat sales, or joins order header/detail if
flat sales are absent. In `both` mode it reads flat sales only. The tool reads
inputs and writes to a new output path. You can import that file separately into
your reporting model. Exact distinct-order tracking uses memory proportional to
distinct orders. Split-order input also holds header keys in memory.

Summary grain is **CustomerID + transaction CurrencyKey**, with a null-currency
zero-purchase row for entities without activity. Each amount uses its original
transaction currency. The observation window is
inclusive. ObservedRevenue is NetPrice × Quantity, net of discounts and **before
returns**. Distinct OrderNumber is counted across batches and customer versions.
Missing order identifiers produce null order metrics, never line-count proxies.
Recency is days from last purchase to as-of. Frequency is days between first and
last purchase divided by distinct orders minus one. Single-order frequency is
null. Realized AOV is revenue divided by distinct orders. Zero purchasers have
zero revenue and order count, with null recency, frequency and AOV.

## Subscriptions

CustomerSubscriptions is lifetime entity billing generated once from the current
customer row, keyed to its CustomerKey. Period dates, subscription identities,
prices and billing sequences are neither split nor duplicated across versions.
Attribute slicing uses current customer attributes even for past billing.
Only plans with Plans.HasFreeTrial can start with a trial, and
`subscriptions.trial_rate` is the share of their subscriptions that do.

Most plans were launched before the data, the others during its first year.
Customers from before the data can have subscriptions from that time. Their rows
begin on the first day of the data, and subscriptions that ended earlier are left out.

Plans fit the customer type. Only companies take Dropbox Business and Microsoft 365
Business. Their other choices are LinkedIn Learning, NordVPN and the NYT plans.
People choose from all plans except the two business ones.

The generated `vw_CustomerSubscriptionsByCurrentAttributes` view (unprefixed in
a custom view schema) names that policy and exposes CustomerID,
CurrentGeographyKey, CurrentYearlyIncome and CurrentMaritalStatus. Existing PBIP
subscription relationships use the same current-attribute policy.

## Migration

A raised customer cache version forces regeneration on the next normal dimension run.
Seed and date defaults now participate in the version key. Existing dimension cascades
and upstream customer-file signatures invalidate dependent caches. Profile
schemas and all source-backed CSV/Parquet PBIP variants include CustomerID and
ProfileAsOfDate and use the renamed columns. SQL DDL uses the updated schema
registry. Profile primary/foreign keys remain CustomerKey. SCD2 adds profile
rows for historical keys of the same entity.

Generate dimensions and facts together so customer version keys match sales and
subscriptions. Use each older package with its original model. This migration
covers the source-backed PBIP templates. The binary standalone PBIT templates
still use the previous schema. Random streams, household participation, DOB and
occupation changes intentionally alter newly generated customer and sales
fingerprints.

## Verification

`tests/test_customer_realism.py` checks names, titles, contact details, families,
life events and companies, for populations generated in one stream and in chunks.

The customer regression tests compare 199,999 and 200,000 customer runs across
one, two and three workers. They also exercise the parallel SCD2 worker with
12,000 customers. The SCD2 oracle checks household addresses and version
intervals at each effective-date boundary. The activity tests cover CSV,
Parquet and Delta for flat, split and combined order output.

An isolated CLI run reconciled a packaged fixture with 12,000 sales lines,
4,000 customer entities and six currencies. The output had 7,613 rows at the
customer and currency grain. Revenue and distinct order counts matched direct
aggregations of the input facts by currency.

The changed customer lifecycle and demographic draws affect all 15 cells in
the five sales fingerprint fixtures. The SCD2 fixture also uses revised customer
version keys. The sales baseline was regenerated with `REGEN_SALES_SNAPSHOT=1`
and the standard fingerprint assertions remain in the suite.

```powershell
.venv/Scripts/python.exe -m pytest tests/test_customer_semantics.py tests/test_dimensions.py -k 'not threshold' -q
.venv/Scripts/python.exe -m pytest tests/test_sales_snapshot.py -q
.venv/Scripts/python.exe -m pytest -q -ra --deselect=tests/test_store_cluster_snapshot.py::test_golden_fingerprint
```

The store cluster fingerprint test differs for Employees and EmployeeStoreAssignments
in both workforce fixtures. The same four mismatches reproduced in an isolated
archive of committed HEAD `7e2376a` using `tests/test_store_cluster_snapshot.py -k
golden -q`. The final command excludes only that case. It finished with 2,884
passing tests and two skips for POSIX process signaling on Windows. This includes
39 customer regression cases and the updated sales fingerprint checks.

SQL checks cover generated statements and joins on fixture data. PBIP checks
cover profile columns and relationships in all six source-backed variants.
Live refresh and database import remain separate integration checks.
