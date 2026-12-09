# SQL Server Import

Load a CSV-format generated dataset into SQL Server in one step. The import script reads the SQL scripts that were generated alongside the CSVs (`sql/sqlserver/schema/`, `sql/sqlserver/load/`, `sql/sqlserver/indexes/`) and executes them with configurable parallelism, constraint handling, and post-load verification.

> Available only for `--format csv` runs. Parquet and Delta outputs do not generate SQL bootstrap scripts.

`uv sync` installs the required Python driver (`pyodbc`) by default. The machine
running the importer also needs Microsoft ODBC Driver 17 or 18 for SQL Server;
that system driver is installed separately from Python dependencies.

> If the target database already exists, the import aborts. Use a fresh database name per run, or drop the database first.

---

## Quick recipes

### Fast load, Windows Authentication (recommended for SSAS / Power BI)
```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\2026-03-26 06_40_28 PM Customers 29K Sales 1M CSV" `
  -Server "YOURSERVER\SQL2022" `
  -Database Sales1M `
  -TrustedConnection `
  -ApplyCCI $true `
  -DropPKBeforeLoad $true `
  -RestorePKAfterLoad $true `
  -LoadWorkers 8 `
  -Verify
```

### SQL Authentication
`-Password` is a `SecureString`, so read it into a variable first (it is never
placed on the command line — it is forwarded to the importer via the
`SYNDATA_DB_PASSWORD` environment variable):
```powershell
$pwd = Read-Host -AsSecureString "SQL password"
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -Server "YOURSERVER\SQL2022" `
  -Database ContosoSales `
  -User sa `
  -Password $pwd
```

> SQL Authentication requires Mixed Mode to be enabled on the SQL Server instance.

### Defensive load (reject duplicate keys as they land)
```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -Server "YOURSERVER\SQL2022" `
  -Database SalesDebug `
  -TrustedConnection
```
No PK flags = primary keys stay active during load, so duplicates stop it at once. Foreign keys and value rules are checked right after the load (see [Constraint checks](#constraint-checks)).

### Smallest possible final database (no PKs/FKs after load)
```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -Server "YOURSERVER\SQL2022" `
  -Database SalesAnalytics `
  -TrustedConnection `
  -ApplyCCI $true `
  -DropPKBeforeLoad $true `
  -LoadWorkers 8 `
  -Verify
```
Notice the missing `-RestorePKAfterLoad $true` — constraints stay dropped. CCI alone is enough for analytical workloads.

### Fast load + provision a tabular login for Power BI
```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -Server "YOURSERVER\SQL2022" `
  -Database SalesPBI `
  -TrustedConnection `
  -ApplyCCI $true `
  -DropPKBeforeLoad $true `
  -RestorePKAfterLoad $true `
  -LoadWorkers 8 `
  -Verify `
  -ProvisionTabularUser `
  -TabularLogin tabular_user
```
See [tabular-user.md](./tabular-user.md) for password-handling modes.

### Iterating quickly while debugging generator changes
```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -Server "YOURSERVER\SQL2022" `
  -Database SalesIterate `
  -TrustedConnection `
  -LoadWorkers 4
```
No CCI (skip the expensive index build), constraints active (catch generator bugs at load time), moderate parallelism.

### Importing the same run into multiple databases
```powershell
# Same RunPath, different database names — useful for A/B testing query patterns
.\scripts\run_sql_server_import.ps1 -RunPath ".\generated_datasets\<run>" -Server "SRV\SQL" -Database Sales_NoCCI -TrustedConnection
.\scripts\run_sql_server_import.ps1 -RunPath ".\generated_datasets\<run>" -Server "SRV\SQL" -Database Sales_CCI    -TrustedConnection -ApplyCCI $true -DropPKBeforeLoad $true -RestorePKAfterLoad $true
```

### Conservative load on an HDD-backed instance
```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -Server "YOURSERVER\SQL2022" `
  -Database SalesHDD `
  -TrustedConnection `
  -LoadWorkers 2
```
On spinning disks, parallel workers cause seek thrashing. Use 2 workers max.

### Maximum-throughput load on a beefy NVMe box
```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -Server "BEEFY\SQL2022" `
  -Database SalesBig `
  -TrustedConnection `
  -ApplyCCI $true `
  -DropPKBeforeLoad $true `
  -RestorePKAfterLoad $true `
  -LoadWorkers 12 `
  -Verify
```

---

## Full flag reference

| Flag | Description |
|---|---|
| `-RunPath` | Path to the generated dataset folder (the one with `dimensions/`, `facts/`, `sql/`) |
| `-Server` | SQL Server instance, e.g. `SERVERNAME\SQL2022` |
| `-Database` | Target database name. Must not exist yet; the import creates it. |
| `-TrustedConnection` | Use Windows Authentication |
| `-User` / `-Password` | SQL Authentication credentials (alternative to `-TrustedConnection`). `-Password` is a `SecureString` (use `Read-Host -AsSecureString`) |
| `-ApplyCCI $true` | Create clustered columnstore indexes on fact tables after load |
| `-DropPKBeforeLoad $true` | Drop PKs and FKs **before** the data load. Removes per-row validation overhead. Definitions saved to `[admin].[_PK_Backup]`. |
| `-RestorePKAfterLoad $true` | Restore PKs and FKs from `[admin].[_PK_Backup]` after load (and after CCI apply). Requires `-DropPKBeforeLoad $true`. Cannot be combined with `-DropPK $true`. |
| `-DropPK $true` | Drop PKs and FKs **after** load (analytics-only end state, smallest DB). Keeps constraints active during the load. |
| `-ServerDataPath` | The `-RunPath` folder as SQL Server sees it, when it runs in a container or on another machine. See [Which files are loaded](#which-files-are-loaded). |
| `-OdbcDriver` | ODBC driver to connect with (default `ODBC Driver 17 for SQL Server`), e.g. `ODBC Driver 18 for SQL Server`. |
| `-TrustServerCertificate` | Accept the server's certificate without checking it. Needed for a SQL Server container with ODBC Driver 18, which encrypts the connection and refuses the container's self-signed certificate. Use it only for a server you trust, such as one on your own computer. In the web wizard: **Trust the server certificate**. |
| `-LoadWorkers <N>` | Parallel `BULK INSERT` worker count for multi-chunk fact tables (default `4`). Each worker holds its own pyodbc connection. |
| `-Verify` | Run post-import data integrity checks (executes `verify.RunAll`) |
| `-IdentifierCase` | `pascal` (default) or `snake`. `pascal` runs the PascalCase scripts packaged with the run. `snake` re-renders the DDL/constraints/views/indexes/load in `lower_snake_case` from the run's config before importing (cosmetic on case-insensitive SQL Server; the CSV data files are never touched). `snake` skips the PascalCase-only verification diagnostics, so it pairs with `-Verify` as a no-op. Runs generated before `config/sql_generation.json` existed re-render from the packaged `config.yaml` and warn if the run used CLI overrides (e.g. `--sales-rows`) at generation. |
| `-ProvisionTabularUser` | After import, ensure a SQL login + DB user exists with `DB_OWNER`. See [tabular-user.md](./tabular-user.md). |
| `-TabularLogin` | Login name for the tabular user (default: `tabular_user`) |
| `-TabularPassword` | `SecureString` password for the tabular user |
| `-PythonExe` | Python interpreter to invoke. Defaults to the repo's `.venv` (no activation needed), then `python` on `PATH`. |

---

## Pick the right flag combination for your end-state

| Goal | Flags | Notes |
|---|---|---|
| **Fast load + PKs/FKs intact + CCI** (recommended for SSAS / Power BI) | `-ApplyCCI $true -DropPKBeforeLoad $true -RestorePKAfterLoad $true -LoadWorkers 8` | Fastest end-to-end. Pre-drops constraints, parallel-loads heaps, applies CCI, re-adds PKs/FKs. |
| **Fast load, analytics-only, smallest DB** | `-ApplyCCI $true -DropPKBeforeLoad $true -LoadWorkers 8` | Same fast load, but PKs/FKs stay dropped. Smallest final size. Can be restored later with `EXEC [admin].[ManagePrimaryKeys] @Action = 'RESTORE'`. |
| **Safe load with row-by-row constraint validation** | (no PK flags) | Default behavior. PKs/FKs validated as data arrives. Slowest at scale, but defensive. |
| **Defensive load + analytics-only end state** | `-ApplyCCI $true -DropPK $true` | Validates every row against PKs/FKs as it loads, then drops constraints for a small final DB. Use when CSVs are untrusted (manually edited, debugging generator changes, third-party data) — fails immediately on duplicates or orphan FKs instead of late at the restore step. Trades load speed for early-failure feedback. |
| **Iterating on generator changes** | `-ApplyCCI $false` (default), no PK flags | Skip CCI build to shorten iteration loop. Constraint validation catches generator bugs early. |

For a 200M-row Sales fact table on a typical NVMe box with 8 cores, the fast-load preset cuts total import time from ~25 min (default behavior) to **~10 min** end-to-end. The biggest contributor is dropping FKs before load — Sales has 11 FK constraints, each adding per-row dimension lookups during `BULK INSERT`.

---

## Why `-DropPKBeforeLoad $true` is faster than `-DropPK $true`

`-DropPK $true` drops constraints **after** the load. During the load, SQL Server still maintains every primary key index, and parallel loads into one table wait for each other. `BULK INSERT` itself skips foreign keys; the importer checks them after the load.

`-DropPKBeforeLoad $true` drops constraints **before** the load, turning each target table into a heap with no FK relationships. `BULK INSERT` then runs at raw write speed. The restore step (`-RestorePKAfterLoad $true`) re-adds PKs and FKs from `[admin].[_PK_Backup]` after the data is in place — at this point SQL Server can validate against fully-populated tables in bulk, which is much faster than maintaining the indexes row by row.

The trade-off: if the data has bad rows (duplicates, orphan FKs), you find out at restore time rather than load time. For trusted generator output this is fine. For untrusted/edited CSVs, prefer the defensive variant.

---

## Constraint checks

`BULK INSERT` does not check foreign keys or CHECK constraints and leaves them "not trusted", which also stops the optimizer from using them. After loading, the importer checks every one of them, so they end up trusted. With `-RestorePKAfterLoad $true`, restoring the keys checks them.

If a key or rule does not hold, or a key cannot be restored, the import still runs the remaining steps, then fails with exit code 1 and names each one. The rows stay in the database so you can investigate. Definitions of keys that were not restored stay in `[admin].[_PK_Backup]`.

---

## Which files are loaded

The importer loads the CSV files inside the folder given as `-RunPath`, even when the dataset was moved or copied after generation. If one is missing, it stops before creating the database.

SQL Server opens the files itself. If it runs in a container or on another machine, it needs the same folder too, usually under a different path. Give that path as `-ServerDataPath` (in the web wizard: **Dataset folder on the server**, under the advanced options):

```powershell
.\scripts\run_sql_server_import.ps1 `
  -RunPath ".\generated_datasets\<your-run-folder>" `
  -ServerDataPath "/data/<your-run-folder>" `
  -Server "localhost,1433" `
  -Database Sales `
  -User sa -Password $pwd `
  -OdbcDriver "ODBC Driver 18 for SQL Server" -TrustServerCertificate
```

This example fits a SQL Server 2025 container (image `mcr.microsoft.com/mssql/server:2025-latest`) started with `-v "<repo>\generated_datasets:/data"`. `-TrustServerCertificate` is needed with ODBC Driver 18, because the container's certificate is self-signed; Driver 17 does not check it by default. Paths you edited in the load scripts are not used; this option replaces them.

The importer still checks the files under `-RunPath`, while SQL Server loads the ones under `-ServerDataPath`, so both must hold the same files. Copy them unchanged: the CSV files end their lines with a line feed only, and a copy that turns that into Windows line endings cannot be loaded (see Troubleshooting). The `SQL Server for Linux import` workflow (`.github/workflows/sql-server-linux-import.yml`) tests this on GitHub: it generates a small dataset, starts SQL Server 2025 for Linux in a container with the datasets mounted at `/data`, imports with ODBC Driver 18 and `--trust-server-certificate`, and then runs `scripts/sql/check_sql_server_import.py`. That script compares every table's rows with its CSV files, looks up the names with accents or symbols to see that they loaded unchanged, and fails on any failed verification check. It runs when the import code changes, or by hand from the Actions tab.

### SQL Server for Linux needs version 2025

The CSV files are UTF-8. On Windows the load scripts say so with `CODEPAGE = '65001'`, but SQL Server for Linux refuses that option. SQL Server 2025 for Linux reads the files correctly without it, so the importer leaves it out there. SQL Server 2017, 2019 and 2022 for Linux cannot read UTF-8 text into the `NVARCHAR` columns at all: names such as `Nestlé` or symbols such as `₹` load garbled, whatever the collation. The importer therefore stops before creating the database on those versions and asks for SQL Server 2025, for example the container image `mcr.microsoft.com/mssql/server:2025-latest`.

If you run the packaged load scripts by hand on SQL Server 2025 for Linux, remove the `CODEPAGE = '65001',` lines first.

If you run the packaged `sql/sqlserver/load` scripts by hand instead, they still hold the original folder's absolute paths.

---

## Worker tuning

The default `-LoadWorkers 4` is conservative. Practical guidance:

| Storage / cores | Recommended `-LoadWorkers` |
|---|---|
| HDD, any core count | 2 — disk seeks dominate, parallelism hurts |
| SATA SSD, 4–8 cores | 4 |
| NVMe, 8+ cores | 8 |
| NVMe, 16+ cores, dedicated SQL box | 8–12 (diminishing returns past ~8) |

Each worker holds its own pyodbc connection. Past ~8 workers on a single NVMe device, contention on the transaction log usually outweighs parallelism gains.

---

## Manual constraint recovery

Constraints saved to `[admin].[_PK_Backup]` by `-DropPKBeforeLoad $true` can be restored at any time without re-importing:

```sql
EXEC [admin].[ManagePrimaryKeys] @Action = 'RESTORE'
```

Other actions on the same procedure:

| `@Action` | Effect |
|---|---|
| `BACKUP` | Save current PK/FK definitions to `[admin].[_PK_Backup]` |
| `DROP` | Drop all PKs and FKs (use `BACKUP` first if you want to restore later) |
| `RESTORE` | Re-create PKs and FKs from `[admin].[_PK_Backup]` |
| `RECREATE` | `DROP` then `RESTORE` (resets constraints to backed-up state) |

---

## Provisioning a tabular user

For SSAS Tabular / Power BI usage, a dedicated SQL login is usually expected. The import script can create one for you with `-ProvisionTabularUser`. See [tabular-user.md](./tabular-user.md) for full coverage.

---

## Post-import stored procedures

The import generates stored procedures in the `admin` and `verify` schemas for ongoing management and validation. See [post-import-procedures.md](./post-import-procedures.md) for the full catalog.

---

## Troubleshooting

**"Database 'X' already exists. Import aborted to avoid partial drops / FK failures."**
Drop the database first, or use a different `-Database` name.

**`Cannot obtain the required interface ("IID_IColumnsInfo") from OLE DB provider "BULK"` (error 7301)**
A CSV file no longer has the layout the load script expects. Most often its line endings changed: the files end each line with a line feed only (`ROWTERMINATOR = '0x0a'`), and a copy or an editor that writes Windows line endings leaves a carriage return in the last column. Copy the dataset again without converting it (for git, mark `*.csv` as `-text`).

**`Keyword or statement option 'CODEPAGE' is not supported on the 'Linux' platform` (error 16202)**
The packaged load scripts were run by hand on SQL Server for Linux. Use the importer, which leaves the option out there, or remove the `CODEPAGE = '65001',` lines. This needs SQL Server 2025 for Linux; see [SQL Server for Linux needs version 2025](#sql-server-for-linux-needs-version-2025).

**`BULK INSERT` fails with code-page errors**
Generated CSVs are UTF-8. The generated `BULK INSERT` statements use `CODEPAGE = '65001'`, and columns with accents or symbols (product, place and currency names, addresses) are `NVARCHAR`, so they load correctly under any collation. Datasets generated before this change use `VARCHAR` there and show `₹` as `?`; generate them again to fix it.

**`-RestorePKAfterLoad $true` fails with duplicate-key errors**
The data has duplicate PKs. This is the trade-off of pre-dropping constraints — bad rows aren't caught until restore. Investigate the source CSVs, fix, and retry. For repeated debugging cycles, switch to defensive load (no PK flags).

**`-ProvisionTabularUser` logs a warning but the import succeeded**
Provisioning failures are non-fatal. The importing connection probably lacks server-level rights (e.g. `securityadmin`). Create the login manually once and re-run; subsequent runs only need DB-level rights to map the user.

**Import is much slower than expected**
Check that `-DropPKBeforeLoad $true` is actually passed. The default (no PK flags) keeps constraints active and is the slow path. Also confirm `-LoadWorkers` is set appropriately for your storage.

**Out-of-memory or transaction-log full**
Lower `-LoadWorkers`. Fewer concurrent inserts means smaller peak transaction log usage.
