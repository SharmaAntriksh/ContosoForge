# NOTE:
# This script is intended for CSV-based runs only.
# The run path must contain 'sql/sqlserver/schema/' and 'sql/sqlserver/load/' folders.

[CmdletBinding(DefaultParameterSetName = "Trusted")]
param (
    [Parameter(Mandatory = $true)]
    [string]$RunPath,

    [Parameter(Mandatory = $true)]
    [string]$Server,

    [Parameter(Mandatory = $true)]
    [string]$Database,

    # --- Auth (choose ONE mode) ---
    [Parameter(ParameterSetName = "Trusted")]
    [switch]$TrustedConnection,

    [Parameter(Mandatory = $true, ParameterSetName = "SqlAuth")]
    [string]$User,

    # SecureString password for SQL authentication. Pass via:
    #   $sec = Read-Host -AsSecureString "SQL password"
    #   .\run_sql_server_import.ps1 ... -User sa -Password $sec
    # Forwarded to the Python child via the SYNDATA_DB_PASSWORD env var, never
    # on the command line (avoids exposure in process listings).
    [Parameter(Mandatory = $true, ParameterSetName = "SqlAuth")]
    [SecureString]$Password,

    # --- Optional flags ---
    [bool]$ApplyCCI = $false,

    # Drop primary key and foreign key constraints after import (reduces size)
    [bool]$DropPK = $false,

    # Drop PKs and FKs BEFORE the load so BULK INSERT runs into pure heaps.
    # Removes per-row PK maintenance and FK validation that bottlenecks
    # parallel loads. Definitions are saved to [admin].[_PK_Backup]; pair
    # with -RestorePKAfterLoad to re-add them automatically post-load.
    [bool]$DropPKBeforeLoad = $false,

    # Restore PKs/FKs from [admin].[_PK_Backup] after the load (and after
    # CCI apply if -ApplyCCI). Requires -DropPKBeforeLoad $true. Cannot be
    # combined with -DropPK $true (conflicting end-state).
    [bool]$RestorePKAfterLoad = $false,

    # Run data verification after import (EXEC verify.RunAll)
    [switch]$Verify,

    # Provision a SQL login + DB user with DB_OWNER for SSAS/Power BI access.
    # Password resolution order: -TabularPassword > $env:SYNDATA_TABULAR_PASSWORD > interactive prompt.
    [switch]$ProvisionTabularUser,

    # Login name for the tabular user (default: tabular_user).
    # Used as both the SQL login and the per-DB user. Letters/digits/underscores only.
    [string]$TabularLogin = "tabular_user",

    # SecureString password for the tabular user. Pass via:
    #   $sec = Read-Host -AsSecureString "Enter tabular password"
    #   .\run_sql_server_import.ps1 ... -ProvisionTabularUser -TabularPassword $sec
    [SecureString]$TabularPassword,

    # e.g. "ODBC Driver 18 for SQL Server"
    [string]$OdbcDriver,

    # Accept the server's certificate without checking it. Needed for a SQL
    # Server container with ODBC Driver 18, which encrypts by default and
    # rejects the container's self-signed certificate. Only for a server you trust.
    [switch]$TrustServerCertificate,

    # Number of parallel BULK INSERT workers for multi-chunk fact tables.
    # Each worker holds its own connection and loads chunks concurrently
    # into the same heap (TABLOCK allows this). 1 disables parallelism.
    # Default 4. Diminishing returns past ~8 on a single NVMe.
    [int]$LoadWorkers = 4,

    # Identifier casing to import under. 'pascal' (default) runs the PascalCase
    # scripts packaged with the run; 'snake' re-renders the DDL/load/constraints/
    # views/indexes in lower_snake_case from the run's config before importing
    # (the CSV data files are never touched).
    [ValidateSet("pascal", "snake")]
    [string]$IdentifierCase = "pascal",

    # The run folder as SQL Server itself sees it, when that differs from this
    # machine: a mount in a container ("/data/my-run") or a share.
    [string]$ServerDataPath,

    # Override python executable. Defaults to the repo's .venv (no activation
    # needed), then to python on PATH.
    [string]$PythonExe,

    # Show full absolute paths in the "Running:" line
    [switch]$ShowFullPaths
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "_common.ps1")

try {
    $ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
    $RepoRoot   = (Resolve-Path (Join-Path $ScriptRoot "..")).Path

    $PyEntrypoint = Join-Path $RepoRoot "scripts\sql\run_sql_server_import.py"
    if (-not (Test-Path $PyEntrypoint)) {
        throw "Python entrypoint not found: $PyEntrypoint"
    }

    $ResolvedRunPath = (Resolve-Path $RunPath).Path

    # CSV-only guard
    $schemaDir = Join-Path $ResolvedRunPath "sql\sqlserver\schema"
    $loadDir   = Join-Path $ResolvedRunPath "sql\sqlserver\load"
    if (-not (Test-Path $schemaDir) -or -not (Test-Path $loadDir)) {
        throw "CSV run required. Expected sql/sqlserver/schema/ and sql/sqlserver/load/ folders in: $ResolvedRunPath"
    }
    if ((Get-ChildItem -Path $schemaDir -File | Measure-Object).Count -eq 0) {
        throw "sql/sqlserver/schema/ folder is empty - no SQL scripts to execute in: $schemaDir"
    }
    if ((Get-ChildItem -Path $loadDir -File | Measure-Object).Count -eq 0) {
        throw "sql/sqlserver/load/ folder is empty - no data files to load in: $loadDir"
    }

    # Resolve and log the python interpreter (explicit > repo .venv > PATH)
    $PythonExe = Resolve-ImportPython -PythonExe $PythonExe -ProjectRoot $RepoRoot

    # Preflight: repair incomplete installs ('sql' is a compatibility extra;
    # pyodbc is now a core dependency).
    Invoke-DriverSelfHeal -PythonExe $PythonExe -Module "pyodbc" -Extra "sql" -ProjectRoot $RepoRoot

    # Build argument list (array form handles spaces safely)
    $argsList = @(
        $PyEntrypoint,
        "--server",   $Server,
        "--database", $Database,
        "--run-path", $ResolvedRunPath,
        "--identifier-case", $IdentifierCase
    )

    # Tracks whether we set SYNDATA_DB_PASSWORD / SYNDATA_TABULAR_PASSWORD so the
    # finally block can restore them and not leak the plaintext to the parent shell.
    $dbPasswordSet  = $false
    $prevDbPassword = $null
    $tabularPasswordSet  = $false
    $prevTabularPassword = $null

    if ($PSCmdlet.ParameterSetName -eq "Trusted") {
        $argsList += "--trusted"
    } else {
        # Forward the password to the python child via env var rather than argv
        # (avoids exposing it in process listings). Snapshot the prior value so
        # the finally block can restore the caller's environment.
        $prevDbPassword = $env:SYNDATA_DB_PASSWORD
        $env:SYNDATA_DB_PASSWORD = Resolve-SecureString $Password
        $dbPasswordSet = $true
        $argsList += @("--user", $User, "--password-env")
    }

    if ($ApplyCCI) { $argsList += "--apply-cci" }
    if ($DropPK)   { $argsList += "--drop-pk" }
    if ($DropPKBeforeLoad)  { $argsList += "--drop-pk-before-load" }
    if ($RestorePKAfterLoad) { $argsList += "--restore-pk-after-load" }
    if ($Verify)   { $argsList += "--verify" }
    if ($ProvisionTabularUser) {
        # Validate login name (must match the Python-side regex)
        if ($TabularLogin -notmatch '^[A-Za-z_][A-Za-z0-9_]{0,127}$') {
            throw "-TabularLogin '$TabularLogin' is invalid. Use letters, digits, underscores only (max 128 chars)."
        }

        # Resolve password: -TabularPassword > env var > prompt (interactive only)
        $resolvedPassword = $null
        if ($TabularPassword) {
            $resolvedPassword = Resolve-SecureString $TabularPassword
        } elseif ($env:SYNDATA_TABULAR_PASSWORD) {
            $resolvedPassword = $env:SYNDATA_TABULAR_PASSWORD
        } elseif ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
            $promptedSec = Read-Host -AsSecureString "Enter password for tabular login [$TabularLogin]"
            $resolvedPassword = Resolve-SecureString $promptedSec
        } else {
            throw "-ProvisionTabularUser needs a password. Pass -TabularPassword, set `$env:SYNDATA_TABULAR_PASSWORD, or run interactively."
        }

        # Forward to the python child via env var (avoids process-listing exposure).
        # Snapshot the prior value so the finally block restores the caller's
        # environment instead of leaking the resolved password to the parent shell.
        $prevTabularPassword = $env:SYNDATA_TABULAR_PASSWORD
        $env:SYNDATA_TABULAR_PASSWORD = $resolvedPassword
        $tabularPasswordSet = $true

        $argsList += @("--provision-tabular-user", "--tabular-login", $TabularLogin)
    }
    if ($OdbcDriver) { $argsList += @("--odbc-driver", $OdbcDriver) }
    if ($TrustServerCertificate) { $argsList += "--trust-server-certificate" }
    if ($ServerDataPath) { $argsList += @("--server-data-path", $ServerDataPath) }

    if ($LoadWorkers -lt 1) {
        throw "-LoadWorkers must be >= 1 (got $LoadWorkers)."
    }
    $argsList += @("--load-workers", $LoadWorkers.ToString())

    # Log the command. The password is passed via env var (SYNDATA_DB_PASSWORD),
    # not argv, so there is nothing to mask in the argument list.
    if ($ShowFullPaths) {
        Write-Step ("Running: {0} {1}" -f $PythonExe, ($argsList -join " ")) -Level cmd
    } else {
        $pyName    = Split-Path -Leaf $PythonExe
        $entryName = Split-Path -Leaf $PyEntrypoint

        $runDisplay = $ResolvedRunPath
        if ($ResolvedRunPath.Length -gt $RepoRoot.Length -and
            $ResolvedRunPath.StartsWith($RepoRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            $runDisplay = $ResolvedRunPath.Substring($RepoRoot.Length).TrimStart('\')
        } elseif ($ResolvedRunPath -ne $RepoRoot) {
            $runDisplay = Split-Path -Leaf $ResolvedRunPath
        }

        $authLabel = if ($PSCmdlet.ParameterSetName -eq "Trusted") { "trusted" } else { "sql-auth" }

        $flags = @()
        if ($ApplyCCI) { $flags += "apply-cci" }
        if ($DropPK)   { $flags += "drop-pk" }
        if ($DropPKBeforeLoad)  { $flags += "drop-pk-before-load" }
        if ($RestorePKAfterLoad) { $flags += "restore-pk-after-load" }
        if ($Verify)   { $flags += "verify" }
        if ($ProvisionTabularUser) { $flags += ("provision-tabular-user=" + $TabularLogin) }
        if ($OdbcDriver) { $flags += ("odbc=" + $OdbcDriver) }
        if ($TrustServerCertificate) { $flags += "trust-server-certificate" }
        if ($ServerDataPath) { $flags += ("server-data=" + $ServerDataPath) }
        $flags += ("case=" + $IdentifierCase)
        $flags += ("load-workers=" + $LoadWorkers)

        $flagText = if ($flags.Count -gt 0) { " [" + ($flags -join ", ") + "]" } else { "" }

        Write-Step ("Running: {0} {1} --server {2} --database {3} --run {4} ({5}){6}" -f $pyName, $entryName, $Server, $Database, $runDisplay, $authLabel, $flagText) -Level cmd
    }

    # Execute
    try {
        & $PythonExe @argsList
        $ec = $LASTEXITCODE
    } finally {
        # Restore the caller's password env vars so the resolved plaintext
        # doesn't leak into the parent shell.
        if ($dbPasswordSet) { $env:SYNDATA_DB_PASSWORD = $prevDbPassword }
        if ($tabularPasswordSet) { $env:SYNDATA_TABULAR_PASSWORD = $prevTabularPassword }
    }
    if ($ec -ne 0) {
        Write-Step "SQL Server import exited with code $ec." -Level err
    }
    exit $ec
}
catch {
    Write-Step "run_sql_server_import failed: $($_.Exception.Message)" -Level err
    exit 1
}
