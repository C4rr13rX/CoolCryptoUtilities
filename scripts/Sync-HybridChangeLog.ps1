[CmdletBinding()]
param(
    [string]$SqlitePath,
    [string]$Bucket = 'ccu-hybrid-20261112',
    [string]$Project = 'adamedsalldotcom-1759096489951',
    [switch]$Upload,
    [switch]$Status,
    [string]$CheckpointBaseline,
    [switch]$MarkVerified
)

$ErrorActionPreference = 'Stop'
$scriptRoot = $PSScriptRoot
$localDataRoot = $env:LOCALAPPDATA
if ([string]::IsNullOrWhiteSpace($localDataRoot)) {
    $localDataRoot = [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
}
if ([string]::IsNullOrWhiteSpace($localDataRoot)) {
    $localDataRoot = [System.IO.Path]::GetTempPath()
}
$syncLogPath = Join-Path (Join-Path $localDataRoot 'CoolCryptoUtilities\hybrid-sync') 'sync.log'

function Write-SyncLog {
    param([string]$Message)
    try {
        $logDirectory = Split-Path -Parent $syncLogPath
        New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
        $safeMessage = $Message -replace 'ya29\.[A-Za-z0-9._-]+', '[REDACTED_ACCESS_TOKEN]' `
            -replace '(?i)Bearer\s+[^\s"'']+', 'Bearer [REDACTED]'
        Add-Content -LiteralPath $syncLogPath -Value "$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') $safeMessage" -Encoding UTF8
    } catch {
        Write-Warning "Could not persist sync diagnostics: $($_.Exception.Message)"
    }
}

Write-SyncLog "run_started mode=$(if ($Status) { 'status' } elseif ($Upload) { 'upload' } else { 'dry-run' })"
Write-SyncLog 'phase=resolve_paths_started'
try {
    if ([string]::IsNullOrWhiteSpace($SqlitePath)) {
        $SqlitePath = Join-Path $scriptRoot '..\storage\trading_cache.db'
    }
    $repoRoot = (Resolve-Path (Join-Path $scriptRoot '..')).Path
    $dbPath = (Resolve-Path -LiteralPath $SqlitePath).Path
} catch {
    Write-SyncLog "phase=resolve_paths_failed error_type=$($_.Exception.GetType().Name) detail=$($_.Exception.Message)"
    throw
}
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
$syncer = Join-Path $repoRoot 'serverless\hybrid\sync_sqlite_change_log.py'
$capturer = Join-Path $repoRoot 'serverless\hybrid\sqlite_change_capture.py'

if ($Status) {
    if (-not (Test-Path -LiteralPath $capturer -PathType Leaf)) {
        Write-SyncLog 'preflight_failed reason=change_capture_program_missing'
        throw "Change-capture program was not found: $capturer"
    }
    Write-Host "Checking change capture and journal status for $dbPath..."
    & $python $capturer --sqlite $dbPath --status
    return
}

function Stop-ChildProcess {
    param(
        [Parameter(Mandatory = $true)][System.Diagnostics.Process]$Process,
        [int]$WaitMilliseconds = 5000
    )

    if ($Process.HasExited) { return 'already_exited' }
    try {
        # Token acquisition runs the Cloud SDK's bundled Python directly, so
        # there is no cmd.exe wrapper to leave behind. Kill only this child and
        # bound the wait; never launch a second, potentially unbounded taskkill.
        $Process.Kill()
        if ($Process.WaitForExit($WaitMilliseconds)) { return 'terminated' }
        return 'cleanup_unconfirmed'
    } catch {
        try { $Process.Refresh() } catch {}
        if ($Process.HasExited) { return 'already_exited' }
        return 'cleanup_unconfirmed'
    }
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-SyncLog 'preflight_failed reason=project_python_missing'
    throw "Project virtualenv Python was not found: $python"
}
if (-not (Test-Path -LiteralPath $syncer -PathType Leaf)) {
    Write-SyncLog 'preflight_failed reason=sync_program_missing'
    throw "Change-log sync program was not found: $syncer"
}
if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    Write-SyncLog 'preflight_failed reason=gcloud_command_missing'
    throw 'Google Cloud CLI is required so authentication can use the existing local login.'
}
Write-SyncLog 'preflight_succeeded'

function Get-GcloudAccessToken {
    $gcloudEntry = Get-Command gcloud -ErrorAction Stop
    $sdkRoot = (Resolve-Path (Join-Path (Split-Path -Parent $gcloudEntry.Source) '..')).Path
    $gcloudPython = Join-Path $sdkRoot 'platform\bundledpython\python.exe'
    $gcloudScript = Join-Path $sdkRoot 'lib\gcloud.py'
    if (-not (Test-Path -LiteralPath $gcloudPython -PathType Leaf) -or
        -not (Test-Path -LiteralPath $gcloudScript -PathType Leaf)) {
        throw 'Google Cloud SDK bundled Python or gcloud.py was not found under the configured SDK root.'
    }

    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $gcloudPython
    $startInfo.Arguments = '-S "' + $gcloudScript + '" auth print-access-token --quiet'
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.EnvironmentVariables['CLOUDSDK_ROOT_DIR'] = $sdkRoot
    $startInfo.EnvironmentVariables['PYTHONHOME'] = ''
    $startInfo.EnvironmentVariables['PATH'] = (Join-Path $sdkRoot 'bin\sdk') + ';' + $env:PATH
    # Scheduled Task launches can have a reduced environment and miss gcloud's
    # per-user config discovery. Point the child at the signed-in user's
    # existing Cloud SDK config only when its local credential DB is present.
    $roamingData = [Environment]::GetFolderPath([Environment+SpecialFolder]::ApplicationData)
    if (-not [string]::IsNullOrWhiteSpace($roamingData)) {
        $gcloudConfig = Join-Path $roamingData 'gcloud'
        if (Test-Path -LiteralPath (Join-Path $gcloudConfig 'credentials.db') -PathType Leaf) {
            $startInfo.EnvironmentVariables['CLOUDSDK_CONFIG'] = $gcloudConfig
        }
    }
    # gcloud normally copies stdout into a local debug log. Access tokens must
    # never be persisted there, so disable file logging for this child only.
    $startInfo.EnvironmentVariables['CLOUDSDK_CORE_DISABLE_FILE_LOGGING'] = 'true'
    # This command runs unattended from Task Scheduler. Never wait on a prompt
    # or background SDK update check; if credentials need interactive repair,
    # fail promptly and leave the next scheduled run available.
    $startInfo.EnvironmentVariables['CLOUDSDK_CORE_DISABLE_PROMPTS'] = '1'
    $startInfo.EnvironmentVariables['CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK'] = 'true'
    $startInfo.EnvironmentVariables['CLOUDSDK_CORE_DISABLE_USAGE_REPORTING'] = 'true'
    if (-not [string]::IsNullOrWhiteSpace($env:CLOUDSDK_ENCODING)) {
        $startInfo.EnvironmentVariables['PYTHONIOENCODING'] = $env:CLOUDSDK_ENCODING
    }

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    $cleanupAttempted = $false
    $token = $null
    try {
        [void]$process.Start()
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(90000)) {
            $cleanupAttempted = $true
            $cleanupResult = Stop-ChildProcess -Process $process
            if ($cleanupResult -eq 'cleanup_unconfirmed') {
                Write-SyncLog "phase=gcloud_token_cleanup_unconfirmed pid=$($process.Id) wait_ms=5000"
            } else {
                Write-SyncLog "phase=gcloud_token_cleanup_result result=$cleanupResult"
            }
            throw 'Google Cloud token refresh exceeded 90 seconds; the token child was stopped or cleanup was reported unconfirmed.'
        }
        $process.WaitForExit()
        $token = $stdoutTask.GetAwaiter().GetResult().Trim()
        if ($process.ExitCode -ne 0 -or $token -notmatch '^ya29\.') {
            $token = $null
            throw 'Google Cloud token refresh failed. Check the signed-in gcloud account and network.'
        }
        return $token
    } finally {
        if (-not $cleanupAttempted -and -not $process.HasExited) {
            $cleanupAttempted = $true
            $cleanupResult = Stop-ChildProcess -Process $process
            if ($cleanupResult -eq 'cleanup_unconfirmed') {
                Write-SyncLog "phase=gcloud_token_cleanup_unconfirmed pid=$($process.Id) wait_ms=5000"
            }
        }
        $token = $null
        $process.Dispose()
    }
}

# Pass a short-lived access token only to this process tree. Never write it to
# disk or print it. The adapter refreshes it through gcloud if it expires.
$environmentNames = @(
    'HYBRID_STORAGE_PROVIDER', 'HYBRID_BUCKET',
    'GOOGLE_CLOUD_PROJECT', 'GOOGLE_ACCESS_TOKEN'
)
$previousEnvironment = @{}
foreach ($name in $environmentNames) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
$env:HYBRID_STORAGE_PROVIDER = 'gcs'
$env:HYBRID_BUCKET = $Bucket
$env:GOOGLE_CLOUD_PROJECT = $Project
$requiresCloud = [bool]($Upload -or $CheckpointBaseline)
if ($requiresCloud) {
    $tokenRefreshTimer = [System.Diagnostics.Stopwatch]::StartNew()
    Write-SyncLog 'phase=gcloud_token_refresh_started'
    try {
        $env:GOOGLE_ACCESS_TOKEN = Get-GcloudAccessToken
        $tokenRefreshTimer.Stop()
        Write-SyncLog "phase=gcloud_token_refresh_succeeded elapsed_ms=$($tokenRefreshTimer.ElapsedMilliseconds)"
    } catch {
        $tokenRefreshTimer.Stop()
        Write-SyncLog "phase=gcloud_token_refresh_failed elapsed_ms=$($tokenRefreshTimer.ElapsedMilliseconds) error_type=$($_.Exception.GetType().Name) detail=$($_.Exception.Message)"
        foreach ($name in $environmentNames) {
            [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process')
        }
        throw
    }
} else {
    try {
        $env:GOOGLE_ACCESS_TOKEN = Get-GcloudAccessToken
    } catch {
        Write-Warning "Could not refresh Google Cloud token ($($_.Exception.Message)); running offline local inspection."
        $env:HYBRID_STORAGE_PROVIDER = $null
    }
}

try {
    $argList = @('"' + $syncer + '"', '--sqlite', '"' + $dbPath + '"')
    if ($CheckpointBaseline) {
        Write-Host "Checkpointing baseline for snapshot $CheckpointBaseline..."
        $argList += @('--checkpoint-baseline', '"' + $CheckpointBaseline + '"')
        if ($MarkVerified) { $argList += '--mark-verified' }
    } elseif ($Upload) {
        Write-Host 'Upload mode: the syncer will commit a verified GCS segment and then prune only acknowledged journal rows.'
        $argList += '--sync'
    } else {
        Write-Host 'Dry-run mode: no cloud objects or SQLite rows will be changed. Use -Upload only after capture is installed and the persistent Cloud sync switch is enabled.'
    }

    $syncStartInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $syncStartInfo.FileName = $python
    $syncStartInfo.Arguments = $argList -join ' '
    $syncStartInfo.UseShellExecute = $false
    $syncStartInfo.CreateNoWindow = $true
    $syncStartInfo.RedirectStandardOutput = $true
    $syncStartInfo.RedirectStandardError = $true
    $syncStartInfo.EnvironmentVariables['PYTHONUNBUFFERED'] = '1'
    # The syncer writes only fixed phase names and scalar metrics here. Keeping
    # the file beside the wrapper log makes timeout diagnosis durable across
    # scheduled runs without recording row contents or credentials.
    $syncProgressLogPath = Join-Path (Split-Path -Parent $syncLogPath) 'sync-progress.jsonl'
    $syncStartInfo.EnvironmentVariables['HYBRID_SYNC_PROGRESS_LOG'] = $syncProgressLogPath
    foreach ($name in $environmentNames) {
        $value = [Environment]::GetEnvironmentVariable($name, 'Process')
        if ($null -ne $value) {
            $syncStartInfo.EnvironmentVariables[$name] = $value
        }
    }

    $syncProcess = [System.Diagnostics.Process]::new()
    $syncProcess.StartInfo = $syncStartInfo
    try {
        [void]$syncProcess.Start()
        Write-SyncLog "sync_process_started pid=$($syncProcess.Id) mode=$(if ($Upload) { 'upload' } else { 'dry-run' })"
        $stdoutTask = $syncProcess.StandardOutput.ReadToEndAsync()
        $stderrTask = $syncProcess.StandardError.ReadToEndAsync()
        if (-not $syncProcess.WaitForExit(1440000)) {
            $syncCleanupResult = Stop-ChildProcess -Process $syncProcess
            $syncOutput = $stdoutTask.GetAwaiter().GetResult()
            $syncErrors = $stderrTask.GetAwaiter().GetResult()
            if ($syncOutput) { Write-SyncLog ($syncOutput.TrimEnd()) }
            if ($syncErrors) { Write-SyncLog ("stderr: " + $syncErrors.TrimEnd()) }
            Write-SyncLog "run_timed_out elapsed_s=1440 process_cleanup=$syncCleanupResult; inspect last sync_phase before changing batch size or timeout"
            throw "Hybrid change-log sync exceeded 24 minutes; diagnostics saved to $syncLogPath."
        }
        $syncProcess.WaitForExit()
        $syncOutput = $stdoutTask.GetAwaiter().GetResult()
        $syncErrors = $stderrTask.GetAwaiter().GetResult()
        if ($syncOutput) { Write-SyncLog ($syncOutput.TrimEnd()) }
        if ($syncErrors) { Write-SyncLog ("stderr: " + $syncErrors.TrimEnd()) }
        Write-SyncLog "run_finished exit_code=$($syncProcess.ExitCode)"
        if ($syncOutput) { Write-Host $syncOutput.TrimEnd() }
        if ($syncProcess.ExitCode -ne 0) {
            if ($syncErrors) { Write-Error $syncErrors.TrimEnd() }
            throw "Hybrid change-log sync failed with exit code $($syncProcess.ExitCode)."
        }
        if ($syncErrors) { Write-Warning $syncErrors.TrimEnd() }
    } catch {
        Write-SyncLog "sync_wrapper_failed error_type=$($_.Exception.GetType().Name) detail=$($_.Exception.Message)"
        throw
    } finally {
        if (-not $syncProcess.HasExited) {
            $syncCleanupResult = Stop-ChildProcess -Process $syncProcess
            if ($syncCleanupResult -eq 'cleanup_unconfirmed') {
                Write-SyncLog "sync_cleanup_unconfirmed pid=$($syncProcess.Id) wait_ms=5000"
            }
        }
        $syncProcess.Dispose()
    }
} finally {
    $env:GOOGLE_ACCESS_TOKEN = $null
    foreach ($name in $environmentNames) {
        [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process')
    }
}
