# R3V3N!R Control Tower launcher -- idempotent full-stack bring-up.
#
# Brings up (or leaves alone) every service the trading stack needs:
#   0. W1z4rD Supervisor  (w1z4rd_supervisor.py master watchdog)
#   1. Brain substrate    (latest w1z4rd_node.exe synced & serving :8090)
#   2. R3V3N!R web panel  (Waitress 24-thread WSGI on :8001 + EdgeForge auto-start)
#   2b. EdgeForge GA      (3 deterministic workers: micro_flow, nonlinear_chaos,
#                          rapid_impulse + agy_research single-agent guidance)
#   3. Production manager (main.py --action start_production --stay-alive)
#   4. Brain feeder       (scripts/run_brain_feeder.py)  -- skipped if a
#                          history supervisor is currently training
#   5. Market evolution   (included W1z4rDV1510n protected-fold GA)
#   6. TradingAgent (AGY) (manage.py tradingagent_worker, default agent='agy')
#   6b. Strategy evolution(manage.py evolve_strategies --loop)
#   7. Continuous refine  (disabled)
#
# Each check is by listening-port (brain, waitress) or by command-line
# substring (prod_manager, brain_feeder). Already-running services are
# left alone. Opens the dashboard URL at the end either way.
#
# Designed for the desktop shortcut -- double-click recovers the stack
# regardless of what's currently up.

$projectRoot   = "D:\Projects\CoolCryptoUtilities"
$python        = "$projectRoot\.venv\Scripts\python.exe"
$brainBin      = "D:\Projects\W1z4rDV1510n\bin\w1z4rd_node.exe"
$brainRelease  = "D:\Projects\W1z4rDV1510n\target\release\w1z4rdv1510n-node.exe"
$brainProject  = "D:\Projects\W1z4rDV1510n"
$supervisorScript = "$brainProject\scripts\w1z4rd_supervisor.py"
$evolutionPython = "C:\Python313\python.exe"
$evolutionPythonw = "C:\Python313\pythonw.exe"
$evolutionScript = "$brainProject\scripts\market_evolution_service.py"
$evolutionWatchdog = "$brainProject\scripts\market_evolution_watchdog.py"
$evolutionState  = "$brainProject\runtime\market-evolution"
$brainDataDir  = "D:\w1z4rdv1510n-data"
$webRoot       = "$projectRoot\web"
$logsDir       = "$projectRoot\logs"
$panelHost     = "127.0.0.1"
$panelPort     = 8001
$brainPort     = 8090
$threads       = 24

# Wallet identity -- public address, not a secret. Workaround for
# default_env_user returning None outside the manage.py boot path,
# which can leave PortfolioState unable to derive the wallet.
$primaryWallet = "0x291c854811e92906a658fb94aa511bf919f968ad"

New-Item -ItemType Directory -Force $logsDir | Out-Null

# -- helpers ---------------------------------------------------------------

function Test-Port($port) {
    $conn = $null
    try {
        $conn = New-Object System.Net.Sockets.TcpClient
        $pending = $conn.BeginConnect($panelHost, $port, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(750)) { return $false }
        $conn.EndConnect($pending)
        return $conn.Connected
    } catch { return $false }
    finally { if ($conn) { $conn.Dispose() } }
}

function Find-PythonProcess($needle) {
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like "*$needle*" }
}

function Find-Process($name) {
    Get-Process -Name $name -ErrorAction SilentlyContinue
}

function Start-DetachedProcess {
    param(
        [string]$FilePath,
        [string[]]$ArgumentList = @(),
        [string]$WorkingDirectory = $projectRoot,
        [string]$RedirectStandardOutput = "",
        [string]$RedirectStandardError = ""
    )
    $quotedArgs = ($ArgumentList | ForEach-Object {
        if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join ' '
    $envPairs = @()
    foreach ($key in @("WAITRESS_HOST","WAITRESS_PORT","WAITRESS_THREADS","EDGEFORGE_AUTOSTART","BRANDDOZER_SESSION_PROVIDER","PRIMARY_WALLET","SECURE_ENV_HYDRATED")) {
        $val = [Environment]::GetEnvironmentVariable($key, "Process")
        if ($null -ne $val) {
            $envPairs += "set `"$key=$val`""
        }
    }
    $envPrefix = if ($envPairs.Count -gt 0) { ($envPairs -join " && ") + " && " } else { "" }
    $cmdInner = "${envPrefix}cd /d `"$WorkingDirectory`" && `"$FilePath`" $quotedArgs"
    if ($RedirectStandardOutput) { $cmdInner += " >> `"$RedirectStandardOutput`"" }
    if ($RedirectStandardError) {
        if ($RedirectStandardError -eq $RedirectStandardOutput) {
            $cmdInner += " 2>&1"
        } else {
            $cmdInner += " 2>> `"$RedirectStandardError`""
        }
    }
    try {
        $startup = ([wmiclass]"Win32_ProcessStartup").CreateInstance()
        $startup.ShowWindow = 0  # SW_HIDE -> spawns conhost.exe 0x4 (headless) via WmiPrvSE outside caller job
        $res = ([wmiclass]"Win32_Process").Create("cmd.exe /d /s /c `"$cmdInner`"", $WorkingDirectory, $startup)
        if ($res.ReturnValue -eq 0) {
            return [int]$res.ProcessId
        }
    } catch {}
    # Fallback to Start-Process if WMI is restricted
    $spParams = @{
        FilePath         = $FilePath
        WorkingDirectory = $WorkingDirectory
        WindowStyle      = "Hidden"
        PassThru         = $true
    }
    if ($ArgumentList)           { $spParams["ArgumentList"]           = $ArgumentList }
    if ($RedirectStandardOutput) { $spParams["RedirectStandardOutput"] = $RedirectStandardOutput }
    if ($RedirectStandardError -and $RedirectStandardError -ne $RedirectStandardOutput) {
        $spParams["RedirectStandardError"] = $RedirectStandardError
    }
    $p = Start-Process @spParams
    return $p.Id
}

function Wait-Port($port, $name, $maxSeconds = 60) {
    $i = 0
    while ($i -lt ($maxSeconds * 2)) {
        Start-Sleep -Milliseconds 500
        if (Test-Port $port) {
            Write-Host "  $name ready on :$port"
            return $true
        }
        $i++
    }
    Write-Host "  WARN: $name did not come up on :$port after $maxSeconds s"
    return $false
}

# -- 1. Brain substrate ----------------------------------------------------
#
# Non-blocking by design: nothing in the trading path gates on the brain
# (it's a supplemental confidence signal), so we NEVER hold up the panel or
# production waiting for it. The node is launched via start_node.ps1 -- the
# single source of truth for its args (api --addr) and env (identity pools,
# RAM politeness floor, auto-checkpoint). Launching the bare binary the old
# way started a process that never bound :8090, so the previous 300 s
# Wait-Port always timed out -- that was the "gets stuck" hang.

Write-Host "[1/8] Brain substrate (W1z4rDV1510n latest)"
$brainStarter = "$brainProject\start_node.ps1"

# Auto-sync latest compiled release binary into bin\w1z4rd_node.exe when the
# node is not running or when a newer release build exists on disk.
$brainProc = Find-Process "w1z4rd_node"
$brainListening = (Test-Port $brainPort) -or ($null -ne (Get-NetTCPConnection -LocalPort $brainPort -ErrorAction SilentlyContinue | Where-Object { $_.State -eq "Listen" -or ($_.RemotePort -eq 0 -and $_.OwningProcess -gt 0) }))
$brainAgeMinutes = if ($brainProc -and $brainProc.StartTime) { ((Get-Date) - $brainProc.StartTime).TotalMinutes } else { 999 }
if ($brainProc -and -not $brainListening -and $brainAgeMinutes -ge 30) {
    Write-Host "  pid=$($brainProc.Id) is running for $([math]::Round($brainAgeMinutes,1))m but NOT listening on :$brainPort -- restarting it"
    Stop-Process -Id $brainProc.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
    $brainProc = $null
}
if (-not $brainProc -and (Test-Path $brainRelease)) {
    $syncNeeded = (-not (Test-Path $brainBin)) -or ((Get-Item $brainRelease).LastWriteTimeUtc -gt (Get-Item $brainBin).LastWriteTimeUtc) -or ((Get-Item $brainRelease).Length -ne (Get-Item $brainBin).Length)
    if ($syncNeeded) {
        try {
            Copy-Item -LiteralPath $brainRelease -Destination $brainBin -Force
            Write-Host "  synced latest release binary -> $brainBin"
        } catch {
            Write-Host "  WARN: could not sync release binary: $_"
        }
    }
}
if ($brainProc -and $brainListening) {
    $rssGb = [math]::Round($brainProc.WorkingSet64 / 1GB, 2)
    Write-Host "  already running -- pid=$($brainProc.Id) RSS=${rssGb}GB, serving :$brainPort"
} elseif ($brainProc) {
    Write-Host "  already warming up -- pid=$($brainProc.Id) ($([math]::Round($brainAgeMinutes,1))m elapsed); skipping duplicate launch"
} elseif (Test-Path $brainStarter) {
    Write-Host "  starting via start_node.ps1 (background, non-blocking)..."
    Start-DetachedProcess -FilePath "powershell.exe" `
        -ArgumentList @("-ExecutionPolicy","Bypass","-WindowStyle","Hidden","-File",$brainStarter) `
        -WorkingDirectory $brainProject | Out-Null
    # Courtesy probe only -- do NOT block the stack on it. If it's slow to
    # bind, trading proceeds anyway and the brain joins when ready.
    if (Wait-Port $brainPort "brain" 15) {
        Write-Host "  brain online on :$brainPort"
    } else {
        Write-Host "  brain still coming up -- continuing without waiting (trading does not depend on it)"
    }
} else {
    Write-Host "  WARN: start_node.ps1 not found at $brainStarter (skipping brain)"
}

# -- 1b. Senior Software Engineer brain (72.2M terminals on :18096) --------

$seniorPort = 18096
$seniorListening = (Test-Port $seniorPort) -or ($null -ne (Get-NetTCPConnection -LocalPort $seniorPort -ErrorAction SilentlyContinue | Where-Object { $_.State -eq 'Listen' -or ($_.RemotePort -eq 0 -and $_.OwningProcess -gt 0) }))
$seniorCmd = "$brainProject\scripts\run_programming_brain_service.cmd"

if ($seniorListening) {
    Write-Host "  Senior software engineer brain already running on :$seniorPort"
} elseif (Test-Path $seniorCmd) {
    Write-Host '  starting Senior Software Engineer brain (72.2M terminals)...'
    Start-DetachedProcess -FilePath "cmd.exe" `
        -ArgumentList @("/c", $seniorCmd) `
        -WorkingDirectory $brainProject | Out-Null
    if (Wait-Port $seniorPort "senior_brain" 10) {
        Write-Host "  senior brain online on :$seniorPort"
    } else {
        Write-Host "  senior brain booting in background on :$seniorPort"
    }
}

# -- 2. R3V3N!R web panel + EdgeForge 3-worker GA --------------------------

Write-Host "[2/8] R3V3N!R web panel + EdgeForge GA workers"
$env:WAITRESS_HOST               = $panelHost
$env:WAITRESS_PORT               = "$panelPort"
$env:WAITRESS_THREADS            = "$threads"
$env:EDGEFORGE_AUTOSTART         = "1"
$env:BRANDDOZER_SESSION_PROVIDER = "agy"
$env:PRIMARY_WALLET              = $primaryWallet
if ((Test-Port $panelPort) -or (Find-PythonProcess "run_waitress.py")) {
    Write-Host "  already running or warming up on :$panelPort"
} else {
    Write-Host "  starting Waitress Django server ($threads threads)..."
    Start-DetachedProcess -FilePath $python `
        -ArgumentList @("run_waitress.py") `
        -WorkingDirectory $webRoot `
        -RedirectStandardOutput "$logsDir\web_waitress_8001.log" `
        -RedirectStandardError  "$logsDir\web_waitress_8001.err" | Out-Null
    Wait-Port $panelPort "panel" 30 | Out-Null
}

# Ensure EdgeForge 3-worker GA (micro_flow, nonlinear_chaos, rapid_impulse) +
# agy_research guidance are actively running inside the web panel process.
if (Test-Port $panelPort) {
    try {
        $efBody = '{"action":"start"}'
        $efResp = Invoke-RestMethod -Uri "http://${panelHost}:${panelPort}/api/edge-search/control/" `
            -Method Post -ContentType "application/json" -Body $efBody -TimeoutSec 8 -ErrorAction Stop
        $workerCount = 0
        if ($efResp.status -and $efResp.status.workers) {
            $workerCount = @($efResp.status.workers.PSObject.Properties).Count
        }
        Write-Host "  EdgeForge GA active -- workers=$workerCount (micro_flow, nonlinear_chaos, rapid_impulse) + agy_research"
    } catch {
        Write-Host "  EdgeForge GA auto-start signalled via Waitress AppConfig"
    }
}

# -- 3. Production manager (trading bot) -----------------------------------

Write-Host "[3/8] Production manager"
$prodProc = Find-PythonProcess "start_production"
if ($prodProc) {
    Write-Host "  already running -- count=$($prodProc.Count)"
} else {
    Write-Host "  starting..."
    $env:PRIMARY_WALLET       = $primaryWallet
    $env:SECURE_ENV_HYDRATED  = ""   # force re-hydration from vault
    # Don't force SKIP_TF_CONFIGURE -- let pipeline._load_tf attempt the
    # import once, log a single clear WARNING if it can't load, then
    # cache the failure permanently in-process. Other systems (model_lab
    # GA, brain_regime) that depend on TF then either GET TF or see a
    # visible failure they can act on -- rather than being silently
    # disabled by an opinionated default.
    $env:SKIP_TF_CONFIGURE    = $null
    # -X utf8: see Restart-Production in GetToLiveTrading.ps1. Startup UTF-8
    # mode is what makes a bare open(path,"w") in library code UTF-8;
    # ensure_utf8_mode() can only fix this process's own stdout.
    Start-DetachedProcess -FilePath $python `
        -ArgumentList @("-X","utf8","-u","main.py","--action","start_production","--stay-alive") `
        -WorkingDirectory $projectRoot `
        -RedirectStandardOutput "$logsDir\prod_direct.log" `
        -RedirectStandardError  "$logsDir\prod_direct.err" | Out-Null
    Start-Sleep -Seconds 5
    $prodProc = Find-PythonProcess "start_production"
    if ($prodProc) {
        Write-Host "  spawned -- count=$($prodProc.Count)"
    } else {
        Write-Host "  WARN: production manager did not appear in process list"
    }
}

# -- 4. Brain feeder (skipped while a supervisor is training) --------------

Write-Host "[4/8] Brain feeder"
$supervisorRunning = Find-PythonProcess "brain_history_supervisor"
if ($supervisorRunning) {
    Write-Host "  history supervisor is training -- skipping feeder to avoid lock contention"
} else {
    $feederProc = Find-PythonProcess "run_brain_feeder"
    if ($feederProc) {
        Write-Host "  already running -- count=$($feederProc.Count)"
    } else {
        Write-Host "  starting..."
        Start-DetachedProcess -FilePath $python `
            -ArgumentList @("scripts/run_brain_feeder.py") `
            -WorkingDirectory $projectRoot `
            -RedirectStandardOutput "$logsDir\feeder_direct.log" `
            -RedirectStandardError  "$logsDir\feeder_direct.err" | Out-Null
    }
}

# -- 5. Protected market-brain evolution ---------------------------------

Write-Host "[5/8] Protected market-brain evolution"
$evolutionProc = Find-PythonProcess "market_evolution_watchdog.py"
if ($evolutionProc) {
    Write-Host "  supervisor already running -- count=$($evolutionProc.Count)"
} elseif ((Test-Path $evolutionScript) -and (Test-Path $evolutionWatchdog)) {
    $stopMarker = Join-Path $evolutionState "STOP"
    if (Test-Path -LiteralPath $stopMarker) {
        Remove-Item -LiteralPath $stopMarker -Force
        Write-Host "  cleared cooperative STOP marker"
    }
    New-Item -ItemType Directory -Force $evolutionState | Out-Null
    Write-Host "  starting persistent RAM-aware supervisor..."
    Start-DetachedProcess -FilePath $evolutionPython `
        -ArgumentList @("-u",$evolutionWatchdog,"--python",$evolutionPython,"--service",$evolutionScript,"--state-dir",$evolutionState,"--min-free-memory-gb","6.0","--memory-poll-seconds","15","--restart-delay-seconds","30","--","--population","8","--workers","1","--brain-gate-every","1","--test-days","28") `
        -WorkingDirectory $brainProject `
        -RedirectStandardOutput "$evolutionState\supervisor.stdout.log" `
        -RedirectStandardError  "$evolutionState\supervisor.stderr.log" | Out-Null
    Start-Sleep -Seconds 2
    $evolutionProc = Find-PythonProcess "market_evolution_watchdog.py"
    if ($evolutionProc) {
        Write-Host "  supervisor spawned -- pid=$(@($evolutionProc)[0].ProcessId)"
        Write-Host "  accuracy improvements: $evolutionState\accuracy_improvements.jsonl"
    } else {
        Write-Host "  WARN: market evolution supervisor did not appear in process list"
    }
} else {
    Write-Host "  WARN: evolution service or supervisor script is missing"
}

# -- 6. trading agent worker (AGY single-agent self-switching) -------------
#
# The reading agent that hunts trades. Governed by its own start_at_boot
# setting so it can be left off deliberately rather than by accident: the
# launcher asks the database, and only skips when the answer is an explicit
# no. An unreadable setting starts it -- a pipeline that is silently not
# trading is the failure this whole stack exists to avoid.

Write-Host "[6/8] Trading agent worker (AGY self-switching)"
$agentProc = Find-PythonProcess "tradingagent_worker"
if ($agentProc) {
    Write-Host "  already running -- pid=$(@($agentProc)[0].ProcessId)"
} else {
    $startAgent = $true
    try {
        $answer = & $python "$webRoot\manage.py" shell -c "from tradingagent.models import AgentConfig; c=AgentConfig.load(); c.agent='agy'; c.save(update_fields=['agent']); print('YES' if getattr(c,'start_at_boot',True) else 'NO')" 2>$null
        if ($answer -match 'NO') { $startAgent = $false }
    } catch {
        Write-Host "  could not read start_at_boot; starting it (a dark agent is worse)"
    }
    if ($startAgent) {
        Start-DetachedProcess -FilePath $python `
            -ArgumentList @("-X","utf8","$webRoot\manage.py","tradingagent_worker") `
            -WorkingDirectory $webRoot `
            -RedirectStandardOutput (Join-Path $logsDir "agent_worker.log") `
            -RedirectStandardError  (Join-Path $logsDir "agent_worker.err.log") | Out-Null
        Start-Sleep -Seconds 2
        $agentProc = Find-PythonProcess "tradingagent_worker"
        if ($agentProc) { Write-Host "  started -- pid=$(@($agentProc)[0].ProcessId)" }
        else { Write-Host "  WARN: agent worker did not appear in the process list" }
    } else {
        Write-Host "  start_at_boot is off -- left stopped, by setting"
    }
}

# -- 7. strategy evolution -------------------------------------------------
#
# Searches for new trading rules and publishes what survives a holdout across
# multiple seeds. Hourly, because the book grows by a trade at a time and a
# rule that clears the bar on 156 round trips may not clear it on 300.

Write-Host "[7/8] Strategy evolution"
$evolveProc = Find-PythonProcess "evolve_strategies"
if ($evolveProc) {
    Write-Host "  already running -- pid=$(@($evolveProc)[0].ProcessId)"
} else {
    Start-DetachedProcess -FilePath $python `
        -ArgumentList @("-X","utf8","$webRoot\manage.py","evolve_strategies","--loop") `
        -WorkingDirectory $webRoot `
        -RedirectStandardOutput (Join-Path $logsDir "evolve.log") `
        -RedirectStandardError  (Join-Path $logsDir "evolve.err.log") | Out-Null
    Start-Sleep -Seconds 2
    Write-Host "  started"
}

# 8. Continuous refinement loop disabled per user request.

# -- 8b. W1z4rD master supervisor (keeps node + web + crypto services alive) --

Write-Host "[8b/8] W1z4rD master supervisor"
$supProc = Find-PythonProcess "w1z4rd_supervisor.py"
if ($supProc) {
    Write-Host "  already running -- pid=$(@($supProc)[0].ProcessId)"
} elseif (Test-Path $supervisorScript) {
    $supRunner = if (Test-Path $evolutionPythonw) { $evolutionPythonw } else { $python }
    Write-Host "  starting w1z4rd_supervisor.py..."
    Start-DetachedProcess -FilePath $supRunner `
        -ArgumentList @($supervisorScript) `
        -WorkingDirectory $brainProject | Out-Null
    Start-Sleep -Seconds 1
    $supProc = Find-PythonProcess "w1z4rd_supervisor.py"
    if ($supProc) {
        Write-Host "  started -- pid=$(@($supProc)[0].ProcessId)"
    } else {
        Write-Host "  WARN: w1z4rd_supervisor.py did not appear in process list"
    }
}

# -- 9. Guardian autonomous recovery agent ----------------------------------

Write-Host "[9/9] Guardian autonomous recovery daemon"
$guardianProc = Find-PythonProcess "monitoring_guardian\guardian.py"
if ($guardianProc) {
    Write-Host "  already running -- pid=$(@($guardianProc)[0].ProcessId)"
} else {
    Write-Host "  starting Guardian recovery daemon..."
    $guardianLog = Join-Path $logsDir "services\guardian.log"
    Start-DetachedProcess -FilePath $python `
        -ArgumentList @("-X","utf8","-u","monitoring_guardian\guardian.py") `
        -WorkingDirectory $projectRoot `
        -RedirectStandardOutput $guardianLog `
        -RedirectStandardError  $guardianLog | Out-Null
    Start-Sleep -Seconds 2
    $guardianProc = Find-PythonProcess "monitoring_guardian\guardian.py"
    if ($guardianProc) {
        Write-Host "  started -- pid=$(@($guardianProc)[0].ProcessId)"
    } else {
        Write-Host "  WARN: Guardian daemon did not appear in process list"
    }
}
# -- open the panel --------------------------------------------------------

if (-not $env:REVENIR_SKIP_BROWSER) {
    Write-Host ""
    Write-Host "Opening dashboard..."
    Start-Process "http://${panelHost}:${panelPort}/"
}
