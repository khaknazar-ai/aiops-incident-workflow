# Starts or stops the whole local application. Use start-aiops.cmd and stop-aiops.cmd.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('start', 'stop')]
    [string]$Mode,
    [string]$Model = 'qwen3.8:27b-q4_K_M',
    # Answer yes to every question and do not open the browser.
    [switch]$Unattended
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$launcher = Join-Path $root 'ollama-local.ps1'
$projectPath = Join-Path $root '.ollama-demo-state.json'
$envPath = Join-Path $root '.env.ollama.local'
$logs = Join-Path $root 'output\app'
$statePath = Join-Path $logs 'running.json'
$ollamaUrl = 'http://127.0.0.1:11434'
$services = @('api', 'worker', 'dispatcher')
$modelChosen = $PSBoundParameters.ContainsKey('Model')

function Write-Step([string]$Text) { Write-Host "  $Text" }

function Confirm-Step([string]$Question) {
    if ($Unattended) { return $true }
    return (Read-Host "$Question [y/n]") -match '^\s*(y|yes)\s*$'
}

function Test-Url([string]$Url) {
    try { return (Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 }
    catch { return $false }
}

# Runs a native command; its messages on the error stream are not PowerShell errors.
function Invoke-Native([string]$File, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    $output = & $File @Arguments 2>$null
    return [pscustomobject]@{ Code = $LASTEXITCODE; Output = @($output) }
}

function Test-Docker { return (Invoke-Native 'docker' @('info', '--format', '{{.ServerVersion}}')).Code -eq 0 }

function Start-Logged([string]$Name, [string]$File, [string]$Arguments) {
    return Start-Process -FilePath $File -ArgumentList $Arguments -WorkingDirectory $root `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logs "$Name.log") `
        -RedirectStandardError (Join-Path $logs "$Name.err.log")
}

function Start-Launcher([string]$Name, [string]$Arguments) {
    return Start-Logged $Name 'powershell.exe' `
        "-NoProfile -ExecutionPolicy Bypass -File `"$launcher`" $Arguments"
}

function Invoke-Launcher([string]$Name, [string]$Arguments) {
    $process = Start-Launcher $Name $Arguments
    $null = $process.Handle  # keeps the exit code available after the process ends
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw "Step '$Name' failed." }
}

# A process id can be reused, so a process counts as ours only with the same start time.
function Get-OwnProcess([object]$Entry) {
    if (-not $Entry) { return $null }
    $process = Get-Process -Id $Entry.id -ErrorAction SilentlyContinue
    if ($process -and $process.StartTime.ToUniversalTime().ToString('o') -ceq $Entry.started) { return $process }
    return $null
}

function New-Entry([object]$Process) {
    return [pscustomobject]@{ id = $Process.Id; started = $Process.StartTime.ToUniversalTime().ToString('o') }
}

function Stop-Own([object]$Entry) {
    $process = Get-OwnProcess $Entry
    if ($process) { $null = Invoke-Native 'taskkill.exe' @('/PID', "$($process.Id)", '/T', '/F') }
}

function Read-State {
    if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) { return $null }
    # ConvertFrom-Json in newer versions turns timestamps into dates; read them as text.
    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    foreach ($entry in @($state.api, $state.worker, $state.dispatcher, $state.ollama)) {
        if ($entry -and $entry.started -is [DateTime]) { $entry.started = $entry.started.ToUniversalTime().ToString('o') }
    }
    return $state
}

function Save-State([object]$State) {
    $State | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $statePath -Encoding utf8
}

function Get-Project {
    if (-not (Test-Path -LiteralPath $projectPath -PathType Leaf)) { return $null }
    return Get-Content -LiteralPath $projectPath -Raw | ConvertFrom-Json
}

function Stop-Everything([object]$State) {
    $clean = $true
    foreach ($name in $services) { Stop-Own $State.$name }
    $project = Get-Project
    if ($project -and (Test-Docker)) {
        Write-Step 'Stopping the database (its data is kept)'
        try { Invoke-Launcher 'stop' 'stop' }
        catch {
            $clean = $false
            Write-Host "  The database did not stop: see $logs" -ForegroundColor Yellow
        }
    }
    # An Ollama that was already on may serve other programs, so its models are left alone.
    # It unloads an unused model by itself after a few minutes.
    if ($State.ollama) { Write-Step 'Stopping Ollama'; Stop-Own $State.ollama }
    if ($State.docker_started -and (Test-Docker)) {
        if ((Invoke-Native 'docker' @('ps', '--quiet')).Output.Count -eq 0) {
            Write-Step 'Stopping Docker Desktop'
            $null = Invoke-Native 'docker' @('desktop', 'stop')
        } else {
            Write-Step 'Docker stays on: another container is running'
        }
    }
    # Kept after a failure, so that the stop file can be used again.
    if ($clean -and (Test-Path -LiteralPath $statePath)) { Remove-Item -LiteralPath $statePath }
    return $clean
}

function Exit-Lock {
    if ($script:locked) { $script:locked = $false; $mutex.ReleaseMutex() }
}

function Show-Page([int]$Port) {
    Exit-Lock  # the window may stay open while the application runs
    $page = "http://127.0.0.1:$Port/dashboard"
    Write-Host "Ready: $page" -ForegroundColor Green
    if ($Unattended) { return }
    Start-Process $page
    if ((Read-Host 'Type c and press Enter to copy the sign-in key, or just press Enter to close') -match '^\s*c\s*$') {
        $line = Get-Content -LiteralPath $envPath | Where-Object { $_ -match '^AGENTOPS_API_KEYS=' } | Select-Object -First 1
        $entry = ($line -replace '^AGENTOPS_API_KEYS=', '').Trim().Split(',')[0]
        Set-Clipboard -Value $entry.Substring(0, $entry.LastIndexOf('='))
        Write-Host 'Copied. Paste it into the sign-in page.'
        Start-Sleep -Seconds 2
    }
}

function Start-Everything {
    foreach ($command in @('docker', 'ollama')) {
        if (-not (Get-Command $command -ErrorAction SilentlyContinue)) { throw "'$command' is not installed or not on PATH." }
    }
    $null = New-Item -ItemType Directory -Force -Path $logs
    $project = Get-Project
    $state = Read-State
    if ($state) {
        $alive = @($services | Where-Object { Get-OwnProcess $state.$_ })
        if ($alive.Count -eq $services.Count -and (Test-Url "http://127.0.0.1:$($project.api_port)/ready")) {
            Write-Step 'Already running'
            Show-Page $project.api_port
            return
        }
        Write-Step 'Cleaning up after an unfinished start'
        if (-not (Stop-Everything $state)) { throw 'The previous start could not be cleaned up.' }
    }
    if ($project -and $modelChosen -and $Model -cne $project.model) {
        throw "The saved local project uses $($project.model). To use another model, first move .ollama-demo-state.json away."
    }
    $port = if ($project) { [int]$project.api_port } else { 8001 }
    if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) {
        throw "Port $port is used by another program. Nothing was started."
    }
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $used = (Invoke-Native 'nvidia-smi' @('--query-gpu=memory.used', '--format=csv,noheader,nounits')).Output |
            Select-Object -First 1
        # The tool can answer with text instead of a number; then the check is skipped.
        if ($used -match '^\s*\d+\s*$' -and [int]$used -gt 4000 -and -not (Confirm-Step "The graphics card is busy ($used MiB used). The model may be slow or disturb that program. Continue?")) {
            Write-Step 'Nothing was started'
            return
        }
    }
    $state = [pscustomobject]@{ docker_started = $false; ollama = $null; api = $null; worker = $null; dispatcher = $null }
    try {
        if (-not (Test-Docker)) {
            Write-Step 'Starting Docker Desktop (up to 2 minutes)'
            $state.docker_started = $true
            Save-State $state
            $null = Invoke-Native 'docker' @('desktop', 'start')
            for ($i = 0; $i -lt 60 -and -not (Test-Docker); $i++) { Start-Sleep -Seconds 2 }
            if (-not (Test-Docker)) { throw 'Docker did not start. Open Docker Desktop and try again.' }
        }
        if (-not (Test-Url "$ollamaUrl/api/version")) {
            Write-Step 'Starting Ollama'
            $env:OLLAMA_HOST = '127.0.0.1:11434'
            $state.ollama = New-Entry (Start-Logged 'ollama' 'ollama.exe' 'serve')
            Save-State $state
            for ($i = 0; $i -lt 30 -and -not (Test-Url "$ollamaUrl/api/version"); $i++) { Start-Sleep -Seconds 1 }
        }
        Write-Step 'Starting the database'
        Invoke-Launcher 'infra' $(if ($project) { 'infra -ReuseExistingProject' } else { "infra -Model `"$Model`"" })
        Invoke-Launcher 'migrate' 'migrate'
        $project = Get-Project
        Write-Step "Starting the application with $($project.model)"
        foreach ($name in $services) {
            $state.$name = New-Entry (Start-Launcher $name $name)
            Save-State $state
        }
        $ready = $false
        for ($i = 0; $i -lt 60 -and -not $ready; $i++) {
            Start-Sleep -Seconds 1
            foreach ($name in $services) {
                if (-not (Get-OwnProcess $state.$name)) { throw "Step '$name' stopped unexpectedly." }
            }
            $workerLog = Get-Content -LiteralPath (Join-Path $logs 'worker.log'), (Join-Path $logs 'worker.err.log') -Raw
            $ready = ("$workerLog" -match 'celery@\S+ ready') -and (Test-Url "http://127.0.0.1:$($project.api_port)/ready")
        }
        if (-not $ready) { throw 'The application did not become ready in time.' }
    } catch {
        Write-Host "Could not start: $($_.Exception.Message)" -ForegroundColor Red
        if ($_.Exception.Message -match "Step '(\w+)'") {
            Get-Content -LiteralPath (Join-Path $logs "$($Matches[1]).err.log") -Tail 8 -ErrorAction SilentlyContinue |
                ForEach-Object { Write-Host "    $_" }
        }
        Write-Host "Logs: $logs"
        $null = Stop-Everything $state
        exit 1
    }
    Show-Page $project.api_port
}

trap {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\aiops-app')
try { $script:locked = $mutex.WaitOne(0) }
catch [System.Threading.AbandonedMutexException] { $script:locked = $true }
if (-not $script:locked) { throw 'Another start or stop is still in progress. Wait for it to finish.' }

if ($Mode -eq 'start') {
    Write-Host 'Starting AIOPS'
    Start-Everything
    exit 0
}

Write-Host 'Stopping AIOPS'
$state = Read-State
if (-not $state) {
    Write-Step 'It was not started with start-aiops.cmd, so nothing was stopped'
    exit 0
}
$project = Get-Project
if ($project -and (Get-OwnProcess $state.worker) -and (Test-Docker)) {
    $query = "select count(*) from agent_runs where status in ('QUEUED', 'RUNNING')"
    $active = (Invoke-Native 'docker' @('exec', "$($project.project)-postgres-1", 'psql', '-U', 'agentops', '-d', 'agentops', '-Atc', $query)).Output |
        Select-Object -First 1
    if ([int]$active -gt 0 -and -not (Confirm-Step "$active investigation(s) are still running and would be interrupted. Stop anyway?")) {
        Write-Step 'Still running'
        exit 0
    }
}
if (-not (Stop-Everything $state)) { exit 1 }
Write-Host 'Stopped.' -ForegroundColor Green
exit 0
