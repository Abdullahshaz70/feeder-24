<#
FEEDER-24 demo launcher: starts the backend and a public tunnel, then opens the dashboard.

  Easiest: double-click start_demo.bat in the project folder.
  PowerShell: powershell -ExecutionPolicy Bypass -File .\start_demo.ps1

Steps
  1. Frees port 8000 if an older FEEDER-24 backend holds it, so the newest models load.
  2. Starts the backend in its own window. Keep that window open.
  3. Waits until http://127.0.0.1:8000/health reports ready.
  4. Starts a Cloudflare quick tunnel in its own window. Keep that window open.
  5. Copies the public https://....trycloudflare.com address to the clipboard and opens
     https://feeder-24-red.vercel.app. Paste the address in Backend settings, then Verify and save.

Options
  -Token <text>      Operator token for the scenario form. Default: $env:FEEDER_OPERATOR_TOKEN,
                     otherwise a random token is generated and printed.
  -DataDir <folder>  Test folder to load (same layout as data\test). Default: data\test.
  -NoTunnel          Local only, no public address.
  -KeepRunning       Reuse a FEEDER-24 backend that is already running.
  -DryRun            Show what would happen without starting or stopping anything.

Stop everything by closing the backend and tunnel windows.
#>
[CmdletBinding()]
param(
    [string]$Token = $env:FEEDER_OPERATOR_TOKEN,
    [string]$DataDir = $env:FEEDER_DATA_DIR,
    [switch]$NoTunnel,
    [switch]$KeepRunning,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Backend = Join-Path $Root 'backend'
$Site = 'https://feeder-24-red.vercel.app'
$Port = 8000
$Local = "http://127.0.0.1:$Port"

function Write-Step([string]$Text) { Write-Host ''; Write-Host "==> $Text" -ForegroundColor Cyan }

function Get-Health([string]$Base) {
    try { return Invoke-RestMethod -Uri "$Base/health" -TimeoutSec 5 } catch { return $null }
}

function Read-Shared([string]$Path) {
    # cloudflared keeps its log file open for writing, so read it with shared access.
    try {
        $stream = [System.IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
        try { return (New-Object System.IO.StreamReader($stream)).ReadToEnd() } finally { $stream.Dispose() }
    } catch { return '' }
}

function Find-Cloudflared {
    $command = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $candidates = @("$env:USERPROFILE\bin\cloudflared.exe", "$env:TEMP\cloudflared-windows-amd64.exe",
                    "$env:ProgramFiles\cloudflared\cloudflared.exe", "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe")
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) { return $candidate }
    }
    return $null
}

if ($DryRun) { Write-Host 'DRY RUN: nothing will be started or stopped.' -ForegroundColor Yellow }

# 1. Port 8000
Write-Step "Checking port $Port"
$reuse = $false
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($listener) {
    $ownerId = $listener.OwningProcess
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$ownerId"
    $ours = $owner -and ($owner.CommandLine -match 'uvicorn\s+app:app')
    if (-not $ours) {
        $name = if ($owner) { $owner.Name } else { 'unknown program' }
        throw "Port $Port is used by another program (PID $ownerId, $name). Close it and run this again."
    }
    if ($KeepRunning) {
        Write-Host "A FEEDER-24 backend is already running (PID $ownerId). Reusing it."
        $reuse = $true
    } elseif ($DryRun) {
        Write-Host "Would stop the older FEEDER-24 backend (PID $ownerId) so the newest models load."
    } else {
        Write-Host "Stopping the older FEEDER-24 backend (PID $ownerId) so the newest models load."
        Stop-Process -Id $ownerId -Force
        Start-Sleep -Seconds 2
    }
} else {
    Write-Host "Port $Port is free."
}

# 2. Backend
if (-not $Token) {
    $bytes = New-Object byte[] 18
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $Token = [Convert]::ToBase64String($bytes) -replace '[+/=]', ''
    $tokenNote = 'generated for this session'
} else {
    $tokenNote = 'from -Token or FEEDER_OPERATOR_TOKEN'
}
$env:FEEDER_ORIGINS = "$Site,http://localhost:5173,http://127.0.0.1:5173"
$env:FEEDER_OPERATOR_TOKEN = $Token
if ($DataDir) {
    $env:FEEDER_DATA_DIR = (Resolve-Path $DataDir).Path
    Write-Host "Data folder: $env:FEEDER_DATA_DIR"
} else {
    Remove-Item Env:FEEDER_DATA_DIR -ErrorAction SilentlyContinue
    Write-Host "Data folder: $(Join-Path $Root 'data\test')"
}

if (-not $reuse) {
    Write-Step 'Starting the backend in a new window (keep it open)'
    if ($DryRun) {
        Write-Host "Would run start_backend.bat in $Backend"
    } else {
        # Full path: on this machine cmd did not find the script by bare name even with -WorkingDirectory set.
        $script = Join-Path $Backend 'start_backend.bat'
        Start-Process -FilePath 'cmd.exe' -ArgumentList '/k', "title FEEDER-24 backend && `"$script`"" -WorkingDirectory $Backend
    }
}

Write-Step 'Waiting for the backend to load the models and data'
$health = $null
if ($DryRun) {
    $health = Get-Health $Local
    $status = if ($health) { $health.status } else { 'not running' }
    Write-Host "Current backend status: $status"
} else {
    $deadline = (Get-Date).AddMinutes(3)
    while ((Get-Date) -lt $deadline) {
        $health = Get-Health $Local
        if ($health -and $health.status -eq 'ready') { break }
        Write-Host '.' -NoNewline
        Start-Sleep -Seconds 2
    }
    Write-Host ''
    if (-not ($health -and $health.status -eq 'ready')) {
        throw 'The backend did not become ready within 3 minutes. Read the error in the backend window.'
    }
    $failed = @($health.components_unavailable.PSObject.Properties | ForEach-Object { $_.Name })
    if ($failed.Count -gt 0) {
        Write-Warning "The backend is up, but these parts failed to load: $($failed -join ', '). See the backend window."
    } else {
        Write-Host "Backend ready at $Local" -ForegroundColor Green
    }
}

if ($NoTunnel) {
    Write-Step 'Local only'
    Write-Host "Open $Site (or http://localhost:5173 after 'npm run dev' in frontend), click Backend settings,"
    Write-Host "enter $Local, then click Verify and save."
    Write-Host "Operator token for the scenario form ($tokenNote): $Token" -ForegroundColor Yellow
    return
}

# 3. Tunnel
Write-Step 'Starting the Cloudflare tunnel in a new window (keep it open)'
$cloudflared = Find-Cloudflared
if (-not $cloudflared) {
    throw ("cloudflared was not found. Download https://github.com/cloudflare/cloudflared/releases/latest/download/" +
           "cloudflared-windows-amd64.exe, save it as $env:USERPROFILE\bin\cloudflared.exe, and run this again.")
}
Write-Host "Using $cloudflared"
$older = @(Get-Process cloudflared -ErrorAction SilentlyContinue)
if ($older.Count -gt 0) {
    Write-Warning "$($older.Count) cloudflared process(es) already running. Use the new address below and close old tunnel windows."
}
$log = Join-Path $env:TEMP ('feeder24-tunnel-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date))
$tunnel = "`"$cloudflared`" tunnel --edge-ip-version 4 --url $Local --logfile `"$log`""
if ($DryRun) {
    Write-Host "Would run: $tunnel"
    return
}
Start-Process -FilePath 'cmd.exe' -ArgumentList '/k', "title FEEDER-24 tunnel && $tunnel"

$url = $null
$deadline = (Get-Date).AddSeconds(90)
while (-not $url -and (Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 1
    $match = [regex]::Match((Read-Shared $log), 'https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com')
    if ($match.Success) { $url = $match.Value }
}
if (-not $url) {
    Write-Warning 'Could not read the tunnel address automatically. Copy the https://....trycloudflare.com address from the tunnel window.'
    Write-Host "Then open $Site, click Backend settings, paste it, and click Verify and save."
    Write-Host "Operator token for the scenario form ($tokenNote): $Token" -ForegroundColor Yellow
    return
}

Write-Host "Tunnel address: $url" -ForegroundColor Green
Write-Host 'Checking that it is reachable (a new address can take a few seconds)...'
$public = $null
for ($i = 0; $i -lt 20 -and -not $public; $i++) {
    Start-Sleep -Seconds 3
    $public = Get-Health $url
}
if ($public) {
    Write-Host "Public health check OK: $url/health" -ForegroundColor Green
} else {
    Write-Warning "The address is not reachable yet. Try $url/health in a browser in a minute."
}

Set-Clipboard -Value $url
Start-Process $Site

Write-Step 'Connect the dashboard'
Write-Host "1. $Site is opening in your browser."
Write-Host "2. Click Backend settings (gear icon) and paste the address (already copied): $url"
Write-Host '3. Click Verify and save.'
Write-Host ''
Write-Host "Operator token for the scenario form ($tokenNote): $Token" -ForegroundColor Yellow
Write-Host 'Keep the backend and tunnel windows open and the laptop awake. Close both windows to stop.'
