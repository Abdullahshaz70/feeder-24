<#
FEEDER-24 watchdog: keeps the backend and the Cloudflare tunnel running for evaluation.

  powershell -ExecutionPolicy Bypass -WindowStyle Hidden -File .\keep_alive.ps1

Every 20 seconds it checks http://127.0.0.1:8000/health and the cloudflared process.
- Backend down: restarts it (same port, so the tunnel address keeps working).
- Tunnel gone: starts a new one. The new public address is written to tunnel_url.txt
  and a shareable dashboard link to dashboard_link.txt (both in this folder, not committed).
Log: keep_alive.log in this folder. Stop: Stop-Process on the watchdog's PowerShell process.
#>
param([string]$Token = $env:FEEDER_OPERATOR_TOKEN)

$Root = $PSScriptRoot
$Script = Join-Path $Root 'backend\start_backend.bat'
$Log = Join-Path $Root 'keep_alive.log'
$Site = 'https://feeder-24-red.vercel.app'
$Cloudflared = @((Get-Command cloudflared -ErrorAction SilentlyContinue).Source, "$env:USERPROFILE\bin\cloudflared.exe") |
    Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

function Write-Log([string]$Text) { Add-Content -Path $Log -Value ("{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $Text) }
function Test-Backend { try { (Invoke-RestMethod http://127.0.0.1:8000/health -TimeoutSec 5).status -eq 'ready' } catch { $false } }

if (-not $Token) { $Token = 'feeder24-' + [guid]::NewGuid().ToString('N') }
$env:FEEDER_OPERATOR_TOKEN = $Token
$env:FEEDER_ORIGINS = "$Site,http://localhost:5173,http://127.0.0.1:5173"
Write-Log "watchdog started (PID $PID)"

while ($true) {
    if (-not (Test-Backend)) {
        Start-Sleep -Seconds 10                      # allow a slow start or a brief hiccup
        if (-not (Test-Backend)) {
            $busy = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
            if ($busy) { Stop-Process -Id $busy[0].OwningProcess -Force -ErrorAction SilentlyContinue; Start-Sleep 2 }
            Write-Log 'backend not responding: restarting'
            Start-Process cmd.exe -ArgumentList '/c', "`"$Script`"" -WorkingDirectory (Split-Path $Script) -WindowStyle Hidden
            for ($i = 0; $i -lt 60 -and -not (Test-Backend); $i++) { Start-Sleep 2 }
            Write-Log ("backend ready: {0}" -f (Test-Backend))
        }
    }
    if ($Cloudflared -and -not (Get-Process cloudflared -ErrorAction SilentlyContinue)) {
        $tlog = Join-Path $env:TEMP ('feeder24-tunnel-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date))
        Write-Log 'tunnel not running: starting a new one (the address will change)'
        Start-Process $Cloudflared -ArgumentList 'tunnel', '--edge-ip-version', '4', '--url', 'http://127.0.0.1:8000', '--logfile', $tlog -WindowStyle Hidden
        $url = $null
        for ($i = 0; $i -lt 60 -and -not $url; $i++) {
            Start-Sleep 1
            try { $fs = [IO.File]::Open($tlog, 'Open', 'Read', 'ReadWrite'); $text = (New-Object IO.StreamReader($fs)).ReadToEnd(); $fs.Dispose() } catch { $text = '' }
            $m = [regex]::Match($text, 'https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com'); if ($m.Success) { $url = $m.Value }
        }
        if ($url) {
            Set-Content (Join-Path $Root 'tunnel_url.txt') $url -Encoding ascii
            Set-Content (Join-Path $Root 'dashboard_link.txt') "$Site/?backend=$url" -Encoding ascii
            Write-Log "new tunnel address: $url"
        } else { Write-Log 'tunnel started but no address found yet' }
    }
    Start-Sleep -Seconds 20
}
