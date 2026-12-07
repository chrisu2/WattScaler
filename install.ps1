#Requires -RunAsAdministrator
<#
.SYNOPSIS
  WattScaler Zero-Config Windows Installer (Admin PowerShell)
  Verifies Python 3 + nvidia-smi, runs --calibrate, installs a 24/7 SYSTEM service,
  and prints the local OpenAI-compatible proxy URL.
#>
$ErrorActionPreference = "Stop"
$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "`n=== WattScaler Zero-Config Windows Installer ===" -ForegroundColor Cyan

# 1. Verify Python 3 & nvidia-smi
$py = (Get-Command python -ErrorAction Stop).Source
& $py --version
& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# 1.5 Configure Ollama Flash Attention + Q8_0 KV Cache for lower VRAM bandwidth
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "Machine")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "Machine")
Write-Host "Configured OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 (restart Ollama to apply)." -ForegroundColor Green

# 2. Auto-calibrate GPU efficiency knees (writes wattscaler_profile.json)
Write-Host "`nRunning auto-calibration (--sweep-prefill)..." -ForegroundColor Cyan
try {
    & $py "$Dir\wattscaler_proxy.py" --sweep-prefill --model llama3.1:8b
} catch {
    Write-Host "Calibration skipped (Ollama may not be running yet; using safe defaults 2250/1500 MHz)." -ForegroundColor Yellow
}

# 3. Install persistent background service (Windows Scheduled Task running as SYSTEM)
$action = New-ScheduledTaskAction -Execute $py -Argument "`"$Dir\wattscaler_proxy.py`" --max-temp 78" -WorkingDirectory $Dir
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName "WattScaler" -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName "WattScaler"

Write-Host "`nWattScaler service is installed and running 24/7!" -ForegroundColor Green
Write-Host "Point Open WebUI or any OpenAI-compatible client to:" -ForegroundColor White
Write-Host "  http://127.0.0.1:11435/v1" -ForegroundColor Cyan
Write-Host "Health check: http://127.0.0.1:11435/healthz  |  Prometheus: http://127.0.0.1:11435/metrics`n" -ForegroundColor Gray
