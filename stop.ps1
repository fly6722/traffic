$ErrorActionPreference = 'Stop'
$projectScript = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'server.py'))
$matches = Get-CimInstance -ClassName Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -and
    ($_.CommandLine.Contains($projectScript) -or $_.CommandLine.Contains('outputs\car-detection\server.py'))
}

if (-not $matches) {
    Write-Host '汽車偵測服務目前未執行。'
    exit 0
}

foreach ($process in $matches) {
    Stop-Process -Id $process.ProcessId -Force
    Write-Host "已停止本機辨識服務（PID $($process.ProcessId)）。"
}

