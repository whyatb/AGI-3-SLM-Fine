param([ValidateRange(1, 65535)][int]$Port = 8000, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
. (Join-Path $PSScriptRoot 'scripts\python_detection.ps1')
if (-not (Get-ChatEMTRuntimeInfo $python)) { throw 'The project Python environment is missing or its interpreter moved. Run Setup ChatEMT.cmd to repair it.' }
New-Item -ItemType Directory -Path '.runtime\tmp' -Force | Out-Null
$env:TEMP = Join-Path $PSScriptRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:DO_NOT_TRACK = '1'
$env:PYTHONUNBUFFERED = '1'
if (-not $NoBrowser) {
    # Wait for the server to be ready before opening the page.
    $browserJob = Start-Job -ArgumentList $Port -ScriptBlock {
        param($LocalPort)
        for ($attempt = 0; $attempt -lt 30; $attempt++) {
            try {
                $response = Invoke-WebRequest -Uri "http://127.0.0.1:$LocalPort/api/status" -UseBasicParsing -TimeoutSec 1
                if ($response.StatusCode -eq 200) {
                    Start-Process "http://127.0.0.1:$LocalPort" -WindowStyle Hidden
                    break
                }
            } catch { }
            Start-Sleep -Milliseconds 500
        }
    }
}
Write-Host "ChatEMT: http://127.0.0.1:$Port (Ctrl+C stops the server)"
# One worker owns one model. Reload mode would repeatedly load GPU weights.
try {
    & $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port --workers 1 --no-access-log
    $serverExitCode = $LASTEXITCODE
} finally {
    if ($browserJob) { Remove-Job -Job $browserJob -Force -ErrorAction SilentlyContinue }
}
if ($serverExitCode) { exit $serverExitCode }
