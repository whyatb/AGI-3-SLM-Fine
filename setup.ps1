param(
    [string]$PythonExe = "",
    [switch]$SkipModelDownload,
    [switch]$CheckOnly,
    [switch]$RebuildEnvironment
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Path '.runtime\tmp','.runtime\pip-cache' -Force | Out-Null
$env:TEMP = Join-Path $PSScriptRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
. (Join-Path $PSScriptRoot 'scripts\python_detection.ps1')
$existingPython = Get-ChatEMTRuntimeInfo $python

if ($CheckOnly) {
    if (-not $existingPython) { throw 'No working project environment. Run Setup ChatEMT.cmd to create or repair it.' }
    $checkArgs = @('scripts\check_install.py')
    if ($SkipModelDownload) { $checkArgs += '--skip-model' }
    & $python @checkArgs
    if ($LASTEXITCODE -ne 0) { throw 'The installation check failed. See the details above.' }
    exit 0
}

Write-Host 'ChatEMT setup: Windows x64, Python 3.12 or newer, NVIDIA CUDA GPU.'
Write-Host 'This one-time step downloads Python packages and about 4.6 GB of model files.'
Write-Host 'Allow about 25 GB of free disk space for packages, download caches, and model files.'

if (-not $existingPython -or $RebuildEnvironment) {
    $selectedPython = Find-ChatEMTPython -ExplicitExecutable $PythonExe
    Write-Host "Selected Python $($selectedPython.version): $($selectedPython.executable)"
    $environmentPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '.venv'))
    if (Test-Path -LiteralPath $environmentPath) {
        $backupPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('.venv.backup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 6))))
        $expectedRoot = [IO.Path]::GetFullPath($PSScriptRoot).TrimEnd('\') + '\'
        if ($environmentPath -ne ($expectedRoot + '.venv') -or -not $backupPath.StartsWith(($expectedRoot + '.venv.backup-'), [StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $backupPath)) {
            throw 'Environment backup path validation failed.'
        }
        Move-Item -LiteralPath $environmentPath -Destination $backupPath
        Write-Host "Preserved the previous environment at $backupPath"
    }
    & $selectedPython.executable -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project Python environment.' }
} elseif ($PythonExe) {
    Write-Host 'Reusing the working project environment. Add -RebuildEnvironment to switch its base Python.'
}
$runtime = Get-ChatEMTRuntimeInfo $python
if (-not $runtime) { throw 'The project Python environment is not working. See QUICKSTART.md.' }
Write-Host "Project Python $($runtime.version)"
& $python -m ensurepip --upgrade
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize pip.' }
& $python -m pip install --only-binary=:all: --cache-dir '.runtime\pip-cache' 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch installation failed on Python $($runtime.version). Check internet access and wheel availability for this version; use -PythonExe and -RebuildEnvironment to select another installed Python 3.12+." }
$requirements = if (Test-Path -LiteralPath 'requirements-lock.txt') { 'requirements-lock.txt' } else { 'requirements-dev.txt' }
& $python -m pip install --only-binary=:all: --cache-dir '.runtime\pip-cache' -r $requirements
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed on Python $($runtime.version). The pinned packages must publish compatible wheels; see the pip error above before choosing another Python 3.12+ interpreter." }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Installed dependencies are inconsistent.' }
& $python scripts\check_install.py --skip-model
if ($LASTEXITCODE -ne 0) { throw 'The Python/GPU execution check failed. See QUICKSTART.md.' }
if (-not $SkipModelDownload) {
    & $python scripts\download_model.py
    if ($LASTEXITCODE -ne 0) { throw 'Model download failed. Re-run setup to resume.' }
    & $python scripts\check_install.py
    if ($LASTEXITCODE -ne 0) { throw 'The installation check failed.' }
}
if ($SkipModelDownload) {
    Write-Host 'Packages installed. Model download was skipped; use -CheckOnly to verify any existing model files.'
} else {
    Write-Host 'Setup complete. Double-click Start ChatEMT.cmd. Later use needs no internet.'
}

