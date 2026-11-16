# Shared by setup/start. No global PATH or Python installation is changed.
function Get-ChatEMTRuntimeInfo {
    param([string]$Executable)
    if (-not (Test-Path -LiteralPath $Executable -PathType Leaf)) { return $null }
    try {
        $probe = & $Executable (Join-Path $PSScriptRoot 'python_runtime.py') --json 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        return ($probe | ConvertFrom-Json)
    } catch { return $null }
}

function Find-ChatEMTPython {
    param([string]$ExplicitExecutable = '')
    if ($ExplicitExecutable) {
        $command = Get-Command $ExplicitExecutable -ErrorAction SilentlyContinue
        $path = if ($command) { $command.Source } else { $ExplicitExecutable }
        $info = Get-ChatEMTRuntimeInfo $path
        if (-not $info) { throw 'The selected interpreter is not working standard x64 Python 3.12+. Check -PythonExe and the Python installation.' }
        return $info
    }

    $candidates = @()
    foreach ($name in @('python', 'python3')) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        # A Store redirect alias can open a storefront instead of running Python.
        if ($command -and $command.Source -notlike '*\Microsoft\WindowsApps\*') { $candidates += $command.Source }
    }
    foreach ($root in @('HKCU:\Software\Python', 'HKLM:\Software\Python', 'HKLM:\Software\WOW6432Node\Python')) {
        if (Test-Path $root) {
            Get-ChildItem $root -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -eq 'InstallPath' } | ForEach-Object {
                $entry = Get-ItemProperty -LiteralPath $_.PSPath
                if ($entry.ExecutablePath) { $candidates += $entry.ExecutablePath }
                elseif ($entry.'(default)') { $candidates += Join-Path $entry.'(default)' 'python.exe' }
            }
        }
    }
    $launchers = @()
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) { $launchers += $launcher.Source }
    $launchers += @((Join-Path $env:LOCALAPPDATA 'Programs\Python\Launcher\py.exe'), (Join-Path $env:WINDIR 'py.exe'))
    foreach ($path in ($launchers | Select-Object -Unique)) {
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            try {
                & $path -0p 2>$null | ForEach-Object {
                    if ($_ -match '([A-Za-z]:\\.*python(?:\d+(?:\.\d+)?)?\.exe)\s*$') { $candidates += $matches[1].Trim() }
                }
            } catch { }
        }
    }
    foreach ($root in @((Join-Path $env:LOCALAPPDATA 'Programs\Python'), (Join-Path $env:LOCALAPPDATA 'Python'))) {
        if (Test-Path -LiteralPath $root) {
            Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue | ForEach-Object { $candidates += Join-Path $_.FullName 'python.exe' }
        }
    }
    $valid = @($candidates | Select-Object -Unique | ForEach-Object { Get-ChatEMTRuntimeInfo $_ })
    $selected = $valid | Sort-Object -Property @{Expression = { [version]$_.version }; Descending = $true} | Select-Object -First 1
    if (-not $selected) { throw 'Install standard 64-bit Python 3.12 or newer from python.org, or pass -PythonExe "C:\path\to\python.exe".' }
    return $selected
}
