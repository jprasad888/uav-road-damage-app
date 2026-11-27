# One-click launcher for the UAV Road Damage Detector (Windows).
#
# First run (on a fresh clone) it sets everything up:
#   finds Python 3.10-3.13 -> creates .venv -> installs requirements -> downloads model/best.pt
#   -> puts "UAV Road Damage Detector" and "Stop UAV Detector" shortcuts on the Desktop.
# Every run: starts the Flask server in the background (if not already running) and opens the browser.
param([switch]$FromShortcut)

$ErrorActionPreference = "Continue"
$root     = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$venvPy   = Join-Path $root ".venv\Scripts\python.exe"
$model    = Join-Path $root "model\best.pt"
$modelUrl = "https://github.com/jprasad888/uav-road-damage-app/releases/download/v1.0/best.pt"
$url      = "http://127.0.0.1:5000"
Add-Type -AssemblyName System.Windows.Forms

function Show-Error($msg) {
    [System.Windows.Forms.MessageBox]::Show($msg, "UAV Road Damage Detector", "OK", "Error") | Out-Null
    exit 1
}
function Test-Server {
    try { Invoke-RestMethod "$url/health" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}
function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }

function Find-Python {
    $cands = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in "3.12", "3.13", "3.11", "3.10") {
            $p = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { $cands += $p.Trim() }
        }
    }
    $cands += (Get-Command python -All -ErrorAction SilentlyContinue | Where-Object { $_.Source -notmatch 'WindowsApps' }).Source
    $cands += Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python31*\python.exe" -ErrorAction SilentlyContinue | ForEach-Object FullName
    $cands += "$env:USERPROFILE\anaconda3\python.exe", "$env:USERPROFILE\miniconda3\python.exe"
    foreach ($c in $cands | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique) {
        $v = & $c -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($v -in "3.10", "3.11", "3.12", "3.13") { return $c }
    }
    return $null
}

function New-Shortcuts {
    $desk = [Environment]::GetFolderPath("Desktop")
    $ps   = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $ws   = New-Object -ComObject WScript.Shell
    $items = @(
        @{ Name = "UAV Road Damage Detector"; Script = "start_app.ps1"; Icon = "app_icon.ico";  Extra = " -FromShortcut"; Desc = "Start the UAV Road Damage Detector and open it in the browser" },
        @{ Name = "Stop UAV Detector";        Script = "stop_app.ps1";  Icon = "stop_icon.ico"; Extra = "";              Desc = "Stop the UAV Road Damage Detector server" }
    )
    foreach ($it in $items) {
        $s = $ws.CreateShortcut((Join-Path $desk "$($it.Name).lnk"))
        $s.TargetPath       = $ps
        $s.Arguments        = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $root $it.Script)`"$($it.Extra)"
        $s.WorkingDirectory = $root
        $s.IconLocation     = Join-Path $root "static\icons\$($it.Icon)"
        $s.WindowStyle      = 7
        $s.Description      = $it.Desc
        $s.Save()
    }
}

# ---------------------------------------------------------------- first-run setup
$needSetup = -not (Test-Path $venvPy) -or -not (Test-Path $model)
if ($needSetup -and $FromShortcut) {
    # the shortcut runs hidden; re-open in a visible window so the user can watch the setup
    Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit 0
}

if (-not (Test-Path $venvPy)) {
    Step "Looking for Python 3.10 - 3.13"
    $py = Find-Python
    if (-not $py) {
        $ans = [System.Windows.Forms.MessageBox]::Show("Python 3.10 - 3.13 was not found.`n`nInstall Python 3.12 now with winget?", "UAV Road Damage Detector", "YesNo", "Question")
        if ($ans -ne "Yes") { Show-Error "Please install Python 3.12 from https://www.python.org/downloads/ and run this again." }
        winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
        $py = Find-Python
        if (-not $py) { Show-Error "Python was installed but could not be found. Please restart the PC and run this again." }
    }
    Write-Host "    using $py"

    Step "Creating virtual environment (.venv)"
    & $py -m venv (Join-Path $root ".venv")
    if ($LASTEXITCODE -ne 0) { Show-Error "Could not create the virtual environment." }

    Step "Installing packages (first time only, this downloads about 1 GB and can take several minutes)"
    & $venvPy -m pip install --upgrade pip
    & $venvPy -m pip install -r (Join-Path $root "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -Recurse -Force (Join-Path $root ".venv") -ErrorAction SilentlyContinue
        Show-Error "Installing the Python packages failed. Check your internet connection and run this again."
    }

    Step "Checking that the packages load"
    & $venvPy -c "import numpy, cv2, torch, ultralytics; print('    ok: torch', torch.__version__)"
    if ($LASTEXITCODE -ne 0) {
        Show-Error "The packages were installed but could not be loaded.`nIf Windows 'Smart App Control' is on, it may be blocking new DLLs (see the console window for the exact error)."
    }
}

if (-not (Test-Path $model)) {
    Step "Downloading the trained model (66 MB)"
    curl.exe -L --fail -o $model $modelUrl
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $model)) { Remove-Item $model -ErrorAction SilentlyContinue; Show-Error "Could not download the model from:`n$modelUrl" }
    $want = (Get-Content (Join-Path $root "model\model_config.json") -Raw | ConvertFrom-Json).weights_sha256
    $got  = (Get-FileHash $model -Algorithm SHA256).Hash.ToLower()
    if ($want -and $got -ne $want.ToLower()) { Remove-Item $model; Show-Error "The downloaded model file is corrupt (SHA-256 mismatch). Please run this again." }
    Write-Host "    SHA-256 verified"
}

$desk = [Environment]::GetFolderPath("Desktop")
if ($needSetup -or -not (Test-Path (Join-Path $desk "UAV Road Damage Detector.lnk"))) {
    Step "Creating Desktop shortcuts"
    New-Shortcuts
}

# ---------------------------------------------------------------- start + open
if (-not (Test-Server)) {
    Step "Starting the detector (loading the model takes a few seconds)"
    Start-Process -FilePath $venvPy -ArgumentList "app.py" -WorkingDirectory $root -WindowStyle Hidden
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 2
        if (Test-Server) { $ready = $true; break }
    }
    if (-not $ready) { Show-Error "The server did not start within 2 minutes.`nRun this in the project folder to see the error:`n.venv\Scripts\python.exe app.py" }
}

Start-Process $url
if ($needSetup) { Step "Done. Next time just double-click 'UAV Road Damage Detector' on the Desktop."; Start-Sleep -Seconds 4 }
