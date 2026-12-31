# Virtual AI Band: one-command installer and launcher (Windows PowerShell).
#   irm https://raw.githubusercontent.com/DG3-here/Virtual-AI-Band/main/install.ps1 | iex
$ErrorActionPreference = "Stop"
$Repo = "https://github.com/DG3-here/Virtual-AI-Band.git"
$Dir = if ($env:VAB_DIR) { $env:VAB_DIR } else { Join-Path $HOME "Virtual-AI-Band" }

function Say($m) { Write-Host ""; Write-Host "==> $m" -ForegroundColor Magenta }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "git is missing. Install it from https://git-scm.com and run this command again." }

Say "1/4  Getting the app into $Dir"
if (Test-Path (Join-Path $Dir ".git")) { git -C $Dir pull --ff-only -q } else { git clone -q $Repo $Dir }
Set-Location $Dir

Say "2/4  Preparing Python 3.12"
$Py = Join-Path $Dir ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
  if (Get-Command py -ErrorAction SilentlyContinue) { py -3.12 -m venv .venv }
  else {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
      Write-Host "Python 3.12 not found, installing the small 'uv' helper to fetch it..."
      powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
      $env:Path = "$HOME\.local\bin;$env:Path"
    }
    uv venv --python 3.12 .venv -q
  }
}

Say "3/4  Installing libraries (first time only, takes a minute or two)"
$Stamp = Join-Path $Dir ".venv\.installed"
if (-not (Test-Path $Stamp)) {
  Get-Content requirements.txt | Where-Object { $_ -notmatch "scikit" } | Set-Content .venv\requirements.run.txt
  if (Get-Command uv -ErrorAction SilentlyContinue) { uv pip install -q --python $Py -r .venv\requirements.run.txt }
  else { & $Py -m pip install -q --disable-pip-version-check -r .venv\requirements.run.txt }
  New-Item $Stamp -ItemType File | Out-Null
}

Say "4/4  Starting Virtual AI Band (allow camera access if asked, press Q in the window to quit)"
& $Py main.py
