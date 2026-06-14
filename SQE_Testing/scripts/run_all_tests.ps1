$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$project = Split-Path -Parent $root
Set-Location $root

python -m pip install -r requirements-test.txt
python -m playwright install chromium firefox webkit

if (Test-Path package.json) {
    npm install
}

$env:APP_URL = if ($env:APP_URL) { $env:APP_URL } else { "http://localhost:8501" }

python -m pytest tests `
  --cov="$project" `
  --cov-report=term-missing `
  --cov-report=html:reports/coverage-html

if (Test-Path node_modules\.bin\allure.cmd) {
    npm run allure:generate
}

