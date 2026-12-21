# Start from any working directory using the Hub's root interpreter.
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Run setup.ps1 first to create the root environment.'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -B -c "import sys; sys.exit(sys.version_info[:2] != (3,12))"
    if ($LASTEXITCODE) { throw 'The root environment needs Python 3.12. See README.md.' }
    & $python -u run.py
    if ($LASTEXITCODE) { throw 'Hub exited with an error. Check the output above and port 8080.' }
} finally {
    Pop-Location
}
