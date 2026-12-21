# Windows PowerShell 5.1 or PowerShell 7. Never replace a user's environment or .env.
[CmdletBinding()]
param([switch]$VerifyOnly, [switch]$Offline)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
        if ($VerifyOnly) { throw 'Missing .venv. Run setup.ps1 without -VerifyOnly.' }
        if (Test-Path -LiteralPath '.venv') { throw 'Incomplete .venv. Preserve it and use a clean checkout.' }
        & py -3.12 -m venv .venv
        if ($LASTEXITCODE) { throw 'Install 64-bit Python 3.12 with the Windows py launcher.' }
    }
    & $python -B -c "import sys; print(sys.version); sys.exit(sys.version_info[:2] != (3,12) or sys.maxsize <= 2**32)"
    if ($LASTEXITCODE) { throw 'Expected 64-bit Python 3.12. No environment was replaced.' }

    if (Test-Path -LiteralPath '.git') {
        & git lfs version
        if ($LASTEXITCODE) { throw 'Install Git LFS and run git lfs install.' }
        if (!$VerifyOnly -and !$Offline) {
            & git lfs pull
            if ($LASTEXITCODE) { throw 'Git LFS download failed. Check remote access and LFS quota.' }
        }
    }

    Write-Host 'Checking the research snapshot...'
    $manifest = Get-Content -Raw -LiteralPath 'hub/research-sha256.json' -Encoding UTF8 | ConvertFrom-Json
    function Get-SnapshotHash([string]$Name) {
        $full = Join-Path $PSScriptRoot $Name
        $stream = [IO.File]::Open($full, 'Open', 'Read', 'ReadWrite')
        try { return (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash }
        finally { $stream.Dispose() }
    }
    $issues = @()
    foreach ($file in $manifest.PSObject.Properties) {
        $path = $file.Name
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
            $issues += "Missing file: $path"
        } elseif ((Get-SnapshotHash $path) -ne $file.Value) {
            if ((Get-Item -LiteralPath $path).Length -lt 1024 -and
                (Get-Content -LiteralPath $path -TotalCount 1) -like 'version https://git-lfs.github.com/spec/*') {
                $issues += "LFS pointer: $path"
            } else {
                $issues += "Different snapshot: $path"
            }
        }
    }
    if ($issues.Count) {
        $issues | ForEach-Object { Write-Warning $_ }
        throw 'Incomplete or changed research data. See README.md. No indexes will be rebuilt.'
    }

    if (!$VerifyOnly) {
        $options = @('--disable-pip-version-check', 'install', '-r', 'requirements.txt')
        if ($Offline) { $options += '--no-index' }
        & $python -B -m pip @options
        if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
    }
    & $python -B -m pip --disable-pip-version-check check
    if ($LASTEXITCODE) { throw 'Dependency check failed.' }

    $mode = 'prepare'
    if ($VerifyOnly -or $Offline) { $mode = 'cached' }
    @'
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download
from hub.model_client import MODEL, REVISION

cached = sys.argv[1] == "cached"
common = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
bert = common + ["vocab.txt", "special_tokens_map.json"]
qwen_cache = Path("Vector_Search_Crowding_Demo_Qwen/backend/models/Qwen2.5-1.5B-Instruct")
models = [
    (MODEL, REVISION, None, bert + ["modules.json", "1_Pooling/config.json",
                                    "sentence_bert_config.json", "config_sentence_transformers.json"]),
    ("cross-encoder/ms-marco-MiniLM-L-6-v2", "main", None, bert),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
     qwen_cache, common + ["generation_config.json", "merges.txt", "vocab.json"]),
]
for repo, revision, cache, files in models:
    print("Checking" if cached else "Preparing", repo, flush=True)
    for name in files:
        try:
            path = Path(hf_hub_download(repo, name, revision=revision, cache_dir=cache,
                                        local_files_only=cached))
            if path.stat().st_size == 0 or (name.endswith(".safetensors") and path.stat().st_size < 1024):
                raise ValueError("empty or placeholder file")
        except Exception as exc:
            raise SystemExit(f"{repo}/{name}: {type(exc).__name__}. Check internet access or local cache.")
import run
apps = run.scan()
if {app["id"] for app in apps} != set(run.load_overrides()) or len(apps) != 5:
    raise SystemExit("Expected five apps. Check project names and extra top-level directories.")
print("Five projects discovered.")
'@ | & $python -B - $mode
    if ($LASTEXITCODE) { throw 'Public model or launcher check failed.' }

    foreach ($project in 'PROBLEM IMPLEMENTATION (RAG)', 'rag-research') {
        $target = Join-Path $project '.env'
        if (!(Test-Path -LiteralPath $target)) {
            if (!$VerifyOnly) {
                [IO.File]::Copy((Join-Path $PSScriptRoot "$target.example"), (Join-Path $PSScriptRoot $target), $false)
                Write-Host "Created $target with an empty key."
            }
        }
    }
    Write-Host 'Checks passed. Add your own Groq credentials for live answers. Run .\start.ps1.'
} finally {
    Pop-Location
}
