<#
.SYNOPSIS
    Starts the 100% local, offline Meeting Minutes application on 127.0.0.1.

.DESCRIPTION
    Checks local Ollama availability (http://127.0.0.1:11434), ensures Python
    dependencies are synced via uv, optionally builds frontend/dist if missing,
    and starts FastAPI bound strictly to 127.0.0.1.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$SkipFrontendBuild,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== Summary: Local Offline Meeting Minutes ===" -ForegroundColor Cyan
Write-Host "Workspace: $RepoRoot"

# 1. Verify uv is available and sync virtual environment if needed
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv was not found on PATH. Install uv first: https://docs.astral.sh/uv/"
    exit 1
}

if (-not (Test-Path (Join-Path $RepoRoot ".venv"))) {
    Write-Host "[1/3] Creating Python environment with uv sync..." -ForegroundColor Yellow
    uv sync
    if ($LASTEXITCODE -ne 0) {
        Write-Error "uv sync failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[1/3] Python .venv detected." -ForegroundColor Green
}

# 2. Check local Ollama on 127.0.0.1:11434
$OllamaUrl = "http://127.0.0.1:11434/api/tags"
Write-Host "[2/3] Checking local Ollama at $OllamaUrl..." -ForegroundColor Yellow
try {
    $resp = Invoke-RestMethod -Uri $OllamaUrl -Method Get -TimeoutSec 3
    $installed = @()
    if ($resp.models) {
        $installed = $resp.models | ForEach-Object { $_.name }
    }
    Write-Host ("      Ollama reachable. Installed models ({0}): {1}" -f $installed.Count, ($installed -join ", ")) -ForegroundColor Green

    $hasFast = ($installed | Where-Object { $_ -like "qwen3:4b*" }).Count -gt 0
    $hasEmbed = ($installed | Where-Object { $_ -like "bge-m3*" }).Count -gt 0
    if (-not $hasFast) {
        Write-Warning "Default chat model 'qwen3:4b' not found. Run: ollama pull qwen3:4b"
    }
    if (-not $hasEmbed) {
        Write-Warning "Embedding model 'bge-m3' not found. Run: ollama pull bge-m3"
    }
} catch {
    Write-Warning "Local Ollama is not reachable at http://127.0.0.1:11434. Start Ollama before generating minutes."
}

# 3. Build frontend/dist if missing (unless -SkipFrontendBuild)
$FrontendDir = Join-Path $RepoRoot "frontend"
$FrontendDistIndex = Join-Path $FrontendDir "dist\index.html"
if (-not $SkipFrontendBuild -and (Test-Path (Join-Path $FrontendDir "package.json"))) {
    if (-not (Test-Path $FrontendDistIndex)) {
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            Write-Warning "npm not found on PATH; skipping frontend build (API will still run)."
        } else {
            Write-Host "[3/3] Building local offline frontend (frontend/dist)..." -ForegroundColor Yellow
            Push-Location $FrontendDir
            try {
                if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
                    npm install
                    if ($LASTEXITCODE -ne 0) {
                        Write-Error "npm install failed with exit code $LASTEXITCODE."
                        exit $LASTEXITCODE
                    }
                }
                npm run build
                if ($LASTEXITCODE -ne 0) {
                    Write-Error "npm run build failed with exit code $LASTEXITCODE."
                    exit $LASTEXITCODE
                }
                Write-Host "      Frontend build complete." -ForegroundColor Green
            } finally {
                Pop-Location
            }
        }
    } else {
        Write-Host "[3/3] Frontend bundle frontend/dist detected." -ForegroundColor Green
    }
} else {
    Write-Host "[3/3] Skipping frontend build." -ForegroundColor DarkGray
}

# 4. Launch FastAPI bound strictly to 127.0.0.1
$AppUrl = "http://127.0.0.1:$Port"
Write-Host ""
Write-Host "Starting backend strictly on $AppUrl (100% local / offline)..." -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray

$uvicornArgs = @(
    "run", "uvicorn", "backend.app.main:create_app",
    "--factory",
    "--host", "127.0.0.1",
    "--port", "$Port"
)
if ($Reload) {
    $uvicornArgs += "--reload"
}

& uv @uvicornArgs
exit $LASTEXITCODE
