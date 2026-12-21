<#
.SYNOPSIS
    Launches BriefLocal desktop development mode (local FastAPI + Vite/frontend + Tauri v2 window).

.DESCRIPTION
    Starts the FastAPI backend locally via `uv run` on 127.0.0.1:<BackendPort> without
    requiring a PyInstaller sidecar build, waits for /api/health, and launches the Tauri v2
    desktop window configured with BRIEFLOCAL_BACKEND_URL=http://127.0.0.1:<BackendPort>.
    Cleanly terminates spawned background dev servers when the desktop window closes.

.EXAMPLE
    .\scripts\dev_desktop.ps1

.EXAMPLE
    .\scripts\dev_desktop.ps1 -BackendPort 8000 -UseBuiltFrontend
#>
[CmdletBinding()]
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173,
    [string]$DataDir = "",
    [switch]$UseBuiltFrontend
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"
$TauriDir = Join-Path $RepoRoot "src-tauri"
$BinariesDir = Join-Path $TauriDir "binaries"
$TargetTriple = "x86_64-pc-windows-msvc"
$SidecarPlaceholder = Join-Path $BinariesDir "brieflocal-backend-$TargetTriple.exe"
$BackendUrl = "http://127.0.0.1:$BackendPort"

Set-Location $RepoRoot

Write-Host "=== BriefLocal v2 Desktop Dev Mode ===" -ForegroundColor Cyan
Write-Host "Workspace:   $RepoRoot"
Write-Host "Backend URL: $BackendUrl"
Write-Host ""

# 1. Verify toolchain prerequisites
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv was not found on PATH. Install uv first: https://docs.astral.sh/uv/"
    exit 1
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Error "cargo (Rust toolchain) was not found on PATH. Install rustup first."
    exit 1
}
if (-not (Test-Path (Join-Path $RepoRoot ".venv"))) {
    Write-Host "[1/4] Syncing Python environment with uv sync..." -ForegroundColor Yellow
    & uv sync
    if ($LASTEXITCODE -ne 0) {
        Write-Error "uv sync failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
}

# 2. Check local Ollama on 127.0.0.1:11434 (non-fatal warning)
Write-Host "[2/4] Checking local Ollama at http://127.0.0.1:11434..." -ForegroundColor Yellow
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 2
    Write-Host "      Ollama reachable." -ForegroundColor Green
} catch {
    Write-Warning "Local Ollama is not reachable at http://127.0.0.1:11434. Start Ollama before generating minutes."
}

$backendProc = $null
$viteProc = $null
$createdPlaceholder = $false
$tempTauriConfig = $null

try {
    # Ensure tauri-build externalBin path check passes in dev mode without requiring a full PyInstaller build
    if (-not (Test-Path $SidecarPlaceholder)) {
        if (-not (Test-Path $BinariesDir)) {
            New-Item -ItemType Directory -Path $BinariesDir -Force | Out-Null
        }
        New-Item -ItemType File -Path $SidecarPlaceholder -Force | Out-Null
        $createdPlaceholder = $true
    }

    # 3. Start local FastAPI backend on 127.0.0.1:$BackendPort
    Write-Host "[3/4] Starting local FastAPI backend on $BackendUrl..." -ForegroundColor Yellow
    $prevDataDir = $env:SUMMARY_DATA_DIR
    if (-not [string]::IsNullOrWhiteSpace($DataDir)) {
        $env:SUMMARY_DATA_DIR = $DataDir
    }

    $backendArgs = @(
        "run", "uvicorn", "backend.app.main:create_app",
        "--factory",
        "--host", "127.0.0.1",
        "--port", "$BackendPort"
    )
    $backendProc = Start-Process -FilePath "uv" -ArgumentList $backendArgs -WorkingDirectory $RepoRoot -PassThru -NoNewWindow

    if (-not [string]::IsNullOrWhiteSpace($DataDir)) {
        if ($null -eq $prevDataDir) {
            Remove-Item Env:SUMMARY_DATA_DIR -ErrorAction SilentlyContinue
        } else {
            $env:SUMMARY_DATA_DIR = $prevDataDir
        }
    }

    # Wait for /api/health
    $healthy = $false
    for ($i = 0; $i -lt 50; $i++) {
        if ($backendProc.HasExited) {
            Write-Error "Local FastAPI backend exited prematurely with code $($backendProc.ExitCode)."
            exit 1
        }
        try {
            $resp = Invoke-WebRequest -Uri "$BackendUrl/api/health" -Method Get -TimeoutSec 6 -UseBasicParsing
            if ($resp.StatusCode -eq 200) {
                $healthy = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 300
        }
    }

    if (-not $healthy) {
        Write-Error "Timed out waiting for local FastAPI backend at $BackendUrl/api/health."
        exit 1
    }
    Write-Host "      Backend healthy at $BackendUrl" -ForegroundColor Green

    # 4. Launch Tauri desktop window pointing to local FastAPI backend
    $env:BRIEFLOCAL_BACKEND_URL = $BackendUrl

    $hasCargoTauri = $false
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $null = & cargo tauri --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        $hasCargoTauri = $true
    }
    $ErrorActionPreference = $prevPref

    if (-not $UseBuiltFrontend -and $hasCargoTauri) {
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            Write-Error "npm was not found on PATH. Install Node.js 20+ or pass -UseBuiltFrontend."
            exit 1
        }

        if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
            Write-Host "      Installing frontend dependencies (npm install)..." -ForegroundColor Yellow
            Push-Location $FrontendDir
            try {
                & npm install
                if ($LASTEXITCODE -ne 0) {
                    Write-Error "npm install failed with exit code $LASTEXITCODE."
                    exit $LASTEXITCODE
                }
            } finally {
                Pop-Location
            }
        }

        Write-Host "[4/4] Starting Vite dev server (127.0.0.1:$FrontendPort) + Tauri v2 window..." -ForegroundColor Yellow
        $viteProc = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run dev -- --host 127.0.0.1 --port $FrontendPort --strictPort" -WorkingDirectory $FrontendDir -PassThru -NoNewWindow

        # Wait briefly for Vite dev server
        for ($i = 0; $i -lt 30; $i++) {
            if ($viteProc.HasExited) {
                Write-Error "Vite dev server exited prematurely with code $($viteProc.ExitCode)."
                exit 1
            }
            try {
                $null = Invoke-WebRequest -Uri "http://127.0.0.1:$FrontendPort" -Method Get -TimeoutSec 1 -UseBasicParsing
                break
            } catch {
                Start-Sleep -Milliseconds 300
            }
        }

        $tauriDevArgs = @("tauri", "dev", "--no-watch")
        if ($FrontendPort -ne 5173) {
            # Pass devUrl override via a temp JSON config file (avoids PowerShell 5.1 inline JSON quote stripping)
            $tempTauriConfig = Join-Path ([System.IO.Path]::GetTempPath()) ("brieflocal-tauri-dev-" + [guid]::NewGuid().ToString("N") + ".json")
            @{ build = @{ devUrl = "http://127.0.0.1:$FrontendPort" } } | ConvertTo-Json -Compress | Set-Content -Path $tempTauriConfig -Encoding UTF8
            $tauriDevArgs += @("--config", $tempTauriConfig)
        }

        Push-Location $TauriDir
        try {
            & cargo @tauriDevArgs
            $tauriExit = $LASTEXITCODE
        } finally {
            Pop-Location
        }
        exit $tauriExit
    } else {
        # Fallback / -UseBuiltFrontend: build frontend/dist if needed and run `cargo run` directly
        $FrontendDistIndex = Join-Path $FrontendDir "dist\index.html"
        if (-not (Test-Path $FrontendDistIndex)) {
            if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
                Write-Error "frontend/dist is missing and npm was not found on PATH."
                exit 1
            }
            Write-Host "      Building frontend/dist..." -ForegroundColor Yellow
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
            } finally {
                Pop-Location
            }
        }

        Write-Host "[4/4] Launching Tauri desktop window via cargo run (using frontend/dist)..." -ForegroundColor Yellow
        Push-Location $TauriDir
        try {
            & cargo run --features tauri/custom-protocol
            $tauriExit = $LASTEXITCODE
        } finally {
            Pop-Location
        }
        exit $tauriExit
    }
} finally {
    Remove-Item Env:BRIEFLOCAL_BACKEND_URL -ErrorAction SilentlyContinue

    if ($null -ne $viteProc -and -not $viteProc.HasExited) {
        Write-Host "Stopping Vite dev server (PID $($viteProc.Id))..." -ForegroundColor DarkGray
        & taskkill /PID $viteProc.Id /T /F 2>&1 | Out-Null
    }
    if ($null -ne $backendProc -and -not $backendProc.HasExited) {
        Write-Host "Stopping local FastAPI backend (PID $($backendProc.Id))..." -ForegroundColor DarkGray
        & taskkill /PID $backendProc.Id /T /F 2>&1 | Out-Null
    }
    if ($createdPlaceholder -and (Test-Path $SidecarPlaceholder)) {
        Remove-Item $SidecarPlaceholder -Force -ErrorAction SilentlyContinue
    }
    if ($null -ne $tempTauriConfig -and (Test-Path $tempTauriConfig)) {
        Remove-Item $tempTauriConfig -Force -ErrorAction SilentlyContinue
    }
}
