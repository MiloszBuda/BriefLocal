<#
.SYNOPSIS
    Builds the native Windows BriefLocal desktop application (Frontend + PyInstaller Sidecar + Tauri v2).

.DESCRIPTION
    Reproducible 3-stage desktop build for Windows PowerShell 5.1+:
      1. Builds the 100% offline React/Vite frontend into frontend/dist.
      2. Syncs the optional desktop extra (uv sync --extra desktop) and compiles
         backend/sidecar_entry.py into src-tauri/binaries/brieflocal-backend-<target>.exe
         using PyInstaller (--onefile).
      3. Builds the Tauri v2 desktop binary and Windows NSIS installer via `cargo tauri build`.

.EXAMPLE
    .\scripts\build_desktop.ps1

.EXAMPLE
    .\scripts\build_desktop.ps1 -SkipFrontendBuild
#>
[CmdletBinding()]
param(
    [switch]$SkipFrontendBuild,
    [switch]$SkipSidecarBuild,
    [switch]$SkipTauriBuild,
    [string]$TargetTriple = "x86_64-pc-windows-msvc"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"
$TauriDir = Join-Path $RepoRoot "src-tauri"
$BinariesDir = Join-Path $TauriDir "binaries"
$SidecarEntry = Join-Path $RepoRoot "backend\sidecar_entry.py"
$SidecarName = "brieflocal-backend-$TargetTriple"
$SidecarExe = Join-Path $BinariesDir "$SidecarName.exe"
$PyInstallerWorkDir = Join-Path $RepoRoot "build\pyinstaller"

Set-Location $RepoRoot

Write-Host "=== BriefLocal v2 Desktop Build (Tauri v2 + PyInstaller Sidecar) ===" -ForegroundColor Cyan
Write-Host "Workspace: $RepoRoot"
Write-Host "Target:    $TargetTriple"
Write-Host ""

# ---------------------------------------------------------------------------
# Stage 1: Build offline frontend (frontend/dist)
# ---------------------------------------------------------------------------
if (-not $SkipFrontendBuild) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Error "npm was not found on PATH. Install Node.js 20+ before building."
        exit 1
    }

    Write-Host "[1/3] Building offline React/Vite frontend (frontend/dist)..." -ForegroundColor Yellow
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

    $FrontendDistIndex = Join-Path $FrontendDir "dist\index.html"
    if (-not (Test-Path $FrontendDistIndex)) {
        Write-Error "Expected frontend bundle at '$FrontendDistIndex' was not produced."
        exit 1
    }
    Write-Host "      Frontend bundle ready: $FrontendDistIndex" -ForegroundColor Green
} else {
    Write-Host "[1/3] Skipping frontend build (-SkipFrontendBuild)." -ForegroundColor DarkGray
}

# ---------------------------------------------------------------------------
# Stage 2: Build Python FastAPI + faster-whisper PyInstaller sidecar
# ---------------------------------------------------------------------------
if (-not $SkipSidecarBuild) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Error "uv was not found on PATH. Install uv first: https://docs.astral.sh/uv/"
        exit 1
    }
    if (-not (Test-Path $SidecarEntry)) {
        Write-Error "Sidecar entrypoint not found: $SidecarEntry"
        exit 1
    }

    Write-Host "[2/3] Syncing desktop extra (PyInstaller) and building backend sidecar..." -ForegroundColor Yellow
    & uv sync --extra desktop
    if ($LASTEXITCODE -ne 0) {
        Write-Error "uv sync --extra desktop failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }

    if (-not (Test-Path $BinariesDir)) {
        New-Item -ItemType Directory -Path $BinariesDir -Force | Out-Null
    }
    if (-not (Test-Path $PyInstallerWorkDir)) {
        New-Item -ItemType Directory -Path $PyInstallerWorkDir -Force | Out-Null
    }

    $pyInstallerArgs = @(
        "run", "pyinstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name", $SidecarName,
        "--distpath", $BinariesDir,
        "--workpath", $PyInstallerWorkDir,
        "--specpath", $PyInstallerWorkDir,
        "--collect-all", "faster_whisper",
        "--collect-all", "ctranslate2",
        "--collect-all", "av",
        "--collect-all", "tokenizers",
        "--collect-all", "docx",
        "--collect-all", "onnxruntime",
        "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops",
        "--hidden-import", "uvicorn.loops.auto",
        "--hidden-import", "uvicorn.protocols",
        "--hidden-import", "uvicorn.protocols.http",
        "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.protocols.websockets",
        "--hidden-import", "uvicorn.protocols.websockets.auto",
        "--hidden-import", "uvicorn.lifespan",
        "--hidden-import", "uvicorn.lifespan.on",
        "--hidden-import", "multipart",
        "--hidden-import", "python_multipart",
        $SidecarEntry
    )

    & uv @pyInstallerArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "PyInstaller build failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }

    if (-not (Test-Path $SidecarExe)) {
        Write-Error "Expected sidecar executable was not created: $SidecarExe"
        exit 1
    }

    $sizeMb = [Math]::Round((Get-Item $SidecarExe).Length / 1MB, 1)
    Write-Host "      Sidecar built: $SidecarExe ($sizeMb MB)" -ForegroundColor Green
} else {
    Write-Host "[2/3] Skipping PyInstaller sidecar build (-SkipSidecarBuild)." -ForegroundColor DarkGray
}

# ---------------------------------------------------------------------------
# Stage 3: Build Tauri v2 desktop executable & Windows NSIS installer
# ---------------------------------------------------------------------------
if (-not $SkipTauriBuild) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Write-Error "cargo (Rust toolchain) was not found on PATH. Install rustup first."
        exit 1
    }

    if (-not (Test-Path $SidecarExe) -or ((Get-Item $SidecarExe).Length -lt 1024)) {
        Write-Error "Bundled sidecar missing or invalid at '$SidecarExe'. Run without -SkipSidecarBuild first."
        exit 1
    }

    $FrontendDistIndex = Join-Path $FrontendDir "dist\index.html"
    if (-not (Test-Path $FrontendDistIndex)) {
        Write-Error "Frontend dist missing at '$FrontendDistIndex'. Run without -SkipFrontendBuild first."
        exit 1
    }

    Write-Host "[3/3] Building Tauri v2 desktop app & NSIS installer..." -ForegroundColor Yellow

    $hasCargoTauri = $false
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $null = & cargo tauri --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        $hasCargoTauri = $true
    }
    $ErrorActionPreference = $prevPref

    if (-not $hasCargoTauri) {
        Write-Error "Tauri CLI (`cargo tauri`) is not installed. Install it once with: cargo install tauri-cli --version ""^2"""
        exit 1
    }

    Push-Location $TauriDir
    try {
        & cargo tauri build
        if ($LASTEXITCODE -ne 0) {
            Write-Error "cargo tauri build failed with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }

    $ReleaseExe = Join-Path $TauriDir "target\release\brieflocal-desktop.exe"
    $NsisDir = Join-Path $TauriDir "target\release\bundle\nsis"
    Write-Host ""
    Write-Host "=== Desktop Build Complete ===" -ForegroundColor Green
    if (Test-Path $ReleaseExe) {
        Write-Host "Desktop binary: $ReleaseExe" -ForegroundColor Cyan
    }
    if (Test-Path $NsisDir) {
        Get-ChildItem -Path $NsisDir -Filter "*.exe" -ErrorAction SilentlyContinue | ForEach-Object {
            Write-Host "NSIS installer: $($_.FullName)" -ForegroundColor Cyan
        }
    }
} else {
    Write-Host "[3/3] Skipping Tauri build (-SkipTauriBuild)." -ForegroundColor DarkGray
}

exit 0
