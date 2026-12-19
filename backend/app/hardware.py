"""Zero-dependency, 100% offline cross-platform hardware detection and 4-tier runtime tuning."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from typing import Any

from backend.app.models.schemas import (
    ASRProfileId,
    DetectedHardware,
    HardwareOverride,
    HardwareStatusResponse,
    HardwareTier,
    HardwareTuning,
    SpeedMode,
)

HARDWARE_OVERRIDE_SETTING_KEY = "hardware_override"

VALID_HARDWARE_OVERRIDES: frozenset[str] = frozenset(
    {"auto", "cpu_igpu", "gpu_4gb", "gpu_6_8gb", "gpu_12gb_plus"}
)

HARDWARE_TIER_LABELS: dict[HardwareTier, str] = {
    "cpu_igpu": "CPU / Zintegrowana GPU",
    "gpu_4gb": "GPU 4 GB VRAM",
    "gpu_6_8gb": "GPU 6–8 GB VRAM",
    "gpu_12gb_plus": "GPU 12 GB+ / Apple Silicon",
}

_INTEGRATED_GPU_MARKERS: tuple[str, ...] = (
    "intel uhd",
    "intel iris",
    "intel hd",
    "uhd graphics",
    "iris xe",
    "iris plus",
    "hd graphics",
    "amd radeon graphics",
    "radeon graphics",
    "microsoft basic",
    "microsoft remote display",
    "vmware",
    "virtualbox",
    "paravirtual",
    "qxl",
)

_VIRTUAL_ADAPTER_MARKERS: tuple[str, ...] = (
    "microsoft basic",
    "microsoft remote display",
    "parsec virtual",
    "spacedesk",
    "idd sample",
)

_TRADEMARK_RE = re.compile(r"\((?:r|tm|c)\)", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_PARAM_SIZE_RE = re.compile(
    r"(?:^|[:\-_./\s])(\d+(?:\.\d+)?)b(?:$|[:\-_./\s])",
    flags=re.IGNORECASE,
)

# Known model size lookup (GB, Q4_K_M / standard Ollama weights) when /api/tags is unavailable.
KNOWN_MODEL_SIZES_GB: dict[str, float] = {
    "qwen3:4b": 2.5,
    "qwen3:8b": 5.2,
    "bielik-minitron-7b": 4.5,
    "hf.co/speakleash/bielik-minitron-7b-v3.0-instruct-gguf:q4_k_m": 4.5,
    "bge-m3": 1.2,
}


@dataclass(frozen=True, slots=True)
class RuntimeTuning:
    """Resolved model-size-aware runtime tuning for Ollama chat, embeddings, and chunking."""

    tier: HardwareTier
    label: str
    chat_num_gpu: int | None
    embed_num_gpu: int | None
    chat_num_ctx: int
    chunk_target_tokens: int
    chat_num_thread: int | None
    recommended_model_profile: str
    recommended_speed_mode: SpeedMode
    recommended_asr_profile: ASRProfileId

    def to_hardware_tuning(self) -> HardwareTuning:
        """Convert to the public API ``HardwareTuning`` Pydantic schema."""
        return HardwareTuning(
            tier=self.tier,
            label=self.label,
            chat_num_ctx=self.chat_num_ctx,
            chunk_target_tokens=self.chunk_target_tokens,
            embed_num_gpu=self.embed_num_gpu,
            chat_num_thread=self.chat_num_thread,
            recommended_model_profile=self.recommended_model_profile,
            recommended_speed_mode=self.recommended_speed_mode,
            recommended_asr_profile=self.recommended_asr_profile,
        )


def _normalize_gpu_name(name: str) -> str:
    cleaned = _TRADEMARK_RE.sub("", name.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def is_integrated_gpu(name: str, vendor: str | None = None) -> bool:
    """Accurately distinguish integrated / virtual display adapters from discrete GPUs."""
    norm = _normalize_gpu_name(name)
    if not norm:
        return True

    # Explicit discrete families should never be misclassified as integrated.
    if any(
        marker in norm
        for marker in (
            "geforce",
            "rtx",
            "gtx",
            "quadro",
            "tesla",
            "intel arc",
            "radeon rx",
            "radeon pro",
        )
    ):
        return False

    if any(marker in norm for marker in _INTEGRATED_GPU_MARKERS):
        return True

    # Integrated AMD Ryzen APUs frequently report "Vega 8" / "Radeon Vega Graphics" without "RX".
    if "vega" in norm:
        return True

    # Generic Intel Graphics without "Arc" are integrated.
    if (vendor or "").lower() == "intel" and "arc" not in norm:
        return True

    return False


def _is_virtual_adapter(name: str) -> bool:
    norm = _normalize_gpu_name(name)
    return any(marker in norm for marker in _VIRTUAL_ADAPTER_MARKERS)


def _infer_gpu_vendor(name: str, compatibility: str | None = None) -> str | None:
    combined = f"{name} {compatibility or ''}".lower()
    if any(tok in combined for tok in ("nvidia", "geforce", "quadro", "rtx", "gtx", "tesla")):
        return "NVIDIA"
    if (
        any(tok in combined for tok in ("amd", "radeon", "advanced micro devices"))
        or re.search(r"\bati\b", combined) is not None
    ):
        return "AMD"
    if "intel" in combined:
        return "Intel"
    if "apple" in combined:
        return "Apple"
    cleaned = (compatibility or "").strip()
    return cleaned or None


def _subprocess_run_kwargs(timeout: float) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "check": False,
    }
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def _parse_int_mb(raw: str) -> int | None:
    stripped = raw.strip()
    if not stripped or stripped.lower() in {"[n/a]", "n/a", "none", "null"}:
        return None
    try:
        value = int(round(float(stripped)))
    except ValueError:
        return None
    return value if value > 0 else None


def _detect_nvidia_smi() -> tuple[str, int, int | None] | None:
    """Query local NVIDIA dGPUs via ``nvidia-smi`` and return the highest-VRAM GPU."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, **_subprocess_run_kwargs(timeout=2.0))
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    best: tuple[str, int, int | None] | None = None
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        total_mb = _parse_int_mb(parts[1])
        free_mb = _parse_int_mb(parts[2]) if len(parts) >= 3 else None
        if not name or total_mb is None:
            continue
        if best is None or total_mb > best[1]:
            best = (name, total_mb, free_mb)
    return best


def _detect_windows_cim_gpu() -> tuple[str | None, str | None, int | None, bool] | None:
    """Fallback GPU adapter detection on Windows via PowerShell ``Win32_VideoController``."""
    ps_script = (
        "Get-CimInstance Win32_VideoController "
        "| Select-Object Name, AdapterRAM, AdapterCompatibility "
        "| ConvertTo-Json -Compress"
    )
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script]
    try:
        proc = subprocess.run(cmd, **_subprocess_run_kwargs(timeout=2.5))
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    try:
        parsed = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return None

    records = [parsed] if isinstance(parsed, dict) else parsed if isinstance(parsed, list) else []
    candidates: list[tuple[bool, bool, int, str, str | None, int | None, bool]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        raw_name = str(rec.get("Name") or "").strip()
        if not raw_name:
            continue
        compat = str(rec.get("AdapterCompatibility") or "").strip() or None
        vendor = _infer_gpu_vendor(raw_name, compat)
        raw_ram = rec.get("AdapterRAM")
        vram_mb: int | None = None
        if isinstance(raw_ram, (int, float)) and raw_ram > 0:
            vram_mb = max(1, int(round(float(raw_ram) / (1024 * 1024))))
        integrated = is_integrated_gpu(raw_name, vendor)
        virtual = _is_virtual_adapter(raw_name)
        # Sort priority: non-virtual first, discrete GPU before iGPU, highest VRAM first.
        candidates.append(
            (not virtual, not integrated, vram_mb or 0, raw_name, vendor, vram_mb, integrated)
        )

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    _, _, _, best_name, best_vendor, best_vram_mb, best_integrated = candidates[0]
    return best_name, best_vendor, best_vram_mb, best_integrated


def _detect_cpu_cores() -> int:
    return max(1, int(os.cpu_count() or 1))


def _detect_ram_total_gb() -> float:
    """Detect total system RAM in GiB using zero-dependency OS APIs."""
    system = platform.system()
    try:
        if system == "Windows":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullTotalPhys / (1024**3), 1)
        elif system == "Linux":
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            kb = float(parts[1])
                            return round(kb / (1024 * 1024), 1)
                        break
        elif system == "Darwin":
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                **_subprocess_run_kwargs(timeout=2.0),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                total_bytes = float(proc.stdout.strip())
                return round(total_bytes / (1024**3), 1)
    except Exception:
        return 0.0
    return 0.0


def _detect_apple_chip_name() -> str:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            **_subprocess_run_kwargs(timeout=2.0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "Apple Silicon Unified GPU"


def classify_hardware_tier(hw: DetectedHardware) -> HardwareTier:
    """Classify detected hardware into one of 4 adaptive runtime tiers."""
    if hw.is_apple_silicon:
        if hw.ram_total_gb >= 16.0:
            return "gpu_12gb_plus"
        if hw.ram_total_gb >= 8.0:
            return "gpu_6_8gb"
        return "cpu_igpu"

    if hw.is_integrated or hw.vram_total_mb is None or hw.vram_total_mb < 3500:
        return "cpu_igpu"
    if hw.vram_total_mb <= 5632:
        return "gpu_4gb"
    if hw.vram_total_mb <= 10752:
        return "gpu_6_8gb"
    return "gpu_12gb_plus"


def detect_hardware() -> DetectedHardware:
    """Detect local GPU, VRAM/unified memory, RAM, and CPU cores strictly offline."""
    system = platform.system()
    machine = platform.machine().lower()
    ram_total_gb = _detect_ram_total_gb()
    cpu_cores = _detect_cpu_cores()

    # 1. macOS Apple Silicon (unified memory architecture: ~75% usable by Metal GPU)
    if system == "Darwin" and machine in {"arm64", "aarch64"}:
        usable_vram_mb = int(round(ram_total_gb * 1024.0 * 0.75)) if ram_total_gb > 0 else None
        raw = DetectedHardware(
            tier="cpu_igpu",
            gpu_name=_detect_apple_chip_name(),
            gpu_vendor="Apple",
            is_integrated=False,
            is_apple_silicon=True,
            vram_total_mb=usable_vram_mb,
            vram_free_mb=None,
            ram_total_gb=ram_total_gb,
            cpu_cores=cpu_cores,
        )
        return raw.model_copy(update={"tier": classify_hardware_tier(raw)})

    # 2. NVIDIA dGPU via nvidia-smi (Windows & Linux)
    nvidia = _detect_nvidia_smi()
    if nvidia is not None:
        gpu_name, vram_total_mb, vram_free_mb = nvidia
        raw = DetectedHardware(
            tier="cpu_igpu",
            gpu_name=gpu_name,
            gpu_vendor="NVIDIA",
            is_integrated=False,
            is_apple_silicon=False,
            vram_total_mb=vram_total_mb,
            vram_free_mb=vram_free_mb,
            ram_total_gb=ram_total_gb,
            cpu_cores=cpu_cores,
        )
        return raw.model_copy(update={"tier": classify_hardware_tier(raw)})

    # 3. Windows fallback: AMD / Intel / non-NVIDIA GPU detection via Win32_VideoController
    if system == "Windows":
        cim_gpu = _detect_windows_cim_gpu()
        if cim_gpu is not None:
            gpu_name, gpu_vendor, vram_total_mb, integrated = cim_gpu
            raw = DetectedHardware(
                tier="cpu_igpu",
                gpu_name=gpu_name,
                gpu_vendor=gpu_vendor,
                is_integrated=integrated,
                is_apple_silicon=False,
                vram_total_mb=vram_total_mb,
                vram_free_mb=None,
                ram_total_gb=ram_total_gb,
                cpu_cores=cpu_cores,
            )
            return raw.model_copy(update={"tier": classify_hardware_tier(raw)})

    # 4. CPU-only fallback
    raw = DetectedHardware(
        tier="cpu_igpu",
        gpu_name=None,
        gpu_vendor=None,
        is_integrated=False,
        is_apple_silicon=False,
        vram_total_mb=None,
        vram_free_mb=None,
        ram_total_gb=ram_total_gb,
        cpu_cores=cpu_cores,
    )
    return raw.model_copy(update={"tier": classify_hardware_tier(raw)})


def estimate_model_size_gb(
    model_name: str,
    live_sizes: dict[str, float] | None = None,
) -> float | None:
    """Resolve model footprint in GB from live Ollama ``/api/tags`` sizes or heuristic fallback."""
    cleaned = model_name.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()

    if live_sizes:
        if cleaned in live_sizes:
            return float(live_sizes[cleaned])
        lowered_map = {k.lower(): float(v) for k, v in live_sizes.items()}
        if lowered in lowered_map:
            return lowered_map[lowered]
        if f"{lowered}:latest" in lowered_map:
            return lowered_map[f"{lowered}:latest"]
        if lowered.endswith(":latest"):
            without_latest = lowered[: -len(":latest")]
            if without_latest in lowered_map:
                return lowered_map[without_latest]

    for key, size_gb in KNOWN_MODEL_SIZES_GB.items():
        if key == lowered or key in lowered:
            return size_gb

    match = _PARAM_SIZE_RE.search(lowered)
    if match:
        params_b = float(match.group(1))
        if params_b <= 1.8:
            return 1.2
        if params_b <= 3.5:
            return 2.0
        if params_b <= 4.5:
            return 2.5
        if params_b <= 7.5:
            return 4.5
        if params_b <= 9.5:
            return 5.2
        if params_b <= 12.5:
            return 6.8
        if params_b <= 16.0:
            return 9.0
        if params_b <= 36.0:
            return 15.0
        return 38.0

    return None


def resolve_effective_tier(
    detected: DetectedHardware,
    override: HardwareOverride | str | None = "auto",
) -> HardwareTier:
    """Resolve the active ``HardwareTier`` from detected hardware and optional manual override."""
    if override in ("cpu_igpu", "gpu_4gb", "gpu_6_8gb", "gpu_12gb_plus"):
        return override  # type: ignore[return-value]
    return detected.tier


def resolve_runtime_tuning(
    tier: HardwareTier,
    hw: DetectedHardware,
    model_size_gb: float | None = None,
) -> RuntimeTuning:
    """Compute model-size-aware Ollama & chunking parameters for a given hardware tier."""
    label = HARDWARE_TIER_LABELS[tier]

    if tier == "cpu_igpu":
        chat_num_thread = max(2, hw.cpu_cores // 2) if hw.cpu_cores >= 8 else None
        return RuntimeTuning(
            tier="cpu_igpu",
            label=label,
            chat_num_gpu=0,
            embed_num_gpu=0,
            chat_num_ctx=3072,
            chunk_target_tokens=1100,
            chat_num_thread=chat_num_thread,
            recommended_model_profile="fast_4gb",
            recommended_speed_mode="fast",
            recommended_asr_profile="small",
        )

    if tier == "gpu_4gb":
        chat_num_gpu = 99 if (model_size_gb is not None and model_size_gb <= 3.1) else None
        return RuntimeTuning(
            tier="gpu_4gb",
            label=label,
            chat_num_gpu=chat_num_gpu,
            embed_num_gpu=0,
            chat_num_ctx=4096,
            chunk_target_tokens=1350,
            chat_num_thread=None,
            recommended_model_profile="fast_4gb",
            recommended_speed_mode="fast",
            recommended_asr_profile="small",
        )

    if tier == "gpu_6_8gb":
        # When manually overridden from another tier (e.g. testing on 4 GB or CPU), assume 8 GB.
        if hw.tier == "gpu_6_8gb" and hw.vram_total_mb is not None:
            vram_gb = hw.vram_total_mb / 1024.0
        else:
            vram_gb = 8.0
        chat_num_gpu = (
            99
            if (model_size_gb is None or model_size_gb <= max(5.6, vram_gb - 1.4))
            else None
        )
        embed_num_gpu = (
            None
            if (model_size_gb is not None and (vram_gb - model_size_gb) >= 2.5)
            else 0
        )
        return RuntimeTuning(
            tier="gpu_6_8gb",
            label=label,
            chat_num_gpu=chat_num_gpu,
            embed_num_gpu=embed_num_gpu,
            chat_num_ctx=6144,
            chunk_target_tokens=1600,
            chat_num_thread=None,
            recommended_model_profile="polish_7b",
            recommended_speed_mode="fast",
            recommended_asr_profile="small",
        )

    # gpu_12gb_plus (12 GB+ discrete GPU or Apple Silicon >= 16 GB unified RAM)
    return RuntimeTuning(
        tier="gpu_12gb_plus",
        label=label,
        chat_num_gpu=99,
        embed_num_gpu=None,
        chat_num_ctx=8192,
        chunk_target_tokens=1800,
        chat_num_thread=None,
        recommended_model_profile="quality_8b",
        recommended_speed_mode="thorough",
        recommended_asr_profile="large-v3-turbo",
    )


def build_hardware_status(
    detected: DetectedHardware,
    override: HardwareOverride | str | None = "auto",
) -> HardwareStatusResponse:
    """Build the API ``HardwareStatusResponse`` payload for a detected hardware + override pair."""
    normalized_override: HardwareOverride = (
        override  # type: ignore[assignment]
        if override in VALID_HARDWARE_OVERRIDES
        else "auto"
    )
    effective_tier = resolve_effective_tier(detected, normalized_override)
    runtime_tuning = resolve_runtime_tuning(effective_tier, detected)
    return HardwareStatusResponse(
        detected=detected,
        override=normalized_override,
        effective_tier=effective_tier,
        tuning=runtime_tuning.to_hardware_tuning(),
    )
