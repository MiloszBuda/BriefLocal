"""Unit and integration tests for 4-tier offline hardware detection, persistence, and tuning."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.db import AppSettingsRepository, Database, MeetingRepository
from backend.app.hardware import (
    HARDWARE_OVERRIDE_SETTING_KEY,
    build_hardware_status,
    classify_hardware_tier,
    detect_hardware,
    estimate_model_size_gb,
    is_integrated_gpu,
    resolve_runtime_tuning,
)
from backend.app.llm import MockLLMClient, OllamaClient
from backend.app.main import create_app
from backend.app.models.schemas import (
    DetectedHardware,
    ParsedTranscript,
    PipelineConfig,
    Utterance,
)
from backend.app.pipeline.extractor import ChunkExtractionResponse, RawExtractedFact
from backend.app.pipeline.orchestrator import PipelineOrchestrator

# ---------------------------------------------------------------------------
# 1. Classification & Hardware Detection Tests
# ---------------------------------------------------------------------------


def test_is_integrated_gpu_classification() -> None:
    assert is_integrated_gpu("Intel(R) UHD Graphics 620", "Intel") is True
    assert is_integrated_gpu("Intel(R) Iris(R) Xe Graphics", "Intel") is True
    assert is_integrated_gpu("Intel HD Graphics 530", "Intel") is True
    assert is_integrated_gpu("AMD Radeon(TM) Graphics", "AMD") is True
    assert is_integrated_gpu("AMD Radeon(TM) Vega 8 Graphics", "AMD") is True
    assert is_integrated_gpu("Microsoft Basic Display Adapter", None) is True

    assert is_integrated_gpu("NVIDIA GeForce GTX 1650", "NVIDIA") is False
    assert is_integrated_gpu("NVIDIA GeForce RTX 4060", "NVIDIA") is False
    assert is_integrated_gpu("AMD Radeon RX 6700 XT", "AMD") is False
    assert is_integrated_gpu("AMD Radeon RX Vega 64", "AMD") is False
    assert is_integrated_gpu("Intel Arc A770", "Intel") is False


def test_classify_hardware_tier_all_boundaries() -> None:
    # CPU-only
    cpu_hw = DetectedHardware(tier="cpu_igpu", ram_total_gb=16.0, cpu_cores=8)
    assert classify_hardware_tier(cpu_hw) == "cpu_igpu"

    # Integrated GPU stays cpu_igpu even with 4096 MiB shared memory
    assert (
        classify_hardware_tier(
            DetectedHardware(
                tier="cpu_igpu",
                gpu_name="AMD Radeon(TM) Graphics",
                gpu_vendor="AMD",
                is_integrated=True,
                vram_total_mb=4096,
                ram_total_gb=16.0,
                cpu_cores=12,
            )
        )
        == "cpu_igpu"
    )

    # Low discrete GPU < 3500 MiB -> cpu_igpu
    assert (
        classify_hardware_tier(
            DetectedHardware(
                tier="cpu_igpu",
                gpu_name="NVIDIA GeForce MX250",
                gpu_vendor="NVIDIA",
                is_integrated=False,
                vram_total_mb=2048,
                ram_total_gb=16.0,
                cpu_cores=8,
            )
        )
        == "cpu_igpu"
    )

    # 4 GB VRAM tier: 3500..5632 MiB
    for mb in (3500, 4096, 5632):
        assert (
            classify_hardware_tier(
                DetectedHardware(
                    tier="cpu_igpu",
                    gpu_name="NVIDIA GeForce GTX 1650",
                    gpu_vendor="NVIDIA",
                    vram_total_mb=mb,
                    ram_total_gb=16.0,
                    cpu_cores=12,
                )
            )
            == "gpu_4gb"
        )

    # 6-8-10 GB VRAM tier: 5633..10752 MiB
    for mb in (5633, 6144, 8192, 10240, 10752):
        assert (
            classify_hardware_tier(
                DetectedHardware(
                    tier="cpu_igpu",
                    gpu_name="NVIDIA GeForce RTX 4060",
                    gpu_vendor="NVIDIA",
                    vram_total_mb=mb,
                    ram_total_gb=32.0,
                    cpu_cores=16,
                )
            )
            == "gpu_6_8gb"
        )

    # 12 GB+ VRAM tier: >= 10753 MiB
    for mb in (10753, 12288, 16384, 24576):
        assert (
            classify_hardware_tier(
                DetectedHardware(
                    tier="cpu_igpu",
                    gpu_name="NVIDIA GeForce RTX 4070",
                    gpu_vendor="NVIDIA",
                    vram_total_mb=mb,
                    ram_total_gb=32.0,
                    cpu_cores=16,
                )
            )
            == "gpu_12gb_plus"
        )

    # Apple Silicon unified memory: 8-15 GB -> gpu_6_8gb, >= 16 GB -> gpu_12gb_plus
    assert (
        classify_hardware_tier(
            DetectedHardware(
                tier="cpu_igpu",
                gpu_name="Apple M2",
                gpu_vendor="Apple",
                is_apple_silicon=True,
                vram_total_mb=6144,
                ram_total_gb=8.0,
                cpu_cores=8,
            )
        )
        == "gpu_6_8gb"
    )
    assert (
        classify_hardware_tier(
            DetectedHardware(
                tier="cpu_igpu",
                gpu_name="Apple M3 Pro",
                gpu_vendor="Apple",
                is_apple_silicon=True,
                vram_total_mb=13824,
                ram_total_gb=18.0,
                cpu_cores=12,
            )
        )
        == "gpu_12gb_plus"
    )


def test_detect_hardware_nvidia_smi_picks_highest_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backend.app.hardware.platform.system", lambda: "Linux")
    monkeypatch.setattr("backend.app.hardware.platform.machine", lambda: "x86_64")
    monkeypatch.setattr("backend.app.hardware._detect_ram_total_gb", lambda: 32.0)
    monkeypatch.setattr("backend.app.hardware._detect_cpu_cores", lambda: 16)

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "nvidia-smi"
        stdout = (
            "NVIDIA GeForce GTX 1650, 4096, 3500\n"
            "NVIDIA GeForce RTX 4070 Ti, 12288, 11800\n"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr("backend.app.hardware.subprocess.run", _fake_run)

    hw = detect_hardware()
    assert hw.tier == "gpu_12gb_plus"
    assert hw.gpu_name == "NVIDIA GeForce RTX 4070 Ti"
    assert hw.gpu_vendor == "NVIDIA"
    assert hw.is_integrated is False
    assert hw.vram_total_mb == 12288
    assert hw.vram_free_mb == 11800
    assert hw.ram_total_gb == 32.0
    assert hw.cpu_cores == 16


def test_detect_hardware_windows_dual_gpu_prefers_dgpu_over_igpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backend.app.hardware.platform.system", lambda: "Windows")
    monkeypatch.setattr("backend.app.hardware.platform.machine", lambda: "AMD64")
    monkeypatch.setattr("backend.app.hardware._detect_ram_total_gb", lambda: 16.0)
    monkeypatch.setattr("backend.app.hardware._detect_cpu_cores", lambda: 12)
    monkeypatch.setattr("backend.app.hardware._detect_nvidia_smi", lambda: None)

    cim_payload = json.dumps(
        [
            {
                "Name": "AMD Radeon(TM) Graphics",
                "AdapterRAM": 2147483648,
                "AdapterCompatibility": "Advanced Micro Devices, Inc.",
            },
            {
                "Name": "AMD Radeon RX 6600M",
                "AdapterRAM": 8589934592,
                "AdapterCompatibility": "Advanced Micro Devices, Inc.",
            },
        ]
    )

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "powershell"
        return subprocess.CompletedProcess(cmd, 0, stdout=cim_payload, stderr="")

    monkeypatch.setattr("backend.app.hardware.subprocess.run", _fake_run)

    hw = detect_hardware()
    assert hw.tier == "gpu_6_8gb"
    assert hw.gpu_name == "AMD Radeon RX 6600M"
    assert hw.gpu_vendor == "AMD"
    assert hw.is_integrated is False
    assert hw.vram_total_mb == 8192


def test_detect_hardware_windows_igpu_only_maps_to_cpu_igpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backend.app.hardware.platform.system", lambda: "Windows")
    monkeypatch.setattr("backend.app.hardware.platform.machine", lambda: "AMD64")
    monkeypatch.setattr("backend.app.hardware._detect_ram_total_gb", lambda: 16.0)
    monkeypatch.setattr("backend.app.hardware._detect_cpu_cores", lambda: 8)
    monkeypatch.setattr("backend.app.hardware._detect_nvidia_smi", lambda: None)

    cim_payload = json.dumps(
        {
            "Name": "Intel(R) Iris(R) Xe Graphics",
            "AdapterRAM": 2147483648,
            "AdapterCompatibility": "Intel Corporation",
        }
    )

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout=cim_payload, stderr="")

    monkeypatch.setattr("backend.app.hardware.subprocess.run", _fake_run)

    hw = detect_hardware()
    assert hw.tier == "cpu_igpu"
    assert hw.gpu_name == "Intel(R) Iris(R) Xe Graphics"
    assert hw.gpu_vendor == "Intel"
    assert hw.is_integrated is True


def test_detect_hardware_apple_silicon_unified_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backend.app.hardware.platform.system", lambda: "Darwin")
    monkeypatch.setattr("backend.app.hardware.platform.machine", lambda: "arm64")
    monkeypatch.setattr("backend.app.hardware._detect_ram_total_gb", lambda: 16.0)
    monkeypatch.setattr("backend.app.hardware._detect_cpu_cores", lambda: 10)
    monkeypatch.setattr("backend.app.hardware._detect_apple_chip_name", lambda: "Apple M2 Pro")

    hw = detect_hardware()
    assert hw.is_apple_silicon is True
    assert hw.gpu_vendor == "Apple"
    assert hw.gpu_name == "Apple M2 Pro"
    assert hw.vram_total_mb == 12288  # 75% of 16 GB
    assert hw.tier == "gpu_12gb_plus"


# ---------------------------------------------------------------------------
# 2. Model Size Lookup & Dynamic Runtime Tuning Tests
# ---------------------------------------------------------------------------


def test_estimate_model_size_gb_live_and_heuristics() -> None:
    live = {"qwen3:4b": 2.48, "custom-quant:latest": 3.7}
    assert estimate_model_size_gb("qwen3:4b", live) == 2.48
    assert estimate_model_size_gb("custom-quant", live) == 3.7

    # Fallback lookup when live sizes are unavailable
    assert estimate_model_size_gb("qwen3:4b") == 2.5
    assert (
        estimate_model_size_gb("hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M")
        == 4.5
    )
    assert estimate_model_size_gb("qwen3:8b") == 5.2
    assert estimate_model_size_gb("qwen2.5:1.5b") == 1.2
    assert estimate_model_size_gb("qwen3:1.7b") == 1.2
    assert estimate_model_size_gb("llama3.2:3b") == 2.0
    assert estimate_model_size_gb("speakleash/bielik-11b-v2.3-instruct") == 6.8
    assert estimate_model_size_gb("gemma3:12b") == 6.8
    assert estimate_model_size_gb("qwen3:14b") == 9.0
    assert estimate_model_size_gb("mistral-small:24b") == 15.0
    assert estimate_model_size_gb("qwen3:32b") == 15.0


def test_resolve_runtime_tuning_all_four_tiers() -> None:
    # Tier 1: cpu_igpu (>= 8 cores sets chat_num_thread; < 8 cores leaves None)
    hw_cpu_12 = DetectedHardware(tier="cpu_igpu", ram_total_gb=16.0, cpu_cores=12)
    t_cpu_12 = resolve_runtime_tuning("cpu_igpu", hw_cpu_12, model_size_gb=2.5)
    assert t_cpu_12.chat_num_gpu == 0
    assert t_cpu_12.embed_num_gpu == 0
    assert t_cpu_12.chat_num_ctx == 3072
    assert t_cpu_12.chunk_target_tokens == 1100
    assert t_cpu_12.chat_num_thread == 6
    assert t_cpu_12.recommended_model_profile == "fast_4gb"
    assert t_cpu_12.recommended_speed_mode == "fast"
    assert t_cpu_12.recommended_asr_profile == "small"

    hw_cpu_4 = DetectedHardware(tier="cpu_igpu", ram_total_gb=8.0, cpu_cores=4)
    assert resolve_runtime_tuning("cpu_igpu", hw_cpu_4, model_size_gb=2.5).chat_num_thread is None

    # Tier 2: gpu_4gb (dynamic 4B -> 99 GPU layers, 7B/8B -> auto hybrid None, bge-m3 -> CPU 0)
    hw_4gb = DetectedHardware(
        tier="gpu_4gb",
        gpu_name="NVIDIA GeForce GTX 1650",
        gpu_vendor="NVIDIA",
        vram_total_mb=4096,
        ram_total_gb=16.0,
        cpu_cores=12,
    )
    t_4gb_4b = resolve_runtime_tuning("gpu_4gb", hw_4gb, model_size_gb=2.5)
    assert t_4gb_4b.chat_num_gpu == 99
    assert t_4gb_4b.embed_num_gpu == 0
    assert t_4gb_4b.chat_num_ctx == 4096
    assert t_4gb_4b.chunk_target_tokens == 1350
    assert t_4gb_4b.chat_num_thread is None

    t_4gb_8b = resolve_runtime_tuning("gpu_4gb", hw_4gb, model_size_gb=5.2)
    assert t_4gb_8b.chat_num_gpu is None
    assert t_4gb_8b.embed_num_gpu == 0

    # Tier 3: gpu_6_8gb (8 GB allows GPU embeds with 7B/8B; 6 GB keeps embeds on CPU with 7B)
    hw_8gb = DetectedHardware(
        tier="gpu_6_8gb",
        gpu_name="NVIDIA GeForce RTX 4060",
        gpu_vendor="NVIDIA",
        vram_total_mb=8192,
        ram_total_gb=32.0,
        cpu_cores=16,
    )
    t_8gb_7b = resolve_runtime_tuning("gpu_6_8gb", hw_8gb, model_size_gb=4.5)
    assert t_8gb_7b.chat_num_gpu == 99
    assert t_8gb_7b.embed_num_gpu is None  # 8.0 - 4.5 = 3.5 >= 2.5 -> GPU!
    assert t_8gb_7b.chat_num_ctx == 6144
    assert t_8gb_7b.chunk_target_tokens == 1600
    assert t_8gb_7b.recommended_model_profile == "polish_7b"

    t_8gb_8b = resolve_runtime_tuning("gpu_6_8gb", hw_8gb, model_size_gb=5.2)
    assert t_8gb_8b.chat_num_gpu == 99
    assert t_8gb_8b.embed_num_gpu is None  # 8.0 - 5.2 = 2.8 >= 2.5 -> GPU!

    t_8gb_14b = resolve_runtime_tuning("gpu_6_8gb", hw_8gb, model_size_gb=9.0)
    assert t_8gb_14b.chat_num_gpu is None  # Exceeds max(5.6, 8.0 - 1.4 = 6.6)
    assert t_8gb_14b.embed_num_gpu == 0

    hw_6gb = DetectedHardware(
        tier="gpu_6_8gb",
        gpu_name="NVIDIA GeForce RTX 3060 Laptop",
        gpu_vendor="NVIDIA",
        vram_total_mb=6144,
        ram_total_gb=16.0,
        cpu_cores=12,
    )
    t_6gb_4b = resolve_runtime_tuning("gpu_6_8gb", hw_6gb, model_size_gb=2.5)
    assert t_6gb_4b.chat_num_gpu == 99  # 2.5 <= max(3.5, 6.0 - 1.6 = 4.4)
    assert t_6gb_4b.embed_num_gpu is None  # 6.0 - 2.5 = 3.5 >= 2.5

    t_6gb_7b = resolve_runtime_tuning("gpu_6_8gb", hw_6gb, model_size_gb=4.5)
    assert t_6gb_7b.chat_num_gpu is None  # 4.5 > max(3.5, 6.0 - 1.6 = 4.4) -> no 6 GB OOM!
    assert t_6gb_7b.embed_num_gpu == 0  # 6.0 - 4.5 = 1.5 < 2.5 -> CPU (zero eviction!)

    # Manual override to gpu_6_8gb on a 4 GB card assumes 8.0 GB VRAM
    t_override_8gb = resolve_runtime_tuning("gpu_6_8gb", hw_4gb, model_size_gb=4.5)
    assert t_override_8gb.chat_num_gpu == 99
    assert t_override_8gb.embed_num_gpu is None

    # Tier 4: gpu_12gb_plus (gated on model_size_gb <= vram_gb - 2.0)
    hw_12gb = DetectedHardware(
        tier="gpu_12gb_plus",
        gpu_name="NVIDIA GeForce RTX 4070",
        gpu_vendor="NVIDIA",
        vram_total_mb=12288,
        ram_total_gb=32.0,
        cpu_cores=16,
    )
    t_12gb = resolve_runtime_tuning("gpu_12gb_plus", hw_12gb, model_size_gb=9.0)
    assert t_12gb.chat_num_gpu == 99
    assert t_12gb.embed_num_gpu is None
    assert t_12gb.chat_num_ctx == 8192
    assert t_12gb.chunk_target_tokens == 1800
    assert t_12gb.recommended_model_profile == "quality_8b"
    assert t_12gb.recommended_speed_mode == "thorough"
    assert t_12gb.recommended_asr_profile == "large-v3-turbo"

    t_12gb_huge = resolve_runtime_tuning("gpu_12gb_plus", hw_12gb, model_size_gb=15.0)
    assert t_12gb_huge.chat_num_gpu is None  # 15.0 > 12.0 - 2.0 = 10.0
    assert t_12gb_huge.embed_num_gpu == 0


# ---------------------------------------------------------------------------
# 3. OllamaClient Dynamic Options & list_model_sizes Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ollama_client_num_thread_embed_override_and_model_sizes() -> None:
    recorded_requests: list[tuple[str, dict[str, Any] | None]] = []
    tags_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tags_calls
        if request.url.path == "/api/tags":
            tags_calls += 1
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3:4b", "size": int(2.5 * 1024**3)},
                        {"name": "qwen3:8b", "size": int(5.2 * 1024**3)},
                    ]
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append((request.url.path, body))
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "ok"}, "done": True},
            )
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            default_num_gpu=99,
            embed_num_gpu=0,
            http_client=http_client,
        )

        # 1. Explicit num_gpu=None overrides default_num_gpu=99, and num_thread=6 is forwarded
        await client.chat_text(
            [{"role": "user", "content": "hi"}],
            num_ctx=3072,
            num_gpu=None,
            num_thread=6,
        )
        # 2. Default embed_batch inherits embed_num_gpu=0 (CPU)
        await client.embed_batch(["hello"])
        # 3. Explicit num_gpu=None on embed_batch overrides embed_num_gpu=0 (GPU!)
        await client.embed_batch(["hello"], num_gpu=None)

        # 4. list_model_sizes converts bytes -> GiB and caches subsequent call
        sizes_1 = await client.list_model_sizes()
        sizes_2 = await client.list_model_sizes()

    assert sizes_1 == {"qwen3:4b": 2.5, "qwen3:8b": 5.2}
    assert sizes_2 == sizes_1
    assert tags_calls == 1

    chat_body = recorded_requests[0][1]
    assert chat_body is not None
    assert "num_gpu" not in chat_body["options"]
    assert chat_body["options"]["num_thread"] == 6
    assert chat_body["options"]["num_ctx"] == 3072

    embed_cpu_body = recorded_requests[1][1]
    assert embed_cpu_body is not None
    assert embed_cpu_body["options"] == {"num_gpu": 0}

    embed_gpu_body = recorded_requests[2][1]
    assert embed_gpu_body is not None
    assert "options" not in embed_gpu_body


# ---------------------------------------------------------------------------
# 4. SQLite AppSettingsRepository Persistence & /api/hardware Routes Tests
# ---------------------------------------------------------------------------


def test_app_settings_repository_persists_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "settings_test.db"
    db1 = Database(db_path)
    db1.init_db(seed_presets=False)
    repo1 = AppSettingsRepository(db1)

    assert repo1.get(HARDWARE_OVERRIDE_SETTING_KEY) is None
    assert repo1.get(HARDWARE_OVERRIDE_SETTING_KEY, "auto") == "auto"

    repo1.set(HARDWARE_OVERRIDE_SETTING_KEY, "gpu_12gb_plus")
    assert repo1.get(HARDWARE_OVERRIDE_SETTING_KEY) == "gpu_12gb_plus"

    # Upsert overwrites cleanly
    repo1.set(HARDWARE_OVERRIDE_SETTING_KEY, "cpu_igpu")
    assert repo1.get(HARDWARE_OVERRIDE_SETTING_KEY) == "cpu_igpu"

    # Re-open from disk -> still persisted
    db2 = Database(db_path)
    repo2 = AppSettingsRepository(db2)
    assert repo2.get(HARDWARE_OVERRIDE_SETTING_KEY) == "cpu_igpu"
    assert repo2.delete(HARDWARE_OVERRIDE_SETTING_KEY) is True
    assert repo2.get(HARDWARE_OVERRIDE_SETTING_KEY) is None


def test_api_hardware_get_put_refresh_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "api_hw.db"
    hw_initial = DetectedHardware(
        tier="gpu_4gb",
        gpu_name="NVIDIA GeForce GTX 1650",
        gpu_vendor="NVIDIA",
        is_integrated=False,
        is_apple_silicon=False,
        vram_total_mb=4096,
        vram_free_mb=3600,
        ram_total_gb=16.0,
        cpu_cores=12,
    )
    settings = Settings(db_path=db_path, _env_file=None)
    app = create_app(
        settings=settings,
        llm_client=MockLLMClient(),
        detected_hardware=hw_initial,
    )

    with TestClient(app) as client:
        # GET /api/hardware
        res = client.get("/api/hardware")
        assert res.status_code == 200
        body = res.json()
        assert body["detected"]["tier"] == "gpu_4gb"
        assert body["detected"]["gpu_name"] == "NVIDIA GeForce GTX 1650"
        assert body["override"] == "auto"
        assert body["effective_tier"] == "gpu_4gb"
        assert body["tuning"]["chat_num_ctx"] == 4096
        assert body["tuning"]["chunk_target_tokens"] == 1350
        assert body["tuning"]["embed_num_gpu"] == 0

        # PUT /api/hardware -> override to gpu_12gb_plus
        put_res = client.put("/api/hardware", json={"override": "gpu_12gb_plus"})
        assert put_res.status_code == 200
        put_body = put_res.json()
        assert put_body["override"] == "gpu_12gb_plus"
        assert put_body["effective_tier"] == "gpu_12gb_plus"
        assert put_body["tuning"]["chat_num_ctx"] == 8192
        assert put_body["tuning"]["embed_num_gpu"] is None
        assert put_body["tuning"]["recommended_asr_profile"] == "large-v3-turbo"

        # Invalid override rejected with 422
        bad_res = client.put("/api/hardware", json={"override": "supercomputer"})
        assert bad_res.status_code == 422

        # POST /api/hardware/refresh updates app.state.detected_hardware & orchestrator
        hw_refreshed = DetectedHardware(
            tier="gpu_6_8gb",
            gpu_name="NVIDIA GeForce RTX 4060",
            gpu_vendor="NVIDIA",
            vram_total_mb=8192,
            vram_free_mb=7800,
            ram_total_gb=32.0,
            cpu_cores=16,
        )
        monkeypatch.setattr("backend.app.api.routes.detect_hardware", lambda: hw_refreshed)
        ref_res = client.post("/api/hardware/refresh")
        assert ref_res.status_code == 200
        ref_body = ref_res.json()
        assert ref_body["detected"]["gpu_name"] == "NVIDIA GeForce RTX 4060"
        assert ref_body["override"] == "gpu_12gb_plus"
        assert app.state.detected_hardware.gpu_name == "NVIDIA GeForce RTX 4060"
        assert app.state.orchestrator.detected_hardware.gpu_name == "NVIDIA GeForce RTX 4060"

    # Re-creating app with same SQLite DB retains persisted override
    app2 = create_app(
        settings=Settings(db_path=db_path, _env_file=None),
        llm_client=MockLLMClient(),
        detected_hardware=hw_initial,
    )
    with TestClient(app2) as client2:
        res2 = client2.get("/api/hardware")
        assert res2.status_code == 200
        assert res2.json()["override"] == "gpu_12gb_plus"
        assert res2.json()["effective_tier"] == "gpu_12gb_plus"


# ---------------------------------------------------------------------------
# 5. PipelineOrchestrator Dynamic Hardware Tuning Integration Test
# ---------------------------------------------------------------------------


def _sample_transcript() -> ParsedTranscript:
    utterances = [
        Utterance(
            utterance_code="U001",
            seq_index=0,
            speaker="Anna",
            start_sec=0.0,
            end_sec=10.0,
            start_char=0,
            end_char=60,
            text="Zatwierdzamy wdrożenie nowego modułu płatności BLIK na piątek.",
        ),
        Utterance(
            utterance_code="U002",
            seq_index=1,
            speaker="Piotr",
            start_sec=11.0,
            end_sec=22.0,
            start_char=61,
            end_char=130,
            text="Przygotuję testy obciążeniowe API do czwartku do 15:00.",
        ),
    ]
    canonical = "\n".join(f"[{u.utterance_code}] {u.speaker}: {u.text}" for u in utterances)
    return ParsedTranscript(
        source_format="txt",
        detected_language="pl",
        canonical_text=canonical,
        utterances=utterances,
    )


def _register_extractor(llm: MockLLMClient) -> None:
    llm.register_handler(
        ChunkExtractionResponse,
        lambda _msgs: ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="decision",
                    content="Zatwierdzono wdrożenie modułu płatności BLIK na piątek.",
                    utterance_codes=["U001"],
                    owner=None,
                    deadline="piątek",
                    base_global_importance=0.9,
                ),
                RawExtractedFact(
                    fact_type="action_item",
                    content="Piotr przygotuje testy obciążeniowe API do czwartku do 15:00.",
                    utterance_codes=["U002"],
                    owner="Piotr",
                    deadline="do czwartku do 15:00",
                    base_global_importance=0.88,
                ),
            ]
        ),
    )


@pytest.mark.asyncio
async def test_orchestrator_applies_dynamic_hardware_tuning_without_restart(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "orch_hw.db"
    db = Database(db_path)
    db.init_db(seed_presets=True)
    settings = Settings(db_path=db_path, _env_file=None)
    app_settings = AppSettingsRepository(db)

    meeting = MeetingRepository(db).create_meeting(
        title="Adaptive HW Sync",
        parsed=_sample_transcript(),
        source_filename="sync.txt",
    )

    hw_4gb = DetectedHardware(
        tier="gpu_4gb",
        gpu_name="NVIDIA GeForce GTX 1650",
        gpu_vendor="NVIDIA",
        vram_total_mb=4096,
        ram_total_gb=16.0,
        cpu_cores=12,
    )

    llm = MockLLMClient()
    _register_extractor(llm)
    orchestrator = PipelineOrchestrator(
        db=db,
        llm=llm,
        settings=settings,
        detected_hardware=hw_4gb,
        app_settings=app_settings,
    )

    # 1. Auto tier = gpu_4gb + fast_4gb (2.5 GB) -> chat_num_gpu=99, embed_num_gpu=0, num_ctx=4096
    cfg_4b = PipelineConfig(
        model_profile="fast_4gb",
        enable_embeddings=True,
        enable_llm_scoring=False,
        enable_llm_verification=False,
        fast_synthesis=True,
    )
    run_4gb_4b = await orchestrator.run_meeting_minutes(meeting.id, "preset-pm", cfg_4b)
    assert run_4gb_4b.metrics["hardware_tier"] == "gpu_4gb"
    assert run_4gb_4b.metrics["chat_num_gpu"] == 99
    assert run_4gb_4b.metrics["embed_num_gpu"] == 0
    assert run_4gb_4b.metrics["chat_num_ctx"] == 4096
    chat_logs = [e for e in llm.call_log if e["method"] == "chat_json"]
    embed_logs = [e for e in llm.call_log if e["method"] == "embed_batch"]
    assert all(e["num_gpu"] == 99 and e["num_ctx"] == 4096 for e in chat_logs)
    assert all(e["num_gpu"] == 0 and e["num_gpu_explicit"] is True for e in embed_logs)

    # 2. Same gpu_4gb tier + quality_8b (5.2 GB) -> chat_num_gpu=None (auto hybrid), embed_num_gpu=0
    llm.call_log.clear()
    cfg_8b = cfg_4b.model_copy(update={"model_profile": "quality_8b", "force_reextract": True})
    run_4gb_8b = await orchestrator.run_meeting_minutes(meeting.id, "preset-pm", cfg_8b)
    assert run_4gb_8b.metrics["hardware_tier"] == "gpu_4gb"
    assert run_4gb_8b.metrics["chat_num_gpu"] is None
    assert run_4gb_8b.metrics["embed_num_gpu"] == 0
    assert run_4gb_8b.metrics["chat_num_ctx"] == 4096
    assert all(e["num_gpu"] is None for e in llm.call_log if e["method"] == "chat_json")

    # 3. Live override in SQLite to cpu_igpu (no restart): num_gpu=0, num_ctx=3072, num_thread=6
    app_settings.set(HARDWARE_OVERRIDE_SETTING_KEY, "cpu_igpu")
    llm.call_log.clear()
    run_cpu = await orchestrator.run_meeting_minutes(
        meeting.id,
        "preset-dev",
        cfg_4b.model_copy(update={"force_reextract": True}),
    )
    assert run_cpu.metrics["hardware_tier"] == "cpu_igpu"
    assert run_cpu.metrics["chat_num_gpu"] == 0
    assert run_cpu.metrics["embed_num_gpu"] == 0
    assert run_cpu.metrics["chat_num_ctx"] == 3072
    assert run_cpu.metrics["chat_num_thread"] == 6
    cpu_chats = [e for e in llm.call_log if e["method"] == "chat_json"]
    assert all(
        e["num_gpu"] == 0 and e["num_ctx"] == 3072 and e["num_thread"] == 6
        for e in cpu_chats
    )

    # 4. Live override to gpu_12gb_plus: chat_num_gpu=99, embed_num_gpu=None (GPU),
    # num_ctx capped at min(tuning.chat_num_ctx=8192, profile.num_ctx=6144) == 6144
    app_settings.set(HARDWARE_OVERRIDE_SETTING_KEY, "gpu_12gb_plus")
    llm.call_log.clear()
    run_12gb = await orchestrator.run_meeting_minutes(
        meeting.id,
        "preset-dev",
        cfg_8b.model_copy(update={"force_reextract": True}),
    )
    assert run_12gb.metrics["hardware_tier"] == "gpu_12gb_plus"
    assert run_12gb.metrics["chat_num_gpu"] == 99
    assert run_12gb.metrics["embed_num_gpu"] is None
    assert run_12gb.metrics["chat_num_ctx"] == 6144
    gpu12_embeds = [e for e in llm.call_log if e["method"] == "embed_batch"]
    assert gpu12_embeds
    assert all(e["num_gpu"] is None and e["num_gpu_explicit"] is True for e in gpu12_embeds)

    # 5. polish_7b (profile_num_ctx=4096) on gpu_12gb_plus stays capped at 4096
    run_bielik = await orchestrator.run_meeting_minutes(
        meeting.id,
        "preset-dev",
        cfg_4b.model_copy(update={"model_profile": "polish_7b", "force_reextract": True}),
    )
    assert run_bielik.metrics["chat_num_ctx"] == 4096


def test_build_hardware_status_handles_invalid_override_gracefully() -> None:
    hw = DetectedHardware(
        tier="gpu_4gb",
        gpu_name="NVIDIA GeForce GTX 1650",
        gpu_vendor="NVIDIA",
        vram_total_mb=4096,
        ram_total_gb=16.0,
        cpu_cores=12,
    )
    status = build_hardware_status(hw, "invalid_value")
    assert status.override == "auto"
    assert status.effective_tier == "gpu_4gb"


def test_windows_registry_qw_memory_size_overrides_uint32_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.hardware import _parse_registry_vram_bytes

    sixteen_gb_bytes = 16 * 1024**3
    assert _parse_registry_vram_bytes(sixteen_gb_bytes) == sixteen_gb_bytes
    assert (
        _parse_registry_vram_bytes(sixteen_gb_bytes.to_bytes(8, byteorder="little"))
        == sixteen_gb_bytes
    )
    assert _parse_registry_vram_bytes(0) is None

    monkeypatch.setattr("backend.app.hardware.platform.system", lambda: "Windows")
    monkeypatch.setattr("backend.app.hardware.platform.machine", lambda: "AMD64")
    monkeypatch.setattr("backend.app.hardware._detect_ram_total_gb", lambda: 32.0)
    monkeypatch.setattr("backend.app.hardware._detect_cpu_cores", lambda: 16)
    monkeypatch.setattr("backend.app.hardware._detect_nvidia_smi", lambda: None)
    monkeypatch.setattr(
        "backend.app.hardware._read_windows_registry_gpu_vram",
        lambda: {"amd radeon rx 7800 xt": 16384},
    )

    # Win32_VideoController.AdapterRAM overflows uint32 and caps at ~4095 MB (4293918720 bytes)
    cim_payload = json.dumps(
        {
            "Name": "AMD Radeon RX 7800 XT",
            "AdapterRAM": 4293918720,
            "AdapterCompatibility": "Advanced Micro Devices, Inc.",
        }
    )
    monkeypatch.setattr(
        "backend.app.hardware.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=cim_payload, stderr=""),
    )

    hw = detect_hardware()
    assert hw.vram_total_mb == 16384
    assert hw.tier == "gpu_12gb_plus"


@pytest.mark.asyncio
async def test_ollama_client_truncation_unclosed_think_repair_count_timeout_and_models() -> None:
    import asyncio

    from pydantic import BaseModel

    from backend.app.llm.client import LLMConnectionError

    class _SimpleResp(BaseModel):
        answer: str

    # 1) _should_disable_thinking includes qwen3, deepseek-r1, qwq
    assert OllamaClient._should_disable_thinking("qwen3:4b", None) is False
    assert OllamaClient._should_disable_thinking("deepseek-r1:8b", None) is False
    assert OllamaClient._should_disable_thinking("qwq:32b", None) is False
    assert OllamaClient._should_disable_thinking("bielik-7b", None) is None

    # 2) done_reason == "length" triggers 1-shot repair AND increments chat_json_calls to 2
    calls = 0

    def _trunc_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": '{"answer": "cut'},
                    "done": True,
                    "done_reason": "length",
                },
            )
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"answer": "ok"}'},
                "done": True,
                "done_reason": "stop",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_trunc_handler)) as hc:
        client = OllamaClient(base_url="http://127.0.0.1:11434", http_client=hc)
        res = await client.chat_json([{"role": "user", "content": "hi"}], _SimpleResp)
        assert res.answer == "ok"
        assert client.chat_json_calls == 2

    # 3) Unclosed <think> truncation triggers repair cleanly with think=False
    think_bodies: list[dict[str, Any]] = []

    def _unclosed_think_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        think_bodies.append(body)
        if len(think_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": "<think>still reasoning..."},
                    "done": True,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"answer": "fixed"}'},
                "done": True,
                "done_reason": "stop",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_unclosed_think_handler)) as hc:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            default_model="custom-reasoner",
            http_client=hc,
        )
        res2 = await client.chat_json([{"role": "user", "content": "hi"}], _SimpleResp)
        assert res2.answer == "fixed"
        assert client.chat_json_calls == 2
        assert think_bodies[1].get("think") is False

    # 4) Wall-clock stream timeout raises LLMConnectionError
    class _SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"message":{"content":"a"},"done":false}\n'
            await asyncio.sleep(0.5)
            yield b'{"message":{"content":"b"},"done":true}\n'

    async def _slow_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_SlowStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_handler)) as hc:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            timeout_sec=0.05,
            stream_read_timeout_sec=10.0,
            http_client=hc,
        )
        with pytest.raises(LLMConnectionError, match="wall-clock timeout"):
            await client.chat_text([{"role": "user", "content": "hi"}])
