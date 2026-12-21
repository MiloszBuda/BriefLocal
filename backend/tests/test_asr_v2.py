"""Comprehensive tests for v2 local ASR (faster-whisper), transcript export, sidecar & CORS."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from backend.app.asr import (
    ASRError,
    ASRSegment,
    ASRTranscriptionResult,
    FasterWhisperProvider,
    MockASRProvider,
    asr_result_to_parsed_transcript,
)
from backend.app.config import ASR_PROFILES, Settings, get_settings
from backend.app.exporters import export_transcript_txt, export_transcript_vtt
from backend.app.llm.mock_client import MockLLMClient
from backend.app.main import create_app
from backend.app.models.schemas import Utterance
from backend.cli import app as cli_app
from backend.sidecar_entry import build_sidecar_settings, parse_sidecar_args


def _parse_sse_events(raw_body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw_body.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


def _make_test_app(
    tmp_path: Path,
    *,
    mock_asr: MockASRProvider | None = None,
) -> tuple[TestClient, MockASRProvider]:
    settings = Settings(data_dir=tmp_path / "app_data")
    asr = mock_asr or MockASRProvider(cache_dir=settings.whisper_cache_dir)
    app = create_app(
        settings=settings,
        llm_client=MockLLMClient(),
        asr_provider=asr,
    )
    return TestClient(app), asr


# ---------------------------------------------------------------------------
# Settings SUMMARY_DATA_DIR & Sidecar CLI
# ---------------------------------------------------------------------------


def test_settings_data_dir_resolution_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_settings = Settings()
    assert default_settings.db_path == Path("data/summary.db")
    assert default_settings.whisper_cache_dir == Path("data/whisper_cache")
    assert set(ASR_PROFILES.keys()) == {"small", "large-v3-turbo"}
    assert ASR_PROFILES["small"].label == "Whisper Small · Szybki"
    assert ASR_PROFILES["large-v3-turbo"].label == "Whisper Turbo · Dokładny"

    data_dir = tmp_path / "BriefLocal"
    monkeypatch.setenv("SUMMARY_DATA_DIR", str(data_dir))
    get_settings.cache_clear()
    try:
        env_settings = Settings()
        assert env_settings.data_dir == data_dir
        assert env_settings.db_path == data_dir / "summary.db"
        assert env_settings.whisper_cache_dir == data_dir / "whisper_cache"

        # Explicit db_path still overrides default derived from data_dir
        custom_db = tmp_path / "override.db"
        override_settings = Settings(data_dir=data_dir, db_path=custom_db)
        assert override_settings.db_path == custom_db
        assert override_settings.whisper_cache_dir == data_dir / "whisper_cache"
    finally:
        monkeypatch.delenv("SUMMARY_DATA_DIR", raising=False)
        get_settings.cache_clear()


def test_sidecar_args_and_loopback_enforcement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SUMMARY_DATA_DIR", raising=False)
    data_dir = tmp_path / "sidecar_data"
    args = parse_sidecar_args(
        ["--host", "127.0.0.1", "--port", "9123", "--data-dir", str(data_dir)]
    )
    try:
        settings = build_sidecar_settings(args)
        assert settings.host == "127.0.0.1"
        assert settings.port == 9123
        assert settings.db_path == data_dir.resolve() / "summary.db"
        assert settings.whisper_cache_dir == data_dir.resolve() / "whisper_cache"
        assert data_dir.is_dir()
    finally:
        os.environ.pop("SUMMARY_DATA_DIR", None)
        get_settings.cache_clear()

    bad_args = parse_sidecar_args(["--host", "0.0.0.0", "--port", "8000"])
    with pytest.raises(ValueError, match="loopback"):
        build_sidecar_settings(bad_args)

    for bad_port in ("0", "65536", "-1"):
        bad_port_args = parse_sidecar_args(["--host", "127.0.0.1", "--port", bad_port])
        with pytest.raises(ValueError, match="Port"):
            build_sidecar_settings(bad_port_args)

    bad_pid_args = parse_sidecar_args(
        ["--host", "127.0.0.1", "--port", "8000", "--parent-pid", "0"]
    )
    with pytest.raises(ValueError, match="Parent PID"):
        build_sidecar_settings(bad_pid_args)

    ok_pid_args = parse_sidecar_args(
        ["--host", "127.0.0.1", "--port", "8000", "--parent-pid", str(os.getpid())]
    )
    assert ok_pid_args.parent_pid == os.getpid()


# ---------------------------------------------------------------------------
# Normalizer Bridge & Transcript Exporters (.txt / .vtt)
# ---------------------------------------------------------------------------


def test_asr_result_to_parsed_transcript_preserves_segments_and_offsets() -> None:
    result = ASRTranscriptionResult(
        segments=[
            ASRSegment(
                start_sec=0.0,
                end_sec=4.2,
                text="Cześć, zaczynamy spotkanie o wdrożeniu API v2 na produkcji.",
            ),
            ASRSegment(
                start_sec=4.5,
                end_sec=9.8,
                text="Decyzja: wdrażamy PgBouncer i indeks złożony do piątku.",
            ),
        ],
        detected_language="pl",
        duration_sec=9.8,
    )
    parsed = asr_result_to_parsed_transcript(result)

    assert parsed.source_format == "audio"
    assert parsed.detected_language in ("pl", "mixed")
    # Segments must NOT be merged into one utterance even though speaker is Unknown
    assert len(parsed.utterances) == 2
    assert parsed.utterances[0].utterance_code == "U001"
    assert parsed.utterances[0].start_sec == pytest.approx(0.0)
    assert parsed.utterances[0].end_sec == pytest.approx(4.2)
    assert parsed.utterances[1].utterance_code == "U002"
    assert parsed.utterances[1].start_sec == pytest.approx(4.5)
    assert parsed.utterances[1].end_sec == pytest.approx(9.8)

    for utt in parsed.utterances:
        sliced = parsed.canonical_text[utt.start_char : utt.end_char]
        assert utt.utterance_code in sliced
        assert utt.text in sliced


def test_transcript_exporters_txt_and_vtt() -> None:
    utterances = [
        Utterance(
            utterance_code="U001",
            seq_index=0,
            speaker="Unknown",
            start_sec=1.25,
            end_sec=5.5,
            start_char=0,
            end_char=30,
            text="Zaczynamy spotkanie projektowe.",
        ),
        Utterance(
            utterance_code="U002",
            seq_index=1,
            speaker="Anna",
            start_sec=65.0,
            end_sec=72.345,
            start_char=31,
            end_char=80,
            text="Decyzja: release zaplanowano na piątek.",
        ),
        Utterance(
            utterance_code="U003",
            seq_index=2,
            speaker="Mówca",
            start_sec=3661.0,
            end_sec=None,
            start_char=81,
            end_char=110,
            text="Zamykamy temat.",
        ),
    ]

    txt = export_transcript_txt(utterances)
    lines = txt.strip().splitlines()
    assert lines[0] == "[00:00:01] Zaczynamy spotkanie projektowe."
    assert lines[1] == "[00:01:05] Anna: Decyzja: release zaplanowano na piątek."
    assert lines[2] == "[01:01:01] Zamykamy temat."

    vtt = export_transcript_vtt(utterances)
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:01.250 --> 00:00:05.500\nZaczynamy spotkanie projektowe." in vtt
    assert (
        "00:01:05.000 --> 00:01:12.345\nAnna: Decyzja: release zaplanowano na piątek." in vtt
    )
    assert "01:01:01.000 --> 01:01:04.000\nZamykamy temat." in vtt

    # VTT cue sanitization: embedded '-->' and double newlines must not corrupt WebVTT cues
    tricky = [
        Utterance(
            utterance_code="U001",
            seq_index=0,
            speaker="Anna",
            start_sec=0.0,
            end_sec=4.0,
            start_char=0,
            end_char=50,
            text="Flow A --> B ---> C\n\nSecond paragraph\x00 here",
        )
    ]
    safe_vtt = export_transcript_vtt(tricky)
    cue_body = safe_vtt.split("00:00:00.000 --> 00:00:04.000\n", 1)[1]
    assert "-->" not in cue_body
    assert "\n\n" not in cue_body.strip()
    assert "\x00" not in cue_body
    assert "Second paragraph here" in cue_body


# ---------------------------------------------------------------------------
# FasterWhisperProvider Offline Status & CUDA->CPU Fallback
# ---------------------------------------------------------------------------


def test_faster_whisper_provider_offline_status_and_cuda_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "whisper_cache"
    settings = Settings(whisper_cache_dir=cache_dir)
    provider = FasterWhisperProvider(settings)

    status_resp = provider.get_status()
    assert status_resp.available is True
    assert status_resp.active_device in ("cuda", "cpu")
    assert status_resp.default_profile == "small"
    assert status_resp.cache_dir == str(cache_dir)
    assert len(status_resp.profiles) == 2
    assert all(not p.downloaded for p in status_resp.profiles)
    assert provider.is_model_downloaded("small") is False

    # Create a complete local model directory so offline transcribe() passes cache check
    model_dir = cache_dir / "models--Systran--faster-whisper-small" / "snapshots" / "abc"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"weights")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    # Simulate CUDA init failure -> automatic fallback to CPU int8 + progress callback
    calls: list[dict[str, Any]] = []
    progress_updates: list[tuple[float, float]] = []

    class _FakeSeg:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text

    class _FakeInfo:
        duration = 12.0
        language = "pl"

    class _FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            calls.append({"model_name": model_name, **kwargs})
            if kwargs.get("device") == "cuda":
                raise RuntimeError("Simulated missing cuDNN DLL")

        def transcribe(self, path: str, **kwargs: Any) -> tuple[list[_FakeSeg], _FakeInfo]:
            return (
                [_FakeSeg(0.0, 6.0, "Test lokalnej transkrypcji."), _FakeSeg(6.2, 12.0, "Gotowe.")],
                _FakeInfo(),
            )

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]
    fake_fw_utils = types.ModuleType("faster_whisper.utils")
    fake_fw_utils.download_model = lambda name, **kwargs: str(model_dir)  # type: ignore[attr-defined]
    fake_ct2 = types.ModuleType("ctranslate2")
    fake_ct2.get_cuda_device_count = lambda: 1  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fake_fw_utils)
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)

    dummy_audio = tmp_path / "sample.mp3"
    dummy_audio.write_bytes(b"fake-mp3-data")

    result = provider.transcribe(
        dummy_audio,
        profile="small",
        on_progress=lambda p, t: progress_updates.append((p, t)),
    )
    assert len(calls) == 2
    assert calls[0]["device"] == "cuda"
    assert calls[0]["compute_type"] == "int8_float16"
    assert calls[0]["local_files_only"] is True
    assert calls[1]["device"] == "cpu"
    assert calls[1]["compute_type"] == "int8"
    assert calls[1]["local_files_only"] is True
    assert calls[1]["download_root"] == str(cache_dir)
    assert len(result.segments) == 2
    assert progress_updates == [(6.0, 12.0), (12.0, 12.0)]
    # Provider remembers CUDA init failure and reports cpu afterwards
    assert provider.get_status().active_device == "cpu"


def test_faster_whisper_non_cuda_error_does_not_latch_cpu_and_uncached_fails_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "whisper_cache"
    settings = Settings(whisper_cache_dir=cache_dir)
    provider = FasterWhisperProvider(settings)

    dummy_audio = tmp_path / "corrupt.mp3"
    dummy_audio.write_bytes(b"not-valid-audio")

    # 1. Incomplete cache (missing tokenizer/config) -> fails fast offline
    incomplete_dir = cache_dir / "incomplete"
    incomplete_dir.mkdir(parents=True)
    (incomplete_dir / "model.bin").write_bytes(b"weights")

    fake_fw_utils = types.ModuleType("faster_whisper.utils")
    fake_fw_utils.download_model = lambda name, **kwargs: str(incomplete_dir)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fake_fw_utils)

    assert provider.is_model_downloaded("small") is False
    with pytest.raises(ASRError, match="not cached"):
        provider.transcribe(dummy_audio, profile="small")

    # 2. Complete cache + non-CUDA corrupt-audio error must NOT latch _force_cpu = True
    (incomplete_dir / "config.json").write_text("{}", encoding="utf-8")
    (incomplete_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert provider.is_model_downloaded("small") is True

    class _CorruptAudioModel:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            self.device = kwargs.get("device")

        def transcribe(self, path: str, **kwargs: Any) -> object:
            raise ValueError("Invalid data found when processing input")

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = _CorruptAudioModel  # type: ignore[attr-defined]
    fake_ct2 = types.ModuleType("ctranslate2")
    fake_ct2.get_cuda_device_count = lambda: 1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)

    with pytest.raises(ASRError, match="Invalid data"):
        provider.transcribe(dummy_audio, profile="small")

    assert provider._force_cpu is False
    assert provider.get_status().active_device == "cuda"


# ---------------------------------------------------------------------------
# FastAPI ASR Endpoints, End-to-End Audio SSE Job, Export & Tauri CORS
# ---------------------------------------------------------------------------


def test_asr_status_and_download_endpoints(tmp_path: Path) -> None:
    client, _ = _make_test_app(tmp_path)
    with client:
        status_res = client.get("/api/asr/status")
        assert status_res.status_code == 200
        body = status_res.json()
        assert body["available"] is True
        assert body["default_profile"] == "small"
        profiles_by_id = {p["id"]: p for p in body["profiles"]}
        assert profiles_by_id["small"]["downloaded"] is True
        assert profiles_by_id["large-v3-turbo"]["downloaded"] is False

        # Already downloaded profile
        dl_small = client.post("/api/asr/download", json={"profile": "small"})
        assert dl_small.status_code == 200
        assert dl_small.json() == {
            "status": "already_downloaded",
            "profile": "small",
            "downloaded": True,
        }

        # Trigger background download for large-v3-turbo
        dl_turbo = client.post("/api/asr/download", json={"profile": "large-v3-turbo"})
        assert dl_turbo.status_code == 200
        assert dl_turbo.json()["profile"] == "large-v3-turbo"
        assert dl_turbo.json()["status"] in ("started", "already_downloaded")

        # After background task settles, status reports large-v3-turbo downloaded
        after_res = client.get("/api/asr/status")
        assert after_res.status_code == 200
        after_profiles = {p["id"]: p for p in after_res.json()["profiles"]}
        assert after_profiles["large-v3-turbo"]["downloaded"] is True


def test_audio_upload_sse_pipeline_cleanup_and_role_switch_skips_whisper(
    tmp_path: Path,
) -> None:
    client, mock_asr = _make_test_app(tmp_path)
    with client:
        # 1. Validation: reject non-audio extension
        bad_ext = client.post(
            "/api/meetings/from-audio",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={
                "asr_profile": "small",
                "config_json": json.dumps({"role_profile_id": "preset-pm"}),
            },
        )
        assert bad_ext.status_code == 400

        # 2. Validation: reject empty audio file
        empty_audio = client.post(
            "/api/meetings/from-audio",
            files={"file": ("empty.mp3", b"", "audio/mpeg")},
            data={
                "asr_profile": "small",
                "config_json": json.dumps({"role_profile_id": "preset-pm"}),
            },
        )
        assert empty_audio.status_code == 400

        # 3. Valid end-to-end audio upload + transcription + minutes generation
        start_res = client.post(
            "/api/meetings/from-audio",
            files={"file": ("sync_q3.mp3", b"ID3-fake-audio-payload", "audio/mpeg")},
            data={
                "title": "Sync Q3 Audio — BLIK",
                "adhoc_glossary": json.dumps([{"term": "BLIK", "expansion": "System płatności"}]),
                "asr_profile": "small",
                "config_json": json.dumps(
                    {
                        "role_profile_id": "preset-pm",
                        "model_profile": "fast_4gb",
                        "output_language": "pl",
                    }
                ),
            },
        )
        assert start_res.status_code == 200
        job_id = start_res.json()["job_id"]
        assert job_id.startswith("job-")

        # Stream SSE events to completion
        sse_res = client.get(f"/api/jobs/{job_id}/events")
        assert sse_res.status_code == 200
        events = _parse_sse_events(sse_res.text)
        assert len(events) >= 3

        transcribing_events = [e for e in events if e["stage"] == "transcribing"]
        assert len(transcribing_events) >= 2
        assert any("/" in e["message"] for e in transcribing_events)
        assert all(0.0 <= e["percent"] <= 35.0 for e in transcribing_events)

        final_event = events[-1]
        assert final_event["stage"] == "completed"
        assert final_event["status"] == "completed"
        assert final_event["percent"] == 100.0
        meeting_id = final_event["meeting_id"]
        run_id = final_event["run_id"]
        assert meeting_id
        assert run_id

        # Verify Whisper was called once and temp audio file was deleted immediately in finally:
        assert len(mock_asr.transcribe_calls) == 1
        temp_audio_path = Path(str(mock_asr.transcribe_calls[0]["audio_path"]))
        assert not temp_audio_path.exists()

        # Verify persisted meeting & run in SQLite
        meeting_res = client.get(f"/api/meetings/{meeting_id}")
        assert meeting_res.status_code == 200
        meeting_data = meeting_res.json()
        assert meeting_data["source_format"] == "audio"
        assert meeting_data["title"] == "Sync Q3 Audio — BLIK"
        assert len(meeting_data["utterances"]) == 6
        assert meeting_data["utterances"][0]["utterance_code"] == "U001"
        assert meeting_data["utterances"][0]["start_sec"] == pytest.approx(0.0)

        run_res = client.get(f"/api/runs/{run_id}")
        assert run_res.status_code == 200
        assert run_res.json()["meeting_id"] == meeting_id

        # 4. Transcript export endpoints (.txt & .vtt)
        txt_res = client.get(f"/api/meetings/{meeting_id}/transcript/export?format=txt")
        assert txt_res.status_code == 200
        assert txt_res.headers["content-type"].startswith("text/plain")
        assert "attachment;" in txt_res.headers["content-disposition"]
        assert ".txt" in txt_res.headers["content-disposition"]
        assert "[00:00:00]" in txt_res.text
        assert "PgBouncer" in txt_res.text

        vtt_res = client.get(f"/api/meetings/{meeting_id}/transcript/export?format=vtt")
        assert vtt_res.status_code == 200
        assert vtt_res.headers["content-type"].startswith("text/vtt")
        assert ".vtt" in vtt_res.headers["content-disposition"]
        assert vtt_res.text.startswith("WEBVTT\n\n")
        assert "00:00:00.000 --> 00:00:14.500" in vtt_res.text

        # 5. Subsequent role switch on the SAME meeting MUST NOT invoke Whisper again!
        gen2_res = client.post(
            f"/api/meetings/{meeting_id}/generate",
            json={"role_profile_id": "preset-dev", "model_profile": "fast_4gb"},
        )
        assert gen2_res.status_code == 200
        job2_id = gen2_res.json()["job_id"]
        sse2_res = client.get(f"/api/jobs/{job2_id}/events")
        assert sse2_res.status_code == 200
        events2 = _parse_sse_events(sse2_res.text)
        assert events2[-1]["status"] == "completed"
        assert events2[-1]["meeting_id"] == meeting_id
        assert len(mock_asr.transcribe_calls) == 1


def test_tauri_loopback_cors_allows_only_local_origins(tmp_path: Path) -> None:
    client, _ = _make_test_app(tmp_path)
    allowed_origins = [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://tauri.localhost",
        "https://tauri.localhost",
        "tauri://localhost",
    ]
    blocked_origins = [
        "https://evil.example.com",
        "http://tauri.localhost.evil.com",
        "http://192.168.1.20:5173",
    ]

    with client:
        for origin in allowed_origins:
            res = client.options(
                "/api/asr/status",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert res.headers.get("access-control-allow-origin") == origin, origin

        for origin in blocked_origins:
            res = client.options(
                "/api/asr/status",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert "access-control-allow-origin" not in res.headers, origin


def test_cli_summarize_accepts_audio_file_with_mock(tmp_path: Path) -> None:
    audio_file = tmp_path / "meeting_recording.mp3"
    audio_file.write_bytes(b"fake-mp3-content")
    out_md = tmp_path / "minutes.md"
    data_dir = tmp_path / "cli_data"

    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        [
            "summarize",
            str(audio_file),
            "--role",
            "preset-pm",
            "--mock",
            "--data-dir",
            str(data_dir),
            "--asr-profile",
            "small",
            "--output",
            str(out_md),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_md.is_file()
    content = out_md.read_text(encoding="utf-8")
    assert "Product Manager" in content
    assert (data_dir / "summary.db").is_file()
