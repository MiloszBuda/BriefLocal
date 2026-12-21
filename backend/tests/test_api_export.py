"""Tests for exporters (MD/DOCX/JSON), FastAPI REST + SSE API, and Typer CLI."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from backend.app.api import routes as api_routes
from backend.app.api.jobs import JobManager
from backend.app.config import Settings
from backend.app.exporters import export_docx, export_json, export_markdown
from backend.app.llm.client import LLMError
from backend.app.llm.mock_client import MockLLMClient
from backend.app.main import cleanup_orphaned_audio_tempfiles, create_app
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    MinutesDocument,
    PipelineConfig,
    SourceSpan,
)
from backend.cli import app as cli_app

SAMPLE_TRANSCRIPT_PL = (
    "[00:00:12] Anna: Cześć, zaczynamy sync Q3 dla płatności BLIK One-Click.\n"
    "[00:00:35] Marek: API v2 jest na stagingu, ale w testach obciążeniowych PostgreSQL "
    "ma wysokie opóźnienia przy 800 req/s.\n"
    "[00:01:05] Piotr: Decyzja: wdrażamy PgBouncer i indeks złożony do piątku 11 października, "
    "a release robimy 15 października.\n"
    "[00:01:40] Marek: Ja wdrożę PgBouncer i dodam indeks do czwartku 10 października.\n"
    "[00:02:10] Kasia: Wyślę harmonogram wdrożenia do FinPay do jutra do 12:00.\n"
    "[00:02:35] Piotr: Ryzyko: brak pokrycia on-call SRE w weekend po wdrożeniu.\n"
)


def _sample_minutes_doc(output_language: str = "pl") -> MinutesDocument:
    span_u1 = SourceSpan(
        utterance_code="U001",
        speaker="Anna",
        start_sec=12.0,
        end_sec=25.0,
        start_char=0,
        end_char=60,
        quote="zaczynamy sync Q3 dla płatności BLIK One-Click",
    )
    span_u3 = SourceSpan(
        utterance_code="U003",
        speaker="Piotr",
        start_sec=65.0,
        end_sec=80.0,
        start_char=150,
        end_char=260,
        quote="wdrażamy PgBouncer i indeks złożony",
    )
    span_u4 = SourceSpan(
        utterance_code="U004",
        speaker="Marek",
        start_sec=100.0,
        end_sec=115.0,
        start_char=261,
        end_char=330,
        quote="wdrożę PgBouncer do czwartku",
    )
    return MinutesDocument(
        meeting_title="Sync Q3 — Płatności BLIK",
        role_name="Product Manager",
        output_language="en" if output_language == "en" else "pl",
        executive_summary=(
            "Omówiono gotowość wdrożenia BLIK One-Click na 15 października "
            "oraz ryzyko wydajnościowe bazy danych."
        ),
        for_you=[
            BulletItem(
                id="fy-1",
                text="Release BLIK One-Click zaplanowano na 15 października z feature flagą.",
                fact_type="decision",
                topic_tags=["roadmapa", "release"],
                utterance_codes=["U001", "U003"],
                source_spans=[span_u1, span_u3],
                global_importance=0.92,
                role_relevance=0.95,
                inclusion_reason="both",
                verification_status="supported",
                is_deep_scan=True,
            )
        ],
        decisions=[
            BulletItem(
                id="dec-1",
                text="Wdrożenie PgBouncer oraz indeksu złożonego przed 11 października.",
                fact_type="decision",
                topic_tags=["architektura"],
                utterance_codes=["U003"],
                source_spans=[span_u3],
                global_importance=0.9,
                role_relevance=0.72,
                inclusion_reason="global_quota",
                verification_status="partial",
                verification_note="Brak potwierdzenia konkretnej godziny wdrożenia",
            )
        ],
        action_items=[
            ActionItem(
                id="act-1",
                text="Marek wdroży PgBouncer | konfiguracja poolingu do 10 października.",
                owner="Marek",
                task="Wdrożyć PgBouncer | konfiguracja poolingu",
                deadline="10 października",
                utterance_codes=["U004"],
                source_spans=[span_u4],
                global_importance=0.88,
                role_relevance=0.7,
                inclusion_reason="global_quota",
                verification_status="supported",
            )
        ],
        risks_and_questions=[
            BulletItem(
                id="risk-1",
                text="Brak pokrycia on-call SRE w weekend po wdrożeniu.",
                fact_type="risk",
                utterance_codes=["U006"],
                source_spans=[],
                global_importance=0.8,
                role_relevance=0.65,
                inclusion_reason="global_quota",
                verification_status="unsupported",
                verification_note="Brak jawnego potwierdzenia w cytowanych fragmentach",
            )
        ],
        other_topics=[
            BulletItem(
                id="oth-1",
                text="Testy obciążeniowe na środowisku staging przy 800 req/s.",
                fact_type="metric",
                utterance_codes=["U002"],
                source_spans=[],
                global_importance=0.6,
                role_relevance=0.5,
                inclusion_reason="global_quota",
                verification_status="supported",
            )
        ],
    )


def _parse_sse_events(raw_body: str) -> list[dict]:
    events: list[dict] = []
    for line in raw_body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: ") :]))
    return events


def _make_test_app(
    tmp_path: Path,
    *,
    healthy: bool = True,
    frontend_dist: Path | None = None,
) -> TestClient:
    settings = Settings(db_path=tmp_path / "test_summary.db")
    mock_llm = MockLLMClient(healthy=healthy)
    app = create_app(
        settings=settings,
        llm_client=mock_llm,
        frontend_dist=frontend_dist,
    )
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Exporters Unit Tests
# ---------------------------------------------------------------------------


def test_export_markdown_polish_with_and_without_citations() -> None:
    doc = _sample_minutes_doc("pl")

    md_full = export_markdown(doc, include_citations=True)
    assert "# Sync Q3 — Płatności BLIK" in md_full
    assert "**Rola:** Product Manager" in md_full
    assert "## Podsumowanie wykonawcze" in md_full
    assert "## Dla Ciebie (Product Manager)" in md_full
    assert "## Decyzje" in md_full
    assert "| Kto | Zadanie | Termin | Źródło |" in md_full
    assert r"Wdrożyć PgBouncer \| konfiguracja poolingu" in md_full
    assert "[00:12]" in md_full
    assert "[01:40]" in md_full
    assert "[#6]" in md_full
    assert "U001" not in md_full
    assert "U004" not in md_full
    assert "U006" not in md_full
    assert "`[Deep Scan]`" in md_full
    assert "⚠️ [Częściowo potwierdzone]" in md_full
    assert "❗ [Niepotwierdzone — wymaga sprawdzenia]" in md_full
    assert "## Ryzyka i pytania otwarte" in md_full
    assert "## Pozostałe istotne tematy" in md_full

    md_no_cites = export_markdown(doc, include_citations=False)
    assert "| Kto | Zadanie | Termin |" in md_no_cites
    assert "| Źródło |" not in md_no_cites
    assert "[00:12]" not in md_no_cites


def test_export_docx_valid_zip_and_readable_by_python_docx() -> None:
    doc = _sample_minutes_doc("pl")
    raw_docx = export_docx(doc)

    assert len(raw_docx) > 1000
    assert zipfile.is_zipfile(io.BytesIO(raw_docx))

    parsed_docx = Document(io.BytesIO(raw_docx))
    all_paragraphs = "\n".join(p.text for p in parsed_docx.paragraphs)
    assert "Sync Q3 — Płatności BLIK" in all_paragraphs
    assert "Podsumowanie wykonawcze" in all_paragraphs
    assert "Dla Ciebie (Product Manager)" in all_paragraphs
    assert "Decyzje" in all_paragraphs
    assert "Częściowo potwierdzone" in all_paragraphs
    assert "Wymaga sprawdzenia" in all_paragraphs
    assert "[00:12]" in all_paragraphs
    assert "[#6]" in all_paragraphs
    assert "U001" not in all_paragraphs
    assert "U006" not in all_paragraphs

    # Expect metadata table + Action Items table
    assert len(parsed_docx.tables) == 2
    action_table = parsed_docx.tables[1]
    headers = [cell.text.strip() for cell in action_table.rows[0].cells]
    assert headers == ["Kto", "Zadanie", "Termin", "Źródło"]
    row_values = [cell.text.strip() for cell in action_table.rows[1].cells]
    assert row_values[0] == "Marek"
    assert "PgBouncer" in row_values[1]
    assert row_values[2] == "10 października"
    assert "[01:40]" in row_values[3]
    assert "U004" not in row_values[3]


def test_export_json_utf8_and_metrics() -> None:
    doc = _sample_minutes_doc("pl")
    metrics = {"total_seconds": 1.23, "llm_calls": 4}
    raw_json = export_json(doc, metrics=metrics)

    assert "Płatności BLIK" in raw_json  # UTF-8 unescaped Polish characters
    loaded = json.loads(raw_json)
    assert loaded["meeting_title"] == doc.meeting_title
    assert loaded["metrics"] == metrics
    # Also round-trips cleanly back to MinutesDocument
    restored = MinutesDocument.model_validate_json(raw_json)
    assert restored.role_name == "Product Manager"


# ---------------------------------------------------------------------------
# 2. FastAPI REST & SSE Integration Tests
# ---------------------------------------------------------------------------


def test_health_and_models_config(tmp_path: Path) -> None:
    with _make_test_app(tmp_path, healthy=True) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["ollama_reachable"] is True
        assert body["default_model"] == "qwen3:4b"
        assert body["embedding_model"] == "bge-m3"
        assert "qwen3:4b" in body["installed_models"]

        rm = client.get("/api/config/models")
        assert rm.status_code == 200
        mbody = rm.json()
        profile_ids = [p["id"] for p in mbody["profiles"]]
        assert {"fast_4gb", "polish_7b", "quality_8b"}.issubset(set(profile_ids))
        assert mbody["embedding_model"] == "bge-m3"

    with _make_test_app(tmp_path / "degraded", healthy=False) as degraded_client:
        rd = degraded_client.get("/api/health")
        assert rd.status_code == 200
        assert rd.json()["status"] == "degraded"
        assert rd.json()["ollama_reachable"] is False


def test_roles_crud_and_reset_presets(tmp_path: Path) -> None:
    with _make_test_app(tmp_path) as client:
        # 5 built-in presets seeded automatically
        roles = client.get("/api/roles").json()
        assert len(roles) == 5
        assert {r["id"] for r in roles} == {
            "preset-pm",
            "preset-dev",
            "preset-em",
            "preset-sales",
            "preset-exec",
        }

        # Create custom role
        created_resp = client.post(
            "/api/roles",
            json={
                "name": "Security Architect",
                "focus_topics": ["bezpieczeństwo", "IAM", "audyt"],
                "deprioritize": ["marketing"],
                "always_include": ["decision", "risk"],
                "detail_level": "high",
                "max_bullets": 10,
            },
        )
        assert created_resp.status_code == 201
        created = created_resp.json()
        assert created["is_preset"] is False
        custom_id = created["id"]

        # Update custom role & modify a preset
        upd_resp = client.put(
            f"/api/roles/{custom_id}",
            json={"name": "Lead Security Architect", "max_bullets": 15},
        )
        assert upd_resp.status_code == 200
        assert upd_resp.json()["name"] == "Lead Security Architect"
        assert upd_resp.json()["max_bullets"] == 15

        client.put("/api/roles/preset-pm", json={"name": "Modified PM"})
        # Reset presets restores preset-pm while keeping custom role
        reset_resp = client.post("/api/roles/reset-presets")
        assert reset_resp.status_code == 200
        by_id = {r["id"]: r for r in reset_resp.json()}
        assert by_id["preset-pm"]["name"] == "Product Manager"
        assert custom_id in by_id

        # Delete custom role
        del_resp = client.delete(f"/api/roles/{custom_id}")
        assert del_resp.status_code == 204
        assert client.delete(f"/api/roles/{custom_id}").status_code == 404


def test_glossary_crud(tmp_path: Path) -> None:
    with _make_test_app(tmp_path) as client:
        assert client.get("/api/glossary").json() == []

        c_resp = client.post(
            "/api/glossary",
            json={
                "term": "PgBouncer",
                "expansion": "Connection pooler dla PostgreSQL",
                "category": "infra",
                "notes": "Używany na produkcji",
            },
        )
        assert c_resp.status_code == 201
        tid = c_resp.json()["id"]

        u_resp = client.put(f"/api/glossary/{tid}", json={"notes": "Zaktualizowana notatka"})
        assert u_resp.status_code == 200
        assert u_resp.json()["notes"] == "Zaktualizowana notatka"

        assert len(client.get("/api/glossary").json()) == 1
        assert client.delete(f"/api/glossary/{tid}").status_code == 204
        assert client.delete(f"/api/glossary/{tid}").status_code == 404


def test_upload_generate_sse_edit_compare_and_export_flow(tmp_path: Path) -> None:
    with _make_test_app(tmp_path) as client:
        # 1. Upload via pasted text with ad-hoc glossary
        paste_resp = client.post(
            "/api/meetings/upload",
            data={
                "text": SAMPLE_TRANSCRIPT_PL,
                "title": "Sync Q3 — Płatności BLIK",
                "adhoc_glossary": json.dumps(
                    [{"term": "FinPay", "expansion": "Kluczowy klient enterprise"}]
                ),
            },
        )
        assert paste_resp.status_code == 201
        meeting_paste = paste_resp.json()
        assert meeting_paste["source_format"] == "paste"
        assert len(meeting_paste["utterances"]) >= 5
        assert meeting_paste["adhoc_glossary"][0]["term"] == "FinPay"

        # 2. Upload via .txt file
        file_resp = client.post(
            "/api/meetings/upload",
            files={"file": ("sync_q3.txt", SAMPLE_TRANSCRIPT_PL.encode("utf-8"), "text/plain")},
            data={"title": "Plik Sync Q3"},
        )
        assert file_resp.status_code == 201
        meeting_file = file_resp.json()
        assert meeting_file["source_format"] == "txt"
        assert meeting_file["source_filename"] == "sync_q3.txt"
        meeting_id = meeting_file["id"]

        # List & get meetings
        meetings_list = client.get("/api/meetings").json()
        assert len(meetings_list) == 2
        assert client.get(f"/api/meetings/{meeting_id}").status_code == 200

        # Validation error on empty upload
        assert client.post("/api/meetings/upload", data={"title": "Empty"}).status_code == 400

        # 3. Generate minutes for Role A (preset-pm) + stream SSE events
        gen_a = client.post(
            f"/api/meetings/{meeting_id}/generate",
            json={
                "role_profile_id": "preset-pm",
                "model_profile": "fast_4gb",
                "output_language": "pl",
                "enable_deep_scan": False,
                "enable_llm_verification": True,
                "strict_verification": False,
                "mode": "pipeline",
            },
        )
        assert gen_a.status_code == 200
        job_a = gen_a.json()["job_id"]

        sse_a = client.get(f"/api/jobs/{job_a}/events")
        assert sse_a.status_code == 200
        assert "text/event-stream" in sse_a.headers["content-type"]
        events_a = _parse_sse_events(sse_a.text)
        assert len(events_a) >= 2
        assert events_a[-1]["status"] == "completed"
        run_a_id = events_a[-1]["run_id"]
        assert run_a_id

        # Late subscriber still receives buffered history + completion event
        late_sse = client.get(f"/api/jobs/{job_a}/events")
        assert late_sse.status_code == 200
        late_events = _parse_sse_events(late_sse.text)
        assert late_events[-1]["status"] == "completed"
        assert late_events[-1]["run_id"] == run_a_id

        # 4. Get run detail, edit minutes, export edited vs original, then reset edits
        run_detail_resp = client.get(f"/api/runs/{run_a_id}")
        assert run_detail_resp.status_code == 200
        run_detail = run_detail_resp.json()
        assert run_detail["edited_minutes"] is None
        assert run_detail["role_profile_id"] == "preset-pm"

        edited_doc = dict(run_detail["generated_minutes"])
        edited_doc["executive_summary"] = "RĘCZNIE EDYTOWANE PODSUMOWANIE WYKONAWCZE."
        put_resp = client.put(f"/api/runs/{run_a_id}/edited", json=edited_doc)
        assert put_resp.status_code == 200
        assert (
            put_resp.json()["edited_minutes"]["executive_summary"]
            == "RĘCZNIE EDYTOWANE PODSUMOWANIE WYKONAWCZE."
        )

        # Export Markdown (use_edited=true vs use_edited=false)
        exp_md_edited = client.get(f"/api/runs/{run_a_id}/export?format=md&use_edited=true")
        assert exp_md_edited.status_code == 200
        assert "text/markdown" in exp_md_edited.headers["content-type"]
        assert "attachment;" in exp_md_edited.headers["content-disposition"]
        assert ".md" in exp_md_edited.headers["content-disposition"]
        assert "RĘCZNIE EDYTOWANE PODSUMOWANIE WYKONAWCZE." in exp_md_edited.text

        exp_md_orig = client.get(f"/api/runs/{run_a_id}/export?format=md&use_edited=false")
        assert exp_md_orig.status_code == 200
        assert "RĘCZNIE EDYTOWANE PODSUMOWANIE WYKONAWCZE." not in exp_md_orig.text

        # Export DOCX and verify valid python-docx document
        exp_docx = client.get(f"/api/runs/{run_a_id}/export?format=docx&use_edited=true")
        assert exp_docx.status_code == 200
        assert (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            in exp_docx.headers["content-type"]
        )
        assert ".docx" in exp_docx.headers["content-disposition"]
        assert zipfile.is_zipfile(io.BytesIO(exp_docx.content))
        docx_obj = Document(io.BytesIO(exp_docx.content))
        docx_text = "\n".join(p.text for p in docx_obj.paragraphs)
        assert "RĘCZNIE EDYTOWANE PODSUMOWANIE WYKONAWCZE." in docx_text

        # Export JSON
        exp_json = client.get(f"/api/runs/{run_a_id}/export?format=json&use_edited=true")
        assert exp_json.status_code == 200
        assert "application/json" in exp_json.headers["content-type"]
        assert ".json" in exp_json.headers["content-disposition"]
        json_payload = exp_json.json()
        assert json_payload["executive_summary"] == "RĘCZNIE EDYTOWANE PODSUMOWANIE WYKONAWCZE."
        assert "metrics" in json_payload

        # Reset edited minutes
        reset_edit_resp = client.delete(f"/api/runs/{run_a_id}/edited")
        assert reset_edit_resp.status_code == 200
        assert reset_edit_resp.json()["edited_minutes"] is None

        # 5. Generate minutes for Role B (preset-dev) and compare 2 runs
        gen_b = client.post(
            f"/api/meetings/{meeting_id}/generate",
            json={
                "role_profile_id": "preset-dev",
                "model_profile": "fast_4gb",
                "output_language": "pl",
                "mode": "pipeline",
            },
        )
        assert gen_b.status_code == 200
        events_b = _parse_sse_events(client.get(f"/api/jobs/{gen_b.json()['job_id']}/events").text)
        assert events_b[-1]["status"] == "completed"
        run_b_id = events_b[-1]["run_id"]

        cmp_resp = client.get(
            f"/api/meetings/{meeting_id}/compare",
            params={"run_a": run_a_id, "run_b": run_b_id},
        )
        assert cmp_resp.status_code == 200
        cmp_body = cmp_resp.json()
        assert cmp_body["run_a"]["id"] == run_a_id
        assert cmp_body["run_b"]["id"] == run_b_id
        assert isinstance(cmp_body["shared_utterance_codes"], list)
        assert isinstance(cmp_body["only_a_bullets"], list)
        assert isinstance(cmp_body["only_b_bullets"], list)

        # Delete meeting cascades cleanly
        assert client.delete(f"/api/meetings/{meeting_id}").status_code == 204
        assert client.get(f"/api/meetings/{meeting_id}").status_code == 404


def test_cors_loopback_and_spa_fallback(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>SPA_OK</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    with _make_test_app(tmp_path, frontend_dist=dist_dir) as client:
        # Loopback origin allowed
        cors_ok = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # CORS preflight OPTIONS on /api/health and /api/asr/status from Tauri & local origins
        for endpoint in ("/api/health", "/api/asr/status"):
            for origin in (
                "http://tauri.localhost",
                "https://tauri.localhost",
                "tauri://localhost",
                "http://127.0.0.1:5173",
                "http://localhost:5173",
                "http://[::1]:5173",
            ):
                opt = client.options(
                    endpoint,
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "GET",
                        "Access-Control-Request-Headers": "content-type, x-brieflocal-token",
                    },
                )
                assert opt.status_code == 200, f"{endpoint} {origin}: {opt.text}"
                assert opt.headers.get("access-control-allow-origin") == origin
                assert opt.headers.get("access-control-allow-credentials") != "true"

            for bad_origin in ("https://evil.example.com", "http://sub.localhost"):
                opt_bad = client.options(
                    endpoint,
                    headers={
                        "Origin": bad_origin,
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert opt_bad.status_code == 400
                assert "access-control-allow-origin" not in opt_bad.headers

        # Non-loopback origin rejected
        cors_bad = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
        assert "access-control-allow-origin" not in cors_bad.headers

        # SPA index & client route served, /api/* 404 untouched
        assert "SPA_OK" in client.get("/").text
        assert "SPA_OK" in client.get("/history").text
        assert "console.log" in client.get("/assets/app.js").text
        assert client.get("/api/does-not-exist").status_code == 404


# ---------------------------------------------------------------------------
# 3. CLI Smoke Tests
# ---------------------------------------------------------------------------


def test_cli_roles_health_and_summarize(tmp_path: Path) -> None:
    runner = CliRunner()
    db_file = tmp_path / "cli_test.db"
    transcript_file = tmp_path / "sample.txt"
    transcript_file.write_text(SAMPLE_TRANSCRIPT_PL, encoding="utf-8")

    # roles command
    res_roles = runner.invoke(cli_app, ["roles", "--db-path", str(db_file)])
    assert res_roles.exit_code == 0, res_roles.output
    assert "preset-pm" in res_roles.output
    assert "Product Manager" in res_roles.output

    # health --mock command
    res_health = runner.invoke(cli_app, ["health", "--mock"])
    assert res_health.exit_code == 0, res_health.output
    assert "qwen3:4b" in res_health.output

    # summarize -> Markdown
    out_md = tmp_path / "minutes.md"
    res_md = runner.invoke(
        cli_app,
        [
            "summarize",
            str(transcript_file),
            "--role",
            "preset-pm",
            "--model-profile",
            "fast_4gb",
            "--output",
            str(out_md),
            "--format",
            "md",
            "--mock",
            "--db-path",
            str(db_file),
        ],
    )
    assert res_md.exit_code == 0, res_md.output
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "# sample" in md_text
    assert "Product Manager" in md_text

    # summarize -> DOCX (baseline mode)
    out_docx = tmp_path / "minutes.docx"
    res_docx = runner.invoke(
        cli_app,
        [
            "summarize",
            str(transcript_file),
            "--role",
            "preset-dev",
            "--output",
            str(out_docx),
            "--format",
            "docx",
            "--baseline",
            "--mock",
            "--db-path",
            str(db_file),
        ],
    )
    assert res_docx.exit_code == 0, res_docx.output
    assert out_docx.is_file()
    assert zipfile.is_zipfile(out_docx)
    parsed = Document(str(out_docx))
    assert any("sample" in p.text for p in parsed.paragraphs)

    # summarize -> JSON
    out_json = tmp_path / "minutes.json"
    res_json = runner.invoke(
        cli_app,
        [
            "summarize",
            str(transcript_file),
            "--role",
            "preset-em",
            "--output",
            str(out_json),
            "--format",
            "json",
            "--mock",
            "--db-path",
            str(db_file),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_json["meeting_title"] == "sample"
    assert "metrics" in parsed_json


# ---------------------------------------------------------------------------
# 4. Security, Upload Limits, Cancellation/Eviction & Sanitization Tests
# ---------------------------------------------------------------------------


def test_host_header_and_auth_token_middleware_and_shutdown(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html>SPA_AUTH_OK</html>", encoding="utf-8")

    shutdown_called: list[bool] = []
    app = create_app(
        settings=Settings(db_path=tmp_path / "sec.db"),
        llm_client=MockLLMClient(),
        frontend_dist=dist_dir,
        auth_token="secret-launch-token-1234567890",
        shutdown_callback=lambda: shutdown_called.append(True),
    )
    assert app.version == "2.0.0"

    with TestClient(app) as client:
        # DNS rebinding Host header rejected with 403
        bad_host = client.get("/api/health", headers={"Host": "evil.example.com"})
        assert bad_host.status_code == 403
        bad_host_2 = client.get("/api/health", headers={"Host": "127.0.0.1.evil.com:8000"})
        assert bad_host_2.status_code == 403

        # Valid loopback Hosts pass
        for valid_host in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000"):
            ok_host = client.get("/api/health", headers={"Host": valid_host})
            assert ok_host.status_code == 200

        # /api/health and SPA assets are exempt from auth token
        assert client.get("/api/health").status_code == 200
        assert client.get("/").status_code == 200
        assert "SPA_AUTH_OK" in client.get("/").text

        # Protected API routes require token (header or ?token=)
        assert client.get("/api/roles").status_code == 401
        assert client.get("/api/roles", headers={"X-BriefLocal-Token": "wrong"}).status_code == 401
        assert (
            client.get(
                "/api/roles",
                headers={"X-BriefLocal-Token": "secret-launch-token-1234567890"},
            ).status_code
            == 200
        )
        assert (
            client.get("/api/roles?token=secret-launch-token-1234567890").status_code == 200
        )

        # CORS preflight OPTIONS works without auth token
        preflight = client.options(
            "/api/roles",
            headers={
                "Origin": "http://tauri.localhost",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "x-brieflocal-token",
            },
        )
        assert preflight.status_code == 200

        # /api/internal/shutdown requires token and triggers shutdown_callback
        assert client.post("/api/internal/shutdown").status_code == 401
        sd = client.post(
            "/api/internal/shutdown",
            headers={"X-BriefLocal-Token": "secret-launch-token-1234567890"},
        )
        assert sd.status_code == 200
        assert sd.json() == {"status": "shutting_down"}
        assert shutdown_called == [True]

    # Without BRIEFLOCAL_AUTH_TOKEN, /api/internal/shutdown is disabled (404)
    with _make_test_app(tmp_path / "no_tok") as unauth_client:
        assert unauth_client.post("/api/internal/shutdown").status_code == 404


def test_upload_limits_zero_byte_and_audio_tempfile_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_routes, "MAX_TRANSCRIPT_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(api_routes, "MAX_AUDIO_UPLOAD_BYTES", 2048)

    with _make_test_app(tmp_path) as client:
        # 0-byte transcript file rejected with 400
        zero_txt = client.post(
            "/api/meetings/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert zero_txt.status_code == 400

        # Oversized transcript file rejected with 413
        big_txt = client.post(
            "/api/meetings/upload",
            files={"file": ("big.txt", b"a" * 2048, "text/plain")},
        )
        assert big_txt.status_code == 413

        # Oversized pasted text rejected with 413
        big_paste = client.post(
            "/api/meetings/upload",
            data={"text": "x" * 2048},
        )
        assert big_paste.status_code == 413

        # Oversized audio upload rejected with 413 AND temp file cleaned up
        created_tmp_paths: list[Path] = []
        orig_named_tmp = api_routes.tempfile.NamedTemporaryFile

        def _tracking_tmp(*args: object, **kwargs: object) -> object:
            f = orig_named_tmp(*args, **kwargs)
            created_tmp_paths.append(Path(f.name))
            return f

        monkeypatch.setattr(api_routes.tempfile, "NamedTemporaryFile", _tracking_tmp)
        big_audio = client.post(
            "/api/meetings/from-audio",
            files={"file": ("huge.mp3", b"0" * 4096, "audio/mpeg")},
            data={
                "asr_profile": "small",
                "config_json": json.dumps({"role_profile_id": "preset-pm"}),
            },
        )
        assert big_audio.status_code == 413
        assert len(created_tmp_paths) == 1
        assert not created_tmp_paths[0].exists()

    # Orphaned brieflocal_audio_* sweep helper removes leftover files
    orphan_dir = tmp_path / "orphans"
    orphan_dir.mkdir()
    orphan_file = orphan_dir / "brieflocal_audio_stale123.wav"
    unrelated_file = orphan_dir / "keep_me.wav"
    orphan_file.write_bytes(b"stale")
    unrelated_file.write_bytes(b"keep")
    removed = cleanup_orphaned_audio_tempfiles(orphan_dir)
    assert removed == 1
    assert not orphan_file.exists()
    assert unrelated_file.exists()


def test_job_cancel_endpoint_and_lru_eviction(tmp_path: Path) -> None:
    with _make_test_app(tmp_path) as client:
        # Unknown job returns 404
        assert client.post("/api/jobs/job-does-not-exist/cancel").status_code == 404

        # Upload meeting and start a slow job to cancel cleanly
        up = client.post("/api/meetings/upload", data={"text": SAMPLE_TRANSCRIPT_PL})
        assert up.status_code == 201
        meeting_id = up.json()["id"]

        gate = asyncio.Event()

        async def _slow_run(
            meeting_id: str,
            role_profile_id: str,
            config: PipelineConfig,
            on_progress: object = None,
        ) -> object:
            await gate.wait()
            raise AssertionError("should have been cancelled")

        client.app.state.job_manager._orchestrator = type(  # type: ignore[union-attr]
            "_SlowOrch", (), {"run_meeting_minutes": staticmethod(_slow_run)}
        )()

        gen = client.post(
            f"/api/meetings/{meeting_id}/generate",
            json={"role_profile_id": "preset-pm"},
        )
        assert gen.status_code == 200
        job_id = gen.json()["job_id"]

        cancel_res = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json() == {"job_id": job_id, "status": "cancelled"}

        sse = client.get(f"/api/jobs/{job_id}/events")
        assert sse.status_code == 200
        events = _parse_sse_events(sse.text)
        assert events[-1]["status"] == "failed"
        assert events[-1]["error"] == "Job cancelled"

    # Verify JobManager completed-job eviction cap
    class _FastOrch:
        async def run_meeting_minutes(self, **kwargs: object) -> object:
            return type("_Run", (), {"id": "run-1"})()

    async def _run_eviction_check() -> None:
        mgr = JobManager(orchestrator=_FastOrch(), max_completed_jobs=3)  # type: ignore[arg-type]
        job_ids: list[str] = []
        for idx in range(6):
            jid = mgr.start_job(
                meeting_id=f"m-{idx}",
                role_profile_id="preset-pm",
                config=PipelineConfig(),
            )
            job_ids.append(jid)
            await asyncio.sleep(0.01)
        assert len(mgr._jobs) <= 3
        assert not mgr.has_job(job_ids[0])
        assert mgr.has_job(job_ids[-1])

    asyncio.run(_run_eviction_check())


def test_docx_and_markdown_sanitization_of_control_chars_and_newlines() -> None:
    doc = _sample_minutes_doc("pl")
    doc.meeting_title = "Sync\x00 Q3\nInjected Heading\x07"
    doc.role_name = "PM\x0b\nRole"
    doc.executive_summary = "Summary with \x00null and \x1funit sep."
    doc.for_you[0].text = "First line\nSecond line\x08 clean"
    doc.decisions[0].verification_note = "Note\x0c with\nnewline"
    doc.action_items[0].owner = "Marek\x00"
    doc.action_items[0].task = "Task\x01 line1\nline2"

    # DOCX must serialize cleanly without lxml ValueError on control chars
    raw_docx = export_docx(doc)
    parsed_docx = Document(io.BytesIO(raw_docx))
    joined = "\n".join(p.text for p in parsed_docx.paragraphs)
    assert "\x00" not in joined
    assert "\x1f" not in joined
    assert "Summary with null and unit sep." in joined

    # Markdown title and bullet lines must not split across multiple lines or keep control chars
    md = export_markdown(doc)
    assert "\x00" not in md
    assert "\x07" not in md
    assert md.splitlines()[0] == "# Sync Q3 Injected Heading"
    assert "- First line Second line clean" in md


def test_cli_summarize_handles_llm_error_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript_file = tmp_path / "sample.txt"
    transcript_file.write_text(SAMPLE_TRANSCRIPT_PL, encoding="utf-8")

    class _FailingLLM(MockLLMClient):
        async def chat_json(self, *args: object, **kwargs: object) -> object:
            raise LLMError("Simulated Ollama offline")

    monkeypatch.setattr("backend.cli._build_llm", lambda settings, mock: _FailingLLM())

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "summarize",
            str(transcript_file),
            "--role",
            "preset-pm",
            "--mock",
            "--db-path",
            str(tmp_path / "cli_err.db"),
        ],
    )
    assert res.exit_code == 1
    assert "Error (LLM):" in res.output
