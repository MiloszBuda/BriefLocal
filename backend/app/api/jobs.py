"""In-memory async JobManager for running pipeline and ASR jobs and streaming SSE ProgressEvents."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

from backend.app.asr.provider import ASRProvider, asr_result_to_parsed_transcript
from backend.app.db.repositories import MeetingRepository
from backend.app.models.schemas import (
    ASRProfileId,
    GlossaryTermCreate,
    MinutesRunDetail,
    PipelineConfig,
    ProgressEvent,
)

DEFAULT_MAX_COMPLETED_JOBS: Final[int] = 100
DEFAULT_COMPLETED_JOB_TTL_SEC: Final[float] = 3600.0
DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE: Final[int] = 256
DEFAULT_SSE_HEARTBEAT_SEC: Final[float] = 15.0

_END_OF_STREAM: Final[object] = object()


def _format_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


class MinutesRunner(Protocol):
    """Protocol implemented by ``PipelineOrchestrator``."""

    async def run_meeting_minutes(
        self,
        meeting_id: str,
        role_profile_id: str,
        config: PipelineConfig,
        on_progress: Callable[[ProgressEvent], Awaitable[None]] | None = None,
    ) -> MinutesRunDetail:
        ...


@dataclass
class _JobState:
    job_id: str
    events: list[ProgressEvent] = field(default_factory=list)
    done: bool = False
    cancelled: bool = False
    completed_at: float | None = None
    subscribers: set[asyncio.Queue[ProgressEvent | object]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None


class JobManager:
    """Manages async pipeline jobs and buffers ``ProgressEvent`` history for SSE subscribers."""

    def __init__(
        self,
        orchestrator: MinutesRunner,
        *,
        max_completed_jobs: int = DEFAULT_MAX_COMPLETED_JOBS,
        completed_job_ttl_sec: float = DEFAULT_COMPLETED_JOB_TTL_SEC,
        subscriber_queue_maxsize: int = DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE,
        heartbeat_interval_sec: float = DEFAULT_SSE_HEARTBEAT_SEC,
    ) -> None:
        self._orchestrator = orchestrator
        self._jobs: dict[str, _JobState] = {}
        self._max_completed_jobs = max(0, max_completed_jobs)
        self._completed_job_ttl_sec = max(0.0, completed_job_ttl_sec)
        self._subscriber_queue_maxsize = max(2, subscriber_queue_maxsize)
        self._heartbeat_interval_sec = max(0.05, heartbeat_interval_sec)

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_events(self, job_id: str) -> list[ProgressEvent]:
        state = self._jobs[job_id]
        return list(state.events)

    @staticmethod
    def _enqueue_bounded(
        queue: asyncio.Queue[ProgressEvent | object],
        item: ProgressEvent | object,
    ) -> None:
        """Push *item* into a bounded queue, dropping the oldest buffered item if full."""
        try:
            queue.put_nowait(item)
            return
        except asyncio.QueueFull:
            pass
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def _evict_completed_jobs(self) -> None:
        """Evict expired or excess completed jobs (LRU/TTL) that have no active subscribers."""
        now = time.monotonic()
        completed_ids: list[tuple[float, str]] = []
        for job_id, state in list(self._jobs.items()):
            if not state.done or state.subscribers:
                continue
            finished_at = state.completed_at if state.completed_at is not None else now
            ttl = self._completed_job_ttl_sec
            if ttl > 0.0 and (now - finished_at) > ttl:
                self._jobs.pop(job_id, None)
                continue
            completed_ids.append((finished_at, job_id))

        excess = len(completed_ids) - self._max_completed_jobs
        if excess > 0:
            completed_ids.sort(key=lambda pair: pair[0])
            for _, job_id in completed_ids[:excess]:
                self._jobs.pop(job_id, None)

    def _publish(self, state: _JobState, event: ProgressEvent) -> None:
        if state.done:
            return
        state.events.append(event)
        is_terminal = event.status in ("completed", "failed")
        if is_terminal:
            state.done = True
            state.completed_at = time.monotonic()
        for queue in list(state.subscribers):
            self._enqueue_bounded(queue, event)
            if is_terminal:
                self._enqueue_bounded(queue, _END_OF_STREAM)
        if is_terminal:
            self._evict_completed_jobs()

    def _close_subscribers(self, state: _JobState) -> None:
        if not state.done:
            state.done = True
            state.completed_at = time.monotonic()
        for queue in list(state.subscribers):
            self._enqueue_bounded(queue, _END_OF_STREAM)
        self._evict_completed_jobs()

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a known job (idempotent for already-finished jobs). Returns False if unknown."""
        state = self._jobs.get(job_id)
        if state is None:
            return False

        state.cancelled = True
        if not state.done:
            self._publish(
                state,
                ProgressEvent(
                    stage="failed",
                    message="Zadanie zostało anulowane.",
                    status="failed",
                    error="Job cancelled",
                ),
            )
        if state.task is not None and not state.task.done():
            state.task.cancel()
        return True

    def start_job(
        self,
        *,
        meeting_id: str,
        role_profile_id: str,
        config: PipelineConfig,
    ) -> str:
        """Schedule a pipeline run on the running event loop and return its ``job_id``."""
        self._evict_completed_jobs()
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        state = _JobState(job_id=job_id)
        self._jobs[job_id] = state

        async def _on_progress(event: ProgressEvent) -> None:
            enriched = (
                event
                if event.meeting_id is not None
                else event.model_copy(update={"meeting_id": meeting_id})
            )
            self._publish(state, enriched)

        async def _runner() -> None:
            try:
                run_detail = await self._orchestrator.run_meeting_minutes(
                    meeting_id=meeting_id,
                    role_profile_id=role_profile_id,
                    config=config,
                    on_progress=_on_progress,
                )
                if not state.done:
                    self._publish(
                        state,
                        ProgressEvent(
                            stage="completed",
                            message="Zakończono generowanie spersonalizowanych minutes.",
                            current=1,
                            total=1,
                            percent=100.0,
                            status="completed",
                            run_id=run_detail.id,
                            meeting_id=meeting_id,
                        ),
                    )
            except asyncio.CancelledError:
                self._publish(
                    state,
                    ProgressEvent(
                        stage="failed",
                        message="Zadanie zostało anulowane.",
                        status="failed",
                        meeting_id=meeting_id,
                        error="Job cancelled",
                    ),
                )
                raise
            except Exception as exc:
                self._publish(
                    state,
                    ProgressEvent(
                        stage="failed",
                        message=f"Błąd generowania minutes: {exc}",
                        status="failed",
                        meeting_id=meeting_id,
                        error=str(exc),
                    ),
                )
            finally:
                self._close_subscribers(state)

        state.task = asyncio.create_task(_runner(), name=f"minutes-{job_id}")
        return job_id

    def start_audio_job(
        self,
        *,
        audio_path: Path,
        source_filename: str | None,
        title: str,
        adhoc_glossary: list[GlossaryTermCreate],
        asr_profile: ASRProfileId,
        role_profile_id: str,
        config: PipelineConfig,
        asr_provider: ASRProvider,
        meeting_repo: MeetingRepository,
    ) -> str:
        """Schedule an end-to-end audio ASR -> SQLite -> Minutes pipeline job."""
        self._evict_completed_jobs()
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        state = _JobState(job_id=job_id)
        self._jobs[job_id] = state

        async def _runner() -> None:
            meeting_id: str | None = None
            try:
                loop = asyncio.get_running_loop()
                self._publish(
                    state,
                    ProgressEvent(
                        stage="transcribing",
                        message="Uruchamianie lokalnej transkrypcji audio (Whisper)...",
                        current=0,
                        total=0,
                        percent=1.0,
                        status="running",
                    ),
                )

                def _on_asr_progress(processed_sec: float, total_sec: float) -> None:
                    ratio = (
                        min(1.0, max(0.0, processed_sec / total_sec))
                        if total_sec > 0.0
                        else 0.0
                    )
                    percent = round(1.0 + ratio * 33.0, 1)
                    if total_sec > 0.0:
                        msg = (
                            f"Transkrypcja audio: "
                            f"{_format_mmss(processed_sec)} / {_format_mmss(total_sec)}"
                        )
                    else:
                        msg = f"Transkrypcja audio: {_format_mmss(processed_sec)}"
                    event = ProgressEvent(
                        stage="transcribing",
                        message=msg,
                        current=max(0, int(processed_sec)),
                        total=max(0, int(total_sec)),
                        percent=percent,
                        status="running",
                    )
                    loop.call_soon_threadsafe(self._publish, state, event)

                try:
                    asr_result = await asyncio.to_thread(
                        asr_provider.transcribe,
                        audio_path,
                        asr_profile,
                        None,
                        _on_asr_progress,
                    )
                finally:
                    try:
                        audio_path.unlink(missing_ok=True)
                    except OSError:
                        pass

                if state.cancelled or state.done:
                    return

                parsed = asr_result_to_parsed_transcript(asr_result)
                if not parsed.utterances:
                    raise ValueError(
                        "Nie wykryto wypowiedzi w przesłanym pliku audio/wideo."
                    )

                self._publish(
                    state,
                    ProgressEvent(
                        stage="transcribing",
                        message=(
                            f"Transkrypcja zakończona ({len(parsed.utterances)} wypowiedzi). "
                            "Zapisywanie spotkania..."
                        ),
                        current=len(parsed.utterances),
                        total=len(parsed.utterances),
                        percent=35.0,
                        status="running",
                    ),
                )

                meeting = meeting_repo.create_meeting(
                    title=title,
                    parsed=parsed,
                    source_filename=source_filename,
                    raw_text=parsed.canonical_text,
                    adhoc_glossary=adhoc_glossary,
                )
                meeting_id = meeting.id

                async def _on_pipeline_progress(event: ProgressEvent) -> None:
                    if event.status == "completed":
                        return
                    scaled_percent = round(
                        35.0 + (min(100.0, max(0.0, event.percent)) / 100.0) * 64.0,
                        1,
                    )
                    self._publish(
                        state,
                        event.model_copy(
                            update={
                                "percent": scaled_percent,
                                "meeting_id": meeting_id,
                            }
                        ),
                    )

                run_detail = await self._orchestrator.run_meeting_minutes(
                    meeting_id=meeting.id,
                    role_profile_id=role_profile_id,
                    config=config,
                    on_progress=_on_pipeline_progress,
                )

                if not state.done:
                    self._publish(
                        state,
                        ProgressEvent(
                            stage="completed",
                            message="Zakończono transkrypcję i generowanie minutes.",
                            current=1,
                            total=1,
                            percent=100.0,
                            status="completed",
                            run_id=run_detail.id,
                            meeting_id=meeting.id,
                        ),
                    )
            except asyncio.CancelledError:
                self._publish(
                    state,
                    ProgressEvent(
                        stage="failed",
                        message="Zadanie transkrypcji zostało anulowane.",
                        status="failed",
                        meeting_id=meeting_id,
                        error="Job cancelled",
                    ),
                )
                raise
            except Exception as exc:
                self._publish(
                    state,
                    ProgressEvent(
                        stage="failed",
                        message=f"Błąd przetwarzania pliku audio: {exc}",
                        status="failed",
                        meeting_id=meeting_id,
                        error=str(exc),
                    ),
                )
            finally:
                try:
                    audio_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._close_subscribers(state)

        state.task = asyncio.create_task(_runner(), name=f"audio-minutes-{job_id}")
        return job_id

    async def subscribe_with_heartbeats(
        self,
        job_id: str,
        *,
        heartbeat_interval_sec: float | None = None,
    ) -> AsyncIterator[ProgressEvent | None]:
        """Yield buffered/live ``ProgressEvent`` items, plus ``None`` on heartbeat timeout."""
        if job_id not in self._jobs:
            raise KeyError(job_id)

        state = self._jobs[job_id]
        queue: asyncio.Queue[ProgressEvent | object] = asyncio.Queue(
            maxsize=self._subscriber_queue_maxsize
        )
        timeout = (
            self._heartbeat_interval_sec
            if heartbeat_interval_sec is None
            else heartbeat_interval_sec
        )

        # Snapshot history and subscribe synchronously before any await so no event is lost.
        history = list(state.events)
        already_done = state.done
        if not already_done:
            state.subscribers.add(queue)

        try:
            for ev in history:
                yield ev
                if ev.status in ("completed", "failed"):
                    return

            if already_done:
                return

            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=timeout)
                except TimeoutError:
                    if state.done:
                        break
                    yield None
                    continue

                if item is _END_OF_STREAM:
                    break
                assert isinstance(item, ProgressEvent)
                yield item
                if item.status in ("completed", "failed"):
                    break
        finally:
            state.subscribers.discard(queue)
            if state.done:
                self._evict_completed_jobs()

    async def subscribe(self, job_id: str) -> AsyncIterator[ProgressEvent]:
        """Yield buffered historical events followed by live events until completion/failure."""
        async for item in self.subscribe_with_heartbeats(job_id):
            if item is not None:
                yield item

    async def shutdown(self) -> None:
        """Cancel any active background jobs cleanly during app shutdown."""
        tasks = [
            state.task
            for state in self._jobs.values()
            if state.task is not None and not state.task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
