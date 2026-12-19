"""In-memory async JobManager for running pipeline jobs and streaming SSE ProgressEvents."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

from backend.app.models.schemas import MinutesRunDetail, PipelineConfig, ProgressEvent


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
    subscribers: set[asyncio.Queue[ProgressEvent | None]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None


class JobManager:
    """Manages async pipeline jobs and buffers ``ProgressEvent`` history for SSE subscribers."""

    def __init__(self, orchestrator: MinutesRunner) -> None:
        self._orchestrator = orchestrator
        self._jobs: dict[str, _JobState] = {}

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_events(self, job_id: str) -> list[ProgressEvent]:
        state = self._jobs[job_id]
        return list(state.events)

    def _publish(self, state: _JobState, event: ProgressEvent) -> None:
        if state.done:
            return
        state.events.append(event)
        is_terminal = event.status in ("completed", "failed")
        if is_terminal:
            state.done = True
        for queue in list(state.subscribers):
            queue.put_nowait(event)
            if is_terminal:
                queue.put_nowait(None)

    def _close_subscribers(self, state: _JobState) -> None:
        if not state.done:
            state.done = True
        for queue in list(state.subscribers):
            queue.put_nowait(None)

    def start_job(
        self,
        *,
        meeting_id: str,
        role_profile_id: str,
        config: PipelineConfig,
    ) -> str:
        """Schedule a pipeline run on the running event loop and return its ``job_id``."""
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        state = _JobState(job_id=job_id)
        self._jobs[job_id] = state

        async def _on_progress(event: ProgressEvent) -> None:
            self._publish(state, event)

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
                        ),
                    )
            except asyncio.CancelledError:
                self._publish(
                    state,
                    ProgressEvent(
                        stage="failed",
                        message="Zadanie zostało anulowane.",
                        status="failed",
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
                        error=str(exc),
                    ),
                )
            finally:
                self._close_subscribers(state)

        state.task = asyncio.create_task(_runner(), name=f"minutes-{job_id}")
        return job_id

    async def subscribe(self, job_id: str) -> AsyncIterator[ProgressEvent]:
        """Yield buffered historical events followed by live events until completion/failure."""
        if job_id not in self._jobs:
            raise KeyError(job_id)

        state = self._jobs[job_id]
        queue: asyncio.Queue[ProgressEvent | None] = asyncio.Queue()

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
                item = await queue.get()
                if item is None:
                    break
                yield item
                if item.status in ("completed", "failed"):
                    break
        finally:
            state.subscribers.discard(queue)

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
