"""PyInstaller-compatible local FastAPI sidecar entrypoint for the Tauri v2 desktop app."""

from __future__ import annotations

import argparse
import ctypes
import multiprocessing
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import uvicorn

from backend.app.config import LOOPBACK_HOSTS, Settings, get_settings
from backend.app.main import create_app


def parse_sidecar_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments passed by the Tauri desktop shell."""
    parser = argparse.ArgumentParser(
        prog="brieflocal-backend",
        description="BriefLocal local-only FastAPI backend sidecar.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (127.0.0.1, localhost, or ::1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Local TCP port to bind (1-65535).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Persistent directory for summary.db and whisper_cache.",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help="Optional parent process PID; exits cleanly if the parent dies.",
    )
    return parser.parse_args(argv)


def build_sidecar_settings(args: argparse.Namespace) -> Settings:
    """Validate arguments and construct loopback-enforced runtime ``Settings``."""
    host = str(args.host).strip().lower()
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Sidecar enforces loopback host ({sorted(LOOPBACK_HOSTS)}), got: {args.host!r}"
        )

    port = int(args.port)
    if not (1 <= port <= 65535):
        raise ValueError(f"Port must be between 1 and 65535, got: {port}")

    parent_pid = getattr(args, "parent_pid", None)
    if parent_pid is not None and int(parent_pid) <= 0:
        raise ValueError(f"Parent PID must be a positive integer, got: {parent_pid}")

    kwargs: dict[str, object] = {"host": host, "port": port}
    if args.data_dir is not None:
        resolved_data_dir = Path(args.data_dir).expanduser().resolve()
        resolved_data_dir.mkdir(parents=True, exist_ok=True)
        os.environ["SUMMARY_DATA_DIR"] = str(resolved_data_dir)
        kwargs["data_dir"] = resolved_data_dir

    get_settings.cache_clear()
    return Settings(**kwargs)  # type: ignore[arg-type]


def _is_process_alive(pid: int) -> bool:
    """Best-effort cross-platform check whether *pid* is still running."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        synchronize = 0x00100000
        process_query_limited = 0x1000
        error_access_denied = 5
        wait_object_0 = 0
        handle = kernel32.OpenProcess(synchronize | process_query_limited, False, pid)
        if not handle:
            return kernel32.GetLastError() == error_access_denied
        try:
            wait_result = kernel32.WaitForSingleObject(handle, 0)
            return wait_result != wait_object_0
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _start_parent_watchdog(
    parent_pid: int,
    on_parent_exit: Callable[[], None],
    *,
    poll_interval_sec: float = 1.0,
) -> tuple[threading.Event, threading.Thread]:
    """Start a daemon thread that invokes *on_parent_exit* if *parent_pid* terminates."""
    stop_event = threading.Event()

    def _watch() -> None:
        while not stop_event.wait(poll_interval_sec):
            if not _is_process_alive(parent_pid):
                on_parent_exit()
                return

    thread = threading.Thread(
        target=_watch,
        name=f"parent-watchdog-{parent_pid}",
        daemon=True,
    )
    thread.start()
    return stop_event, thread


def main(argv: Sequence[str] | None = None) -> None:
    """Launch the local FastAPI sidecar without reload or multiprocessing workers."""
    multiprocessing.freeze_support()
    args = parse_sidecar_args(argv)
    try:
        settings = build_sidecar_settings(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    app = create_app(settings=settings)
    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
    )
    server = uvicorn.Server(config)

    def _request_shutdown() -> None:
        server.should_exit = True

    app.state.shutdown_callback = _request_shutdown

    stop_watchdog: threading.Event | None = None
    parent_pid = getattr(args, "parent_pid", None)
    if parent_pid is not None:
        def _on_parent_dead() -> None:
            server.should_exit = True
            # Give uvicorn a short window for graceful teardown, then ensure exit.
            time.sleep(3.0)
            if not server.should_exit:
                return
            os._exit(0)

        stop_watchdog, _ = _start_parent_watchdog(int(parent_pid), _on_parent_dead)

    try:
        server.run()
    finally:
        if stop_watchdog is not None:
            stop_watchdog.set()


if __name__ == "__main__":
    main()
