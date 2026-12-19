"""PyInstaller-compatible local FastAPI sidecar entrypoint for the Tauri v2 desktop app."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from collections.abc import Sequence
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
        help="Local TCP port to bind.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Persistent directory for summary.db and whisper_cache.",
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

    kwargs: dict[str, object] = {"host": host, "port": port}
    if args.data_dir is not None:
        resolved_data_dir = Path(args.data_dir).expanduser().resolve()
        resolved_data_dir.mkdir(parents=True, exist_ok=True)
        os.environ["SUMMARY_DATA_DIR"] = str(resolved_data_dir)
        kwargs["data_dir"] = resolved_data_dir

    get_settings.cache_clear()
    return Settings(**kwargs)  # type: ignore[arg-type]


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
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
