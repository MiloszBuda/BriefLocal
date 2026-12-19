"""Adapters for external meeting corpora (e.g., AMI Meeting Corpus)."""

from .ami import (
    convert_ami_meeting,
    import_ami_directory,
    load_ami_meeting,
    parse_ami_summary,
    parse_ami_transcript,
)

__all__ = [
    "convert_ami_meeting",
    "import_ami_directory",
    "load_ami_meeting",
    "parse_ami_summary",
    "parse_ami_transcript",
]
