"""Open Codex rollout transcripts, plain or zstd-compressed.

Codex rewrites older ``rollout-*.jsonl`` files as ``rollout-*.jsonl.zst``.
Both hold the same records, so callers read lines through one function and
never need to know which form is on disk.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

PLAIN_SUFFIX = ".jsonl"
COMPRESSED_SUFFIX = ".jsonl.zst"


def is_compressed(path: Path) -> bool:
    return path.name.endswith(COMPRESSED_SUFFIX)


def rollout_stem(path: Path) -> str:
    """File name without ``.jsonl`` or ``.jsonl.zst``."""
    for suffix in (COMPRESSED_SUFFIX, PLAIN_SUFFIX):
        if path.name.endswith(suffix):
            return path.name[: -len(suffix)]
    return path.stem


def _open_zstd(path: Path) -> tuple[BinaryIO, tuple[type[Exception], ...]]:
    """Return a line-iterable reader and the errors that mean bad zstd data."""
    try:
        from compression import zstd  # Python 3.14+
    except ImportError:
        import zstandard

        reader = zstandard.ZstdDecompressor().stream_reader(
            path.open("rb"), read_across_frames=True, closefd=True,
        )
        return io.BufferedReader(reader), (zstandard.ZstdError,)
    return zstd.open(path, "rb"), (zstd.ZstdError, EOFError)


@contextmanager
def open_rollout(path: Path) -> Iterator[BinaryIO]:
    """Yield a binary line iterator; every read failure is an ``OSError``."""
    if not is_compressed(path):
        with path.open("rb") as handle:
            yield handle
        return
    try:
        handle, data_errors = _open_zstd(path)
    except ImportError as exc:
        raise OSError(f"no zstd decoder available to read {path}") from exc
    try:
        with handle:
            yield handle
    except data_errors as exc:
        raise OSError(f"invalid zstd data in {path}") from exc
