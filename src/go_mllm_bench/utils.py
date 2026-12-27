from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


BOARD_CHARS = frozenset("BW.")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield value


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Atomically write JSONL and return the number of rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary_name = handle.name
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
                count += 1
        os.replace(temporary_name, path)
    except BaseException:
        if temporary_name:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
        raise
    return count


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_board(board: Any, size: int = 19) -> bool:
    return (
        isinstance(board, list)
        and len(board) == size
        and all(
            isinstance(row, str)
            and len(row) == size
            and set(row).issubset(BOARD_CHARS)
            for row in board
        )
    )


def _rotate_clockwise(board: tuple[str, ...]) -> tuple[str, ...]:
    size = len(board)
    return tuple("".join(board[size - 1 - row][column] for row in range(size)) for column in range(size))


def _reflect(board: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(row[::-1] for row in board)


def board_symmetries(board: list[str]) -> tuple[tuple[str, ...], ...]:
    if not is_valid_board(board, len(board)):
        raise ValueError("invalid square board")
    base = tuple(board)
    variants: list[tuple[str, ...]] = []
    rotated = base
    for _ in range(4):
        variants.append(rotated)
        variants.append(_reflect(rotated))
        rotated = _rotate_clockwise(rotated)
    return tuple(variants)


def canonical_state_hash(board: list[str], to_play: str) -> str:
    if to_play not in {"B", "W"}:
        raise ValueError(f"invalid side to play: {to_play!r}")
    canonical = min("/".join(candidate) for candidate in board_symmetries(board))
    return hashlib.sha256(f"{to_play}|{canonical}".encode("ascii")).hexdigest()

