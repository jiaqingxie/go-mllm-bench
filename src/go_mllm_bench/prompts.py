from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


from . import protocol_v02 as protocol

SYSTEM_PROMPT = protocol.SYSTEM

TASK_INSTRUCTIONS = {
    "board": (
        "Read the full board. Return strict JSON with board as 19 top-to-bottom "
        "rows using only B, W, and . characters."
    ),
    "last_move": (
        "Locate the marked last move. Return strict JSON with only last_move as "
        "a GTP coordinate or PASS."
    ),
    "human": (
        "Predict the next move played by the human in this game. Return strict "
        "JSON with only human_next_move as a GTP coordinate or PASS."
    ),
    "katago": (
        "Evaluate the position from Black's perspective. Return strict JSON with "
        "black_winrate, black_score_lead, best_move, and up to five available top_moves "
        "ranked from best to worst."
    ),
}


def resolve_media_path(record_path: str | Path, media_path: str) -> Path:
    path = Path(media_path)
    if path.is_absolute():
        return path
    return (Path(record_path).resolve().parent / path).resolve()


def _metadata(record: dict[str, Any]) -> str:
    return (
        f"Board size: {record.get('board_size', 19)}. "
        f"Side to play: {record.get('to_play', 'unknown')}. "
        f"Komi: {record.get('komi', 7.5)}. "
        f"Rules: {record.get('rules', 'tromp-taylor')}."
    )


def build_prompt(
    record: dict[str, Any], task: str, modality: str, record_path: str | Path
) -> tuple[str, Path | None]:
    if task not in TASK_INSTRUCTIONS:
        raise ValueError(f"unknown task: {task}")
    if modality not in {"image", "board_text", "sgf"}:
        raise ValueError(f"unknown modality: {modality}")
    if task in {"board", "last_move"} and modality != "image":
        raise ValueError(f"{task} is defined only for image input")

    # The published release embeds the verified prefix and last move.
    # Keep the filesystem-based reader for legacy corpus exports only.
    if "clean_sgf" in record:
        return protocol.prompt(record, task, modality, Path(record_path).resolve().parent)

    instruction = TASK_INSTRUCTIONS[task]
    metadata = _metadata(record)
    if modality == "image":
        image_path = resolve_media_path(record_path, str(record["image_path"]))
        return f"<image>\n{metadata}\n{instruction}", image_path
    if modality == "board_text":
        board = record.get("board")
        if not isinstance(board, list):
            raise ValueError("record has no board matrix")
        state = "\n".join(str(row) for row in board)
        return f"{metadata}\nBoard (top to bottom):\n{state}\n{instruction}", None

    sgf_path = resolve_media_path(record_path, str(record["sgf_path"]))
    sgf = sgf_path.read_text(encoding="utf-8")
    return f"{metadata}\nSGF:\n{sgf}\n{instruction}", None


def target_for_task(record: dict[str, Any], task: str, record_path: str | Path) -> dict[str, Any]:
    if task == "board":
        return {"board": record["board"]}
    if task == "last_move":
        if "last_move" in record:
            return {"last_move": record["last_move"]}
        if "clean_sgf" in record:
            return {"last_move": last_move_from_sgf(record["clean_sgf"])}
        sgf_path = resolve_media_path(record_path, str(record["sgf_path"]))
        return {"last_move": last_move_from_sgf(sgf_path.read_text(encoding="utf-8"))}
    if task == "human":
        move = record.get("human_next_move")
        if not move:
            raise ValueError("record has no human next move")
        return {"human_next_move": move}
    if task == "katago":
        target = record.get("target")
        if not isinstance(target, dict):
            raise ValueError("record has no KataGo target")
        return {
            "best_move": target["best_move"],
            "black_score_lead": target["black_score_lead"],
            "black_winrate": target["black_winrate"],
            "top_moves": target["top_moves"][:5],
        }
    raise ValueError(f"unknown task: {task}")


_SGF_MOVE = re.compile(r";\s*([BW])\[([^]]*)\]")
_GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"


def last_move_from_sgf(sgf: str, board_size: int = 19) -> str:
    matches = list(_SGF_MOVE.finditer(sgf))
    if not matches:
        raise ValueError("SGF contains no moves")
    coordinate = matches[-1].group(2).lower()
    if coordinate == "":
        return "PASS"
    if len(coordinate) != 2:
        raise ValueError(f"unsupported SGF move: {coordinate!r}")
    x = ord(coordinate[0]) - ord("a")
    y = ord(coordinate[1]) - ord("a")
    # Older SGF producers commonly encode a pass as tt on boards up to 19x19.
    if coordinate == "tt" and board_size <= 19:
        return "PASS"
    if not (0 <= x < board_size and 0 <= y < board_size):
        raise ValueError(f"SGF move outside board: {coordinate!r}")
    return f"{_GTP_COLUMNS[x]}{board_size - y}"


def compact_target(record: dict[str, Any], task: str, record_path: str | Path) -> str:
    return json.dumps(target_for_task(record, task, record_path), separators=(",", ":"))
