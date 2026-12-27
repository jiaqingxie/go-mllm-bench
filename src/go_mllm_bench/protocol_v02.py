"""Versioned static development protocol. Legacy v0.1 remains unchanged.

Frozen releases supply replay-verified boards, legal moves, and history metadata.
This module does not turn the 64-visit development teacher into final test gold.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from . import metrics
from .utils import is_valid_board

VERSION = "0.2-dev"
SYSTEM = "You are a Go position analyst. Return only the requested JSON object, without markdown, commentary, or reasoning."
CELLS = ("board:image", "last_move:image", "human:image", "human:board_text", "human:sgf",
         "katago:image", "katago:board_text", "katago:sgf")
BUDGETS = {"board": 1024, "last_move": 256, "human": 256, "katago": 512}
INSTRUCTIONS = {
    "board": 'Read every intersection. Return {"board":[...]} with exactly 19 strings, each exactly 19 characters long. Use B=black stone, W=white stone, .=empty. Rows run top (19) to bottom (1); characters run left (A) to right (T, skipping I). No other keys.',
    "last_move": 'Locate the last-move marker. Return {"last_move":"D4"}, replacing D4 with its coordinate, or PASS if the last move was a pass. No other keys.',
    "human": 'Predict the single next move played by the human, not necessarily the engine optimum. Return {"human_next_move":"D4"}, replacing D4 with your prediction (or PASS). No other keys.',
    "katago": 'Predict the fixed KataGo teacher. Return {"best_move":"D4","top_moves":["D4","Q16"],"black_winrate":0.5,"black_score_lead":0.0}, replacing all example values. top_moves must contain 1 to 5 distinct moves ranked best first, starting with best_move. black_winrate is a probability in [0,1]. Positive black_score_lead favors Black; negative favors White. Use only these four keys.',
}


def prompt(record: dict, task: str, modality: str, release: Path) -> tuple[str, Path | None]:
    if f"{task}:{modality}" not in CELLS:
        raise ValueError("Unsupported task/modality")
    text = (f"19x19 Go. GTP columns left-to-right: ABCDEFGHJKLMNOPQRST. Rows bottom-to-top: 1 to 19. "
            f"Side to play: {record['to_play']}. Komi: {record['komi']}. Rules: tromp-taylor "
            "(positional superko, area scoring, multi-stone self-capture allowed).")
    if task in {"human", "katago"}:
        text += (f" Last move: {record['last_move']}. History-dependent repetition-forbidden moves: "
                 + (", ".join(record["superko_forbidden_moves"]) or "none") + ".")
    if modality == "image":
        image = release / record["image_path"]
    elif modality == "board_text":
        image = None
        text += "\nBoard, top-to-bottom, B=black W=white .=empty:\n" + "\n".join(record["board"])
    else:
        image = None
        text += "\nSGF history (history-enriched condition):\n" + record["clean_sgf"]
    return text + "\n" + INSTRUCTIONS[task], image


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse(text: str | None) -> dict | None:
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text, object_pairs_hook=_pairs,
                         parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def valid_schema(obj: dict | None, task: str) -> bool:
    if obj is None:
        return False
    if task == "board":
        return set(obj) == {"board"} and is_valid_board(obj["board"])
    if task in {"human", "last_move"}:
        field = "human_next_move" if task == "human" else "last_move"
        return set(obj) == {field} and metrics.normalize_move(obj[field]) is not None
    return (set(obj) == {"best_move", "top_moves", "black_winrate", "black_score_lead"}
            and metrics._valid_katago_schema(obj)
            and metrics.normalize_move(obj["best_move"]) == metrics.normalize_move(obj["top_moves"][0]))


def score(records: list[dict], rows: list[dict], task: str) -> dict:
    if len({r["position_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate prediction IDs")
    if len({r["position_id"] for r in records}) != len(records):
        raise ValueError("Duplicate reference IDs")
    ids = {r["position_id"] for r in records}
    if any(r["position_id"] not in ids for r in rows):
        raise ValueError("Unknown prediction ID")
    eligible = [r for r in records if task != "human" or r.get("human_next_move")]
    raw = {r["position_id"]: r for r in rows}
    parsed = {pid: parse(row.get("response")) for pid, row in raw.items()}
    clean = {pid: {"prediction": obj} for pid, obj in parsed.items() if valid_schema(obj, task)}
    n = len(eligible)
    denominator = n or 1
    if task == "board":
        result = metrics.evaluate_board(eligible, clean)
    elif task == "katago":
        result = metrics.evaluate_katago(eligible, clean)
    else:
        field = "human_next_move" if task == "human" else "last_move"
        result = {f"{field}_accuracy": sum(
            r["position_id"] in clean and metrics.normalize_move(clean[r["position_id"]]["prediction"][field])
            == metrics.normalize_move(r[field]) for r in eligible) / denominator}
    valid = sum(r["position_id"] in clean for r in eligible)
    result.update(examples=n, predictions_matched=sum(r["position_id"] in raw for r in eligible),
                  coverage=sum(r["position_id"] in raw for r in eligible) / denominator,
                  parse_rate=sum(parsed.get(r["position_id"]) is not None for r in eligible) / denominator,
                  schema_valid_rate=valid / denominator,
                  inference_error_rate=sum(bool(raw.get(r["position_id"], {}).get("error")) for r in eligible) / denominator,
                  generation_limit_rate=sum(raw.get(r["position_id"], {}).get("finish_reason") == "length" for r in eligible) / denominator)
    if task in {"human", "last_move", "katago"}:
        field = {"human": "human_next_move", "last_move": "last_move", "katago": "best_move"}[task]
        result["coordinate_validity"] = sum(metrics.normalize_move((parsed.get(r["position_id"]) or {}).get(field)) is not None for r in eligible) / denominator
    if task in {"human", "katago"}:
        field = "human_next_move" if task == "human" else "best_move"
        legal = sum(r["position_id"] in clean and metrics.normalize_move(clean[r["position_id"]]["prediction"][field]) in r["legal_moves"] for r in eligible)
        result["legal_move_rate"] = legal / denominator
        result["legal_move_rate_on_valid"] = legal / valid if valid else None
        result["legality_rule"] = "full-history positional superko with self-capture; precomputed from SGF"
    return {"protocol": VERSION, "task": task, "metrics": result}
