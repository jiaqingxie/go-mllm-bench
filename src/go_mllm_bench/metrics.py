from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from typing import Any, Iterable

from .utils import is_valid_board


GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
_GTP_RE = re.compile(r"^(?:PASS|[A-HJ-T](?:[1-9]|1[0-9]))$", re.IGNORECASE)


def normalize_move(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    move = value.strip().upper()
    return move if _GTP_RE.fullmatch(move) else None


def parse_payload(prediction: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strictly parse a prediction; prose/fenced JSON intentionally fails."""
    if prediction is None:
        return None
    value: Any
    if "prediction" in prediction:
        value = prediction["prediction"]
    elif "response" in prediction:
        value = prediction["response"]
    elif "output" in prediction:
        value = prediction["output"]
    else:
        value = prediction
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    try:
        parsed = json.loads(value.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def gtp_to_point(move: str, size: int = 19) -> tuple[int, int] | None:
    normalized = normalize_move(move)
    if normalized is None:
        raise ValueError(f"invalid GTP coordinate: {move!r}")
    if normalized == "PASS":
        return None
    column = GTP_COLUMNS.index(normalized[0])
    row_from_bottom = int(normalized[1:])
    if column >= size or row_from_bottom > size:
        raise ValueError(f"coordinate outside {size}x{size} board: {move!r}")
    return size - row_from_bottom, column


def _neighbors(row: int, column: int, size: int) -> Iterable[tuple[int, int]]:
    if row:
        yield row - 1, column
    if row + 1 < size:
        yield row + 1, column
    if column:
        yield row, column - 1
    if column + 1 < size:
        yield row, column + 1


def _group_and_liberties(
    board: list[list[str]], start: tuple[int, int]
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    color = board[start[0]][start[1]]
    group = {start}
    liberties: set[tuple[int, int]] = set()
    stack = [start]
    while stack:
        row, column = stack.pop()
        for neighbor in _neighbors(row, column, len(board)):
            value = board[neighbor[0]][neighbor[1]]
            if value == ".":
                liberties.add(neighbor)
            elif value == color and neighbor not in group:
                group.add(neighbor)
                stack.append(neighbor)
    return group, liberties


def is_legal_move(board_rows: list[str], to_play: str, move: str) -> bool:
    """Check occupancy, capture, and suicide; ko is excluded in the current data."""
    if not is_valid_board(board_rows):
        return False
    if to_play not in {"B", "W"}:
        return False
    try:
        point = gtp_to_point(move, len(board_rows))
    except ValueError:
        return False
    if point is None:
        return True
    row, column = point
    board = [list(line) for line in board_rows]
    if board[row][column] != ".":
        return False
    board[row][column] = to_play
    opponent = "W" if to_play == "B" else "B"
    for neighbor in _neighbors(row, column, len(board)):
        if board[neighbor[0]][neighbor[1]] != opponent:
            continue
        group, liberties = _group_and_liberties(board, neighbor)
        if not liberties:
            for captured_row, captured_column in group:
                board[captured_row][captured_column] = "."
    _, own_liberties = _group_and_liberties(board, point)
    return bool(own_liberties)


def _safe_mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _base_result(references: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    identifiers = [str(record["position_id"]) for record in references]
    covered = sum(identifier in predictions for identifier in identifiers)
    return {
        "examples": len(references),
        "predictions_matched": covered,
        "coverage": covered / len(references) if references else 0.0,
    }


def evaluate_board(
    references: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    result = _base_result(references, predictions)
    parsed = valid = exact = correct_cells = valid_correct_cells = valid_cells = 0
    confusion: dict[str, dict[str, int]] = {
        truth: {guess: 0 for guess in "BW."} for truth in "BW."
    }
    false_negative = defaultdict(int)

    for record in references:
        expected = record["board"]
        payload = parse_payload(predictions.get(str(record["position_id"])))
        if payload is not None:
            parsed += 1
        predicted = payload.get("board") if payload else None
        if not is_valid_board(predicted):
            for row in expected:
                for truth in row:
                    false_negative[truth] += 1
            continue
        valid += 1
        is_exact = predicted == expected
        exact += int(is_exact)
        for expected_row, predicted_row in zip(expected, predicted):
            for truth, guess in zip(expected_row, predicted_row):
                confusion[truth][guess] += 1
                value = int(truth == guess)
                correct_cells += value
                valid_correct_cells += value
                valid_cells += 1

    class_f1: dict[str, float] = {}
    for label in "BW.":
        true_positive = confusion[label][label]
        false_positive = sum(confusion[truth][label] for truth in "BW." if truth != label)
        false_negative_count = (
            sum(confusion[label][guess] for guess in "BW." if guess != label)
            + false_negative[label]
        )
        denominator = 2 * true_positive + false_positive + false_negative_count
        class_f1[label] = (2 * true_positive / denominator) if denominator else 0.0

    examples = len(references)
    result.update(
        {
            "parse_rate": parsed / examples if examples else 0.0,
            "valid_board_rate": valid / examples if examples else 0.0,
            "exact_board_accuracy": exact / examples if examples else 0.0,
            "cell_accuracy": correct_cells / (examples * 361) if examples else 0.0,
            "cell_accuracy_on_valid": valid_correct_cells / valid_cells if valid_cells else None,
            "macro_f1": sum(class_f1.values()) / 3,
            "class_f1": class_f1,
        }
    )
    return result


def _ndcg_at_five(predicted: list[str], expected: list[str]) -> float:
    relevance = {move: 5 - rank for rank, move in enumerate(expected[:5])}
    dcg = sum(
        (2 ** relevance.get(move, 0) - 1) / math.log2(rank + 2)
        for rank, move in enumerate(predicted[:5])
    )
    ideal = sum((2 ** (5 - rank) - 1) / math.log2(rank + 2) for rank in range(min(5, len(expected))))
    return dcg / ideal if ideal else 0.0


def _valid_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _valid_katago_schema(payload: dict[str, Any] | None) -> bool:
    if payload is None:
        return False
    best = normalize_move(payload.get("best_move"))
    top_moves = payload.get("top_moves")
    winrate = payload.get("black_winrate")
    score = payload.get("black_score_lead")
    return (
        best is not None
        and isinstance(top_moves, list)
        and 1 <= len(top_moves) <= 5
        and len({normalize_move(move) for move in top_moves}) == len(top_moves)
        and all(normalize_move(move) is not None for move in top_moves)
        and _valid_number(winrate)
        and 0.0 <= float(winrate) <= 1.0
        and _valid_number(score)
    )


def evaluate_katago(
    references: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    references = [record for record in references if isinstance(record.get("target"), dict)]
    result = _base_result(references, predictions)
    parsed = schema_valid = syntax_valid = legal = exact = teacher_hit = reverse_hit = 0
    ndcg_total = 0.0
    winrate_errors: list[float] = []
    score_errors: list[float] = []
    regret_values: list[float] = []

    for record in references:
        payload = parse_payload(predictions.get(str(record["position_id"])))
        if payload is not None:
            parsed += 1
        if not _valid_katago_schema(payload):
            continue
        schema_valid += 1
        assert payload is not None
        predicted_best = normalize_move(payload["best_move"])
        predicted_top = [normalize_move(move) for move in payload["top_moves"]]
        assert predicted_best is not None and all(move is not None for move in predicted_top)
        normalized_top = [move for move in predicted_top if move is not None]
        syntax_valid += 1
        legal += int(is_legal_move(record["board"], record["to_play"], predicted_best))

        target = record["target"]
        expected_best = normalize_move(target.get("best_move"))
        expected_top = [normalize_move(move) for move in target.get("top_moves", [])]
        expected_top = [move for move in expected_top if move is not None]
        exact += int(predicted_best == expected_best)
        teacher_hit += int(predicted_best in expected_top[:5])
        reverse_hit += int(expected_best in normalized_top[:5])
        ndcg_total += _ndcg_at_five(normalized_top, expected_top)

        winrate_errors.append(abs(float(payload["black_winrate"]) - float(target["black_winrate"])))
        score_errors.append(abs(float(payload["black_score_lead"]) - float(target["black_score_lead"])))

        move_values = target.get("move_values")
        if isinstance(move_values, dict) and predicted_best in move_values:
            utilities = [
                float(value["utility"])
                for value in move_values.values()
                if isinstance(value, dict) and _valid_number(value.get("utility"))
            ]
            chosen = move_values[predicted_best]
            if utilities and isinstance(chosen, dict) and _valid_number(chosen.get("utility")):
                regret_values.append(max(utilities) - float(chosen["utility"]))

    examples = len(references)
    result.update(
        {
            "parse_rate": parsed / examples if examples else 0.0,
            "schema_valid_rate": schema_valid / examples if examples else 0.0,
            "coordinate_validity": syntax_valid / examples if examples else 0.0,
            "legal_move_rate": legal / examples if examples else 0.0,
            "legal_move_rate_on_valid": legal / syntax_valid if syntax_valid else None,
            "best_move_accuracy": exact / examples if examples else 0.0,
            "teacher_top5_hit": teacher_hit / examples if examples else 0.0,
            "reference_best_in_predicted_top5": reverse_hit / examples if examples else 0.0,
            "top5_ndcg": ndcg_total / examples if examples else 0.0,
            "black_winrate_coverage": len(winrate_errors) / examples if examples else 0.0,
            "black_winrate_mae": _safe_mean(winrate_errors),
            "black_winrate_mae_missing_as_one": (
                (sum(winrate_errors) + examples - len(winrate_errors)) / examples if examples else None
            ),
            "black_score_lead_coverage": len(score_errors) / examples if examples else 0.0,
            "black_score_lead_mae": _safe_mean(score_errors),
            "black_score_lead_median_absolute_error": (
                statistics.median(score_errors) if score_errors else None
            ),
            "utility_regret_coverage": len(regret_values) / examples if examples else 0.0,
            "utility_regret": _safe_mean(regret_values),
        }
    )
    return result


def evaluate_move(
    references: list[dict[str, Any]], predictions: dict[str, dict[str, Any]], task: str,
    record_path: str,
) -> dict[str, Any]:
    from .prompts import target_for_task

    field = "human_next_move" if task == "human" else "last_move"
    eligible: list[tuple[dict[str, Any], str]] = []
    for record in references:
        try:
            expected = target_for_task(record, task, record_path)[field]
        except (KeyError, ValueError, OSError):
            continue
        eligible.append((record, str(expected)))

    base_references = [record for record, _ in eligible]
    result = _base_result(base_references, predictions)
    parsed = schema_valid = legal = exact = 0
    for record, expected in eligible:
        payload = parse_payload(predictions.get(str(record["position_id"])))
        if payload is not None:
            parsed += 1
        predicted = normalize_move(payload.get(field)) if payload else None
        if predicted is None:
            continue
        schema_valid += 1
        if task == "human":
            legal += int(is_legal_move(record["board"], record["to_play"], predicted))
        exact += int(predicted == normalize_move(expected))
    examples = len(eligible)
    result.update(
        {
            "parse_rate": parsed / examples if examples else 0.0,
            "coordinate_validity": schema_valid / examples if examples else 0.0,
            f"{field}_accuracy": exact / examples if examples else 0.0,
        }
    )
    if task == "human":
        result["legal_move_rate"] = legal / examples if examples else 0.0
        result["legal_move_rate_on_valid"] = legal / schema_valid if schema_valid else None
    return result


def evaluate(
    references: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    task: str,
    record_path: str,
) -> dict[str, Any]:
    if task == "board":
        metrics = evaluate_board(references, predictions)
    elif task == "katago":
        metrics = evaluate_katago(references, predictions)
    elif task in {"human", "last_move"}:
        metrics = evaluate_move(references, predictions, task, record_path)
    else:
        raise ValueError(f"unknown task: {task}")
    return {"task": task, "metrics": metrics}
