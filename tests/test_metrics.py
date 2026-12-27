from __future__ import annotations

from go_mllm_bench.metrics import evaluate_board, evaluate_katago, gtp_to_point, is_legal_move


def empty_board() -> list[str]:
    return ["." * 19 for _ in range(19)]


def reference() -> dict:
    return {
        "position_id": "p1",
        "board": empty_board(),
        "to_play": "B",
        "target": {
            "best_move": "D4",
            "top_moves": ["D4", "Q16", "D16", "Q4", "K10"],
            "black_winrate": 0.55,
            "black_score_lead": 1.5,
        },
    }


def test_gtp_coordinates_skip_i_and_use_bottom_origin() -> None:
    assert gtp_to_point("A19") == (0, 0)
    assert gtp_to_point("T1") == (18, 18)
    assert gtp_to_point("pass") is None


def test_legality_checks_occupancy() -> None:
    board = empty_board()
    assert is_legal_move(board, "B", "D4")
    occupied = list(board)
    occupied[15] = "...W..............."
    assert not is_legal_move(occupied, "B", "D4")


def test_board_oracle_is_perfect_and_strict_json_failure_scores_zero() -> None:
    record = reference()
    oracle = {"p1": {"prediction": {"board": record["board"]}}}
    result = evaluate_board([record], oracle)
    assert result["exact_board_accuracy"] == 1.0
    assert result["cell_accuracy"] == 1.0

    fenced = {"p1": {"response": "```json\n{\"board\": []}\n```"}}
    failed = evaluate_board([record], fenced)
    assert failed["parse_rate"] == 0.0
    assert failed["cell_accuracy"] == 0.0


def test_katago_oracle_is_perfect() -> None:
    record = reference()
    oracle = {"p1": {"prediction": dict(record["target"])}}
    result = evaluate_katago([record], oracle)
    assert result["schema_valid_rate"] == 1.0
    assert result["best_move_accuracy"] == 1.0
    assert result["teacher_top5_hit"] == 1.0
    assert result["top5_ndcg"] == 1.0
    assert result["black_winrate_mae"] == 0.0
    assert result["black_score_lead_mae"] == 0.0

