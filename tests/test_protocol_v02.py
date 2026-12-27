import json

import pytest
from sgfmill import boards

from go_mllm_bench.protocol_v02 import parse, score, valid_schema
from go_mllm_bench.rules_v02 import key, moves_for_board


def test_strict_json_duplicates_nonfinite_and_fences():
    for text in ('{"x":1,"x":2}', '{"x":NaN}', '```json\n{}\n```', '[]'):
        assert parse(text) is None
    assert parse(' {"x":1} ') == {"x": 1}


def test_schema_requires_consistent_top_rank():
    obj = {"best_move": "D4", "top_moves": ["Q16"], "black_winrate": .5, "black_score_lead": 0}
    assert not valid_schema(obj, "katago")
    obj["top_moves"] = ["D4"]
    assert valid_schema(obj, "katago")
    obj["black_winrate"] = True
    assert not valid_schema(obj, "katago")


def test_superko_history_and_pass():
    board = boards.Board(19)
    seen = {key(board)}
    hypothetical = board.copy()
    hypothetical.play(3, 3, "b")
    seen.add(key(hypothetical))
    legal, forbidden = moves_for_board(board, "B", seen)
    assert "D4" not in legal and "D4" in forbidden and "PASS" in legal


def test_single_suicide_is_repetition_but_multi_suicide_can_be_legal():
    board = boards.Board(19)
    board.apply_setup([(0, 0)], [(1, 0), (1, 1), (0, 2)], [])
    legal, _ = moves_for_board(board, "B", {key(board)})
    assert "B1" in legal  # Removes two black stones, changing the position.
    empty_eye = boards.Board(19)
    empty_eye.apply_setup([], [(1, 0), (0, 1)], [])
    legal, _ = moves_for_board(empty_eye, "B", {key(empty_eye)})
    assert "A1" not in legal


def test_missing_invalid_and_rule_legal_denominators():
    records = [{"position_id": "a", "human_next_move": "D4", "legal_moves": ["D4", "PASS"]},
               {"position_id": "b", "human_next_move": "D4", "legal_moves": ["PASS"]}]
    rows = [{"position_id": "a", "response": '{"human_next_move":"D4"}'}]
    result = score(records, rows, "human")["metrics"]
    assert result["human_next_move_accuracy"] == .5
    assert result["legal_move_rate"] == .5
    assert result["coverage"] == .5
    with pytest.raises(ValueError):
        score(records, rows + rows, "human")
