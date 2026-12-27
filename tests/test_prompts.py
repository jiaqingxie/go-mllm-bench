from __future__ import annotations

from go_mllm_bench.prompts import last_move_from_sgf
from go_mllm_bench.utils import canonical_state_hash


def test_last_move_conversion() -> None:
    assert last_move_from_sgf("(;SZ[19];B[pd];W[dp])") == "D4"
    assert last_move_from_sgf("(;SZ[19];B[])" ) == "PASS"
    assert last_move_from_sgf("(;SZ[19];B[tt])") == "PASS"


def test_canonical_hash_is_rotation_invariant() -> None:
    board = ["." * 19 for _ in range(19)]
    board[0] = "B" + "." * 18
    rotated = ["." * 18 + "B"] + ["." * 19 for _ in range(18)]
    assert canonical_state_hash(board, "W") == canonical_state_hash(rotated, "W")
    assert canonical_state_hash(board, "W") != canonical_state_hash(rotated, "B")
