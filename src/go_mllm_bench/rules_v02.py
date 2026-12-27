"""Replay the exact SGF and enumerate Tromp-Taylor moves, including superko."""
from sgfmill import sgf, sgf_moves

COLUMNS = "ABCDEFGHJKLMNOPQRST"


def board_rows(board):
    return ["".join((board.get(row, col) or ".").upper() for col in range(19))
            for row in range(18, -1, -1)]


def key(board):
    return "".join(board_rows(board))


def moves_for_board(board, to_play, history):
    legal, repetition = ["PASS"], []
    current = key(board)
    for row in range(19):
        for col in range(19):
            if board.get(row, col) is not None:
                continue
            candidate = board.copy()
            candidate.play(row, col, to_play.lower())
            after = key(candidate)
            move = f"{COLUMNS[col]}{row + 1}"
            if after not in history:
                legal.append(move)
            elif after != current:
                repetition.append(move)
    return legal, repetition


def audit_record(record, sgf_bytes, enumerate_moves=True):
    game = sgf.Sgf_game.from_bytes(sgf_bytes)
    if game.get_size() != 19 or record["rules"] != "tromp-taylor":
        raise ValueError("Only 19x19 Tromp-Taylor is supported")
    if abs(game.get_komi() - record["komi"]) > 1e-9:
        raise ValueError("Komi mismatch")
    if game.get_root().get("RU") != "tromp-taylor":
        raise ValueError("SGF rule mismatch")
    # Reject rather than silently following one variation or dropping setup nodes.
    for node in game.get_main_sequence():
        if len(node) > 1:
            raise ValueError("Variation tree is not a static history")
    board, moves = sgf_moves.get_setup_and_moves(game)
    if not board.is_empty():
        raise ValueError("Setup stones need a separately audited history convention")
    if len(moves) != record["move_number"]:
        raise ValueError("SGF includes too few/future moves")
    history = {key(board)}
    expected = "b"
    for color, move in moves:
        if color != expected:
            raise ValueError("Unexpected side-to-play in history")
        if move is not None:
            board.play(*move, color)
            state = key(board)
            if state in history:
                raise ValueError("Positional superko violation in source history")
            history.add(state)
        expected = "w" if color == "b" else "b"
    if expected.upper() != record["to_play"] or board_rows(board) != record["board"]:
        raise ValueError("Replayed board/side disagrees with record")
    last = moves[-1][1] if moves else None
    last_move = "PASS" if last is None else f"{COLUMNS[last[1]]}{last[0]+1}"
    clean = sgf.Sgf_game(19)
    clean.get_root().set("KM", record["komi"])
    clean.get_root().set("RU", "tromp-taylor")
    for color, move in moves:
        clean.extend_main_sequence().set_move(color, move)
    result = {"last_move": last_move, "clean_sgf": clean.serialise().decode("ascii")}
    if enumerate_moves:
        legal, repetition = moves_for_board(board, record["to_play"], history)
        result.update(legal_moves=legal, superko_forbidden_moves=repetition)
        for move in record["target"]["top_moves"] + [record["target"]["best_move"]]:
            if move not in legal:
                raise ValueError("Illegal teacher target: " + move)
        if record.get("human_next_move") and record["human_next_move"] not in legal:
            raise ValueError("Illegal human target: " + record["human_next_move"])
    return result
