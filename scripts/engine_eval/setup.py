"""Occupancy-only setup validation. Never reconstruct a predicted history."""
from common import digest, strict_json

COLUMNS = 'ABCDEFGHJKLMNOPQRST'


def coord(index):
    return COLUMNS[index % 19] + str(19 - index // 19)


def index(move):
    if not isinstance(move, str) or len(move) < 2 or move[0] not in COLUMNS:
        raise ValueError('Invalid canonical coordinate')
    n = int(move[1:])
    if not 1 <= n <= 19 or move != move[0] + str(n):
        raise ValueError('Invalid canonical coordinate')
    return (19 - n) * 19 + COLUMNS.index(move[0])


def action(move):
    # KataGo emits lower-case pass. No other coercion or repair is accepted.
    if move in ('pass', 'PASS'):
        return 'PASS'
    index(move)
    return move


def valid_board(board):
    return (type(board) is list and len(board) == 19
            and all(type(r) is str and len(r) == 19 and set(r) <= set('BW.') for r in board))


def parse_board(raw):
    try:
        obj = strict_json(raw)
    except (ValueError, TypeError):
        return None
    return obj['board'] if type(obj) is dict and set(obj) == {'board'} and valid_board(obj['board']) else None


def neighbors(i):
    r, c = divmod(i, 19)
    return [j for j in (i-19 if r else -1, i+19 if r < 18 else -1,
                        i-1 if c else -1, i+1 if c < 18 else -1) if j >= 0]


def chains(board):
    cells = ''.join(board)
    seen = set()
    out = []
    for i, color in enumerate(cells):
        if color == '.' or i in seen:
            continue
        group, todo, liberties = {i}, [i], set()
        while todo:
            for n in neighbors(todo.pop()):
                if cells[n] == '.':
                    liberties.add(n)
                elif cells[n] == color and n not in group:
                    group.add(n)
                    todo.append(n)
        seen.update(group)
        out.append({'color': color, 'stones': sorted(group), 'liberties': sorted(liberties)})
    return out


def initial_stones(board):
    if not valid_board(board):
        raise ValueError('Invalid board')
    return [[color, coord(i)] for i, color in enumerate(''.join(board)) if color != '.']


def placement_witness(board):
    """Witness every insertion is capture-free; independent sgfmill roundtrip.

    This is setup insertion order, not a game history. A final positive-liberty
    chain has a path through yet-empty stones to a final liberty during insertion.
    We explicitly test intermediate chains and all361 final cells nevertheless.
    """
    from sgfmill import boards
    from go_mllm_bench.rules_v02 import board_rows
    flat = ['.'] * 361
    witness = boards.Board(19)
    steps = []
    for color, move in initial_stones(board):
        i = index(move)
        flat[i] = color
        partial = [''.join(flat[r:r+19]) for r in range(0, 361, 19)]
        if any(not group['liberties'] for group in chains(partial)):
            raise ValueError('Placement would capture or self-capture')
        witness.play(int(move[1:])-1, COLUMNS.index(move[0]), color.lower())
        if board_rows(witness) != partial:
            raise ValueError('Independent placement changed occupancy')
        steps.append(digest(partial))
    if board_rows(witness) != board:
        raise ValueError('Placement roundtrip mismatch')
    return {'placements': len(steps), 'step_board_hashes_sha256': digest(steps),
            'roundtrip_sha256': digest(board), 'exact_cells': 361,
            'no_captures_or_self_capture': True}


def validate_setup(board):
    if not valid_board(board):
        return {'status': 'upstream_schema_invalid', 'setup_admissible': False}
    bad = [g for g in chains(board) if not g['liberties']]
    if bad:
        return {'status': 'zero_liberty_chain', 'setup_admissible': False, 'zero_liberty_chains': bad}
    try:
        witness = placement_witness(board)
    except ValueError as exc:
        return {'status': 'placement_roundtrip_failure', 'setup_admissible': False, 'error': str(exc)}
    return {'status': 'setup_admissible', 'setup_admissible': True, 'setup_witness': witness}
