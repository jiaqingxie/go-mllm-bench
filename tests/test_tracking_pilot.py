import copy
import json
from collections import defaultdict
from pathlib import Path
import pytest
from build_tracking_pilot import transitions_agree
from run_tracking_pilot import update_prompt
from go_mllm_bench.utils import iter_jsonl, sha256_file, canonical_state_hash

ROOT = Path(__file__).resolve().parents[1]


def test_sparse_history_transition_includes_every_move():
    empty = ['.' * 19] * 19
    first = {'board': empty, 'komi': 7.5, 'to_play': 'B', 'clean_sgf': '(;SZ[19]KM[7.5])'}
    grid = list(empty); grid[15] = '...B...............'; grid[3] = '...............W...'
    second = {'board': grid, 'komi': 7.5, 'to_play': 'B', 'clean_sgf': '(;SZ[19]KM[7.5];B[dp];W[pd])'}
    transitions_agree([first, second])
    assert second['observed_moves_since_previous'] == [{'side': 'B', 'move': 'D4'}, {'side': 'W', 'move': 'Q16'}]
    broken = copy.deepcopy(second); broken['board'] = empty
    with pytest.raises(ValueError):
        transitions_agree([first, broken])


def test_carry_never_silently_repairs_invalid_previous_answer():
    previous = {'board': ['.' * 19] * 19, 'to_play': 'B'}
    current = {'to_play': 'W', 'observed_moves_since_previous': [{'side': 'B', 'move': 'D4'}]}
    invalid = 'BROKEN PRIOR OUTPUT'
    carry = update_prompt(previous, current, invalid)
    assert invalid in carry and 'Verified previous board' not in carry
    oracle = update_prompt(previous, current, invalid, True)
    assert invalid not in oracle and 'Verified previous board' in oracle
    assert 'B D4' in carry and 'B D4' in oracle


def test_tracking_release_integrity_and_disjoint_games():
    release = ROOT / 'artifacts/tracking_pilot6_v1_20260906'
    if not release.exists():
        pytest.skip('Tracking data release not yet successfully built')
    info = json.loads((release / 'manifest.json').read_text())
    assert sha256_file(release / 'records.jsonl') == info['records_sha256']
    rows = list(iter_jsonl(release / 'records.jsonl')); games = defaultdict(list)
    for row in rows:
        games[row['game_id']].append(row)
        assert sha256_file(release / row['image_path']) == row['image_sha256']
    assert len(games) == 6 and all(len(v) == 11 for v in games.values())
    assert sum(info['conditions'].values()) == 306
    for frames in games.values():
        transitions_agree(frames)
    states = {canonical_state_hash(r['board'], r['to_play']) for r in rows}
    for source in ('go_mllm_bench_v1/records.jsonl', 'diagnostic_dev12_20260906/records.jsonl',
                   'training_pilot_2k_v1_20260906/train_records.jsonl',
                   'training_pilot_2k_v1_20260906/validation/records.jsonl'):
        other = list(iter_jsonl(ROOT / 'artifacts' / source))
        assert not set(games) & {r['game_id'] for r in other}
        assert not states & {canonical_state_hash(r['board'], r['to_play']) for r in other}
