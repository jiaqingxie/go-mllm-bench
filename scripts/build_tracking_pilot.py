#!/usr/bin/env python3
"""Freeze six11-frame tracks, retaining all SGF moves between sparse images."""
import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from sgfmill import sgf, sgf_moves
from experiments.agent_environment import GoEnvironment
from build_frozen_static import check_render
from go_mllm_bench.rules_v02 import audit_record, board_rows
from go_mllm_bench.utils import iter_jsonl, sha256_file, canonical_state_hash, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def state(row):
    return canonical_state_hash(row['board'], row['to_play'])


def transitions_agree(rows):
    history = [sgf_moves.get_setup_and_moves(sgf.Sgf_game.from_string(r['clean_sgf']))[1] for r in rows]
    for index in range(1, len(rows)):
        previous_length = len(history[index - 1])
        if history[index][:previous_length] != history[index - 1] or len(history[index]) <= previous_length:
            raise ValueError('Histories are not increasing prefixes of one game')
        env = GoEnvironment.from_record(rows[index - 1])
        observed = []
        for color, move in history[index][previous_length:]:
            coordinate = 'PASS' if move is None else 'ABCDEFGHJKLMNOPQRST'[move[1]] + str(move[0] + 1)
            if env.to_play != color.upper():
                raise ValueError('Observed move color mismatch')
            env.play(coordinate); observed.append({'side': color.upper(), 'move': coordinate})
        if board_rows(env.board) != rows[index]['board'] or env.to_play != rows[index]['to_play']:
            raise ValueError('Teacher-forced transition does not reproduce next frame')
        rows[index]['observed_moves_since_previous'] = observed


def build(output):
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Refusing to overwrite a tracking release')
    sources = [ROOT / 'artifacts/go_mllm_bench_v1/records.jsonl',
        ROOT / 'artifacts/diagnostic_dev12_20260906/records.jsonl',
        ROOT / 'artifacts/training_pilot_2k_v1_20260906/validation/records.jsonl',
        ROOT / 'artifacts/training_pilot_2k_v1_20260906/train_records.jsonl']
    excluded = [r for p in sources for r in iter_jsonl(p)]
    forbidden_games = {r['game_id'] for r in excluded}
    forbidden_states = {state(r) for r in excluded}
    source = ROOT / 'artifacts/benchmark_v0/trajectory_dev.jsonl'
    grouped = defaultdict(list)
    for row in iter_jsonl(source):
        if row['game_id'] not in forbidden_games:
            grouped[row['game_id']].append(row)
    selected, images, rejections = [], [], []
    for game_id in sorted(grouped, key=lambda g: hashlib.sha256(('tracking-pilot-v1:' + g).encode()).hexdigest()):
        candidates = sorted(grouped[game_id], key=lambda r: r['move_number'])
        window = []; media = []
        for original in candidates:
            row = dict(original)
            try:
                if state(row) in forbidden_states:
                    raise ValueError('Forbidden D4 state')
                image = (source.parent / row['image_path']).resolve()
                sgf_path = (source.parent / row['sgf_path']).resolve()
                row.update(audit_record(row, sgf_path.read_bytes(), enumerate_moves=False))
                check_render(row, image)
                row.update(image_path='media/' + row['position_id'] + '.png', image_sha256=sha256_file(image),
                    source_sgf_sha256=sha256_file(sgf_path), split='tracking-development-only')
                for name in ('source_path', 'source_records', 'sgf_path', 'target', 'human_next_move', 'teacher'):
                    row.pop(name, None)
                if window:
                    transitions_agree([window[-1], row])
                window.append(row); media.append(image)
            except ValueError as exc:
                rejections.append({'position_id': original['position_id'], 'reason': str(exc)})
                window = []; media = []
            if len(window) == 11:
                transitions_agree(window)
                selected.extend(window); images.extend(media)
                forbidden_games.add(game_id); forbidden_states.update(state(r) for r in window)
                break
        if len(selected) == 66:
            break
    if len(selected) != 66:
        raise ValueError(f'Only {len(selected) // 11} complete disjoint trajectories available')
    games = {r['game_id'] for r in selected}; states = {state(r) for r in selected}
    counts = {}; hashes = {}
    for corpus in sorted((ROOT / 'data').glob('*/records.jsonl')):
        count = 0
        for row in iter_jsonl(corpus):
            if row.get('split') != 'train':
                continue
            count += 1
            if row['game_id'] in games or state(row) in states:
                raise ValueError('Tracking intersects a source training game/D4 state')
        counts[corpus.parent.name] = count; hashes[corpus.parent.name] = sha256_file(corpus)
    out.mkdir(parents=True); (out / 'media').mkdir()
    for row, image in zip(selected, images):
        shutil.copy2(image, out / row['image_path'])
    write_jsonl(out / 'records.jsonl', selected)
    manifest = {'role': 'teacher-forced tracking development pilot, not benchmark300 or real MLLM games',
        'games': 6, 'frames': 66, 'transitions': 60, 'frames_per_game': 11,
        'records_sha256': sha256_file(out / 'records.jsonl'), 'builder_sha256': sha256_file(__file__),
        'source_sha256': sha256_file(source), 'excluded_records_sha256': [sha256_file(p) for p in sources],
        'source_training_rows_checked': counts, 'source_training_sha256': hashes,
        'overlap_game_or_d4': 0, 'rejected': rejections,
        'selection': 'SHA-seeded game order, first11 increasing audited frames per game, no model outcomes',
        'sparse_frame_policy': 'Source images are not saved every move; supply ALL intervening SGF moves and verify their replay',
        'plies_per_transition': [len(r['observed_moves_since_previous']) for r in selected if 'observed_moves_since_previous' in r],
        'conditions': {'fresh_image': 66, 'carry_from_image': 60, 'oracle_reset_1': 60,
                       'oracle_reset_5': 60, 'oracle_reset_10': 60},
        'requests_per_model': 306,
        'initialization': 'carry_from_image reuses first fresh-image response; oracle-reset conditions start at true initial state',
        'oracle_reset': 'supply true PREVIOUS board every k observation transitions (not plies), never requested next board',
        'invalid_carry': 'retain verbatim previous output; no repair or hidden oracle fallback',
        'uncertainty_unit': 'source game, not frame',
        'qualification': 'fresh image and carried symbolic state have different information; no strategic/win-rate claim'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'release': str(out), 'manifest_sha256': sha256_file(out / 'manifest.json'),
                      'games': 6, 'frames': 66, 'requests': 306}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True)
    build(p.parse_args().output)
