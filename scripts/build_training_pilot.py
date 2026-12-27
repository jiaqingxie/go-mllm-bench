#!/usr/bin/env python3
"""Create a new audited 2k training / 120-game validation release. No test edits."""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from build_frozen_static import check_render
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.rules_v02 import audit_record
from go_mllm_bench.utils import canonical_state_hash, iter_jsonl, sha256_file, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def phase_side(row):
    return ('opening' if row['move_number'] <= 80 else
            'middle' if row['move_number'] <= 180 else 'late') + ':' + row['to_play']


def state(row):
    return canonical_state_hash(row['board'], row['to_play'])


def checked(item):
    original, base = item
    row = dict(original)
    image, sgf = Path(base) / row['image_path'], Path(base) / row['sgf_path']
    try:
        if not row.get('human_next_move') or not protocol.valid_schema(row['target'], 'katago'):
            raise ValueError('Invalid source target')
        row.update(audit_record(row, sgf.read_bytes()))
        check_render(row, image)
        row.update(image_sha256=sha256_file(image), source_sgf_sha256=sha256_file(sgf),
                   image_path='media/' + row['position_id'] + '.png', phase_side=phase_side(row))
        for key in ('sgf_path', 'source_path', 'source_records'):
            row.pop(key, None)
        return row, str(image.resolve()), None
    except (ValueError, KeyError) as exc:
        return None, None, {'position_id': row['position_id'], 'reason': str(exc)}


def select(candidates, base, n, games, states, pool, role, quotas=None):
    candidates = sorted(candidates, key=lambda r: hashlib.sha256(
        ('go-training-pilot-v1:' + role + ':' + r['position_id']).encode()).hexdigest())
    selected, images, rejected, counts = [], [], [], Counter()
    cursor = 0
    while len(selected) < n and cursor < len(candidates):
        batch = []
        while len(batch) < min(128, n - len(selected) + 12) and cursor < len(candidates):
            row = candidates[cursor]; cursor += 1
            if row['game_id'] in games or state(row) in states:
                continue
            if quotas and counts[phase_side(row)] >= quotas:
                continue
            batch.append((row, base))
        for row, image, error in pool.map(checked, batch):
            if error:
                rejected.append(error); continue
            if len(selected) == n or row['game_id'] in games or state(row) in states:
                continue
            if quotas and counts[phase_side(row)] >= quotas:
                continue
            row['split'] = role
            selected.append(row); images.append(image); counts[phase_side(row)] += 1
            games.add(row['game_id']); states.add(state(row))
        print(json.dumps({'stage': role, 'selected': len(selected), 'target': n,
                          'rejected': len(rejected)}), flush=True)
    if len(selected) != n:
        raise ValueError('Insufficient audited candidates: ' + role)
    return selected, images, rejected, dict(counts)


def annotation(record, task):
    prompt, _ = protocol.prompt(record, task, 'image', Path('.'))
    answer = record['target'] if task == 'katago' else {'board': record['board']}
    return {'id': record['position_id'] + ':' + task, 'position_id': record['position_id'],
            'game_id': record['game_id'], 'task': task, 'image_path': record['image_path'],
            'image_sha256': record['image_sha256'], 'system': protocol.SYSTEM, 'prompt': prompt,
            'answer': json.dumps(answer, separators=(',', ':'))}


def build(output, workers):
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Refusing to overwrite a training release')
    test_path = ROOT / 'artifacts/go_mllm_bench_v1/records.jsonl'
    diag_path = ROOT / 'artifacts/diagnostic_dev12_20260906/records.jsonl'
    excluded = list(iter_jsonl(test_path)) + list(iter_jsonl(diag_path))
    games, states = {r['game_id'] for r in excluded}, {state(r) for r in excluded}
    val_source = ROOT / 'artifacts/benchmark_v0/static_dev.jsonl'
    train_source = ROOT / 'data/human-training-100k/records.jsonl'
    with ProcessPoolExecutor(max_workers=workers) as pool:
        val, val_images, val_rejected, val_counts = select(list(iter_jsonl(val_source)),
            val_source.parent, 120, games, states, pool, 'validation-only', quotas=20)
        training_candidates = [r for r in iter_jsonl(train_source) if r['split'] == 'train']
        train, train_images, train_rejected, train_counts = select(training_candidates,
            train_source.parent, 2000, games, states, pool, 'train-only')
    validation_games = {r['game_id'] for r in val}
    validation_states = {state(r) for r in val}
    checked_sources = {}
    for source in sorted((ROOT / 'data').glob('*/records.jsonl')):
        count = 0
        for row in iter_jsonl(source):
            if row.get('split') != 'train':
                continue
            count += 1
            if row['game_id'] in validation_games or state(row) in validation_states:
                raise ValueError('Validation intersects a source training game/D4 state')
        checked_sources[source.parent.name] = {'rows': count, 'sha256': sha256_file(source)}
    out.mkdir(parents=True); (out / 'media').mkdir(); (out / 'validation').mkdir()
    for record, image in zip(train + val, train_images + val_images):
        shutil.copy2(image, out / record['image_path'])
    write_jsonl(out / 'train_records.jsonl', train)
    write_jsonl(out / 'validation/records.jsonl', [dict(r, image_path='../' + r['image_path']) for r in val])
    engine = [annotation(r, 'katago') for r in train]
    board = [annotation(r, 'board') for r in train]
    arms = {'B1E': engine, 'B1U': engine + engine, 'B2': board,
            'B3': [a for pair in zip(engine, board) for a in pair]}
    for arm, rows in arms.items():
        write_jsonl(out / (arm + '.jsonl'), rows)
    manifest = {'role': 'controlled-training pilot; not a new paper test',
        'train_games': 2000, 'validation_games': 120, 'seed': 42,
        'selection': 'seeded SHA order; one position/game; validation20 per phase/side; no output selection',
        'train_phase_side': train_counts, 'validation_phase_side': val_counts,
        'excluded_benchmark_games': 300, 'excluded_diagnostic_games': 12,
        'benchmark_records_sha256': sha256_file(test_path), 'diagnostic_records_sha256': sha256_file(diag_path),
        'source_training_audit': checked_sources, 'overlap_game_or_d4': 0,
        'validation_source_sha256': sha256_file(val_source),
        'audit_rejections': {'validation': val_rejected, 'train': train_rejected},
        'annotations': {arm: {'examples': len(rows), 'sha256': sha256_file(out / (arm + '.jsonl'))}
                        for arm, rows in arms.items()},
        'train_records_sha256': sha256_file(out / 'train_records.jsonl'),
        'validation_records_sha256': sha256_file(out / 'validation/records.jsonl'),
        'builder_sha256': sha256_file(__file__),
        'protocol_sha256': sha256_file(ROOT / 'src/go_mllm_bench/protocol_v02.py'),
        'training_prompt': 'exact frozen system/user prompt; image only; assistant JSON ground truth',
        'controls': 'B1E matches engine exposure; B1U duplicates engine rows to match B3 updates, NOT tokens',
        'test_policy': 'No test evaluation in this pilot. Fixed final one-epoch checkpoints, no test selection.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'validation/manifest.json').write_text(json.dumps({'role': 'validation-only', 'records': 120,
        'records_sha256': manifest['validation_records_sha256'],
        'parent_manifest_sha256': sha256_file(out / 'manifest.json')}, indent=2) + '\n')
    print(json.dumps({'release': str(out), 'manifest_sha256': sha256_file(out / 'manifest.json')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args(); build(args.output, args.workers)
