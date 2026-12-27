#!/usr/bin/env python3
"""Immutable nested20k release, three fixed seeds and five supervision controls."""
import argparse
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from build_training_pilot import ROOT, annotation, select, state
from go_mllm_bench.utils import iter_jsonl, sha256_file, write_jsonl

RUNTIME = Path(os.environ.get('GO_MLLM_RUNTIME', str(ROOT / 'runtime')))


def closest_token_prefix(rows, counts, target):
    """Repeat a fixed row order; take the whole-example prefix closest to target."""
    if not rows or len(rows) != len(counts) or min(counts) <= 0 or target <= 0:
        raise ValueError('Positive counts and target required')
    selected = []; total = 0; i = 0
    while total < target:
        j = i % len(rows); count = counts[j]
        if total + count > target and target - total <= total + count - target:
            break
        selected.append(rows[j]); total += count; i += 1
    return selected, total


def build(output, workers):
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Refusing to overwrite a scale release')
    old = ROOT / 'artifacts/training_scale8k_v1_20260906'
    old_info = json.loads((old / 'manifest.json').read_text())
    if sha256_file(old / 'manifest.json') != 'f3e7eafdf3bfa8b5ff75efb7449259afbecb24e2a08bd4046aa7d33c3abf281e':
        raise ValueError('Changed pilot release')
    train = list(iter_jsonl(old / 'train_records.jsonl'))
    if sha256_file(old / 'train_records.jsonl') != old_info['train_records_sha256']:
        raise ValueError('Changed original8k')
    source_audit = old_info['source_training_audit_reused_after_hash_verification']
    for corpus, info in source_audit.items():
        if sha256_file(ROOT / 'data' / corpus / 'records.jsonl') != info['sha256']:
            raise ValueError('Source changed; repeat global leakage audit')
    forbidden_files = [ROOT / 'artifacts/go_mllm_bench_v1/records.jsonl',
        ROOT / 'artifacts/diagnostic_dev12_20260906/records.jsonl', old / 'validation/records.jsonl',
        ROOT / 'artifacts/tracking_pilot6_v1_20260906/records.jsonl']
    forbidden = [r for p in forbidden_files for r in iter_jsonl(p)]
    fg = {r['game_id'] for r in forbidden}; fs = {state(r) for r in forbidden}
    if any(r['game_id'] in fg or state(r) in fs for r in train):
        raise ValueError('Pilot overlaps a protected cohort')
    games = fg | {r['game_id'] for r in train}; states = fs | {state(r) for r in train}
    source = ROOT / 'data/human-training-100k/records.jsonl'
    candidates = [r for r in iter_jsonl(source) if r.get('split') == 'train']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        extra, media, rejected, counts = select(candidates, source.parent, 12000,
            games, states, pool, 'train-only')
    train += extra
    from transformers import AutoTokenizer
    model_path = ROOT / 'models/Qwen3-VL-4B-Instruct'
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokens = lambda row: len(tokenizer.encode(row['answer'] + '<|im_end|>\n', add_special_tokens=False))
    # Validate this CPU suffix-count method against every actual native GPU label span.
    for arm in ('B1E', 'B2'):
        actual = {r['id']: r['supervised_tokens'] for r in iter_jsonl(
            RUNTIME / 'checkpoints/pilot2k_v1_0906' / arm / 'token_audit.jsonl')}
        for row in iter_jsonl(ROOT / 'artifacts/training_pilot_2k_v1_20260906' / (arm + '.jsonl')):
            if tokens(row) != actual[row['id']]:
                raise ValueError('Suffix estimate differs from full native supervision')
    engine = [annotation(r, 'katago') for r in train]; board = [annotation(r, 'board') for r in train]
    for row in engine + board:
        row['expected_supervised_tokens'] = tokens(row)
    target = sum(r['expected_supervised_tokens'] for r in engine + board)
    token_arm, matched = closest_token_prefix(engine, [r['expected_supervised_tokens'] for r in engine], target)
    if len({r['position_id'] for r in token_arm}) != 20000:
        raise ValueError('Token control must expose every engine example')
    arms = {'B1E': engine, 'B1U': engine + engine, 'B2': board,
        'B3': [a for pair in zip(engine, board) for a in pair], 'B1T': token_arm}
    out.mkdir(parents=True); (out / 'media').mkdir()
    shutil.copytree(old / 'validation', out / 'validation')
    for row in list(iter_jsonl(old / 'train_records.jsonl')):
        shutil.copy2(old / row['image_path'], out / row['image_path'])
    for row in iter_jsonl(old / 'validation/records.jsonl'):
        image = (old / 'validation' / row['image_path']).resolve()
        shutil.copy2(image, out / 'media' / image.name)
    for row, image in zip(extra, media):
        shutil.copy2(image, out / row['image_path'])
    write_jsonl(out / 'train_records.jsonl', train)
    for arm, rows in arms.items():
        write_jsonl(out / (arm + '.jsonl'), rows)
    configs = {}
    for seed in (42, 43, 44):
        config = json.loads((ROOT / 'configs/training_scale8k_v1_20260906.json').read_text())
        config.update(role='nested20k three-seed controlled development study', seed=seed,
            train_positions=20000, scaling='Authorized20k seeds42/43/44 only; no80k automatic sweep',
            diagnostics='Same12-game208-request native prompt/image dependence panel after tracking')
        name = f'config_seed{seed}.json'
        (out / name).write_text(json.dumps(config, indent=2) + '\n')
        configs[str(seed)] = {'file': name, 'sha256': sha256_file(out / name)}
    manifest = {'role': 'nested20k three-seed development scaling, not a final test', 'selection_seed': 42,
        'training_seeds': [42, 43, 44], 'configs': configs,
        'train_games': 20000, 'validation_games': 120, 'original8k_preserved_exactly': True,
        'parent_manifest_sha256': sha256_file(old / 'manifest.json'),
        'train_records_sha256': sha256_file(out / 'train_records.jsonl'),
        'validation_records_sha256': sha256_file(out / 'validation/records.jsonl'),
        'protected_cohorts_sha256': [sha256_file(p) for p in forbidden_files],
        'protected_games': len(fg), 'game_and_d4_overlap': 0,
        'source_training_audit_reused_after_hash_verification': source_audit,
        'additional12000_rejections': rejected,
        'train_phase_side': dict(Counter(r['phase_side'] for r in train)),
        'annotations': {arm: {'examples': len(rows), 'sha256': sha256_file(out / (arm + '.jsonl')),
            'supervised_tokens': sum(r['expected_supervised_tokens'] for r in rows),
            'unique_positions': len({r['position_id'] for r in rows})} for arm, rows in arms.items()},
        'token_matching': {'B3_target': target, 'B1T_actual': matched, 'residual': matched - target,
            'method': 'closest whole-example prefix of repeated frozen engine order; not matched updates',
            'suffix_method_verified_against_native_gpu_rows': 4000,
            'runtime_policy': 'every unique sample must also pass full native processor token-count equality'},
        'tokenizer_sha256': {f: sha256_file(model_path / f) for f in
            ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.json')},
        'builder_sha256': sha256_file(__file__),
        'dependency_sha256': {f: sha256_file(ROOT / f) for f in
            ('scripts/build_training_pilot.py', 'scripts/build_frozen_static.py', 'src/go_mllm_bench/protocol_v02.py')},
        'evaluation': 'reuse B0; fixed final epoch on SAME120 validation and disjoint6-game tracking; never300',
        'qualification': 'Three fixed seeds, pilot-informed development. B1T matches label tokens approximately, not gradients or compute.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'release': str(out), 'manifest_sha256': sha256_file(out / 'manifest.json'),
                      'annotations': manifest['annotations'], 'token_matching': manifest['token_matching']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args(); build(args.output, args.workers)
