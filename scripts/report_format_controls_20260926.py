#!/usr/bin/env python3
"""Audit and score the frozen format controls, keeping strict and diagnostic scores separate."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.format_controls_20260926 import STATIC_ARMS, static_prompt
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.metrics import normalize_move
from go_mllm_bench.utils import iter_jsonl, sha256_file
import report_scoring_v02 as scoring
from run_tracking_pilot import update_prompt


def tracking_score(previous, truth, response):
    obj = protocol.parse(response)
    valid = protocol.valid_schema(obj, 'board')
    board = obj['board'] if valid else None
    changed = [(r, c) for r in range(19) for c in range(19) if previous[r][c] != truth[r][c]]
    return {'examples': 1, 'parse': int(obj is not None), 'schema': int(valid),
            'exact': int(board == truth), 'copy_previous': int(board == previous),
            'cells': 361, 'cell_correct': sum(board is not None and board[r][c] == truth[r][c] for r in range(19) for c in range(19)),
            'changed': len(changed), 'changed_correct': sum(board is not None and board[r][c] == truth[r][c] for r, c in changed)}


def static_score(ref, response, arm):
    obj = protocol.parse(response)
    move = normalize_move(obj.get('best_move')) if obj else None
    valid = scoring.valid_schema(obj, 'katago') if arm == 'full_json' else obj is not None and set(obj) == {'best_move'} and move is not None
    target = ref['target']
    hit = move is not None and move in target['top_moves'][:5]
    best = move is not None and move == target['best_move']
    legal = move is not None and move in ref['legal_moves']
    return {'examples': 1, 'parse': int(obj is not None), 'schema': int(valid), 'coordinate': int(move is not None),
            'teacher_hit5_strict': int(valid and hit), 'teacher_hit1_strict': int(valid and best),
            'legal_strict': int(valid and legal), 'teacher_hit5_best_field': int(hit),
            'teacher_hit1_best_field': int(best), 'legal_best_field': int(legal)}


def sum_counts(rows):
    return {k: int(sum(r[k] for r in rows)) for k in rows[0]}


def paired(left, right, denominator):
    a, b, den = (np.array(x, dtype=float) for x in (left, right, denominator))
    ix = np.random.default_rng(20260926).integers(0, len(den), (10000, len(den)))
    samples = (a[ix].sum(1) - b[ix].sum(1)) / den[ix].sum(1)
    return {'difference': float((a.sum() - b.sum()) / den.sum()),
            'game_cluster_bootstrap95': np.quantile(samples, [.025, .975]).tolist(), 'independent_games': len(den)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.release / 'manifest.json').read_text())
    for name, digest in plan['files_sha256'].items():
        assert sha256_file(a.release / name) == digest, name
    static = list(iter_jsonl(a.release / 'static/records.jsonl'))
    frames = list(iter_jsonl(a.release / 'tracking/records.jsonl'))
    games = defaultdict(list)
    for r in frames:
        games[r['game_id']].append(r)
    report = {'design': plan['design'], 'release_sha256': sha256_file(a.release / 'manifest.json'),
              'reporter_sha256': sha256_file(__file__), 'models': {}}
    lines = ['# Format-control follow-up: accepted results', '',
             'Frozen existing development-exposed cohorts; seed-42 checkpoints; no retraining.', '',
             '| Model | Tracking arm | Valid /60 | Exact /60 | Changed /233 | Copy previous /60 |',
             '|---|---|---:|---:|---:|---:|']
    for name, model in plan['models'].items():
        run = a.runs / (name + '_full')
        meta = json.loads((run / 'run.json').read_text())
        assert meta['status'] == 'complete' and (run / '.succeeded').exists()
        assert meta['release_sha256'] == report['release_sha256']
        assert meta['predictions_sha256'] == sha256_file(run / 'predictions.jsonl')
        assert meta['policy']['adapter_sha256'] == model['adapter_sha256']
        rows = list(iter_jsonl(run / 'predictions.jsonl'))
        lookup = {r['request_id']: r for r in rows}
        assert len(rows) == len(lookup) == 2820 and not any(r.get('error') for r in rows)
        checked = set()
        def check(rid, ref, prompt, image, budget):
            row = lookup[rid]
            assert row['game_id'] == ref['game_id'] and row['position_id'] == ref['position_id']
            assert row['prompt'] == prompt and row['max_tokens'] == budget
            assert row['prompt_sha256'] == hashlib.sha256((protocol.SYSTEM + '\n' + prompt).encode()).hexdigest()
            assert row['image_sha256'] == (sha256_file(image) if image else None)
            checked.add(rid)
            return row
        tracking = {arm: {} for arm in ('raw', 'syntax')}
        for gid, group in games.items():
            per = {arm: [] for arm in tracking}
            for step in range(1, 11):
                previous, ref = group[step - 1], group[step]
                prompt = update_prompt(previous, ref, None, oracle=True)
                pair = []
                for arm in tracking:
                    row = check(f'tracking:{ref["position_id"]}:{arm}', ref, prompt, None, 1024)
                    assert row['constraint'] == ('board_syntax_only' if arm == 'syntax' else 'none')
                    per[arm].append(tracking_score(previous['board'], ref['board'], row['response']))
                    pair.append(row)
                assert pair[0]['input_tensor_sha256'] == pair[1]['input_tensor_sha256']
            for arm in tracking:
                tracking[arm][gid] = sum_counts(per[arm])
        totals = {arm: sum_counts(list(group.values())) for arm, group in tracking.items()}
        assert all(c['examples'] == 60 and c['changed'] == 233 for c in totals.values())
        assert totals['syntax']['schema'] == 60
        contrasts = {}
        for endpoint, denominator in [('schema', 'examples'), ('exact', 'examples'), ('changed_correct', 'changed'), ('cell_correct', 'cells')]:
            contrasts[endpoint] = paired([tracking['syntax'][g][endpoint] for g in games],
                                         [tracking['raw'][g][endpoint] for g in games],
                                         [tracking['raw'][g][denominator] for g in games])
        static_rows, static_totals, static_contrasts = {}, {}, {}
        for modality in ('image', 'board_text', 'sgf'):
            vectors = {arm: [] for arm in STATIC_ARMS}
            for ref in static:
                for arm in STATIC_ARMS:
                    prompt, image = static_prompt(ref, modality, a.release / 'static', arm)
                    row = check(f'static:{ref["position_id"]}:{modality}:{arm}', ref, prompt, image, 512)
                    assert row['constraint'] == 'none'
                    vectors[arm].append(static_score(ref, row['response'], arm))
            static_rows[modality] = vectors
            static_totals[modality] = {arm: sum_counts(v) for arm, v in vectors.items()}
            for left, right in [('move_only_example', 'full_json'), ('move_only_no_example', 'move_only_example')]:
                static_contrasts[f'{modality}:{left}-minus-{right}'] = {
                    metric: paired([v[metric] for v in vectors[left]], [v[metric] for v in vectors[right]], [1] * 300)
                    for metric in ['schema', 'teacher_hit5_strict', 'teacher_hit5_best_field', 'legal_strict']}
        assert checked == set(lookup)
        result = {'tracking': totals, 'tracking_per_game': tracking, 'tracking_syntax_minus_raw': contrasts,
                  'static': static_totals, 'static_per_game': static_rows, 'static_contrasts': static_contrasts,
                  'source_sha256': {'run.json': sha256_file(run / 'run.json'), 'predictions.jsonl': sha256_file(run / 'predictions.jsonl')},
                  'usage': {'input_tokens': sum(r['input_tokens'] for r in rows),
                            'output_tokens': sum(r['output_tokens'] for r in rows),
                            'inference_seconds': sum(r['latency_seconds'] for r in rows)}}
        report['models'][name] = result
        for arm, c in totals.items():
            lines.append(f'| {name} | {arm} | {c["schema"]} | {c["exact"]} | {c["changed_correct"]} | {c["copy_previous"]} |')
    lines += ['', '| Model | Input | Contract | Valid /300 | Strict Hit@5 /300 | Best-field Hit@5 /300 | Legal /300 |',
              '|---|---|---|---:|---:|---:|---:|']
    for name, result in report['models'].items():
        for modality, arms in result['static'].items():
            for arm, c in arms.items():
                lines.append(f'| {name} | {modality} | {arm} | {c["schema"]} | {c["teacher_hit5_strict"]} | {c["teacher_hit5_best_field"]} | {c["legal_strict"]} |')
    lines += ['', 'Strict Hit@5 applies the required output contract. Best-field Hit@5 ignores other invalid T4 fields and is diagnostic only.',
              'Intervals resample source games: 300 static games or six tracking trajectories. No training-seed uncertainty or multiplicity adjustment.',
              'Syntax assistance enforces board shape, not correct occupancy, captures, legal moves, or teacher choices.']
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (a.output / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
