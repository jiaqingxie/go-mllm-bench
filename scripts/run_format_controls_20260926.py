#!/usr/bin/env python3
"""Matched raw/syntax tracking and full/example-free single-move static controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from experiments.format_controls_20260926 import FormatPolicy, STATIC_ARMS, static_prompt
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl, sha256_file
from run_tracking_pilot import update_prompt


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def append(path, value):
    with path.open('a') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n')
        f.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--release', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--model-key', required=True)
    p.add_argument('--stage', choices=['smoke', 'full'], required=True)
    a = p.parse_args()
    release, out = a.release.resolve(), a.output.resolve()
    plan = json.loads((release / 'manifest.json').read_text())
    for name, digest in plan['files_sha256'].items():
        assert sha256_file(release / name) == digest, name
    config = plan['models'][a.model_key]
    signature = {'release_sha256': sha256_file(release / 'manifest.json'), 'model_key': a.model_key,
                 'runner_sha256': sha256_file(__file__), 'stage': a.stage}
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'signature.json').exists():
        assert json.loads((out / 'signature.json').read_text()) == signature, 'Resume drift'
    else:
        save(out / 'signature.json', signature)
    previous = list(iter_jsonl(out / 'predictions.jsonl')) if (out / 'predictions.jsonl').exists() else []
    done = {r['request_id']: r for r in previous}
    assert len(done) == len(previous)
    assert not any(r.get('error') for r in previous), 'Persisted error requires explicit reconciliation'
    policy = FormatPolicy(plan['base_model'], config['adapter'], config['adapter_sha256'])
    save(out / 'run.json', {**signature, 'status': 'running', 'policy': policy.meta, 'plan': plan['design']})
    if a.stage == 'smoke':
        record = next(iter_jsonl(release / 'diagnostic/records.jsonl'))
        text, image = protocol.prompt(record, 'board', 'image', release / 'diagnostic')
        row = policy.answer(text, image, max_tokens=1024, syntax=True)
        append(out / 'smoke.jsonl', row)
        assert protocol.valid_schema(protocol.parse(row['response']), 'board')
        text, image = static_prompt(record, 'image', release / 'diagnostic', 'move_only_no_example')
        append(out / 'smoke.jsonl', policy.answer(text, image, max_tokens=512))
        (out / '.succeeded').write_text('Engineering smoke; not a scored result\n')
        save(out / 'run.json', {**signature, 'status': 'complete', 'policy': policy.meta})
        return

    target = 2820
    def generate(request_id, record, study, arm, text, image, budget, **extra):
        if request_id in done:
            assert done[request_id]['prompt'] == text
            return done[request_id]
        base = {'request_id': request_id, 'position_id': record['position_id'], 'game_id': record['game_id'],
                'study': study, 'arm': arm, 'prompt': text, 'max_tokens': budget, **extra}
        started = time.perf_counter()
        try:
            row = {**base, **policy.answer(text, image, max_tokens=budget, syntax=arm == 'syntax')}
        except Exception as e:
            append(out / 'predictions.jsonl', {**base, 'error': type(e).__name__ + ': ' + str(e),
                   'response': None, 'latency_seconds': time.perf_counter() - started})
            raise
        append(out / 'predictions.jsonl', row)
        done[request_id] = row
        progress = {'completed': len(done), 'target': target, 'study': study, 'arm': arm,
                    'model': a.model_key, 'latest_seconds': row['latency_seconds']}
        save(out / 'progress.json', progress)
        print(json.dumps(progress), flush=True)
        return row

    games = defaultdict(list)
    for row in iter_jsonl(release / 'tracking/records.jsonl'):
        games[row['game_id']].append(row)
    assert len(games) == 6 and all(len(f) == 11 for f in games.values())
    for frames in games.values():
        for step in range(1, len(frames)):
            record = frames[step]
            text = update_prompt(frames[step - 1], record, None, oracle=True)
            pairs = [generate(f'tracking:{record["position_id"]}:{arm}', record, 'tracking', arm,
                              text, None, 1024, step=step) for arm in ('raw', 'syntax')]
            assert pairs[0]['input_tensor_sha256'] == pairs[1]['input_tensor_sha256']
    records = list(iter_jsonl(release / 'static/records.jsonl'))
    assert len(records) == len({r['game_id'] for r in records}) == 300
    for record in records:
        for modality in ('image', 'board_text', 'sgf'):
            for arm in STATIC_ARMS:
                text, image = static_prompt(record, modality, release / 'static', arm)
                generate(f'static:{record["position_id"]}:{modality}:{arm}', record, 'static', arm,
                         text, image, 512, modality=modality)
    assert len(done) == target
    save(out / 'run.json', {**signature, 'status': 'complete', 'policy': policy.meta,
         'predictions_sha256': sha256_file(out / 'predictions.jsonl'), 'requests': len(done)})
    (out / '.succeeded').write_text('2820 outputs; no training, legality masks, or answer-quality retries\n')


if __name__ == '__main__':
    main()
