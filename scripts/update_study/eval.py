#!/usr/bin/env python3
"""Independent reload and matched raw/syntax oracle-board transition evaluation."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

from common import (append_jsonl, data_path, digest_text, fingerprint, load_rows, logger_for,
                    make_prompt, manifest_receipt, original_tracking_rows, score_one, sha256_file, summarize, utc, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--eval-file', default='update_validation.jsonl')
    p.add_argument('--original-tracking', action='store_true')
    p.add_argument('--checkpoint-dir', required=True, help='Adapter/checkpoint directory, or literal none for frozen base')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--cluster-key', choices=['source_game_id', 'parent_scenario_id'], default='source_game_id')
    a = p.parse_args()
    path = data_path(a.data_dir, a.eval_file)
    receipt = None if a.original_tracking else manifest_receipt(path, required=True)
    rows = original_tracking_rows(path) if a.original_tracking else load_rows(path)
    if a.limit is not None:
        if a.limit <= 0:
            raise ValueError('--limit must be positive')
        rows = rows[:a.limit]
    if a.bootstrap < 0 or any(not r.get(a.cluster_key) for r in rows):
        raise ValueError('Invalid bootstrap count or missing requested cluster IDs')
    if a.output_dir.exists():
        raise ValueError('Existing output; no implicit overwrite or retry')
    a.output_dir.mkdir(parents=True)
    logger = logger_for(a.output_dir)
    adapter = None if a.checkpoint_dir == 'none' else Path(a.checkpoint_dir).resolve()
    if adapter and (adapter/'adapter').is_dir():
        adapter = adapter/'adapter'
    expected_hash = sha256_file(adapter/'adapter_model.safetensors') if adapter else None
    signature = dict(**fingerprint(), command=sys.argv, data_path=str(path), data_sha256=sha256_file(path),
                     model=str(a.model.resolve()), adapter=str(adapter) if adapter else None, dataset_receipt=receipt,
                     adapter_sha256=expected_hash, examples=len(rows), expected_requests=2*len(rows),
                     source_games=len({r['source_game_id'] for r in rows}), original_tracking=a.original_tracking,
                     cluster_key=a.cluster_key,
                     seed=a.seed, limit=a.limit, max_new_tokens=1024, do_sample=False,
                     previous_state='oracle', conditions=['raw', 'syntax'], cpu_affinity=sorted(os.sched_getaffinity(0)),
                     CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'), started_at=utc())
    write_json(a.output_dir/'run.json', {**signature, 'status': 'auditing'})
    for row in rows:
        append_jsonl(a.output_dir/'prompt_audit.jsonl', {'id':row['id'], 'source_game_id':row['source_game_id'],
            'prompt':make_prompt(row), 'prompt_text_sha256':digest_text(make_prompt(row)),
            'gap':len(row['moves']), 'rule_name':row.get('rule_name')})
    if a.dry_run:
        write_json(a.output_dir/'run.json', {**signature, 'status': 'dry-run-complete'})
        logger.info('CPU prompt audit complete: %s requests', 2*len(rows))
        return
    import torch
    import transformers
    import peft
    from transformers import set_seed
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Evaluation requires exactly one assigned visible GPU')
    if transformers.__version__ != '4.57.0' or peft.__version__ != '0.17.1':
        raise ValueError('Evaluation requires frozen Transformers 4.57.0 / PEFT 0.17.1')
    set_seed(a.seed)
    from experiments.format_controls_20260926 import FormatPolicy
    started = time.perf_counter()
    predictions = {'raw': [], 'syntax': []}
    policy = FormatPolicy(a.model, adapter, expected_hash)
    if type(policy.processor).__name__ != 'Qwen3VLProcessor':
        raise ValueError('Native Qwen3VLProcessor required')
    torch.cuda.reset_peak_memory_stats()
    write_json(a.output_dir/'run.json', {**signature, 'status':'running', 'policy':policy.meta})
    try:
        for index, row in enumerate(rows):
            text = make_prompt(row)
            pair = []
            for arm in ('raw', 'syntax'):
                base = dict(id=row['id'], source_game_id=row['source_game_id'],
                    parent_scenario_id=row.get('parent_scenario_id'), condition=arm, split=row.get('split'),
                    tags=row.get('tags', []), gap=len(row['moves']), rule_name=row.get('rule_name'))
                try:
                    answer = policy.answer(text, None, max_tokens=1024, syntax=arm == 'syntax')
                    result = {**base, **answer, 'metrics':score_one(row, answer['response'])}
                except Exception as error:
                    append_jsonl(a.output_dir/'predictions.jsonl', {**base, 'response':None,
                        'error':f'{type(error).__name__}: {error}', 'timestamp':utc()})
                    raise
                append_jsonl(a.output_dir/'predictions.jsonl', result)
                predictions[arm].append(result)
                pair.append(result)
            if pair[0]['input_tensor_sha256'] != pair[1]['input_tensor_sha256']:
                raise ValueError('Raw/syntax input tensors differ')
            write_json(a.output_dir/'progress.json', dict(completed=2*(index+1), target=2*len(rows), timestamp=utc()))
            logger.info('paired transition %s/%s, id=%s raw=%s syntax=%s', index+1, len(rows), row['id'], pair[0]['metrics']['exact'], pair[1]['metrics']['exact'])
        summaries = {arm:summarize(rows, values, a.bootstrap, cluster_key=a.cluster_key) for arm, values in predictions.items()}
        # Explicit source-game paired bootstrap for the syntax minus raw contrast.
        from collections import defaultdict
        differences = defaultdict(list)
        for raw, syntax in zip(predictions['raw'], predictions['syntax']):
            differences[raw[a.cluster_key]].append(syntax['metrics']['exact']-raw['metrics']['exact'])
        groups = list(differences.values())
        rng = random.Random(20261112)
        boot = []
        for _ in range(a.bootstrap):
            values = [v for _ in groups for v in rng.choice(groups)]
            boot.append(sum(values)/len(values))
        boot.sort()
        contrast = {'syntax_minus_raw_exact': summaries['syntax']['exact']-summaries['raw']['exact'],
            'game_cluster_bootstrap_95ci':[boot[int(.025*(len(boot)-1))], boot[int(.975*(len(boot)-1))]] if boot else None}
        write_json(a.output_dir/'scores.json', {'conditions':summaries, 'paired_contrast':contrast,
            'invalid_handling':'all invalid or missing predictions receive zero unconditional accuracy',
            'capture_metric':'net removals of stones present in previous board; not all intermediate capture events'})
        write_json(a.output_dir/'run.json', {**signature, 'status':'complete', 'completed_at':utc(),
            'policy':policy.meta, 'requests':sum(map(len,predictions.values())),
            'predictions_sha256':sha256_file(a.output_dir/'predictions.jsonl'),
            'runtime_seconds':time.perf_counter()-started, 'max_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
            'max_gpu_reserved_bytes':torch.cuda.max_memory_reserved(), 'independent_reload':True})
    except BaseException as error:
        write_json(a.output_dir/'partial_scores.json', {arm:summarize(rows, values, 0, cluster_key=a.cluster_key) for arm,values in predictions.items()})
        write_json(a.output_dir/'run.json', {**signature, 'status':'failed', 'error':f'{type(error).__name__}: {error}',
            'completed_at':utc(), 'requests':sum(map(len,predictions.values()))})
        logger.exception('Evaluation failed; errors and all planned denominators retained')
        raise


if __name__ == '__main__':
    main()
