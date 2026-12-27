#!/usr/bin/env python3
"""Bounded fixed-adapter inference; all labels stay outside the worker bundle."""
import argparse
import fcntl
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from confirmation_precompute import messages_for, validate_item, save_json, now
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl, sha256_file


def validate_requests(bundle, plan):
    if sha256_file(bundle/'requests.jsonl') != plan['requests_sha256']:
        raise ValueError('Frozen requests changed')
    requests = list(iter_jsonl(bundle/'requests.jsonl'))
    identities = {(r['position_id'], r['task'], r['modality']) for r in requests}
    if len(requests) != 2400 or len(identities) != 2400 or len({r['game_id'] for r in requests}) != 300:
        raise ValueError('Expected exactly300 games and2400 unique requests')
    if Counter(r['task']+':'+r['modality'] for r in requests) != Counter({cell: 300 for cell in protocol.CELLS}):
        raise ValueError('Wrong cell coverage')
    for item in requests:
        validate_item(item, bundle)
    return requests


def validate_predictions(rows, requests):
    expected = {(r['position_id'], r['task'], r['modality']): r for r in requests}
    seen = set()
    for row in rows:
        key = (row['position_id'], row['task'], row['modality'])
        if key in seen or key not in expected:
            raise ValueError('Duplicate or foreign prediction')
        for field in ('prompt_sha256', 'image_sha256'):
            if row[field] != expected[key][field]:
                raise ValueError('Prediction/input fingerprint drift')
        if row.get('error') or not isinstance(row.get('response'), str):
            raise ValueError('An existing compute error needs explicit audit, not automatic retry')
        seen.add(key)
    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--key', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    bundle = args.bundle.resolve(); root = Path(__file__).resolve().parents[1]
    plan = json.loads((bundle/'manifest.json').read_text())
    if args.key not in plan['entries'] or not args.key.endswith(':seed42'):
        raise ValueError('Unapproved checkpoint')
    for name, digest in plan['code_sha256'].items():
        if sha256_file(root/name) != digest:
            raise ValueError('Snapshot code drift: '+name)
    requests = validate_requests(bundle, plan)
    entry = plan['entries'][args.key]; checkpoint = Path(entry['checkpoint']); model_path = Path(plan['model'])
    for parent, files in ((checkpoint, entry['artifact_sha256']), (model_path, plan['model_files_sha256'])):
        for name, digest in files.items():
            if sha256_file(parent/name) != digest:
                raise ValueError('Checkpoint/model artifact drift: '+name)
    out = Path(entry['output'])
    if out.exists() and not args.resume:
        raise ValueError('Output exists; inspect before explicitly resuming missing requests')
    import torch
    import transformers
    import peft
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    if not torch.cuda.is_available() or transformers.__version__ != plan['required_transformers'] or torch.__version__ != plan['required_torch']:
        raise ValueError('Requires original CUDA/torch/transformers environment')
    torch.set_num_threads(4)
    model = AutoModelForImageTextToText.from_pretrained(model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa')
    model = PeftModel.from_pretrained(model, checkpoint/'adapter', is_trainable=False)
    model.eval(); model.config.use_cache = True
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, **plan['processor_args'])
    out.mkdir(parents=True, exist_ok=True)
    guard = (out/'.writer.lock').open('a')
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    fingerprint = {'plan_sha256': sha256_file(bundle/'manifest.json'), 'key': args.key,
        'benchmark_manifest_sha256': plan['benchmark_manifest_sha256'], 'requests_sha256': plan['requests_sha256'],
        'adapter_sha256': entry['artifact_sha256']['adapter/adapter_model.safetensors'],
        'runner_sha256': sha256_file(__file__), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'peft': peft.__version__, 'processor_args': plan['processor_args'], 'attention': 'sdpa', 'dtype': 'bfloat16',
        'do_sample': False, 'max_new_tokens': protocol.BUDGETS}
    if (out/'run.json').exists():
        meta = json.loads((out/'run.json').read_text())
        if meta['fingerprint'] != fingerprint:
            raise ValueError('Resume configuration drift')
    else:
        meta = {'created_utc': now(), 'fingerprint': fingerprint, 'role': 'frozen300 formal test; not120 development',
            'expected_requests': 2400, 'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda}
    rows = list(iter_jsonl(out/'predictions.jsonl')) if (out/'predictions.jsonl').exists() else []
    done = validate_predictions(rows, requests)
    meta['status'] = 'running'; save_json(out/'run.json', meta)
    print(json.dumps(meta), flush=True)
    with (out/'predictions.jsonl').open('a') as handle:
        for item in requests:
            identity = (item['position_id'], item['task'], item['modality'])
            if identity in done:
                continue
            started = time.perf_counter()
            row = {k: item[k] for k in ('position_id', 'game_id', 'task', 'modality', 'prompt_sha256', 'image_sha256')}
            row['cell'] = item['task'] + ':' + item['modality']
            try:
                inputs = processor.apply_chat_template(messages_for(item, bundle), tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors='pt', enable_thinking=False).to(model.device)
                inputs.pop('token_type_ids', None)
                length = inputs['input_ids'].shape[-1]
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False, max_new_tokens=item['max_new_tokens'])
                answer = output[0, length:]
                row.update(response=processor.decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                    input_tokens=int(length), output_tokens=int(answer.numel()),
                    finish_reason='length' if answer.numel() >= item['max_new_tokens'] else 'stop')
            except Exception as exc:
                row.update(response=None, error=type(exc).__name__ + ': ' + str(exc))
            row['latency_seconds'] = time.perf_counter()-started
            handle.write(json.dumps(row, allow_nan=False)+'\n'); handle.flush(); rows.append(row)
            progress = {'key': args.key, 'completed': len(rows), 'target': 2400, 'last_cell': row['cell'], 'utc': now()}
            save_json(out/'progress.json', progress)
            if row.get('error'):
                meta.update(status='failed-preserve-output', error=row['error']); save_json(out/'run.json', meta)
                raise RuntimeError('Inference failed; no automatic retry')
            if len(rows) % 40 == 0:
                print(json.dumps(progress), flush=True)
    assert len(validate_predictions(rows, requests)) == 2400
    meta.update(status='complete', completed_utc=now(), predictions_sha256=sha256_file(out/'predictions.jsonl'))
    save_json(out/'run.json', meta)
    (out/'.test300_succeeded').write_text('2400 fixed responses retained; independent scoring required\n')
    print(json.dumps({'key': args.key, 'status': 'complete', 'requests': len(rows)}), flush=True)


if __name__ == '__main__':
    main()
