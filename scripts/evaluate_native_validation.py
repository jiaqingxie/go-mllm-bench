#!/usr/bin/env python3
"""Evaluate a fixed final adapter or B0 on the separate 120-game validation pool."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl, sha256_file
import report_scoring_v02 as scoring


def main():
    p = argparse.ArgumentParser()
    for name in ('release', 'model', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--adapter'); args = p.parse_args()
    release, model_path, out = (Path(s).resolve() for s in (args.release, args.model, args.output))
    info = json.loads((release / 'manifest.json').read_text())
    if info['role'] != 'validation-only' or info['records'] != 120:
        raise ValueError('Only the disjoint 120-game validation release is accepted')
    if sha256_file(release / 'records.jsonl') != info['records_sha256'] or out.exists():
        raise ValueError('Modified inputs or existing output')
    records = list(iter_jsonl(release / 'records.jsonl'))
    for r in records:
        if sha256_file(release / r['image_path']) != r['image_sha256']:
            raise ValueError('Image hash mismatch')
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa')
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval(); model.config.use_cache = True
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
        min_pixels=200704, max_pixels=802816)
    out.mkdir(parents=True)
    meta = {'role': 'validation-only; not primary benchmark', 'status': 'running', 'records': 120,
        'requests': 960, 'adapter_sha256': sha256_file(Path(args.adapter) / 'adapter_model.safetensors') if args.adapter else None,
        'records_sha256': info['records_sha256'], 'runner_sha256': sha256_file(__file__),
        'weight_sha256': {f.name: sha256_file(f) for f in sorted(model_path.glob('*.safetensors'))},
        'processor_args': {'min_pixels': 200704, 'max_pixels': 802816},
        'attention': 'sdpa', 'dtype': 'bfloat16', 'do_sample': False, 'max_new_tokens': protocol.BUDGETS,
        'torch': torch.__version__, 'transformers': transformers.__version__}
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    results = []
    with (out / 'predictions.jsonl').open('x') as handle:
        for record in records:
            for cell in protocol.CELLS:
                task, modality = cell.split(':'); text, image = protocol.prompt(record, task, modality, release)
                content = ([{'type': 'image', 'image': str(image)}] if image else []) + [{'type': 'text', 'text': text}]
                turns = [{'role': 'system', 'content': [{'type': 'text', 'text': protocol.SYSTEM}]},
                         {'role': 'user', 'content': content}]
                start = time.perf_counter()
                inputs = processor.apply_chat_template(turns, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors='pt', enable_thinking=False).to(model.device)
                inputs.pop('token_type_ids', None)
                length = inputs['input_ids'].shape[1]
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False, max_new_tokens=protocol.BUDGETS[task])
                answer = output[0, length:]
                row = {'position_id': record['position_id'], 'cell': cell, 'task': task, 'modality': modality,
                    'response': processor.decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                    'input_tokens': int(length), 'output_tokens': int(answer.numel()),
                    'finish_reason': 'length' if answer.numel() >= protocol.BUDGETS[task] else 'stop',
                    'prompt_sha256': hashlib.sha256((protocol.SYSTEM + '\n' + text).encode()).hexdigest(),
                    'image_sha256': record['image_sha256'] if image else None,
                    'latency_seconds': time.perf_counter() - start}
                handle.write(json.dumps(row) + '\n'); handle.flush(); results.append(row)
                progress = {'completed': len(results), 'target': 960, 'last_cell': cell}
                (out / 'progress.json').write_text(json.dumps(progress) + '\n')
                if len(results) % 8 == 0:
                    print(json.dumps(progress), flush=True)
    summary = {cell: scoring.score(records, [r for r in results if r['cell'] == cell], cell.split(':')[0])
               for cell in protocol.CELLS}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    meta['status'] = 'complete'; (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    (out / '.validation_succeeded').write_text('960 predictions; all outputs retained\n')


if __name__ == '__main__':
    main()
