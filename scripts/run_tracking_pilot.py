#!/usr/bin/env python3
"""Native local state-tracking pilot; no teacher move access or real gameplay."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl, sha256_file
import report_scoring_v02 as scoring


def update_prompt(previous, current, previous_response, oracle=False):
    initial = json.dumps({'board': previous['board']}, separators=(',', ':')) if oracle else previous_response
    observed = current['observed_moves_since_previous']
    text = ('Update a carried 19x19 Go board after the following ordered observed moves. '
        'GTP columns left-to-right: ABCDEFGHJKLMNOPQRST; rows bottom-to-top: 1 to 19. '
        'Rules: tromp-taylor, positional superko, area scoring, multi-stone self-capture allowed. '
        'Apply placements and all captures. Do not choose a move.\n'
        + ('Verified previous board:\n' if oracle else 'Your previous board report (may contain errors):\n')
        + str(initial) + '\nObserved moves in order: ' + ', '.join(m['side'] + ' ' + m['move'] for m in observed)
        + '. Side to play after all moves: ' + current['to_play'] + '.\n'
        'Return the updated board as JSON with exactly one key board, containing exactly19 strings '
        'of19 characters, top-to-bottom; B=black, W=white, .=empty. No other keys or commentary.')
    return text


def main():
    p = argparse.ArgumentParser()
    for name in ('release', 'model', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--adapter'); p.add_argument('--dry-run', action='store_true'); args = p.parse_args()
    release, model_path, out = (Path(s).resolve() for s in (args.release, args.model, args.output))
    info = json.loads((release / 'manifest.json').read_text())
    if info['games'] != 6 or info['requests_per_model'] != 306:
        raise ValueError('Unreviewed tracking release')
    if info['records_sha256'] != sha256_file(release / 'records.jsonl'):
        raise ValueError('Modified tracking records')
    records = list(iter_jsonl(release / 'records.jsonl')); games = defaultdict(list)
    for record in records:
        if sha256_file(release / record['image_path']) != record['image_sha256']:
            raise ValueError('Modified tracking media')
        games[record['game_id']].append(record)
    if len(games) != 6 or any(len(v) != 11 for v in games.values()):
        raise ValueError('Incomplete trajectories')
    if args.dry_run:
        print(json.dumps({'games': 6, 'requests': 306, 'conditions': info['conditions']})); return
    if out.exists():
        raise ValueError('Existing output; no implicit retry/overwrite')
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
    meta = {'role': info['role'], 'status': 'running', 'model': model_path.name,
        'adapter_sha256': sha256_file(Path(args.adapter) / 'adapter_model.safetensors') if args.adapter else None,
        'manifest_sha256': sha256_file(release / 'manifest.json'), 'runner_sha256': sha256_file(__file__),
        'weight_sha256': {f.name: sha256_file(f) for f in sorted(model_path.glob('*.safetensors'))},
        'max_new_tokens': 1024, 'do_sample': False, 'attention': 'sdpa', 'dtype': 'bfloat16',
        'processor_args': {'min_pixels': 200704, 'max_pixels': 802816},
        'transformers': transformers.__version__, 'torch': torch.__version__,
        'requests': 306, 'conditions': info['conditions']}
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    results = []

    def generate(record, condition, text, image, step, oracle=False, previous_response=None):
        content = ([{'type': 'image', 'image': str(image)}] if image else []) + [{'type': 'text', 'text': text}]
        turns = [{'role': 'system', 'content': [{'type': 'text', 'text': protocol.SYSTEM}]},
                 {'role': 'user', 'content': content}]
        start = time.perf_counter()
        inputs = processor.apply_chat_template(turns, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt', enable_thinking=False).to(model.device)
        inputs.pop('token_type_ids', None); length = inputs['input_ids'].shape[1]
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=1024)
        answer = output[0, length:]
        response = processor.decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        row = {'game_id': record['game_id'], 'position_id': record['position_id'], 'condition': condition,
            'step': step, 'response': response, 'oracle_previous_state': oracle, 'prompt': text,
            'previous_response_sha256': hashlib.sha256(previous_response.encode()).hexdigest() if previous_response is not None else None,
            'prompt_sha256': hashlib.sha256((protocol.SYSTEM + '\n' + text).encode()).hexdigest(),
            'image_sha256': record['image_sha256'] if image else None,
            'input_tokens': int(length), 'output_tokens': int(answer.numel()),
            'finish_reason': 'length' if answer.numel() >= 1024 else 'stop',
            'latency_seconds': time.perf_counter() - start}
        results.append(row)
        with (out / 'predictions.jsonl').open('a') as handle:
            handle.write(json.dumps(row) + '\n')
        progress = {'completed': len(results), 'target': 306, 'condition': condition, 'step': step}
        (out / 'progress.json').write_text(json.dumps(progress) + '\n')
        print(json.dumps(progress), flush=True)
        return response

    for frames in games.values():
        first = None
        for step, record in enumerate(frames):
            text, image = protocol.prompt(record, 'board', 'image', release)
            response = generate(record, 'fresh_image', text, image, step)
            if step == 0:
                first = response
        for condition, interval in [('carry_from_image', None), ('oracle_reset_1', 1),
                                    ('oracle_reset_5', 5), ('oracle_reset_10', 10)]:
            previous_response = first
            for step in range(1, 11):
                oracle = interval is not None and (step - 1) % interval == 0
                text = update_prompt(frames[step - 1], frames[step], previous_response, oracle)
                previous_response = generate(frames[step], condition, text, None, step, oracle,
                                             previous_response=None if oracle else previous_response)
    if len(results) != 306:
        raise ValueError('Incomplete tracking matrix')
    summary = {}
    for condition in info['conditions']:
        rows = [r for r in results if r['condition'] == condition]
        ids = {r['position_id'] for r in rows}; refs = [r for r in records if r['position_id'] in ids]
        score = scoring.score(refs, rows, 'board')
        game_rows = {}
        for game_id, frames in games.items():
            subset = [r for r in rows if r['game_id'] == game_id]
            truths = {r['position_id']: r for r in frames}
            errors = [r['step'] for r in subset if not scoring.valid_schema(protocol.parse(r['response']), 'board')
                      or protocol.parse(r['response'])['board'] != truths[r['position_id']]['board']]
            game_rows[game_id] = {'frames': len(subset), 'first_error_step': min(errors) if errors else None}
        summary[condition] = {'score': score, 'per_game': game_rows}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    meta['status'] = 'complete'; (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    (out / '.tracking_succeeded').write_text('306 responses; six games; not real gameplay\n')


if __name__ == '__main__':
    main()
