"""Frozen tracking interface plus strict text-only transition data handling."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys

REPO = Path(__file__).resolve().parent
ROOT = REPO.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import sha256_file
from run_tracking_pilot import update_prompt as original_update_prompt

TT_CLAUSE = 'Rules: tromp-taylor, positional superko, area scoring, multi-stone self-capture allowed. '
RECIPE = dict(epochs=1, batch_size=2, gradient_accumulation_steps=8,
              learning_rate=2e-5, weight_decay=.01, warmup_ratio=.03,
              scheduler='cosine', max_sequence_length=4096, min_pixels=200704,
              max_pixels=802816, lora_rank=32, lora_alpha=64, lora_dropout=.05,
              training_attention='sdpa', precision='bfloat16')
EXPECTED_WEIGHTS = {
    'model-00001-of-00002.safetensors': '30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9',
    'model-00002-of-00002.safetensors': '046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6',
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def append_jsonl(path, value):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(value, allow_nan=False) + '\n')
        handle.flush()


def logger_for(out):
    logger = logging.getLogger(str(out))
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)sZ | %(levelname)s | %(message)s')
    import time
    formatter.converter = time.gmtime
    for handler in (logging.FileHandler(Path(out) / 'events.log'), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def fingerprint():
    # Verify the shared public sources instead of a private vendor tree.
    lock = ROOT / 'manifests/update_runtime.json'
    manifest = json.loads(lock.read_text())
    for name, expected in manifest['files_sha256'].items():
        if sha256_file(ROOT / name) != expected:
            raise ValueError('Frozen support code modified: ' + name)
    return {
        'code_sha256': {p.name: sha256_file(p) for p in sorted(REPO.glob('*.py'))},
        'support_sha256': {p.name: sha256_file(p) for p in sorted(REPO.iterdir())
                           if p.is_file() and p.suffix in ('.sh', '.txt')},
        'support_manifest_sha256': sha256_file(lock),
        'original_update_prompt_source_sha256': manifest['files_sha256']['scripts/run_tracking_pilot.py'],
        'system_sha256': digest_text(protocol.SYSTEM),
    }


def data_path(data_dir, filename):
    path = Path(data_dir).resolve()
    return path if path.is_file() else path / filename


def manifest_receipt(path, required=False):
    """Validate builder-frozen file bytes, without interpreting its scientific labels."""
    path = Path(path)
    manifest = path.parent / 'manifest.json'
    if not manifest.exists() and path.stem in {
        'update_train', 'update_validation', 'update_representative',
        'update_enriched', 'rule_history_challenge',
    }:
        manifest = ROOT / 'manifests/update_data_manifest.json'
    if not manifest.exists():
        if required:
            raise ValueError('Frozen data manifest required: ' + str(manifest))
        return None
    value = json.loads(manifest.read_text())
    entry = value.get('data', {}).get(path.stem)
    if value.get('status') != 'frozen_audited' or entry is None:
        raise ValueError('Expected audited rebuttal data manifest entry: ' + path.stem)
    if sha256_file(path) != entry['sha256']:
        raise ValueError('Dataset differs from frozen manifest: ' + str(path))
    return {'manifest_sha256': sha256_file(manifest), 'dataset_smoke': value.get('smoke'),
            'entry': entry, 'source_gap_histogram': value.get('source_gap_histogram'),
            'qualification': value.get('qualification'), 'provenance': value.get('provenance')}


def load_rows(path):
    with Path(path).open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError('Empty data file: ' + str(path))
    seen = set()
    for row in rows:
        validate_row(row)
        if row['id'] in seen:
            raise ValueError('Duplicate transition ID: ' + row['id'])
        seen.add(row['id'])
    return rows


def check_board(board):
    return (isinstance(board, list) and len(board) == 19 and
            all(isinstance(r, str) and len(r) == 19 and set(r) <= set('BW.') for r in board))


def validate_row(row):
    for key in ('id', 'source_game_id', 'previous_board', 'next_board', 'moves'):
        if key not in row:
            raise ValueError('Missing transition field: ' + key)
    if not isinstance(row['id'], str) or not row['id'] or not row['source_game_id']:
        raise ValueError('Nonempty transition and source-game IDs required')
    if not check_board(row['previous_board']) or not check_board(row['next_board']):
        raise ValueError('Invalid reference board: ' + row['id'])
    if not isinstance(row['moves'], list) or not row['moves']:
        raise ValueError('At least one supplied action required')
    columns = 'ABCDEFGHJKLMNOPQRST'
    for move in row['moves']:
        if move.get('color') not in ('B', 'W'):
            raise ValueError('Invalid action color')
        coord = move.get('coord')
        if coord != 'PASS' and not (isinstance(coord, str) and len(coord) in (2, 3) and
                coord[0] in columns and coord[1:].isdigit() and 1 <= int(coord[1:]) <= 19 and
                coord == coord[0] + str(int(coord[1:]))):
            raise ValueError('Noncanonical supplied action: ' + str(coord))
    final_side = 'W' if row['moves'][-1]['color'] == 'B' else 'B'
    if row.get('next_side_to_play', final_side) != final_side:
        raise ValueError('Inconsistent next-side field')
    if is_tt(row) and isinstance(row.get('rules'), dict):
        for key, expected in {'ko': 'POSITIONAL', 'scoring': 'AREA', 'suicide': True}.items():
            if key in row['rules'] and row['rules'][key] != expected:
                raise ValueError('Declared TT name contradicts explicit rules: ' + key)


def is_tt(row):
    value = row.get('rule_name', row.get('rules', 'tromp-taylor'))
    if isinstance(value, dict):
        value = value.get('name', '')
    return str(value).lower().replace('_', '-').replace(' ', '-') in ('tromp-taylor', 'tt')


def make_prompt(row):
    """Byte-identical to original TT oracle update prompt; only rule clause varies."""
    validate_row(row)
    current = {
        'observed_moves_since_previous': [{'side': m['color'], 'move': m['coord']} for m in row['moves']],
        'to_play': 'W' if row['moves'][-1]['color'] == 'B' else 'B',
    }
    prompt = original_update_prompt({'board': row['previous_board']}, current, None, oracle=True)
    if not is_tt(row):
        if not isinstance(row.get('rules'), dict):
            raise ValueError('Non-TT panels require explicit rules JSON')
        rule_text = row.get('rule_description')
        if not rule_text:
            rule_text = str(row.get('rule_name', 'declared')) + ', ' + json.dumps(
                row['rules'], sort_keys=True, separators=(',', ':'))
        if not isinstance(rule_text, str) or '\n' in rule_text:
            raise ValueError('Rule description must be a single line')
        prompt = prompt.replace(TT_CLAUSE, 'Rules: ' + rule_text.rstrip('. ') + '. ', 1)
    return prompt


def target(row):
    return json.dumps({'board': row['next_board']}, separators=(',', ':'))


def messages(row, include_answer=True):
    turns = [{'role': 'system', 'content': [{'type': 'text', 'text': protocol.SYSTEM}]},
             {'role': 'user', 'content': [{'type': 'text', 'text': make_prompt(row)}]}]
    if include_answer:
        turns.append({'role': 'assistant', 'content': [{'type': 'text', 'text': target(row)}]})
    return turns


def encode(row, processor, max_length=4096):
    from experiments.native_supervision import assistant_boundary
    full = processor.apply_chat_template(messages(row), tokenize=True, add_generation_prompt=False,
        return_dict=True, return_tensors='pt', enable_thinking=False)
    prefix = processor.apply_chat_template(messages(row, False), tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors='pt', enable_thinking=False)
    for values in (full, prefix):
        values.pop('token_type_ids', None)
        if set(values) != {'input_ids', 'attention_mask'}:
            raise ValueError('Unexpected text-only processor keys: ' + str(set(values)))
    ids = full['input_ids'][0].tolist()
    boundary = assistant_boundary(ids, processor.tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False))
    if prefix['input_ids'][0].tolist() != ids[:boundary]:
        raise ValueError('Native inference prefix differs from training prefix')
    if len(ids) > max_length:
        raise ValueError(f"Truncation forbidden: {row['id']} has {len(ids)} > {max_length} tokens")
    decoded = processor.decode(ids[boundary:], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    if decoded != target(row):
        raise ValueError('Supervised suffix does not reproduce exact canonical target')
    labels = full['input_ids'].clone()
    labels[:, :boundary] = -100
    if int((labels != -100).sum()) != len(ids) - boundary or boundary >= len(ids):
        raise ValueError('Invalid assistant-only mask')
    full['labels'] = labels
    return dict(full), {'id': row['id'], 'source_game_id': row['source_game_id'],
        'input_tokens': len(ids), 'prompt_tokens': boundary, 'supervised_tokens': len(ids) - boundary,
        'prefix_verified': True, 'truncated': False, 'prompt_sha256': digest_text(protocol.SYSTEM + '\n' + make_prompt(row)),
        'target_sha256': digest_text(target(row)), 'rule_prompt_variant': 'original_tt' if is_tt(row) else 'explicit_rule_clause'}


def collate(samples, pad_id):
    import torch
    length = max(s['input_ids'].shape[1] for s in samples)
    result = {}
    for name, fill in (('input_ids', pad_id), ('attention_mask', 0), ('labels', -100)):
        result[name] = torch.cat([torch.nn.functional.pad(s[name], (0, length-s[name].shape[1]), value=fill)
                                 for s in samples], dim=0)
    if ((result['attention_mask'] == 0) & (result['labels'] != -100)).any():
        raise ValueError('Padding has nonmasked labels')
    return result


def original_tracking_rows(path):
    groups = defaultdict(list)
    with Path(path).open() as handle:
        for line in handle:
            row = json.loads(line)
            groups[row['game_id']].append(row)
    result = []
    for game, frames in groups.items():
        for prior, current in zip(frames, frames[1:]):
            row = dict(id='original60:' + current['position_id'], source_game_id=game,
                split='original_tracking', previous_board=prior['board'], next_board=current['board'],
                moves=[{'color': m['side'], 'coord': m['move']} for m in current['observed_moves_since_previous']],
                rule_name='tromp-taylor', next_side_to_play=current['to_play'], tags=['original_tracking'])
            if make_prompt(row) != original_update_prompt(prior, current, None, oracle=True):
                raise ValueError('Original tracking prompt drift')
            result.append(row)
    if len(result) != 60 or len(groups) != 6:
        raise ValueError('Expected original six-game, 60-transition panel')
    return result


def score_one(row, response):
    parsed = protocol.parse(response)
    valid = protocol.valid_schema(parsed, 'board')
    pred = ''.join(parsed['board']) if valid else None
    before, truth = ''.join(row['previous_board']), ''.join(row['next_board'])
    changed = [i for i, (a, b) in enumerate(zip(before, truth)) if a != b]
    unchanged = [i for i, (a, b) in enumerate(zip(before, truth)) if a == b]
    removals = [i for i in changed if before[i] in 'BW' and truth[i] == '.']
    return dict(valid=int(valid), exact=int(pred == truth), cells_correct=sum(pred[i] == truth[i] for i in range(361)) if valid else 0,
        changed_total=len(changed), changed_correct=sum(pred[i] == truth[i] for i in changed) if valid else 0,
        unchanged_total=len(unchanged), unchanged_correct=sum(pred[i] == truth[i] for i in unchanged) if valid else 0,
        valid_unchanged_total=len(unchanged) if valid else 0,
        unchanged_false_changes=sum(pred[i] != truth[i] for i in unchanged) if valid else 0,
        net_removed_original_stones=len(removals), net_removed_correct=sum(pred[i] == '.' for i in removals) if valid else 0,
        stale_copy=int(valid and pred == before), stale_copy_on_changed=int(bool(changed) and valid and pred == before),
        changed_transition=int(bool(changed)), removal_transition=int(bool(removals)),
        all_net_removals_correct=int(bool(removals) and valid and all(pred[i] == '.' for i in removals)))


def summarize(rows, predictions, bootstrap=2000, seed=20261112, cluster_key='source_game_id'):
    from statistics import mean
    by_id = {p['id']: p for p in predictions}
    scored = [(row, score_one(row, by_id.get(row['id'], {}).get('response'))) for row in rows]
    totals = {key: sum(s[key] for _, s in scored) for key in scored[0][1]}
    n = len(rows)
    result = dict(examples=n, source_games=len({r['source_game_id'] for r in rows}),
                  predictions=len(predictions), missing=n-len(predictions), totals=totals,
                  exact=totals['exact']/n, valid=totals['valid']/n,
                  cell_accuracy=totals['cells_correct']/(361*n),
                  changed_accuracy=totals['changed_correct']/totals['changed_total'] if totals['changed_total'] else None,
                  unchanged_accuracy=totals['unchanged_correct']/totals['unchanged_total'] if totals['unchanged_total'] else None,
                  unchanged_false_change_rate_on_valid=totals['unchanged_false_changes']/totals['valid_unchanged_total'] if totals['valid_unchanged_total'] else None,
                  net_original_removal_recall=totals['net_removed_correct']/totals['net_removed_original_stones'] if totals['net_removed_original_stones'] else None,
                  all_net_removals_transition_accuracy=totals['all_net_removals_correct']/totals['removal_transition'] if totals['removal_transition'] else None,
                  stale_copy_on_changed_rate=totals['stale_copy_on_changed']/totals['changed_transition'] if totals['changed_transition'] else None)
    groups = defaultdict(list)
    for row, score in scored:
        if not row.get(cluster_key):
            raise ValueError('Missing requested cluster key: ' + cluster_key)
        groups[row[cluster_key]].append(score)
    result['clusters'] = len(groups)
    result['per_game_exact_mean'] = mean(mean(s['exact'] for s in v) for v in groups.values())
    values = list(groups.values())
    rng = random.Random(seed)
    samples = []
    for _ in range(bootstrap):
        chosen = [s for _ in values for s in rng.choice(values)]
        samples.append(sum(s['exact'] for s in chosen)/len(chosen))
    samples.sort()
    if samples:
        result['exact_game_cluster_bootstrap_95ci'] = [samples[int(.025*(len(samples)-1))], samples[int(.975*(len(samples)-1))]]
    result['bootstrap'] = {'unit': cluster_key, 'replicates': bootstrap, 'seed': seed,
                           'scope': 'game sampling only; not training-seed uncertainty'}
    return result
