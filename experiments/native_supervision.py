"""Auditable Qwen supervision using the same native processor as inference."""
import json
from pathlib import Path


def training_image(release, image_path):
    """Accept both the original per-cohort layout and the shared public PNG pool."""
    release = Path(release)
    local = release / image_path
    if (not local.is_file() and release.name in {'cohort_2k', 'cohort_8k', 'cohort_20k'}
            and Path(image_path).parent == Path('media')):
        return release.parent / image_path
    return local


def messages(row, release, include_answer=True):
    result = [{'role': 'system', 'content': [{'type': 'text', 'text': row['system']}]},
              {'role': 'user', 'content': [
                  {'type': 'image', 'image': str(training_image(release, row['image_path']))},
                  {'type': 'text', 'text': row['prompt']}]}]
    if include_answer:
        result.append({'role': 'assistant', 'content': [{'type': 'text', 'text': row['answer']}]})
    return result


def assistant_boundary(ids, header):
    starts = [i + len(header) for i in range(len(ids) - len(header) + 1)
              if ids[i:i + len(header)] == header]
    if len(starts) != 1:
        raise ValueError('Expected exactly one assistant header')
    return starts[0]


def encode(row, release, processor, max_length, verify_prefix=False):
    import torch
    full = processor.apply_chat_template(messages(row, release), tokenize=True,
        add_generation_prompt=False, return_dict=True, return_tensors='pt', enable_thinking=False)
    full.pop('token_type_ids', None)
    ids = full['input_ids'][0].tolist()
    header = processor.tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False)
    boundary = assistant_boundary(ids, header)
    if len(ids) > max_length:
        raise ValueError(f"Truncation forbidden: {row['id']} has {len(ids)} tokens > {max_length}")
    answer = processor.decode(ids[boundary:], skip_special_tokens=True,
                              clean_up_tokenization_spaces=False).strip()
    if answer != row['answer'] or json.loads(answer) != json.loads(row['answer']):
        raise ValueError('Supervised suffix does not reproduce the full target exactly')
    if verify_prefix:
        prefix = processor.apply_chat_template(messages(row, release, False), tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors='pt', enable_thinking=False)
        if prefix['input_ids'][0].tolist() != ids[:boundary]:
            raise ValueError('Training prefix differs from native inference input')
        for name in ('pixel_values', 'image_grid_thw'):
            if not torch.equal(prefix[name], full[name]):
                raise ValueError('Training image preprocessing differs from inference')
    labels = full['input_ids'].clone(); labels[:, :boundary] = -100
    if int((labels != -100).sum()) == 0:
        raise ValueError('Empty supervision')
    full['labels'] = labels
    return dict(full), {'id': row['id'], 'task': row['task'], 'input_tokens': len(ids),
                        'prompt_tokens': boundary, 'supervised_tokens': len(ids) - boundary,
                        'truncated': False, 'prefix_verified': verify_prefix}


def collate(samples, pad_id):
    import torch
    length = max(s['input_ids'].shape[1] for s in samples)
    result = {}
    for name, fill in (('input_ids', pad_id), ('attention_mask', 0), ('labels', -100)):
        rows = []
        for sample in samples:
            value = sample[name]
            rows.append(torch.nn.functional.pad(value, (0, length - value.shape[1]), value=fill))
        result[name] = torch.cat(rows, dim=0)
    for name in ('pixel_values', 'image_grid_thw'):
        result[name] = torch.cat([s[name] for s in samples], dim=0)
    return result
