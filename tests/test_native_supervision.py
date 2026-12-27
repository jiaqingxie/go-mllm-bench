import json
from pathlib import Path
import pytest
from experiments.native_supervision import assistant_boundary, messages
from build_training_pilot import annotation
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_unique_assistant_boundary():
    assert assistant_boundary([0, 8, 9, 1, 2], [8, 9]) == 3
    with pytest.raises(ValueError):
        assistant_boundary([0, 1, 2], [8, 9])
    with pytest.raises(ValueError):
        assistant_boundary([8, 9, 8, 9], [8, 9])


def test_v1_annotations_have_exact_system_prompt_and_ground_truth():
    path = ROOT / 'artifacts/diagnostic_dev12_20260906/records.jsonl'
    if not path.exists():
        pytest.skip('Requires downloaded dataset artifact')
    record = next(iter_jsonl(path))
    for task in ('board', 'katago'):
        row = annotation(record, task)
        assert row['prompt'] == protocol.prompt(record, task, 'image', Path('.'))[0]
        assert row['system'] == protocol.SYSTEM
        assert protocol.valid_schema(json.loads(row['answer']), task)
        turns = messages(row, Path('/release'))
        assert [t['role'] for t in turns] == ['system', 'user', 'assistant']
        assert messages(row, Path('/release'), False) == turns[:2]
        assert turns[-1]['content'][0]['text'] == row['answer']


def test_native_collator_masks_padding_and_preserves_image_order():
    import torch
    from experiments.native_supervision import collate
    a = {'input_ids': torch.tensor([[1, 2, 3]]), 'labels': torch.tensor([[-100, -100, 3]]),
         'attention_mask': torch.ones((1, 3), dtype=torch.long),
         'pixel_values': torch.tensor([[1., 2.]]), 'image_grid_thw': torch.tensor([[1, 2, 2]])}
    b = {'input_ids': torch.tensor([[1, 4]]), 'labels': torch.tensor([[-100, 4]]),
         'attention_mask': torch.ones((1, 2), dtype=torch.long),
         'pixel_values': torch.tensor([[3., 4.]]), 'image_grid_thw': torch.tensor([[1, 2, 2]])}
    batch = collate([a, b], 0)
    assert batch['input_ids'].tolist() == [[1, 2, 3], [1, 4, 0]]
    assert batch['labels'].tolist() == [[-100, -100, 3], [-100, 4, -100]]
    assert batch['attention_mask'].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch['pixel_values'].tolist() == [[1., 2.], [3., 4.]]


def test_training_arms_and_validation_are_disjoint_and_hash_locked():
    from collections import Counter
    from go_mllm_bench.utils import canonical_state_hash, sha256_file
    release = ROOT / 'artifacts/training_pilot_2k_v1_20260906'
    if not (release / 'manifest.json').exists():
        pytest.skip('Requires downloaded training cohort artifact')
    manifest = json.loads((release / 'manifest.json').read_text())
    train = list(iter_jsonl(release / 'train_records.jsonl'))
    val = list(iter_jsonl(release / 'validation/records.jsonl'))
    test = list(iter_jsonl(ROOT / 'artifacts/go_mllm_bench_v1/records.jsonl'))
    diag = list(iter_jsonl(ROOT / 'artifacts/diagnostic_dev12_20260906/records.jsonl'))
    sets = [{r['game_id'] for r in rows} for rows in (train, val, test, diag)]
    states = [{canonical_state_hash(r['board'], r['to_play']) for r in rows} for rows in (train, val, test, diag)]
    assert [len(s) for s in sets] == [2000, 120, 300, 12]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[i] & sets[j] and not states[i] & states[j]
    arms = {arm: list(iter_jsonl(release / (arm + '.jsonl'))) for arm in manifest['annotations']}
    assert len(arms['B1E']) == len(arms['B2']) == 2000
    assert arms['B1U'] == arms['B1E'] * 2
    assert arms['B3'][::2] == arms['B1E'] and arms['B3'][1::2] == arms['B2']
    for arm in arms:
        assert sha256_file(release / (arm + '.jsonl')) == manifest['annotations'][arm]['sha256']
    assert set(Counter(r['phase_side'] for r in val).values()) == {20}
