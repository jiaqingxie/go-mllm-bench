#!/usr/bin/env python3
"""Freeze inputs, model identities, code and analysis plan before new inference."""
import json
from pathlib import Path
import shutil
from go_mllm_bench.utils import iter_jsonl, sha256_file

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'runtime/releases/format_controls_20260926_v1'


def main():
    RELEASE.mkdir(parents=True, exist_ok=False)
    for folder in ('src',):
        shutil.copytree(ROOT / folder, RELEASE / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.egg-info'))
    code = ['experiments/__init__.py', 'experiments/native_policy.py', 'experiments/adapted_policy_20260914.py',
            'experiments/format_controls_20260926.py', 'scripts/run_format_controls_20260926.py',
            'scripts/run_tracking_pilot.py', 'scripts/report_scoring_v02.py',
            'scripts/install_gpu_overlay.sh', 'requirements/qwen3vl-overlay.txt',
            'tests/test_format_controls_20260926.py']
    for name in code:
        source = ROOT / name
        if name == 'experiments/__init__.py' and not source.exists():
            continue
        (RELEASE / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, RELEASE / name)
    inputs = {'static': 'artifacts/go_mllm_bench_v1',
              'tracking': 'artifacts/tracking_pilot6_v1_20260906',
              'diagnostic': 'artifacts/diagnostic_dev12_20260906'}
    source_hashes = {}
    for label, path in inputs.items():
        origin, target = ROOT / path, RELEASE / label
        target.mkdir()
        manifest = json.loads((origin / 'manifest.json').read_text())
        assert sha256_file(origin / 'records.jsonl') == manifest['records_sha256']
        source_hashes[label] = {'source': path, 'manifest_sha256': sha256_file(origin / 'manifest.json'),
                                'records_sha256': manifest['records_sha256']}
        shutil.copy2(origin / 'records.jsonl', target / 'records.jsonl')
        shutil.copy2(origin / 'manifest.json', target / 'source_manifest.json')
        for record in iter_jsonl(origin / 'records.jsonl'):
            source, dest = origin / record['image_path'], target / record['image_path']
            assert source.is_relative_to(origin) and dest.is_relative_to(target)
            assert sha256_file(source) == record['image_sha256']
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    models = {'base': {'adapter': None, 'adapter_sha256': None}}
    for label, arm in [('mixed', 'B3'), ('engine_tokens', 'B1T')]:
        path = ROOT / f'runtime/checkpoints/scale20k_3seed_v1_0906/{arm}/seed42/adapter'
        models[label] = {'adapter': str(path), 'adapter_sha256': sha256_file(path / 'adapter_model.safetensors')}
    plan = {
        'version': 'format-controls-20260926-v1', 'created_before_new_inference': True,
        'base_model': str(ROOT / 'runtime/models/Qwen3-VL-4B-Instruct'), 'models': models,
        'source_inputs': source_hashes,
        'design': {
            'status': 'post-hoc protocol diagnostic; development-exposed cohorts',
            'training': False, 'api': False, 'seed': 20260926,
            'tracking': {'games': 6, 'transitions': 60, 'initial_state': 'true previous board at every transition',
                         'arms': ['raw', 'syntax'], 'max_new_tokens': 1024,
                         'matched': ['system', 'prompt', 'input tensors', 'EOS', 'greedy decoding', 'token budget'],
                         'constraint': 'canonical board JSON only; every B/W/. occupancy allowed; no rule/label access'},
            'static': {'games': 300, 'modalities': ['image', 'board_text', 'sgf'], 'max_new_tokens': 512,
                       'arms': ['full_json', 'move_only_example', 'move_only_no_example'],
                       'constraint': None, 'full_json': 'fresh original T4 prompt control',
                       'interpretation': 'output-contract and example interventions; no pure cognitive-mechanism claim'},
            'requests_per_model': 2820, 'models': 3, 'total_requests': 8460,
            'engineering_smoke': 'diagnostic development cohort; excluded from all scores',
            'metrics': ['JSON parse', 'strict schema', 'whole-board exact', 'unconditional cell accuracy',
                        'changed-intersection accuracy', 'teacher Hit@1/5', 'legality',
                        'best-move-field diagnostic independent of other T4 fields', 'generated tokens', 'latency'],
            'uncertainty': 'paired game-cluster bootstrap 10000 resamples; six tracking games, not sixty independent games',
            'invalid_outputs': 'retained as failures; no repair or answer-quality retries',
            'original_results': 'preserved separately; never overwritten by this diagnostic',
        },
    }
    plan['files_sha256'] = {str(f.relative_to(RELEASE)): sha256_file(f) for f in sorted(RELEASE.rglob('*')) if f.is_file()}
    (RELEASE / 'manifest.json').write_text(json.dumps(plan, indent=2) + '\n')
    artifact = ROOT / 'artifacts/format_controls_20260926'
    artifact.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RELEASE / 'manifest.json', artifact / 'manifest.json')
    print(json.dumps({'release': str(RELEASE), 'manifest_sha256': sha256_file(RELEASE / 'manifest.json'),
                      'requests': plan['design']['total_requests']}, indent=2))


if __name__ == '__main__':
    main()
