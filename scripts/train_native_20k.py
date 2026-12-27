#!/usr/bin/env python3
"""Three-seed20k entry; immutable pilot optimization and native-label assertions."""
import argparse
import json
from pathlib import Path
from go_mllm_bench.utils import sha256_file
import train_native_pilot as pilot


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', required=True); parser.add_argument('--release', required=True)
    parser.add_argument('--config', required=True); parser.add_argument('--arm', required=True)
    args, _ = parser.parse_known_args()
    out = Path(args.output)
    if out.exists():
        raise ValueError('Existing scale output; no implicit overwrite/resume')
    release = Path(args.release)
    info = json.loads((release / 'manifest.json').read_text())
    if info['train_games'] != 20000 or info['validation_games'] != 120 or info['game_and_d4_overlap'] != 0:
        raise ValueError('Unreviewed scaling release')
    config = json.loads(Path(args.config).read_text())
    if config['seed'] not in (42, 43, 44) or sha256_file(args.config) != info['configs'][str(config['seed'])]['sha256']:
        raise ValueError('Unreviewed seed/config')
    original_encode = pilot.encode

    def counted_encode(row, *values, **kwargs):
        tensors, audit = original_encode(row, *values, **kwargs)
        if audit['supervised_tokens'] != row['expected_supervised_tokens']:
            raise ValueError('Actual native labels differ from the frozen token budget')
        return tensors, audit

    pilot.encode = counted_encode
    try:
        pilot.main()
    finally:
        if out.exists():
            fingerprint = {'scale_entry_sha256': sha256_file(__file__),
                'base_trainer_sha256': sha256_file(pilot.__file__),
                'release_manifest_sha256': sha256_file(release / 'manifest.json'),
                'config_sha256': sha256_file(args.config), 'arm': args.arm,
                'planned_supervised_tokens': info['annotations'][args.arm]['supervised_tokens']}
            (out / 'scale_fingerprint.json').write_text(json.dumps(fingerprint, indent=2) + '\n')
    result = json.loads((out / 'run.json').read_text())
    if sum(result['supervised_tokens_by_task'].values()) != info['annotations'][args.arm]['supervised_tokens']:
        raise ValueError('Cumulative token exposure mismatch')


if __name__ == '__main__':
    main()
