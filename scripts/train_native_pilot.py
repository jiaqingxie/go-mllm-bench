#!/usr/bin/env python3
"""Fail-closed native Qwen LoRA pilot; no legacy SFT exports or test data."""
import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

from experiments.native_supervision import collate, encode, training_image
from go_mllm_bench.utils import iter_jsonl, sha256_file


def parse_args():
    p = argparse.ArgumentParser()
    for name in ('release', 'model', 'output', 'config', 'arm'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--dry-run', action='store_true', help='Check annotations and PNGs without loading weights')
    return p.parse_args()


def main(args=None):
    args = args or parse_args()
    release, model_path, out = (Path(x).resolve() for x in (args.release, args.model, args.output))
    config = json.loads(Path(args.config).read_text()); arm = args.arm
    if arm not in config['arms'] or out.exists():
        raise ValueError('Unknown arm or existing output; no implicit overwrite/resume')
    manifest = json.loads((release / 'manifest.json').read_text())
    annotation = release / (arm + '.jsonl')
    if sha256_file(annotation) != manifest['annotations'][arm]['sha256']:
        raise ValueError('Annotation hash mismatch')
    rows = list(iter_jsonl(annotation))
    if len(rows) != manifest['annotations'][arm]['examples']:
        raise ValueError('Annotation count mismatch')
    images = {(row['image_path'], row['image_sha256']) for row in rows}
    for image_path, expected_hash in images:
        if sha256_file(training_image(release, image_path)) != expected_hash:
            raise ValueError('Image hash mismatch')
    if args.dry_run:
        print(json.dumps({'arm': arm, 'examples': len(rows), 'images': len(images), 'seed': config['seed']}))
        return
    import torch
    import transformers
    import peft
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, TaskType
    if not torch.cuda.is_available():
        raise ValueError('CUDA worker required')
    for name in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        os.environ.pop(name, None)
    torch.set_num_threads(4); set_seed(config['seed'])
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
        min_pixels=config['min_pixels'], max_pixels=config['max_pixels'])
    out.mkdir(parents=True)
    weights = {f.name: sha256_file(f) for f in sorted(model_path.glob('*.safetensors'))}
    expected = {'model-00001-of-00002.safetensors': '30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9',
                'model-00002-of-00002.safetensors': '046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6'}
    if weights != expected:
        raise ValueError('Pinned base weights mismatch')
    meta = {'arm': arm, 'config': config, 'release_manifest_sha256': sha256_file(release / 'manifest.json'),
        'config_sha256': sha256_file(args.config), 'runner_sha256': sha256_file(__file__),
        'supervision_sha256': sha256_file(Path(__file__).resolve().parents[1] / 'experiments/native_supervision.py'),
        'weight_sha256': weights, 'annotation_sha256': sha256_file(annotation),
        'transformers': transformers.__version__, 'torch': torch.__version__, 'peft': peft.__version__,
        'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'status': 'auditing',
        'expected_steps': math.ceil(len(rows) / config['batch_size'] / config['gradient_accumulation_steps'])}
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    audit = {}; token_totals = Counter(); maximum = 0
    with (out / 'token_audit.jsonl').open('x') as handle:
        for index, row in enumerate(rows):
            if row['id'] not in audit:
                tensors, summary = encode(row, release, processor, config['max_sequence_length'],
                    verify_prefix=len(audit) < 16)
                del tensors
                audit[row['id']] = summary
                handle.write(json.dumps(summary) + '\n')
            summary = audit[row['id']]
            token_totals[row['task']] += summary['supervised_tokens']
            maximum = max(maximum, summary['input_tokens'])
            if (index + 1) % 100 == 0:
                handle.flush()
                print(json.dumps({'stage': 'token_audit', 'examples': index + 1, 'target': len(rows),
                                  'max_sequence': maximum}), flush=True)
    meta.update(status='training', unique_annotations=len(audit), total_example_exposures=len(rows),
                supervised_tokens_by_task=dict(token_totals), max_observed_sequence=maximum,
                truncations=0, native_prefix_checks=sum(v['prefix_verified'] for v in audit.values()),
                token_audit_sha256=sha256_file(out / 'token_audit.jsonl'))
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation=config['training_attention'])
    targets = [name for name, module in model.named_modules() if 'language_model' in name
               and '.self_attn.' in name and name.split('.')[-1] in ('q_proj', 'k_proj', 'v_proj', 'o_proj')]
    if not targets or any('visual' in name for name in targets):
        raise ValueError('Unreviewed LoRA target mapping')
    for param in model.parameters():
        param.requires_grad = False
    model = get_peft_model(model, LoraConfig(r=config['lora_rank'], lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'], target_modules=targets, bias='none', task_type=TaskType.CAUSAL_LM))
    if any(p.requires_grad and 'visual' in name for name, p in model.named_parameters()):
        raise ValueError('Vision parameters must remain frozen')
    model.config.use_cache = False
    meta.update(lora_targets=targets, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')

    class Data(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            return encode(rows[index], release, processor, config['max_sequence_length'])[0]

    class CheckedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(**inputs)
            loss = outputs.loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss; halt without hiding the event')
            return (loss, outputs) if return_outputs else loss

    training_args = TrainingArguments(output_dir=str(out / 'trainer'),
        per_device_train_batch_size=config['batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'], num_train_epochs=config['epochs'],
        learning_rate=config['learning_rate'], weight_decay=config['weight_decay'],
        warmup_ratio=config['warmup_ratio'], lr_scheduler_type=config['scheduler'],
        bf16=True, tf32=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        dataloader_num_workers=2, remove_unused_columns=False, report_to='none',
        save_strategy='no', logging_steps=5, logging_nan_inf_filter=False, seed=config['seed'],
        data_seed=config['seed'], disable_tqdm=True, optim='adamw_torch')
    trainer = CheckedTrainer(model=model, args=training_args, train_dataset=Data(),
        data_collator=lambda samples: collate(samples, processor.tokenizer.pad_token_id))
    # This custom loss is per-microbatch mean, not Trainer's num_items token-sum loss.
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train()
    if trainer.state.global_step != meta['expected_steps']:
        raise ValueError('Unexpected optimizer-step count')
    if not math.isfinite(result.training_loss):
        raise ValueError('Nonfinite final loss')
    model.save_pretrained(out / 'adapter', safe_serialization=True)
    processor.save_pretrained(out / 'adapter')
    trainer.save_state()
    meta.update(status='trained-awaiting-independent-reload', global_step=trainer.state.global_step,
                train_metrics=result.metrics, adapter_sha256=sha256_file(out / 'adapter/adapter_model.safetensors'))
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({'status': meta['status'], 'arm': arm, 'steps': trainer.state.global_step,
                      'loss': result.training_loss}), flush=True)


if __name__ == '__main__':
    main()
