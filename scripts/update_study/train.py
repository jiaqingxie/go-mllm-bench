#!/usr/bin/env python3
"""Direct full-board transition SFT: fresh base LoRA or trainable B3 continuation."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from common import (EXPECTED_WEIGHTS, RECIPE, append_jsonl, collate, data_path, encode,
                    fingerprint, is_tt, load_rows, logger_for, manifest_receipt, sha256_file, utc, write_json)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True, type=Path)
    p.add_argument('--train-file', default='update_train.jsonl')
    p.add_argument('--checkpoint-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--arm', choices=['U-base', 'U-B3'], required=True)
    p.add_argument('--init-adapter', type=Path)
    p.add_argument('--expected-init-sha256')
    p.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    p.add_argument('--exclusion-file', action='append', type=Path, default=[])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-examples', type=int, default=32)
    p.add_argument('--audit-only', action='store_true')
    return p.parse_args()


def main():
    a = parse_args()
    started = time.perf_counter()
    out, checkpoint = a.output_dir.resolve(), a.checkpoint_dir.resolve()
    if out.exists() or (checkpoint.exists() and not a.audit_only):
        raise ValueError('Existing output/checkpoint directory; no implicit overwrite or resume')
    if (a.arm == 'U-B3') != bool(a.init_adapter):
        raise ValueError('U-B3 requires --init-adapter; U-base must not have one')
    if a.smoke and a.smoke_examples < 16:
        raise ValueError('Smoke must cover at least one full effective batch of 16')
    out.mkdir(parents=True)
    logger = logger_for(out)
    meta = dict(status='auditing', started_at=utc(), arm=a.arm, seed=a.seed,
                command=sys.argv, config={**RECIPE, 'seed': a.seed}, smoke=a.smoke,
                **fingerprint(), model=str(a.model.resolve()), checkpoint_dir=str(checkpoint),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                expected_full_examples=8000, expected_full_steps=500,
                expected_loading_seconds=[5, 120], expected_step_seconds=[.5, 15],
                expected_training_seconds=[250, 7500],
                expectation_note='Broad planning intervals for one isolated H100/H200; smoke observations supersede estimates.')
    write_json(out/'run.json', meta)
    try:
        path = data_path(a.data_dir, a.train_file)
        receipt = manifest_receipt(path, required=not a.audit_only)
        if receipt and receipt['dataset_smoke'] and not a.smoke:
            raise ValueError('Engineering smoke dataset cannot be used as production training')
        rows = load_rows(path)
        if receipt and receipt['entry']['rows'] != len(rows):
            raise ValueError('Manifest/example count mismatch')
        if len(rows) != 8000 and not a.smoke:
            raise ValueError('Full confirmation requires exactly 8,000 training examples')
        if any(r.get('split') != 'train' for r in rows):
            raise ValueError('Training may only consume rows explicitly marked split=train')
        if any(not is_tt(r) for r in rows):
            raise ValueError('Primary training must preserve the original TT rule clause')
        train_games = {r['source_game_id'] for r in rows}
        siblings = [path.parent/n for n in ('update_validation.jsonl', 'update_representative.jsonl', 'update_enriched.jsonl')]
        exclusions = list(dict.fromkeys([p.resolve() for p in siblings + a.exclusion_file if p.exists()]))
        excluded = {}
        for val_path in exclusions:
            other = load_rows(val_path)
            overlap = train_games & {r['source_game_id'] for r in other}
            if overlap:
                raise ValueError(f'Train/evaluation source-game overlap in {val_path}: {sorted(overlap)[:5]}')
            excluded[str(val_path)] = {'sha256': sha256_file(val_path), 'source_games': len({r['source_game_id'] for r in other}), 'overlap': 0}
        if not a.smoke and not any(p.name == 'update_validation.jsonl' for p in exclusions):
            raise ValueError('Frozen validation manifest required to audit source-game separation')
        full_count = len(rows)
        if a.smoke:
            rows = rows[:a.smoke_examples]
        meta.update(data_sha256=sha256_file(path), data_file=str(path), dataset_receipt=receipt, full_dataset_examples=full_count,
                    examples=len(rows), source_games=len({r['source_game_id'] for r in rows}),
                    gap_histogram=dict(sorted(Counter(len(r['moves']) for r in rows).items())),
                    exclusion_audits=excluded, expected_steps=math.ceil(len(rows)/16),
                    truncations=0, checkpoint_rule='fixed final epoch',
                    seed_scope='update-stage conditional on shared B3 initialization' if a.init_adapter else 'fresh adapter initialization and update training')
        if a.init_adapter:
            init = a.init_adapter.resolve()
            digest = sha256_file(init/'adapter_model.safetensors')
            expected = a.expected_init_sha256
            prior_run = init.parent/'run.json'
            if expected is None and prior_run.exists():
                expected = json.loads(prior_run.read_text()).get('adapter_sha256')
            if not expected or digest != expected:
                raise ValueError('B3 adapter must match explicit expected SHA-256 or its immutable source run receipt')
            config = json.loads((init/'adapter_config.json').read_text())
            for key, value in {'r': 32, 'lora_alpha': 64, 'lora_dropout': .05, 'bias': 'none', 'peft_type': 'LORA'}.items():
                if config.get(key) != value:
                    raise ValueError('Continuation adapter architecture differs: ' + key)
            meta.update(init_adapter=str(init), init_adapter_sha256=digest,
                        init_adapter_config_sha256=sha256_file(init/'adapter_config.json'))
        import torch
        import transformers
        from transformers import AutoProcessor, set_seed
        torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
        set_seed(a.seed)
        processor = AutoProcessor.from_pretrained(a.model, local_files_only=True,
            min_pixels=RECIPE['min_pixels'], max_pixels=RECIPE['max_pixels'])
        if type(processor).__name__ != 'Qwen3VLProcessor':
            raise ValueError('Native Qwen3VLProcessor required; install frozen Transformers 4.57.0 overlay')
        encoded = []
        audit_start = time.perf_counter()
        token_counts = Counter()
        maximum = 0
        for i, row in enumerate(rows):
            tensors, audit = encode(row, processor, RECIPE['max_sequence_length'])
            encoded.append(tensors)
            append_jsonl(out/'token_audit.jsonl', audit)
            token_counts.update({k: audit[k] for k in ('input_tokens', 'prompt_tokens', 'supervised_tokens')})
            maximum = max(maximum, audit['input_tokens'])
            if (i+1) % 100 == 0:
                logger.info('native token audit %s/%s; maximum sequence %s', i+1, len(rows), maximum)
        meta.update(token_totals=dict(token_counts), max_observed_sequence=maximum,
                    native_prefix_checks=len(rows), token_audit_sha256=sha256_file(out/'token_audit.jsonl'),
                    audit_seconds=time.perf_counter()-audit_start,
                    data_loading_and_audit_seconds=time.perf_counter()-started,
                    torch=torch.__version__, transformers=transformers.__version__,
                    processor_class=type(processor).__name__,
                    processor_files_sha256={p.name:sha256_file(p) for p in sorted(a.model.glob('*.json'))})
        write_json(out/'run.json', meta)
        if a.audit_only:
            meta.update(status='cpu-audit-complete', completed_at=utc(), runtime_seconds=time.perf_counter()-started)
            write_json(out/'run.json', meta)
            logger.info('CPU audit complete: %s examples, %s supervised tokens', len(rows), token_counts['supervised_tokens'])
            return
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Training requires exactly one assigned visible CUDA GPU; CPU fallback is forbidden')
        if not torch.cuda.is_bf16_supported():
            raise ValueError('BF16-capable GPU required')
        for name in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
            os.environ.pop(name, None)
        from transformers import Qwen3VLForConditionalGeneration, Trainer, TrainingArguments, TrainerCallback
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        import peft
        if transformers.__version__ != '4.57.0' or peft.__version__ != '0.17.1':
            raise ValueError('Training requires frozen Transformers 4.57.0 / PEFT 0.17.1')
        weights = {p.name: sha256_file(p) for p in sorted(a.model.glob('*.safetensors'))}
        if weights != EXPECTED_WEIGHTS:
            raise ValueError('Pinned Qwen3-VL-4B base weight mismatch')
        loading_start = time.perf_counter()
        model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa')
        targets = [name for name, _ in model.named_modules() if 'language_model' in name and '.self_attn.' in name
                   and name.split('.')[-1] in ('q_proj', 'k_proj', 'v_proj', 'o_proj')]
        if not targets:
            raise ValueError('No matching language-attention projections')
        for parameter in model.parameters():
            parameter.requires_grad = False
        if a.init_adapter:
            model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=.05,
                target_modules=targets, bias='none', task_type=TaskType.CAUSAL_LM))
        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if not trainable or any('language_model' not in name or 'lora_' not in name or 'visual' in name for name, _ in trainable):
            raise ValueError('Only language-model attention LoRA parameters may be trainable')
        if sum(p.numel() for _, p in trainable) != 23592960:
            raise ValueError('Unexpected trainable parameter count versus original recipe')
        # A bounded snapshot verifies that smoke optimization actually changes LoRA weights.
        probe_name, probe_parameter = next((n, p) for n, p in trainable if 'lora_B' in n)
        probe_before = probe_parameter.detach().float().cpu().clone()
        model.config.use_cache = False
        checkpoint.mkdir(parents=True)
        meta.update(status='training', peft=peft.__version__, weight_sha256=weights,
                    gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                    trainable_parameters=sum(p.numel() for _,p in trainable),
                    trainable_parameter_names=[n for n,_ in trainable],
                    model_loading_seconds=time.perf_counter()-loading_start)
        write_json(out/'run.json', meta)
        torch.cuda.reset_peak_memory_stats()
        durations = []

        class RuntimeCallback(TrainerCallback):
            def on_step_begin(self, args, state, control, **kwargs):
                self.started = time.perf_counter()
            def on_step_end(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                duration = time.perf_counter()-self.started
                durations.append(duration)
                append_jsonl(out/'step_runtime.jsonl', dict(timestamp=utc(), step=state.global_step,
                    seconds=duration, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            def on_log(self, args, state, control, logs=None, **kwargs):
                logger.info('step=%s %s', state.global_step, json.dumps(logs, allow_nan=False))

        class CheckedTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                outputs = model(**inputs)
                if not torch.isfinite(outputs.loss):
                    raise ValueError('Nonfinite training loss')
                return (outputs.loss, outputs) if return_outputs else outputs.loss

        training_args = TrainingArguments(output_dir=str(checkpoint/'trainer'),
            per_device_train_batch_size=2, gradient_accumulation_steps=8, num_train_epochs=1,
            learning_rate=2e-5, weight_decay=.01, warmup_ratio=.03, lr_scheduler_type='cosine',
            bf16=True, tf32=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            dataloader_num_workers=0, remove_unused_columns=False, report_to='none', save_strategy='no',
            logging_steps=1 if a.smoke else 5, logging_nan_inf_filter=False, seed=a.seed,
            data_seed=a.seed, disable_tqdm=True, optim='adamw_torch')
        trainer = CheckedTrainer(model=model, args=training_args, train_dataset=encoded,
            data_collator=lambda samples: collate(samples, processor.tokenizer.pad_token_id), callbacks=[RuntimeCallback()])
        trainer.model_accepts_loss_kwargs = False
        result = trainer.train()
        if trainer.state.global_step != meta['expected_steps'] or not math.isfinite(result.training_loss):
            raise ValueError('Unexpected final optimizer step count or training loss')
        probe_change = (probe_parameter.detach().float().cpu() - probe_before).abs().max().item()
        if probe_change == 0:
            raise ValueError('LoRA update probe is unchanged after optimizer steps')
        model.save_pretrained(checkpoint/'adapter', safe_serialization=True)
        processor.save_pretrained(checkpoint/'adapter')
        trainer.save_state()
        observed_step = statistics.median(durations[1:] or durations)
        meta.update(status='trained-awaiting-independent-reload', completed_at=utc(),
            global_step=trainer.state.global_step, train_metrics=result.metrics,
            adapter_sha256=sha256_file(checkpoint/'adapter/adapter_model.safetensors'),
            median_optimizer_step_seconds=observed_step, projected_500_step_seconds=500*observed_step,
            max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), max_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
            updated_parameter_probe=probe_name, updated_parameter_max_abs_change=probe_change,
            runtime_seconds=time.perf_counter()-started)
        write_json(out/'run.json', meta)
        write_json(checkpoint/'run.json', meta)
        logger.info('Training complete; independent eval reload still required. steps=%s projection=%ss', trainer.state.global_step, 500*observed_step)
    except BaseException as error:
        meta.update(status='failed', failed_at=utc(), error=f'{type(error).__name__}: {error}',
                    runtime_seconds=time.perf_counter()-started)
        write_json(out/'run.json', meta)
        logger.exception('Training/audit aborted without dropping examples')
        raise


if __name__ == '__main__':
    main()
