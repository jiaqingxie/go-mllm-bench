from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .prompts import SYSTEM_PROMPT, build_prompt
from .protocol_v02 import BUDGETS, VERSION
from .utils import iter_jsonl, write_jsonl


def run_hf_inference(
    records_path: str | Path,
    output_path: str | Path,
    task: str,
    modality: str,
    model_path: str | Path,
    adapter_path: str | Path | None = None,
    limit: int | None = None,
    split: str | None = None,
    max_new_tokens: int | None = None,
    min_pixels: int = 200704,
    max_pixels: int = 802816,
    attention: str = "flash_attention_2",
) -> dict[str, Any]:
    """Run Qwen3-VL directly with Transformers on a CUDA worker."""
    try:
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError("infer-hf requires torch and transformers>=4.57") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("infer-hf requires a CUDA device; use infer --dry-run on CPU")
    transformers_version = getattr(transformers, "__version__", "unknown")
    version_parts = transformers_version.split(".")
    try:
        if tuple(int(part) for part in version_parts[:2]) < (4, 57):
            raise RuntimeError(f"Qwen3-VL requires transformers>=4.57, found {transformers_version}")
    except ValueError:
        pass

    records_path = Path(records_path).resolve()
    output_path = Path(output_path).resolve()
    model_path = Path(model_path).resolve()
    if max_new_tokens is None:
        max_new_tokens = BUDGETS[task]
    identity = dict(protocol=VERSION, task=task, modality=modality, model=str(model_path),
                    adapter=str(Path(adapter_path).resolve()) if adapter_path else None,
                    max_new_tokens=max_new_tokens)
    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for row in iter_jsonl(output_path):
            pid = str(row["position_id"])
            if pid in existing or any(row.get(k) != v for k, v in identity.items()):
                raise ValueError("Duplicate or incompatible saved prediction. Use a fresh output file.")
            existing[pid] = row

    load_started = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=attention,
        local_files_only=True,
    )
    if adapter_path is not None:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("--adapter requires peft") from exc
        model = PeftModel.from_pretrained(model, str(Path(adapter_path).resolve()))
    model.eval()
    processor = AutoProcessor.from_pretrained(
        str(model_path),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        local_files_only=True,
    )
    load_seconds = time.perf_counter() - load_started

    outputs = list(existing.values())
    attempted = errors = selected = 0
    for record in iter_jsonl(records_path):
        if split is not None and record.get("split") != split:
            continue
        if limit is not None and selected >= limit:
            break
        selected += 1
        position_id = str(record["position_id"])
        if position_id in existing:
            continue
        attempted += 1
        started = time.perf_counter()
        try:
            prompt, image_path = build_prompt(record, task, modality, records_path)
            prompt = prompt.replace("<image>\n", "", 1)
            if image_path is None:
                user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            else:
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                user_content = [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": prompt},
                ]
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                },
                {"role": "user", "content": user_content},
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            inputs = inputs.to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            trimmed = [output[len(source) :] for source, output in zip(inputs.input_ids, generated)]
            response = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            row = {
                "position_id": position_id,
                "model": str(model_path),
                "adapter": str(Path(adapter_path).resolve()) if adapter_path else None,
                "task": task,
                "modality": modality,
                "response": response,
                "latency_seconds": time.perf_counter() - started,
                "input_tokens": int(inputs.input_ids.shape[-1]),
                "output_tokens": int(trimmed[0].shape[-1]),
                "cuda_peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
            }
        except Exception as exc:
            errors += 1
            row = {
                "position_id": position_id,
                "model": str(model_path),
                "adapter": str(Path(adapter_path).resolve()) if adapter_path else None,
                "task": task,
                "modality": modality,
                "response": None,
                "error": f"{type(exc).__name__}: {exc}",
                "latency_seconds": time.perf_counter() - started,
            }
        row.update(identity)
        outputs.append(row)
        write_jsonl(output_path, outputs)

    return {
        "records": str(records_path),
        "output": str(output_path),
        "task": task,
        "modality": modality,
        "model": str(model_path),
        "adapter": str(Path(adapter_path).resolve()) if adapter_path else None,
        "attempted": attempted,
        "completed_total": len(outputs),
        "errors_this_run": errors,
        "model_load_seconds": load_seconds,
        "transformers_version": transformers_version,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "max_new_tokens": max_new_tokens,
    }
