#!/usr/bin/env python3
"""Single-load, resumable HF evaluation of an immutable static release."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.frozen import MANIFEST_SHA256, validate_release
from go_mllm_bench.utils import iter_jsonl, sha256_file, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", "--bundle", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Directory containing local model weights and config.json")
    parser.add_argument("--output", type=Path, help="Output directory for the run and its eight prediction files")
    parser.add_argument("--limit", type=int, help="Number of positions (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="Verify the release and prompts without CUDA")
    parser.add_argument("--attention", default="sdpa")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    release = args.release.resolve()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((release/"manifest.json").read_text())
    # Preserve the paper's data/runner manifest. The public patch has its own
    # code lock, bound to that exact dataset, with all original paths covered.
    lock = json.loads((root/"manifests/go_mllm_bench_300_runtime.json").read_text())
    if (lock["manifest_sha256"] != MANIFEST_SHA256
            or not set(manifest["code_sha256"]).issubset(lock["code_sha256"])):
        raise SystemExit("Invalid public runtime lock")
    for path,digest in lock["code_sha256"].items():
        if sha256_file(root/path) != digest:
            raise SystemExit("Frozen code changed: "+path)
    records = validate_release(release)[:args.limit]
    if args.dry_run:
        print(json.dumps({"positions": len(records), "cells": len(protocol.CELLS),
                          "requests": len(records)*len(protocol.CELLS), "max_new_tokens": protocol.BUDGETS}))
        return
    if args.model is None or args.output is None:
        parser.error("--model and --output are required for inference")
    model_path, out = args.model.resolve(), args.output.resolve()
    if not (model_path/"config.json").is_file():
        parser.error("--model must point to a downloaded model directory containing config.json")
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA worker is required")
    config = json.loads((model_path/"config.json").read_text())
    kind = config["model_type"]
    processor_args = {"min_pixels":200704,"max_pixels":802816} if kind == "qwen3_vl" else {"crop_to_patches":True,"min_patches":1,"max_patches":12}
    info = {"manifest_sha256":sha256_file(release/"manifest.json"), "model":str(model_path),
            "model_type":kind, "model_config_sha256":sha256_file(model_path/"config.json"),
            "processor_args":processor_args,"limit":len(records),"attention":args.attention,
            "runtime_sha256":sha256_file(root/"manifests/go_mllm_bench_300_runtime.json"),
            "dtype":"bfloat16","decode":"greedy-standard-mode","max_new_tokens":protocol.BUDGETS,
            "transformers":transformers.__version__,"torch":torch.__version__,"cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(0)}
    source_info = model_path/"go_mllm_source.json"
    info["checkpoint_source"] = json.loads(source_info.read_text()) if source_info.exists() else {
        "revision":"ebb281ec70b05090aa6165b016eac8ec08e71b17" if model_path.name == "Qwen3-VL-4B-Instruct" else None,
        "weight_sha256":{p.name:sha256_file(p) for p in sorted(model_path.glob("*.safetensors"))}}
    out.mkdir(parents=True, exist_ok=True)
    run_info = out/"run.json"
    if run_info.exists() and json.loads(run_info.read_text()) != info:
        raise SystemExit("Resume configuration differs; use a new output directory")
    run_info.write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info),flush=True)
    model = AutoModelForImageTextToText.from_pretrained(model_path,torch_dtype=torch.bfloat16,
               device_map="auto",attn_implementation=args.attention,local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(model_path,local_files_only=True,**processor_args)
    for cell in protocol.CELLS:
        task,modality = cell.split(":")
        path = out/"predictions"/(cell.replace(":","_")+".jsonl")
        selected = [r for r in records if task != "human" or r.get("human_next_move")]
        rows = list(iter_jsonl(path)) if path.exists() else []
        if len({r["position_id"] for r in rows}) != len(rows):
            raise SystemExit("Duplicate persisted predictions")
        # Transport/compute errors are retained; resume does not silently resample.
        done = {r["position_id"] for r in rows}
        for record in selected:
            if record["position_id"] in done:
                continue
            text,image = protocol.prompt(record,task,modality,release)
            content = ([{"type":"image","image":str(image)}] if image else []) + [{"type":"text","text":text}]
            messages = [{"role":"system","content":[{"type":"text","text":protocol.SYSTEM}]},
                        {"role":"user","content":content}]
            row = {"position_id":record["position_id"],"task":task,"modality":modality,
                   "prompt_sha256":hashlib.sha256((protocol.SYSTEM+"\n"+text).encode()).hexdigest()}
            started = time.perf_counter()
            try:
                torch.cuda.reset_peak_memory_stats()
                inputs = processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                            return_dict=True,return_tensors="pt",enable_thinking=False).to(model.device)
                inputs.pop("token_type_ids", None)
                input_length = int(inputs.input_ids.shape[-1])
                with torch.inference_mode():
                    outputs = model.generate(**inputs,max_new_tokens=protocol.BUDGETS[task],do_sample=False)
                answer = outputs[0,input_length:]
                row.update(response=processor.decode(answer,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                           input_tokens=input_length,output_tokens=int(answer.shape[0]),
                           finish_reason="length" if answer.shape[0] >= protocol.BUDGETS[task] else "stop",
                           image_tensor_shape=list(inputs.pixel_values.shape) if "pixel_values" in inputs else None,
                           cuda_peak_memory_bytes=int(torch.cuda.max_memory_allocated()))
            except Exception as exc:
                row.update(response=None,error=type(exc).__name__+": "+str(exc))
            row["latency_seconds"] = time.perf_counter()-started
            rows.append(row)
            write_jsonl(path,rows)
            print(f"cell={cell} done={len(rows)}/{len(selected)} seconds={row['latency_seconds']:.2f} error={bool(row.get('error'))}",flush=True)
            if row.get("error"):
                raise SystemExit("Inference error; halted before spending the remaining matrix budget")
        result = protocol.score(records,rows,task)
        metric = out/"metrics"/(cell.replace(":","_")+".json")
        metric.parent.mkdir(parents=True,exist_ok=True)
        metric.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result),flush=True)
    (out/".matrix_succeeded").write_text("complete\n")


if __name__ == "__main__":
    main()
