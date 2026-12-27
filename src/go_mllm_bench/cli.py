from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .data import audit_data, build_dev_release
from .export import export_qwen
from .inference import run_inference
from .metrics import evaluate
from .prompts import target_for_task
from .utils import iter_jsonl, write_jsonl


TASKS = ("board", "last_move", "human", "katago")
MODALITIES = ("image", "board_text", "sgf")


def _dump(payload: Any, output: str | None = None) -> None:
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def _predictions_by_id(path: str | Path) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        identifier = str(row.get("position_id", row.get("id", "")))
        if not identifier:
            raise ValueError(f"prediction in {path} is missing position_id")
        if identifier in predictions:
            raise ValueError(f"duplicate prediction for {identifier} in {path}")
        predictions[identifier] = row
    return predictions


def _oracle(records_path: str, output_path: str, task: str, limit: int | None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for record in iter_jsonl(records_path):
        try:
            target = target_for_task(record, task, records_path)
        except (KeyError, OSError, ValueError):
            continue
        rows.append({"position_id": record["position_id"], "prediction": target, "oracle": True})
        if limit is not None and len(rows) >= limit:
            break
    count = write_jsonl(output_path, rows)
    return {"task": task, "records": records_path, "output": output_path, "written": count}


def _parse_task_limits(values: list[str] | None) -> dict[str, int]:
    limits: dict[str, int] = {}
    for value in values or []:
        try:
            task, raw_count = value.split("=", 1)
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(f"invalid --task-limit {value!r}; expected TASK=COUNT") from exc
        if task not in TASKS or count < 0:
            raise ValueError(f"invalid --task-limit {value!r}")
        limits[task] = count
    return limits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="go-mllm-bench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="audit data integrity and cross-corpus leakage")
    audit.add_argument("--data-root", default="data")
    audit.add_argument("--output")
    audit.add_argument("--skip-media-check", action="store_true")

    release = subparsers.add_parser("build-release", help="build leakage-clean public dev sets")
    release.add_argument("--data-root", default="data")
    release.add_argument("--output-dir", default="artifacts/benchmark_v0")
    release.add_argument("--static-corpus", default="human-training-100k")
    release.add_argument("--trajectory-corpus", default="human-training-34675")

    oracle = subparsers.add_parser("oracle", help="write gold predictions to validate an evaluator")
    oracle.add_argument("--records", required=True)
    oracle.add_argument("--task", required=True, choices=TASKS)
    oracle.add_argument("--output", required=True)
    oracle.add_argument("--limit", type=int)

    evaluation = subparsers.add_parser("evaluate", help="evaluate JSONL predictions")
    evaluation.add_argument("--records", required=True)
    evaluation.add_argument("--predictions", required=True)
    evaluation.add_argument("--task", required=True, choices=TASKS)
    evaluation.add_argument("--output")
    evaluation.add_argument("--limit", type=int)

    inference = subparsers.add_parser("infer", help="run an OpenAI-compatible local endpoint")
    inference.add_argument("--records", required=True)
    inference.add_argument("--output", required=True)
    inference.add_argument("--task", required=True, choices=TASKS)
    inference.add_argument("--modality", required=True, choices=MODALITIES)
    inference.add_argument("--model", required=True)
    inference.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    inference.add_argument("--limit", type=int)
    inference.add_argument("--split")
    inference.add_argument("--timeout", type=float, default=180.0)
    inference.add_argument("--max-tokens", type=int, default=1024)
    inference.add_argument("--dry-run", action="store_true")

    hf_inference = subparsers.add_parser("infer-hf", help="run Qwen3-VL directly on a CUDA worker")
    hf_inference.add_argument("--records", required=True)
    hf_inference.add_argument("--output", required=True)
    hf_inference.add_argument("--task", required=True, choices=TASKS)
    hf_inference.add_argument("--modality", required=True, choices=MODALITIES)
    hf_inference.add_argument("--model", required=True)
    hf_inference.add_argument("--adapter")
    hf_inference.add_argument("--limit", type=int)
    hf_inference.add_argument("--split")
    hf_inference.add_argument("--max-new-tokens", type=int, default=1024)
    hf_inference.add_argument("--min-pixels", type=int, default=200704)
    hf_inference.add_argument("--max-pixels", type=int, default=802816)
    hf_inference.add_argument("--attention", default="flash_attention_2")

    export = subparsers.add_parser("export-qwen", help="export official Qwen-VL SFT JSONL")
    export.add_argument("--records", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--task", action="append", choices=TASKS, required=True)
    export.add_argument("--modality", action="append", choices=MODALITIES, default=None)
    export.add_argument("--split", default="train")
    export.add_argument("--limit-per-task", type=int)
    export.add_argument(
        "--task-limit",
        action="append",
        help="per-task cap as TASK=COUNT; overrides --limit-per-task",
    )
    export.add_argument("--seed", type=int, default=20260904)
    export.add_argument("--no-shuffle", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "audit":
        result = audit_data(args.data_root, check_media=not args.skip_media_check)
        _dump(result, args.output)
    elif args.command == "build-release":
        _dump(build_dev_release(args.data_root, args.output_dir, args.static_corpus, args.trajectory_corpus))
    elif args.command == "oracle":
        _dump(_oracle(args.records, args.output, args.task, args.limit))
    elif args.command == "evaluate":
        references = list(iter_jsonl(args.records))
        if args.limit is not None:
            references = references[: args.limit]
        predictions = _predictions_by_id(args.predictions)
        _dump(evaluate(references, predictions, args.task, args.records), args.output)
    elif args.command == "infer":
        _dump(
            run_inference(
                args.records,
                args.output,
                args.task,
                args.modality,
                args.model,
                args.endpoint,
                args.limit,
                args.split,
                args.timeout,
                args.max_tokens,
                args.dry_run,
            )
        )
    elif args.command == "infer-hf":
        from .hf_inference import run_hf_inference

        _dump(
            run_hf_inference(
                args.records,
                args.output,
                args.task,
                args.modality,
                args.model,
                args.adapter,
                args.limit,
                args.split,
                args.max_new_tokens,
                args.min_pixels,
                args.max_pixels,
                args.attention,
            )
        )
    elif args.command == "export-qwen":
        _dump(
            export_qwen(
                args.records,
                args.output,
                args.task,
                args.modality or ["image"],
                args.split,
                args.limit_per_task,
                _parse_task_limits(args.task_limit),
                args.seed,
                not args.no_shuffle,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
