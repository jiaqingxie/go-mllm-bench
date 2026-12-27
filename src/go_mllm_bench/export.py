from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .prompts import SYSTEM_PROMPT, build_prompt, compact_target
from .utils import iter_jsonl, write_jsonl


def export_qwen(
    records_path: str | Path,
    output_path: str | Path,
    tasks: list[str],
    modalities: list[str],
    split: str = "train",
    limit_per_task: int | None = None,
    task_limits: dict[str, int] | None = None,
    seed: int = 20260904,
    shuffle: bool = True,
) -> dict[str, Any]:
    records_path = Path(records_path).resolve()
    records = [record for record in iter_jsonl(records_path) if record.get("split") == split]
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for task in tasks:
        for modality in modalities:
            if task in {"board", "last_move"} and modality != "image":
                continue
            candidates = list(records)
            rng.shuffle(candidates)
            emitted = 0
            key = f"{modality}:{task}"
            for record in candidates:
                task_limit = (task_limits or {}).get(task, limit_per_task)
                if task_limit is not None and emitted >= task_limit:
                    break
                try:
                    prompt, image_path = build_prompt(record, task, modality, records_path)
                    target = compact_target(record, task, records_path)
                except (KeyError, OSError, ValueError):
                    continue
                if image_path is not None and not image_path.is_file():
                    continue
                row: dict[str, Any] = {
                    "id": f"{record['position_id']}-{modality}-{task}",
                    "conversations": [
                        {
                            "from": "human",
                            "value": f"[System]\n{SYSTEM_PROMPT}\n\n{prompt}",
                        },
                        {"from": "gpt", "value": target},
                    ],
                }
                if image_path is not None:
                    row["image"] = str(image_path)
                rows.append(row)
                emitted += 1
            counts[key] = emitted

    if shuffle:
        rng.shuffle(rows)
    written = write_jsonl(output_path, rows)
    return {
        "records_source": str(records_path),
        "output": str(Path(output_path).resolve()),
        "split": split,
        "tasks": tasks,
        "modalities": modalities,
        "counts": counts,
        "total": written,
        "seed": seed,
    }
