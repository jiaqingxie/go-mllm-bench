from __future__ import annotations

import base64
import json
import mimetypes
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .prompts import SYSTEM_PROMPT, build_prompt
from .protocol_v02 import BUDGETS, VERSION
from .utils import iter_jsonl, write_jsonl


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def make_messages(prompt: str, image_path: Path | None) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if image_path is None:
        messages.append({"role": "user", "content": prompt})
    else:
        text_prompt = prompt.replace("<image>\n", "", 1)
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _data_url(image_path)}},
                    {"type": "text", "text": text_prompt},
                ],
            }
        )
    return messages


def _request_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    timeout: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    latency = time.perf_counter() - started
    content = payload["choices"][0]["message"]["content"]
    metadata = {
        "latency_seconds": latency,
        "usage": payload.get("usage"),
        "response_id": payload.get("id"),
    }
    return str(content), metadata


def run_inference(
    records_path: str | Path,
    output_path: str | Path,
    task: str,
    modality: str,
    model: str,
    endpoint: str,
    limit: int | None = None,
    split: str | None = None,
    timeout: float = 180.0,
    max_tokens: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    records_path = Path(records_path).resolve()
    output_path = Path(output_path).resolve()
    if max_tokens is None:
        max_tokens = BUDGETS[task]
    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists() and not dry_run:
        for row in iter_jsonl(output_path):
            pid = str(row["position_id"])
            if pid in existing or any(row.get(k) != v for k, v in (
                ("protocol", VERSION), ("task", task), ("modality", modality),
                ("model", model), ("max_tokens", max_tokens),
            )):
                raise ValueError("Duplicate or incompatible saved prediction. Use a fresh output file.")
            existing[pid] = row

    selected: list[dict[str, Any]] = []
    for record in iter_jsonl(records_path):
        if split is not None and record.get("split") != split:
            continue
        selected.append(record)
        if limit is not None and len(selected) >= limit:
            break
    selected = [r for r in selected if str(r["position_id"]) not in existing]

    outputs = list(existing.values())
    errors = 0
    previews: list[dict[str, Any]] = []
    for record in selected:
        prompt, image_path = build_prompt(record, task, modality, records_path)
        if image_path is not None and not image_path.is_file():
            raise FileNotFoundError(image_path)
        if dry_run:
            previews.append(
                {
                    "position_id": record["position_id"],
                    "image": str(image_path) if image_path else None,
                    "prompt": prompt,
                }
            )
            continue
        try:
            messages = make_messages(prompt, image_path)
            response, metadata = _request_completion(endpoint, model, messages, timeout, max_tokens)
            row = {
                "position_id": record["position_id"],
                "model": model,
                "task": task,
                "modality": modality,
                "response": response,
                **metadata,
            }
        except (OSError, KeyError, ValueError, urllib.error.HTTPError) as exc:
            errors += 1
            row = {
                "position_id": record["position_id"],
                "model": model,
                "task": task,
                "modality": modality,
                "response": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        row.update(protocol=VERSION, max_tokens=max_tokens)
        outputs.append(row)
        write_jsonl(output_path, outputs)

    return {
        "records": str(records_path),
        "output": None if dry_run else str(output_path),
        "task": task,
        "modality": modality,
        "model": model,
        "system": SYSTEM_PROMPT,
        "max_tokens": max_tokens,
        "selected": len(selected),
        "completed_total": len(outputs),
        "errors_this_run": errors,
        "dry_run": dry_run,
        "preview": previews,
    }

