"""Validate the public 300-game release against its original request ledger."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import protocol_v02 as protocol
from .utils import iter_jsonl, sha256_file

MANIFEST_SHA256 = "12fab2f6e11f2d997fe9e8a15bed73e49a1a1b269247c189a90565db17e7dac5"


def validate_release(release: Path) -> list[dict]:
    """Verify every input before spending inference budget, also for partial runs."""
    path = release / "manifest.json"
    if sha256_file(path) != MANIFEST_SHA256:
        raise ValueError("Expected the original Go-MLLM-Bench 300-v1 manifest")
    manifest = json.loads(path.read_text())
    for name in ("records", "requests"):
        if sha256_file(release / f"{name}.jsonl") != manifest[f"{name}_sha256"]:
            raise ValueError(f"Frozen {name} changed")
    if manifest["max_new_tokens"] != protocol.BUDGETS or tuple(manifest["cells"]) != protocol.CELLS:
        raise ValueError("Generation budgets or task matrix changed")
    records = list(iter_jsonl(release / "records.jsonl"))
    expected = {(r["position_id"], cell): r for r in records for cell in protocol.CELLS}
    if len(expected) != manifest["requests"] or len(records) != manifest["records"]:
        raise ValueError("Unexpected number of positions or tasks")
    for r in records:
        if sha256_file(release / r["image_path"]) != r["image_sha256"]:
            raise ValueError("Image changed: " + r["position_id"])
    for item in iter_jsonl(release / "requests.jsonl"):
        task, modality = item["task"], item["modality"]
        key = (item["position_id"], f"{task}:{modality}")
        record = expected.pop(key, None)
        if record is None:
            raise ValueError(f"Duplicate or unknown request: {key}")
        text, image = protocol.prompt(record, task, modality, release)
        digest = hashlib.sha256((protocol.SYSTEM + "\n" + text).encode()).hexdigest()
        if (item["prompt"] != text or item["prompt_sha256"] != digest
                or item["max_new_tokens"] != protocol.BUDGETS[task]
                or item["game_id"] != record["game_id"]
                or item["image_path"] != (record["image_path"] if image else None)
                or item["image_sha256"] != (record["image_sha256"] if image else None)):
            raise ValueError(f"Request differs from the frozen release: {key}")
    if expected:
        raise ValueError("Incomplete request ledger")
    return records
