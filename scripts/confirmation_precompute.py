"""Validate label-free frozen requests and prepare native model inputs."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import sha256_file

FIELDS = {"position_id", "game_id", "task", "modality", "prompt", "prompt_sha256", "image_path", "image_sha256", "max_new_tokens"}


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def messages_for(item, bundle):
    content = ([{"type": "image", "image": str(bundle / item["image_path"])}] if item["image_path"] else [])
    content += [{"type": "text", "text": item["prompt"]}]
    return [{"role": "system", "content": [{"type": "text", "text": protocol.SYSTEM}]},
            {"role": "user", "content": content}]


def validate_item(item, bundle):
    if set(item) != FIELDS:
        raise ValueError("Bundle item has unexpected/missing fields (labels forbidden)")
    if item["task"] + ":" + item["modality"] not in protocol.CELLS:
        raise ValueError("Unknown task/input cell")
    if item["max_new_tokens"] != protocol.BUDGETS[item["task"]]:
        raise ValueError("Generation budget changed")
    if item["prompt_sha256"] != hashlib.sha256((protocol.SYSTEM + "\n" + item["prompt"]).encode()).hexdigest():
        raise ValueError("Prompt fingerprint mismatch")
    if bool(item["image_path"]) != (item["modality"] == "image"):
        raise ValueError("Image/input condition mismatch")
    if item["image_path"]:
        path = bundle / item["image_path"]
        if not path.resolve().is_relative_to(bundle.resolve()) or sha256_file(path) != item["image_sha256"]:
            raise ValueError("Image fingerprint/path mismatch")
