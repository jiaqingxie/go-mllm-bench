#!/usr/bin/env python3
"""Verify integrity of a local Go-MLLM-Bench dataset checkout (Parquet viewer + raw JSONLs)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(root: Path, require_all: bool) -> tuple[int, int, list[str]]:
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.exists():
        return 0, 0, ["Missing SHA256SUMS.txt"]
    checked = 0
    skipped = 0
    errors: list[str] = []
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = root / rel
        if not target.exists():
            if require_all:
                errors.append(f"Missing file: {rel}")
            else:
                skipped += 1
            continue
        actual = sha256_file(target)
        if actual != expected:
            errors.append(f"SHA256 mismatch: {rel} (expected {expected[:12]}, got {actual[:12]})")
        checked += 1
    return checked, skipped, errors


def verify_parquet_splits(root: Path, require_all: bool = False) -> list[str]:
    errors: list[str] = []
    data_dir = root / "data"
    if not data_dir.exists():
        return ["Missing data/ directory"] if require_all else errors
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return ["Install pyarrow to verify the Parquet files"]

    expected_counts = {
        "benchmark_300/test": 300,
        "benchmark_300/queries": 2400,
        "fresh_1000/test": 1000,
        "style_120/test": 360,
        "tracking_6/test": 66,
        "state_updates/train": 8000,
        "state_updates/validation": 800,
        "state_updates/test_representative": 600,
        "state_updates/test_capture_ko": 240,
        "rule_history_120/test": 120,
        "visual_stress/marker_120": 480,
        "visual_stress/robustness_12": 132,
        "visual_stress/renderer_120": 240,
        "train_static_sft/train_20k": 20000,
        "train_static_sft/validation_120": 120,
    }
    for prefix, expected in expected_counts.items():
        cfg, split = prefix.split("/")
        shards = sorted((data_dir / cfg).glob(f"{split}-*.parquet"))
        if not shards:
            if require_all:
                errors.append(f"Missing Parquet split: {prefix}")
            continue
        if prefix == "train_static_sft/validation_120":
            for shard in shards:
                for field in ("question_board", "question_katago"):
                    values = pq.read_table(shard, columns=[field])[field].to_pylist()
                    if any(not value or not value.strip() for value in values):
                        errors.append(f"Empty {field} in {shard.name}")
        total = sum(pq.read_metadata(s).num_rows for s in shards)
        if total != expected:
            errors.append(f"Parquet row mismatch for {prefix}: expected {expected}, got {total}")
    return errors


def verify_raw_jsonls(root: Path) -> list[str]:
    errors: list[str] = []
    checks = [
        ("benchmark/go_mllm_bench_300/records.jsonl", "benchmark/go_mllm_bench_300", 300),
        ("benchmark/go_mllm_bench_300/requests.jsonl", "benchmark/go_mllm_bench_300", 2400),
        ("benchmark/fresh_1000/static_fresh.jsonl", "benchmark/fresh_1000", 1000),
        ("benchmark/fresh_1000/requests.jsonl", "benchmark/fresh_1000", 8000),
        ("benchmark/style_120/style_paired.jsonl", "benchmark/style_120", 360),
        ("benchmark/style_120/requests.jsonl", "benchmark/style_120", 1080),
        ("benchmark/tracking_6/records.jsonl", "benchmark/tracking_6", 66),
        ("benchmark/update_eval/update_representative.jsonl", None, 600),
        ("benchmark/update_eval/update_enriched.jsonl", None, 240),
        ("benchmark/rule_history_120/rule_history_challenge.jsonl", None, 120),
        ("benchmark/visual_stress/marker_120/marker_records.jsonl", "benchmark/visual_stress/marker_120", 480),
        ("benchmark/visual_stress/robustness_12/records.jsonl", "benchmark/visual_stress/robustness_12", 132),
        ("benchmark/visual_stress/renderer_120/interface_records.jsonl", "benchmark/visual_stress/renderer_120", 120),
        ("benchmark/closedloop_5/records.jsonl", "benchmark/closedloop_5", 5),
        ("training/static_sft/cohort_2k/train_records.jsonl", None, 2000),
        ("training/static_sft/cohort_8k/train_records.jsonl", None, 8000),
        ("training/static_sft/cohort_20k/train_records.jsonl", None, 20000),
        ("training/static_sft/validation_120/records.jsonl", None, 120),
        ("training/update_sft/update_train.jsonl", None, 8000),
        ("training/update_sft/update_validation.jsonl", None, 800),
    ]
    for rel_jsonl, media_base, expected_rows in checks:
        jp = root / rel_jsonl
        if not jp.exists():
            continue
        base = (root / media_base) if media_base else None
        count = 0
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            count += 1
            if base is not None:
                row = json.loads(line)
                img = row.get("image_path")
                if img and not (base / img).exists():
                    errors.append(f"Missing media {media_base}/{img} referenced by {rel_jsonl}")
                    break
        if count != expected_rows:
            errors.append(f"Row count mismatch in {rel_jsonl}: expected {expected_rows}, got {count}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=".", help="Path to local Go-MLLM-Bench dataset root")
    parser.add_argument("--require-all", action="store_true", help="Fail if any file in SHA256SUMS.txt is absent")
    args = parser.parse_args()
    root = Path(args.dataset_dir).resolve()
    checked, skipped, errs = verify_checksums(root, args.require_all)
    errs.extend(verify_parquet_splits(root, args.require_all))
    errs.extend(verify_raw_jsonls(root))
    print(f"Verified {checked} checksummed files (skipped {skipped} absent optional files).")
    if errs:
        for e in errs[:30]:
            print("ERROR:", e)
        raise SystemExit(1)
    print("OK: Go-MLLM-Bench dataset (Parquet viewer + raw JSONLs) verified.")


if __name__ == "__main__":
    main()
