#!/usr/bin/env python3
"""Verify integrity of a local Go-MLLM-Bench dataset checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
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


def verify_records_and_media(root: Path) -> list[str]:
    errors: list[str] = []
    benchmark_checks = [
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
    ]
    for rel_jsonl, media_base, expected_rows in benchmark_checks:
        jp = root / rel_jsonl
        if not jp.exists():
            continue
        base = (root / media_base) if media_base else None
        count = 0
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            count += 1
            row = json.loads(line)
            if base is not None and row.get("image_path"):
                if not (base / row["image_path"]).exists():
                    errors.append(f"Missing media {media_base}/{row['image_path']} referenced by {rel_jsonl}")
                    break
        if count != expected_rows:
            errors.append(f"Row count mismatch in {rel_jsonl}: expected {expected_rows}, got {count}")

    # Training row checks + media presence (either unpacked media/ or packed media_shards/)
    sft_root = root / "training/static_sft"
    if sft_root.exists():
        media_names: set[str] = set()
        if (sft_root / "media").is_dir():
            media_names = {p.name for p in (sft_root / "media").iterdir() if p.is_file()}
        elif (sft_root / "media_shards/shards_manifest.json").exists():
            m = json.loads((sft_root / "media_shards/shards_manifest.json").read_text(encoding="utf-8"))
            for shard in m["shards"]:
                sp = sft_root / "media_shards" / shard["shard"]
                if sp.exists():
                    with tarfile.open(sp, "r") as tf:
                        for name in tf.getnames():
                            media_names.add(os.path.basename(name))
        if media_names and len(media_names) != 20120:
            errors.append(f"Expected 20120 static SFT images, found {len(media_names)}")

        sft_checks = [
            ("cohort_2k/train_records.jsonl", 2000),
            ("cohort_2k/B3.jsonl", 4000),
            ("cohort_8k/train_records.jsonl", 8000),
            ("cohort_8k/B3.jsonl", 16000),
            ("cohort_20k/train_records.jsonl", 20000),
            ("cohort_20k/B1E.jsonl", 20000),
            ("cohort_20k/B1U.jsonl", 40000),
            ("cohort_20k/B1T.jsonl", 82464),
            ("cohort_20k/B2.jsonl", 20000),
            ("cohort_20k/B3.jsonl", 40000),
            ("validation_120/records.jsonl", 120),
        ]
        for rel, expected_rows in sft_checks:
            jp = sft_root / rel
            if not jp.exists():
                continue
            count = 0
            for line in jp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                count += 1
                if media_names:
                    row = json.loads(line)
                    img = row.get("image_path")
                    if img and os.path.basename(img) not in media_names:
                        errors.append(f"Missing SFT image {img} referenced by {rel}")
                        break
            if count != expected_rows:
                errors.append(f"Row count mismatch in training/static_sft/{rel}: expected {expected_rows}, got {count}")

    update_checks = [
        ("training/update_sft/update_train.jsonl", 8000),
        ("training/update_sft/update_validation.jsonl", 800),
    ]
    for rel, expected_rows in update_checks:
        jp = root / rel
        if jp.exists():
            count = sum(1 for l in jp.read_text(encoding="utf-8").splitlines() if l.strip())
            if count != expected_rows:
                errors.append(f"Row count mismatch in {rel}: expected {expected_rows}, got {count}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=".", help="Path to local Go-MLLM-Bench dataset root")
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Fail if any file listed in SHA256SUMS.txt is absent",
    )
    args = parser.parse_args()
    root = Path(args.dataset_dir).resolve()
    checked, skipped, errs = verify_checksums(root, args.require_all)
    errs.extend(verify_records_and_media(root))
    print(f"Verified {checked} checksummed files (skipped {skipped} absent optional files).")
    if errs:
        for e in errs[:30]:
            print("ERROR:", e)
        raise SystemExit(1)
    print("OK: Go-MLLM-Bench dataset integrity verified.")


if __name__ == "__main__":
    main()
