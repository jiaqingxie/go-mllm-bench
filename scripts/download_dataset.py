#!/usr/bin/env python3
"""Download Go-MLLM-Bench benchmark and/or training datasets from Hugging Face."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_REPO_ID = "jiaxie/go-mllm-bench"

SUBSET_PATTERNS = {
    "benchmark": ["README.md", "SHA256SUMS.txt", "verify_dataset.py", "benchmark/**"],
    "training": ["README.md", "SHA256SUMS.txt", "verify_dataset.py", "unpack_training_media.py",
                 "training/**", "data/train_static_sft/**", "data/state_updates/train-*.parquet",
                 "data/state_updates/validation-*.parquet"],
    "all": None,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repository ID")
    parser.add_argument(
        "--subset",
        choices=tuple(SUBSET_PATTERNS),
        default="benchmark",
        help="Download benchmark splits only (~200 MB), training splits (~2.1 GB), or all (~2.3 GB)",
    )
    parser.add_argument("--local-dir", default="./datasets/go-mllm-bench", help="Destination directory")
    parser.add_argument("--revision", default="main", help="Dataset git revision")
    parser.add_argument("--endpoint", default=None, help="Optional HF_ENDPOINT mirror URL")
    args = parser.parse_args()

    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required. Install with: pip install 'huggingface_hub>=0.24'"
        ) from exc

    local_dir = Path(args.local_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns = SUBSET_PATTERNS[args.subset]
    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    print(f"Downloaded {args.repo_id} ({args.subset}) to {path}")


if __name__ == "__main__":
    main()
