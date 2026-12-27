"""Use the public snapshot for integration tests, with the original lab layout as a fallback."""
import os
from pathlib import Path

import pytest

from go_mllm_bench.utils import iter_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def data_root():
    return Path(os.environ.get("GO_MLLM_DATASET", ROOT / "datasets/go-mllm-bench")).resolve()


@pytest.fixture(scope="session")
def release_path(data_root):
    def resolve(public, original):
        for path in (data_root / public, ROOT / "artifacts" / original):
            if path.exists():
                return path
        pytest.skip(f"Requires the dataset snapshot ({public})")
    return resolve


@pytest.fixture(scope="session")
def diagnostic_records(release_path):
    path = release_path("benchmark/visual_stress/robustness_12/records.jsonl",
                        "diagnostic_dev12_20260906/records.jsonl")
    # The identity rendering has the original SGF, board, labels and legal moves.
    rows = [r for r in iter_jsonl(path) if r.get("variant", "d4_0") == "d4_0"]
    assert len(rows) == 12
    return rows


@pytest.fixture(scope="session")
def static_splits(release_path, diagnostic_records):
    train = release_path("training/static_sft/cohort_2k", "training_pilot_2k_v1_20260906")
    val = release_path("training/static_sft/validation_120", "training_pilot_2k_v1_20260906/validation")
    test = release_path("benchmark/go_mllm_bench_300", "go_mllm_bench_v1")
    return train, [
        list(iter_jsonl(train / "train_records.jsonl")),
        list(iter_jsonl(val / "records.jsonl")),
        list(iter_jsonl(test / "records.jsonl")),
        diagnostic_records,
    ]
