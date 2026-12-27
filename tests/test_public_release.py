"""Regression checks for the CLI used by readers of the camera-ready paper."""
import json

import pytest

from experiments.native_supervision import messages, training_image
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.cli import main
from go_mllm_bench.frozen import validate_release
from go_mllm_bench.prompts import build_prompt, SYSTEM_PROMPT
from go_mllm_bench.utils import iter_jsonl, write_jsonl


@pytest.fixture
def position(tmp_path):
    image = tmp_path / "board.png"
    image.write_bytes(b"test fixture")
    board = ["." * 19] * 19
    board[15] = "...B..............."
    row = dict(position_id="p", board=board, image_path=image.name, to_play="W", komi=7.5,
               clean_sgf="(;SZ[19]KM[7.5];B[dp])", last_move="D4", human_next_move="Q16",
               legal_moves=["Q16", "PASS"], superko_forbidden_moves=[],
               target=dict(best_move="Q16", top_moves=["Q16"], black_score_lead=0, black_winrate=0.5))
    path = tmp_path / "records.jsonl"
    write_jsonl(path, [row])
    return path, row


@pytest.mark.parametrize("cell", protocol.CELLS)
def test_cli_uses_frozen_prompts_and_budgets(position, capsys, cell):
    path, row = position
    task, modality = cell.split(":")
    output = path.with_name("preview.jsonl")
    main(["infer", "--records", str(path), "--output", str(output), "--model", "test",
          "--task", task, "--modality", modality, "--dry-run"])
    preview = json.loads(capsys.readouterr().out)
    text, image = protocol.prompt(row, task, modality, path.parent)
    assert preview["preview"] == [{"position_id": "p", "prompt": text, "image": str(image) if image else None}]
    assert preview["system"] == protocol.SYSTEM
    assert preview["max_tokens"] == protocol.BUDGETS[task]
    assert not output.exists()


@pytest.mark.parametrize("task,metric", [
    ("last_move", "last_move_accuracy"), ("board", "exact_board_accuracy"),
    ("human", "human_next_move_accuracy"), ("katago", "teacher_top5_hit"),
])
def test_oracle_round_trip(position, capsys, task, metric):
    path, _ = position
    out = path.with_name("predictions.jsonl")
    args = ["--records", str(path), "--task", task]
    main(["oracle", *args, "--output", str(out)])
    assert json.loads(capsys.readouterr().out)["written"] == 1
    main(["evaluate", *args, "--predictions", str(out)])
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert metrics["examples"] == metrics[metric] == 1


def test_invalid_t4_responses_stay_in_denominator(position, capsys):
    path, row = position
    target = row["target"]
    invalid = [json.dumps(dict(target, extra=True)), json.dumps(dict(target, top_moves=["PASS"])),
               json.dumps(dict(target, black_score_lead=10**400)),
               '{"best_move":"Q16",' + json.dumps(target)[1:], None]
    write_jsonl(path, [dict(row, position_id=str(i)) for i in range(len(invalid) + 1)])
    pred = path.with_name("predictions.jsonl")
    write_jsonl(pred, [dict(position_id=str(i), response=value) for i, value in enumerate(invalid)])
    main(["evaluate", "--records", str(path), "--task", "katago", "--predictions", str(pred)])
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert metrics["examples"] == 6 and metrics["predictions_matched"] == 5
    assert metrics["schema_valid_rate"] == metrics["teacher_top5_hit"] == 0


def test_shared_and_original_training_layouts(tmp_path):
    cohort = tmp_path / "cohort_20k"
    shared = tmp_path / "media/p.png"
    shared.parent.mkdir()
    shared.touch()
    row = dict(system="system", prompt="prompt", answer="answer", image_path="media/p.png")
    assert training_image(cohort, row["image_path"]) == shared
    assert messages(row, cohort)[1]["content"][0]["image"] == str(shared)
    own = cohort / "media/p.png"
    own.parent.mkdir(parents=True)
    own.touch()
    assert training_image(cohort, row["image_path"]) == own


def test_public_matrix(data_root):
    release = data_root / "benchmark/go_mllm_bench_300"
    if not release.is_dir():
        pytest.skip("Requires the public benchmark snapshot")
    rows = {r["position_id"]: r for r in validate_release(release)}
    assert len(rows) == 300
    assert SYSTEM_PROMPT == protocol.SYSTEM
    requests = list(iter_jsonl(release / "requests.jsonl"))
    assert len(requests) == 2400
    for q in requests:
        text, _ = build_prompt(rows[q["position_id"]], q["task"], q["modality"], release / "records.jsonl")
        assert text == q["prompt"]
