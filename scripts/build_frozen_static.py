#!/usr/bin/env python3
"""Build a new, self-contained, fail-closed development release; never overwrite."""
import argparse
import json
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.rules_v02 import audit_record
from go_mllm_bench.utils import canonical_state_hash, iter_jsonl, sha256_file, write_jsonl


def check_render(record, image_path):
    # This check is deliberately specific to the source renderer, not a model.
    # Fixed 768px image: intersections 42 + 38*i; four off-grid stone samples.
    with Image.open(image_path) as im:
        im.load()
        if im.size != (768, 768):
            raise ValueError("Unreviewed renderer geometry")
        im = im.convert("RGB")
        found_marker = []
        for row in range(19):
            for col in range(19):
                x, y = 42 + 38 * col, 42 + 38 * row
                samples = [im.getpixel((x+dx, y+dy)) for dx,dy in ((8,8),(8,-8),(-8,8),(-8,-8))]
                value = tuple(statistics.median(p[c] for p in samples) for c in range(3))
                stone = "B" if max(value) < 65 else ("W" if min(value) > 210 else ".")
                if stone != record["board"][row][col]:
                    raise ValueError(f"Image/matrix disagreement at {row},{col}")
                marker_pixel = im.getpixel((x+3,y))
                if (stone == "B" and min(marker_pixel) > 210) or (stone == "W" and max(marker_pixel) < 65):
                    found_marker.append("ABCDEFGHJKLMNOPQRST"[col] + str(19-row))
        expected = [] if record["last_move"] == "PASS" else [record["last_move"]]
        if found_marker != expected:
            raise ValueError(f"Last-move marker mismatch: {found_marker} != {expected}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", default="artifacts/benchmark_v0/static_dev.jsonl")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    source, out = Path(args.records).resolve(), Path(args.output).resolve()
    if out.exists():
        raise SystemExit("Refusing to overwrite a release directory")
    selected, media, exclusions = [], [], []
    for row in iter_jsonl(source):
        image = (source.parent / row["image_path"]).resolve()
        sgf_path = (source.parent / row["sgf_path"]).resolve()
        try:
            if not row.get("human_next_move"):
                raise ValueError("Missing human target for the matched eight-cell panel")
            if not protocol.valid_schema(row["target"], "katago"):
                raise ValueError("Teacher target schema is not valid")
            row.update(audit_record(row, sgf_path.read_bytes()))
            check_render(row, image)
        except (ValueError, KeyError) as exc:
            exclusions.append({"position_id":row["position_id"],"reason":str(exc)})
            continue
        row["image_sha256"] = sha256_file(image)
        row["source_sgf_sha256"] = sha256_file(sgf_path)
        row["image_path"] = "media/" + row["position_id"] + ".png"
        for field in ("sgf_path", "source_records", "source_path"):
            row.pop(field, None)
        selected.append(row)
        media.append(image)
        if len(selected) % 25 == 0:
            print(f"replay_render_legal_pass={len(selected)}/{args.limit} exclusions={len(exclusions)}", flush=True)
        if len(selected) == args.limit:
            break
    if len(selected) != args.limit:
        raise SystemExit("Insufficient records")
    games = {r["game_id"] for r in selected}
    states = {canonical_state_hash(r["board"],r["to_play"]) for r in selected}
    if len(games) != len(selected) or len(states) != len(selected):
        raise SystemExit("Duplicate game/state in selected static set")
    train_counts, inputs = {}, {str(source): sha256_file(source)}
    for corpus in sorted(Path(args.data).glob("*/records.jsonl")):
        count = 0
        for row in iter_jsonl(corpus):
            if row.get("split") != "train":
                continue
            count += 1
            if row["game_id"] in games or canonical_state_hash(row["board"],row["to_play"]) in states:
                raise SystemExit("Train/dev game or D4 state overlap")
        inputs[str(corpus.resolve())] = sha256_file(corpus)
        train_counts[corpus.parent.name] = count
        print(f"leakage_pass={corpus.parent.name} train_rows={count}", flush=True)
    # Ground truth through the exact same evaluator must score perfectly.
    oracle = {}
    for task in protocol.BUDGETS:
        rows = []
        for row in selected:
            if task == "human" and not row.get("human_next_move"):
                continue
            target = row["target"] if task == "katago" else {"human_next_move" if task == "human" else task: row["human_next_move" if task == "human" else task]}
            rows.append({"position_id":row["position_id"],"response":json.dumps(target)})
        result = protocol.score(selected, rows, task)["metrics"]
        primary = {"board":"exact_board_accuracy","human":"human_next_move_accuracy",
                   "last_move":"last_move_accuracy","katago":"best_move_accuracy"}[task]
        if result[primary] != 1.0 or result["schema_valid_rate"] != 1.0:
            raise SystemExit(f"Oracle failed: {task}: {result}")
        oracle[task] = result
    out.mkdir(parents=True)
    (out / "media").mkdir()
    for row, image in zip(selected, media):
        shutil.copy2(image, out / row["image_path"])
    write_jsonl(out / "records.jsonl", selected)
    root = Path(__file__).resolve().parents[1]
    code_paths = [*sorted((root/"src/go_mllm_bench").glob("*.py")),
                  root/"scripts/run_frozen_matrix.py", root/"scripts/build_frozen_static.py"]
    manifest = {"protocol": protocol.VERSION, "status":"frozen-development-only",
                "created_utc":datetime.now(timezone.utc).isoformat(), "selection":"first requested N audit-passing records in original static_dev order; one position per game; both targets required; source history must be unambiguous",
                "audit_exclusions":exclusions,
                "records":len(selected),"records_sha256":sha256_file(out/"records.jsonl"),
                "cells":protocol.CELLS,"max_new_tokens":protocol.BUDGETS,
                "source_sha256":inputs,"global_train_rows_checked":train_counts,
                "code_sha256":{str(p.relative_to(root)):sha256_file(p) for p in code_paths},
                "oracle":oracle,"render_checks":{"images":len(selected),"cells":len(selected)*361,"last_move_markers":len(selected)},
                "not_final_test_reasons":["64-visit teacher", "public development games", "source redistribution/provenance not settled", "independent 100-image human review and high-visit relabeling pending"],
                "change_policy":"Do not modify; a semantic change creates a new release and runs. Re-score saved raw predictions only when inputs/outputs remain compatible."}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("release_ready="+str(out)+" manifest_sha256="+sha256_file(out/"manifest.json"), flush=True)


if __name__ == "__main__":
    main()
