from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .utils import canonical_state_hash, is_valid_board, iter_jsonl, sha256_file, write_jsonl


def discover_corpora(data_root: str | Path) -> dict[str, Path]:
    root = Path(data_root).resolve()
    corpora = {path.parent.name: path for path in root.glob("*/records.jsonl")}
    if not corpora:
        raise FileNotFoundError(f"no */records.jsonl found under {root}")
    return dict(sorted(corpora.items()))


def _record_state_hash(record: dict[str, Any]) -> str | None:
    board = record.get("board")
    to_play = record.get("to_play")
    if not is_valid_board(board) or to_play not in {"B", "W"}:
        return None
    return canonical_state_hash(board, to_play)


def audit_data(data_root: str | Path, check_media: bool = True) -> dict[str, Any]:
    corpora = discover_corpora(data_root)
    indexes: dict[str, dict[str, Any]] = {}
    global_split_games: dict[str, set[str]] = defaultdict(set)
    global_split_states: dict[str, set[str]] = defaultdict(set)

    for name, records_path in corpora.items():
        corpus_root = records_path.parent
        split_counts: Counter[str] = Counter()
        teacher_visits: Counter[str] = Counter()
        game_phases: Counter[str] = Counter()
        sides_to_play: Counter[str] = Counter()
        top_move_lengths: Counter[str] = Counter()
        position_ids: set[str] = set()
        game_ids: set[str] = set()
        state_hashes: set[str] = set()
        split_games: dict[str, set[str]] = defaultdict(set)
        split_states: dict[str, set[str]] = defaultdict(set)
        duplicate_positions = duplicate_states = invalid_boards = 0
        missing_images = missing_sgfs = 0
        human_targets = human_engine_agreements = 0
        winrate_min = winrate_max = score_min = score_max = None
        total = 0

        for record in iter_jsonl(records_path):
            total += 1
            split = str(record.get("split", "missing"))
            split_counts[split] += 1
            move_number = int(record.get("move_number", -1))
            if 20 <= move_number <= 80:
                game_phases["opening_20_80"] += 1
            elif 81 <= move_number <= 180:
                game_phases["midgame_81_180"] += 1
            elif 181 <= move_number <= 280:
                game_phases["late_181_280"] += 1
            else:
                game_phases["outside_declared_range"] += 1
            sides_to_play[str(record.get("to_play", "missing"))] += 1
            position_id = str(record.get("position_id", ""))
            game_id = str(record.get("game_id", ""))
            if position_id in position_ids:
                duplicate_positions += 1
            position_ids.add(position_id)
            game_ids.add(game_id)
            split_games[split].add(game_id)
            global_split_games[split].add(game_id)

            state_hash = _record_state_hash(record)
            if state_hash is None:
                invalid_boards += 1
            else:
                if state_hash in state_hashes:
                    duplicate_states += 1
                state_hashes.add(state_hash)
                split_states[split].add(state_hash)
                global_split_states[split].add(state_hash)

            teacher = record.get("teacher")
            if isinstance(teacher, dict):
                teacher_visits[str(teacher.get("visits", "missing"))] += 1
            target = record.get("target")
            if isinstance(target, dict):
                top_move_lengths[str(len(target.get("top_moves", [])))] += 1
                winrate = target.get("black_winrate")
                score = target.get("black_score_lead")
                if isinstance(winrate, (int, float)):
                    winrate_min = float(winrate) if winrate_min is None else min(winrate_min, float(winrate))
                    winrate_max = float(winrate) if winrate_max is None else max(winrate_max, float(winrate))
                if isinstance(score, (int, float)):
                    score_min = float(score) if score_min is None else min(score_min, float(score))
                    score_max = float(score) if score_max is None else max(score_max, float(score))
                human_move = record.get("human_next_move")
                if human_move:
                    human_targets += 1
                    human_engine_agreements += int(human_move == target.get("best_move"))
            if check_media:
                image = record.get("image_path")
                sgf = record.get("sgf_path")
                if not image or not (corpus_root / str(image)).is_file():
                    missing_images += 1
                if not sgf or not (corpus_root / str(sgf)).is_file():
                    missing_sgfs += 1

        within_split_game_overlap: dict[str, int] = {}
        within_split_state_overlap: dict[str, int] = {}
        split_names = sorted(split_counts)
        for index, left in enumerate(split_names):
            for right in split_names[index + 1 :]:
                label = f"{left}__{right}"
                within_split_game_overlap[label] = len(split_games[left] & split_games[right])
                within_split_state_overlap[label] = len(split_states[left] & split_states[right])

        indexes[name] = {
            "records_path": str(records_path),
            "records": total,
            "splits": dict(sorted(split_counts.items())),
            "unique_position_ids": len(position_ids),
            "unique_games": len(game_ids),
            "unique_d4_states": len(state_hashes),
            "duplicate_position_ids": duplicate_positions,
            "duplicate_d4_states": duplicate_states,
            "invalid_boards": invalid_boards,
            "missing_images": missing_images if check_media else None,
            "missing_sgfs": missing_sgfs if check_media else None,
            "teacher_visits": dict(sorted(teacher_visits.items())),
            "game_phases": dict(sorted(game_phases.items())),
            "sides_to_play": dict(sorted(sides_to_play.items())),
            "top_move_count_distribution": dict(sorted(top_move_lengths.items())),
            "human_targets": human_targets,
            "human_engine_best_agreement": (
                human_engine_agreements / human_targets if human_targets else None
            ),
            "black_winrate_range": [winrate_min, winrate_max],
            "black_score_lead_range": [score_min, score_max],
            "within_corpus_split_game_overlap": within_split_game_overlap,
            "within_corpus_split_state_overlap": within_split_state_overlap,
            "_position_ids": position_ids,
            "_game_ids": game_ids,
            "_state_hashes": state_hashes,
        }

    cross_corpus: dict[str, Any] = {}
    names = sorted(indexes)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            left_index, right_index = indexes[left], indexes[right]
            cross_corpus[f"{left}__{right}"] = {
                "position_id_overlap": len(left_index["_position_ids"] & right_index["_position_ids"]),
                "game_overlap": len(left_index["_game_ids"] & right_index["_game_ids"]),
                "d4_state_overlap": len(left_index["_state_hashes"] & right_index["_state_hashes"]),
            }

    global_leakage: dict[str, Any] = {}
    all_splits = sorted(set(global_split_games) | set(global_split_states))
    for index, left in enumerate(all_splits):
        for right in all_splits[index + 1 :]:
            global_leakage[f"{left}__{right}"] = {
                "game_overlap": len(global_split_games[left] & global_split_games[right]),
                "d4_state_overlap": len(global_split_states[left] & global_split_states[right]),
            }

    public_indexes: dict[str, Any] = {}
    total_test = 0
    for name, index in indexes.items():
        total_test += index["splits"].get("test", 0)
        public_indexes[name] = {key: value for key, value in index.items() if not key.startswith("_")}

    risks: list[str] = []
    if total_test == 0:
        risks.append("No local test split exists; current dev data must not be reported as final test.")
    if any(
        value["game_overlap"] or value["d4_state_overlap"] for value in global_leakage.values()
    ):
        risks.append("At least one split overlaps globally across corpora; use build-release before evaluation.")
    if any(
        set(index["teacher_visits"]) == {"64"} for index in public_indexes.values()
    ):
        risks.append("KataGo labels use 64 visits; suitable for train/dev, not final gold.")
    if any(index["missing_images"] or index["missing_sgfs"] for index in public_indexes.values()):
        risks.append("One or more records has missing media.")

    return {
        "schema_version": "0.1",
        "data_root": str(Path(data_root).resolve()),
        "corpora": public_indexes,
        "cross_corpus": cross_corpus,
        "global_split_leakage": global_leakage,
        "final_test_records": total_test,
        "risks": risks,
    }


def _resolve_record_paths(
    record: dict[str, Any], records_path: Path, output_dir: Path, corpus_name: str
) -> dict[str, Any]:
    row = dict(record)
    corpus_root = records_path.parent
    for field in ("image_path", "sgf_path"):
        if field in row:
            source = (corpus_root / str(row[field])).resolve()
            row[field] = os.path.relpath(source, output_dir.resolve())
    row["source_corpus"] = corpus_name
    row["source_records"] = os.path.relpath(records_path.resolve(), output_dir.resolve())
    return row


def build_dev_release(
    data_root: str | Path,
    output_dir: str | Path,
    static_corpus: str = "human-training-100k",
    trajectory_corpus: str = "human-training-34675",
) -> dict[str, Any]:
    corpora = discover_corpora(data_root)
    if static_corpus not in corpora:
        raise ValueError(f"static corpus {static_corpus!r} not found; choices: {sorted(corpora)}")
    if trajectory_corpus not in corpora:
        raise ValueError(f"trajectory corpus {trajectory_corpus!r} not found; choices: {sorted(corpora)}")
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    train_games: set[str] = set()
    train_states: set[str] = set()
    for records_path in corpora.values():
        for record in iter_jsonl(records_path):
            if record.get("split") != "train":
                continue
            train_games.add(str(record.get("game_id", "")))
            state_hash = _record_state_hash(record)
            if state_hash:
                train_states.add(state_hash)

    static_rows: list[dict[str, Any]] = []
    static_seen_games: set[str] = set()
    static_seen_states: set[str] = set()
    static_rejections: Counter[str] = Counter()
    static_path = corpora[static_corpus]
    for record in iter_jsonl(static_path):
        if record.get("split") != "dev":
            continue
        game_id = str(record.get("game_id", ""))
        state_hash = _record_state_hash(record)
        if not state_hash:
            static_rejections["invalid_state"] += 1
        elif game_id in train_games:
            static_rejections["game_in_global_train"] += 1
        elif state_hash in train_states:
            static_rejections["d4_state_in_global_train"] += 1
        elif game_id in static_seen_games:
            static_rejections["duplicate_dev_game"] += 1
        elif state_hash in static_seen_states:
            static_rejections["duplicate_dev_d4_state"] += 1
        else:
            static_seen_games.add(game_id)
            static_seen_states.add(state_hash)
            static_rows.append(_resolve_record_paths(record, static_path, destination, static_corpus))

    trajectory_groups: dict[str, list[tuple[dict[str, Any], str | None]]] = defaultdict(list)
    trajectory_path = corpora[trajectory_corpus]
    for record in iter_jsonl(trajectory_path):
        if record.get("split") == "dev":
            trajectory_groups[str(record.get("game_id", ""))].append((record, _record_state_hash(record)))

    trajectory_rows: list[dict[str, Any]] = []
    trajectory_rejections: Counter[str] = Counter()
    trajectory_seen_states: set[str] = set()
    accepted_trajectory_games = 0
    for game_id in sorted(trajectory_groups):
        group = trajectory_groups[game_id]
        hashes = [state_hash for _, state_hash in group]
        if game_id in train_games:
            trajectory_rejections["games_in_global_train"] += 1
            continue
        if any(state_hash is None for state_hash in hashes):
            trajectory_rejections["games_with_invalid_state"] += 1
            continue
        if any(state_hash in train_states for state_hash in hashes):
            trajectory_rejections["games_with_d4_state_in_global_train"] += 1
            continue
        if any(state_hash in trajectory_seen_states for state_hash in hashes):
            trajectory_rejections["games_with_duplicate_dev_d4_state"] += 1
            continue
        accepted_trajectory_games += 1
        trajectory_seen_states.update(state_hash for state_hash in hashes if state_hash)
        ordered = sorted(group, key=lambda item: (int(item[0].get("move_number", -1)), str(item[0].get("position_id", ""))))
        trajectory_rows.extend(
            _resolve_record_paths(record, trajectory_path, destination, trajectory_corpus)
            for record, _ in ordered
        )

    static_output = destination / "static_dev.jsonl"
    trajectory_output = destination / "trajectory_dev.jsonl"
    write_jsonl(static_output, static_rows)
    write_jsonl(trajectory_output, trajectory_rows)
    manifest = {
        "benchmark": "Go-MLLM-Bench",
        "version": "0.1-dev",
        "status": "public-development-only",
        "leakage_policy": "global game and D4-canonical board+side disjoint from all train splits",
        "train_index": {"games": len(train_games), "d4_states": len(train_states)},
        "files": {
            "static_dev.jsonl": {
                "records": len(static_rows),
                "games": len(static_seen_games),
                "source_corpus": static_corpus,
                "rejections": dict(static_rejections),
                "sha256": sha256_file(static_output),
            },
            "trajectory_dev.jsonl": {
                "records": len(trajectory_rows),
                "games": accepted_trajectory_games,
                "source_corpus": trajectory_corpus,
                "rejections": dict(trajectory_rejections),
                "sha256": sha256_file(trajectory_output),
            },
        },
        "warning": "No hidden test exists locally. Do not report these development sets as final test.",
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
