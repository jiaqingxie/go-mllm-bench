# Data Card: Go-MLLM-Bench

- **Dataset Repository:** `https://huggingface.co/datasets/jiaxie/go-mllm-bench`
- **Code Repository:** `https://github.com/jiaqingxie/go-mllm-bench`
- **Paper:** *Go-MLLM-Bench: Perception, Decisions, and State Updates in 19×19 Go* (ICLR 2027)
- **Authors:** Jiaqing Xie, Ziheng Chi, Shifan Zhao

## 1. Source & Provenance

All human game positions originate from **Joe's Go Database (JGDB)** (`https://pjreddie.com/projects/jgdb/`), released into the public domain by its publisher. SGF records are replayed under Tromp–Taylor rules with komi 7.5 (19×19 board, GTP coordinates `A–T` excluding `I`, rows `1–19` bottom-to-top). Unnecessary player metadata are stripped.

- **Board references:** Verified by full SGF replay and automated image/intersection audits across all 361 intersections.
- **Human move targets (T3):** Observed next move in the recorded game.
- **Engine references (T4):** Finite-search KataGo (64-visit fixed teacher in the primary static release; 4,096- and 16,384-visit fresh teacher subsets documented in Appendix E.6–E.8). These represent fixed-teacher imitation references rather than exact game-theoretic optimality.

## 2. Dataset Inventory

### Benchmark Splits (`benchmark/`)

| Split Directory | Records / Queries | Games / Parents | Images | Description |
| --- | ---: | ---: | ---: | --- |
| `benchmark/go_mllm_bench_300` | 300 positions / 2,400 requests | 300 | 300 PNG (768×768) | Primary 4-task × 3-view benchmark; balanced by phase (100 opening / 100 middle / 100 late) and side (150 B / 150 W) |
| `benchmark/fresh_1000` | 1,000 positions / 8,000 requests | 1,000 | 1,000 PNG (768×768) | Disjoint large-scale static replication panel |
| `benchmark/style_120` | 360 positions / 1,080 requests | 120 | 360 PNG (768×768) | 120 balanced positions × 3 palettes (`canonical`, `line_art`, `high_contrast`) with identical geometry |
| `benchmark/tracking_6` | 66 frames / 60 transitions | 6 | 66 PNG (768×768) | Multi-ply sparse-frame tracking trajectories (1–17 ply gaps, 233 changed intersections) |
| `benchmark/update_eval` | 600 rep. + 240 enriched windows | 120 + 102 | text transitions | Direct state-update evaluation: representative multi-ply gaps + capture/ko-enriched (80 single capture, 80 multi capture, 40 ko, 40 controls) |
| `benchmark/rule_history_120` | 120 legality cases | 60 parents | text transitions | 30 natural ko parents + 30 constructed self-capture motif variants (legal vs. illegal pairs) |
| `benchmark/visual_stress` | 480 marker + 132 robust + 240 renderer | 120 / 12 / 120 | 852 PNG | Marker shape/absence, D4/resolution/monochrome perturbations, source vs. gameplay renderer |
| `benchmark/closedloop_5` | 5 frozen start positions + 24 Gemini logs | 5 | start SGFs + 24 logs | Closed-loop play starts and full 24-episode Gemini transcript archive |

### Training & Validation Splits (`training/`)

| Split Directory | Rows / Examples | Distinct Games | Images | Description |
| --- | ---: | ---: | ---: | --- |
| `training/static_sft/media` | — | 20,120 | 20,120 PNG (768×768) | Shared pool extracted from Parquet with unpack_training_media.py for `cohort_2k`, `cohort_8k`, `cohort_20k`, and `validation_120` |
| `training/static_sft/cohort_2k` | B1-E: 2k, B1-U: 4k, B2: 2k, B3: 4k | 2,000 | shared | Nested 2k SFT cohort (`B1E`, `B1U`, `B2`, `B3`, `train_records`) |
| `training/static_sft/cohort_8k` | B1-E: 8k, B1-U: 16k, B1-T: 33,002, B2: 8k, B3: 16k | 8,000 | shared | Nested 8k SFT cohort including target-token-matched `B1T` |
| `training/static_sft/cohort_20k` | B1-E: 20k, B1-U: 40k, B1-T: 82,464, B2: 20k, B3: 40k | 20,000 | shared | Nested 20k SFT cohort including seed 42/43/44 configs |
| `training/static_sft/validation_120` | 120 positions | 120 | shared | Disjoint training-validation panel |
| `training/update_sft` | 8,000 train + 800 val windows | 400 + 80 | text transitions | Direct state-update SFT windows (`update_train.jsonl`, `update_validation.jsonl`) |

## 3. Leakage Exclusion & Disjointness

- The 300 primary games and 1,000 additional games share no game IDs or D4-equivalent scored states with either static or update training. A state includes the board and the side to play. The 2k and 8k static cohorts are nested within the 20k cohort.
- The style panel reuses 120 games from the 1,000-game panel. Marker and renderer probes use the same 120 validation games. Natural ko cases share games with the enriched update panel, and the five closed-loop starts come from the 12 robustness games. These paired probes should be grouped by source game when pooling results.
- Note on scope: all natural games come from the JGDB source pool, and the primary 300-game set was exposed during benchmark development (though excluded from training and checkpoint selection); pretraining overlap with public Go databases is unknown.

## 4. Strict Evaluation Contract

- **T1 (`board`):** JSON object `{"board": [19 strings of 19 chars in {B, W, .}]}` (row 19 top to row 1 bottom).
- **T2 (`last_move`):** JSON object `{"last_move": "<GTP coord or PASS>"}`.
- **T3 (`human_next_move`):** JSON object `{"human_next_move": "<GTP coord or PASS>"}`.
- **T4 (`katago`):** JSON object `{"best_move": ..., "top_moves": [...], "black_winrate": float in [0,1], "black_score_lead": finite float}`.
- **Strict scoring** requires a single JSON object with the specified keys. The first of 1–5 distinct top moves must match the best move. Extra or duplicate keys, prose, Markdown fences, malformed dimensions and nonfinite numbers fail validation. Missing and invalid outputs count as failures for accuracy and Hit@5. Value errors are conditional on valid responses and reported with coverage.
