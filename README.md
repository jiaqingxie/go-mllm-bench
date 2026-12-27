# Go-MLLM-Bench: Perception, Decisions, and State Updates in 19×19 Go

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue.svg)](https://iclr.cc/)
[![Dataset on Hugging Face](https://img.shields.io/badge/HuggingFace-Dataset-yellow.svg)](https://huggingface.co/datasets/jiaxie/go-mllm-bench)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code, evaluation harness, training scripts, figure reproduction scripts, and transcript archive for:

> **Go-MLLM-Bench: Perception, Decisions, and State Updates in 19×19 Go**  
> Jiaqing Xie (Fudan University), Ziheng Chi (ETH Zurich), Shifan Zhao (Tongji University)  
> *Published as a conference paper at ICLR 2027*

- **Code & Evaluation Harness:** `https://github.com/jiaqingxie/go-mllm-bench`
- **Benchmark & Training Datasets:** `https://huggingface.co/datasets/jiaxie/go-mllm-bench`

---

## Overview

Go-MLLM-Bench asks three distinct questions about the **same 19×19 Go position** through paired visual and symbolic views (768×768 board image, exact occupancy matrix, or SGF move history):

1. **See (Perception):** *Which stones are on the board?* (T1 dense 361-cell board reconstruction; T2 last-move marker localization)
2. **Think (Decisions):** *Which move would you play next?* (T3 recorded human move; T4 KataGo policy & value prediction under image, true matrix, and SGF)
3. **Act (State Updates & Play):** *After a specified move, what should the board look like?* (disjoint multi-step state tracking, 840 direct state-update windows, rule/history tests, and closed-loop play against KataGo)

### Core Findings

- **Finding a salient mark is not reading the board:** Gemini 3.8 Flash localizes 300/300 last-move markers yet reconstructs only 4/300 full boards exactly.
- **Board reading is learnable, but does not transfer within the model to decisions:** Jointly fine-tuning Qwen3-VL-4B on 20k games raises exact board reconstruction from 0% to 69.3–73.3% across three seeds (and 72.2% on 1,000 new games), yet image Hit@5 never exceeds a target-token-matched engine-only control. Feeding the same reconstructed boards to a strong fixed policy (KataGo at 4,096 visits) yields 82.7% acceptable moves vs. 71.0% for board-only reading, confirming the readings are informative while the adapter fails to use them.
- **Reading does not transfer to updating, even with direct supervision:** The 20k mixed adapter reads 65/66 tracking images exactly yet produces 0/60 exact updates, even from the true previous board under syntax-constrained decoding. Directly training 6 update adapters on 8,000 transitions reaches only ~1% exact updates. Handing the model's own readings to a rule engine recovers 60/60 states exactly.
- **Cell accuracy hides stale copies & legal masking does not finish games:** Copying the previous board scores 98.92% cell accuracy with 0/233 correct changed cells; legal-move trie decoding removes illegal proposals and lengthens episodes past 100 plies, yet 0/120 local episodes and 0/24 Gemini episodes complete.

---

## Open-Source Benchmark & Training Data

All benchmark evaluation splits and nested training cohorts are released on Hugging Face at [`jiaxie/go-mllm-bench`](https://huggingface.co/datasets/jiaxie/go-mllm-bench) (see [DATA_CARD.md](DATA_CARD.md) for full provenance, schemas, and exclusion guarantees).

| Split | Path on HF | Size / Scope | Purpose |
| --- | --- | --- | --- |
| Primary Benchmark | `benchmark/go_mllm_bench_300` | 300 games, 2,400 queries, 300 PNGs | Core 4-task × 3-view evaluation |
| Extended Static | `benchmark/fresh_1000` | 1,000 disjoint games, 1,000 PNGs | Larger-scale replication (Sec. 6 / App. E.3) |
| Palette Transfer | `benchmark/style_120` | 120 games × 3 palettes (360 PNGs) | Canonical / line-art / high-contrast shift |
| State Tracking | `benchmark/tracking_6` | 6 games, 66 images, 60 transitions | Fresh reading vs. carry / reset / rule carry |
| Direct Update Eval | `benchmark/update_eval` | 600 rep. + 240 capture/ko windows | Direct transition supervision evaluation |
| Rule / History Probe | `benchmark/rule_history_120` | 60 parents (120 legal/illegal cases) | Natural ko + self-capture rule contrasts |
| Visual Stress Tests | `benchmark/visual_stress` | Marker 120×4, Robust 12×11, Renderer 120×2 | Marker shape, D4/res/mono, renderer shift |
| Closed-Loop Starts | `benchmark/closedloop_5` | 5 frozen start positions + 24 Gemini logs | Closed-loop gameplay & transcript archive |
| Static SFT Training | `training/static_sft` | Nested 2k / 8k / 20k + 120 val, 20,120 PNGs | Controlled LoRA arms (B1-E/U/T, B2, B3) |
| Update SFT Training | `training/update_sft` | 8,000 train + 800 val transition windows | Direct state-update adapters (U-base, U-mixed) |

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/jiaqingxie/go-mllm-bench.git
cd go-mllm-bench
pip install -e ".[test,audit]"
```

For Qwen3-VL LoRA training and local GPU inference, install the pinned GPU overlays under `requirements/qwen3vl-train.txt` and `requirements/qwen3vl-overlay.txt`.

### 2. Download & Verify Datasets

```bash
# Download benchmark splits only (~200 MB)
python scripts/download_dataset.py --subset benchmark --local-dir ./datasets/go-mllm-bench

# Download both benchmark and all nested training cohorts (~2.3 GB)
python scripts/download_dataset.py --subset all --local-dir ./datasets/go-mllm-bench

# Verify SHA-256 checksums and record/image integrity
python scripts/verify_dataset.py --dataset-dir ./datasets/go-mllm-bench
```

### 3. Run Core Tests

```bash
pytest
```

### 4. Evaluate a Model on the 300-Game Benchmark

Run local Hugging Face inference (greedy BF16, strict token budgets):

```bash
python scripts/run_frozen_matrix.py \
  --bundle ./datasets/go-mllm-bench/benchmark/go_mllm_bench_300 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --output ./outputs/qwen3vl4b_bench300.jsonl
```

Or use the CLI on any OpenAI-compatible multimodal endpoint (add `--dry-run` to validate prompts and image paths without API calls):

```bash
go-mllm-bench infer \
  --records ./datasets/go-mllm-bench/benchmark/go_mllm_bench_300/records.jsonl \
  --task katago --modality image \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --endpoint http://127.0.0.1:8000/v1 \
  --output ./outputs/katago_image.jsonl

go-mllm-bench evaluate \
  --records ./datasets/go-mllm-bench/benchmark/go_mllm_bench_300/records.jsonl \
  --predictions ./outputs/katago_image.jsonl \
  --task katago
```

Score a completed 8-cell matrix with paired game-bootstrap confidence intervals:

```bash
python scripts/report_scoring_v02.py --help
```

### 5. Controlled LoRA & Direct-Update Training

- **Nested 2k / 8k / 20k static cohorts (`B1-E`, `B1-U`, `B1-T`, `B2`, `B3`):** `scripts/train_native_pilot.py`, `scripts/train_native_scale.py`, `scripts/train_native_20k.py`
- **Direct state-update supervision (`U-base`, `U-mixed`):** `scripts/update_study/train.py`, `scripts/update_study/eval.py`, `scripts/update_study/rule_eval.py`
- **Higher-search KataGo relabeling & strong fixed-policy test:** `scripts/engine_eval/engine_eval.py`, `scripts/engine_eval/run.py`, `scripts/engine_eval/analyze.py`
- **Dynamic tracking, format controls, visual stress, and closed-loop play:** `scripts/run_tracking_pilot.py`, `scripts/run_format_controls_20260926.py`, `scripts/run_visual_extension_20260914.py`, `scripts/run_closedloop_transfer_20260914.py`, `scripts/run_interface_repair_20260914.py`

### 6. Reproduce Paper Figures & Browse Gemini Closed-Loop Transcripts

```bash
# Regenerate main & appendix figures from frozen summary tables/JSONs
cd scripts/figures && mkdir -p figures && python figure_source/plot_redesign.py

# Browse the 24-episode Gemini closed-loop transcript archive (prompts, board images, raw replies, scores)
unzip transcripts/gemini_closedloop_24/go-play-transcripts.zip -d /tmp/gemini_transcripts
# Open /tmp/gemini_transcripts/index.html in a browser
```

---

## Repository Structure

```text
├── src/go_mllm_bench/       # Core benchmark package: prompts, strict schemas, Go rules, metrics, CLI
├── experiments/             # Agent environment, KataGo GTP wrapper, constrained trie decoding, probes
├── scripts/                 # Evaluation, LoRA training, update_study/, engine_eval/, figures/
├── configs/                 # KataGo engine config and Qwen3-VL LoRA training config
├── manifests/               # Frozen benchmark/training split manifests and audit records
├── transcripts/             # 24-episode Gemini closed-loop transcript archive
├── requirements/            # Pinned GPU overlay requirements
├── tests/                   # Automated unit tests for rules, scoring, prompts, and harnesses
├── DATA_CARD.md             # Complete datasheet for benchmark and training releases
├── CITATION.bib             # BibTeX entry
└── LICENSE                  # MIT License (code) and data license notice
```

---

## Citation

If you use Go-MLLM-Bench or its training/evaluation datasets, please cite:

```bibtex
@inproceedings{xie2027gomllmbench,
  title     = {Go-MLLM-Bench: Perception, Decisions, and State Updates in 19x19 Go},
  author    = {Jiaqing Xie and Ziheng Chi and Shifan Zhao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

- **Code:** Released under the [MIT License](LICENSE).
- **Datasets:** Derived from Joe's Go Database (JGDB), released by its publisher into the public domain, with automated KataGo analysis labels and rendered board images released under CC0 1.0 / CC-BY-4.0 (see [DATA_CARD.md](DATA_CARD.md)).
