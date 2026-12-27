<div align="center">

# Go-MLLM-Bench: Perception, Decisions, and State Updates in 19×19 Go

**Published as a conference paper at ICLR 2027**

Jiaqing Xie<sup>1</sup> · Ziheng Chi<sup>2</sup> · Shifan Zhao<sup>3</sup>

<sup>1</sup>Fudan University &nbsp;&nbsp; <sup>2</sup>ETH Zurich &nbsp;&nbsp; <sup>3</sup>Tongji University

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-2a78d6.svg)](https://iclr.cc/)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-ffcc00.svg)](https://huggingface.co/datasets/jiaxie/go-mllm-bench)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-1baf7a.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-eb6834.svg)](DATA_CARD.md)

[Overview](#overview) · [Key Findings](#key-findings) · [Datasets](#open-source-benchmark--training-data) · [Quickstart](#quickstart) · [Citation](#citation)

</div>

---

## Overview

Multimodal large language models are increasingly expected to act on what they see, yet **reading a scene**, **choosing an action from it**, and **updating the state after an action** are distinct skills that a single end-to-end success rate conflates.

**Go-MLLM-Bench** centers on one 19×19 Go position and three separate questions:
1. **See (Perception):** *Which stones are on the board?* (**T1** full 361-cell board reconstruction; **T2** last-move marker localization)
2. **Think (Decisions):** *Which move would you play next?* (**T3** recorded human move; **T4** KataGo policy & value prediction under paired image, true occupancy matrix, and SGF move history)
3. **Act (State Updates & Play):** *After a specified move, what should the board look like?* (disjoint multi-ply state tracking, 840 direct state-update windows, rule/history legality pairs, and closed-loop play against KataGo)

<p align="center">
  <img src="assets/fig1_overview.png" alt="Go-MLLM-Bench overview" width="100%">
  <br>
  <em><b>Figure 1: Go-MLLM-Bench overview.</b> (1–3) Each of 300 positions from distinct human games is queried as an image, exact occupancy matrix, or SGF prefix under strict JSON scoring. (4–6) Controlled LoRA training cohorts (14 configurations × 3 seeds + 6 direct-update adapters), matched output/decoding controls, and disjoint tracking &amp; closed-loop probes.</em>
</p>

<p align="center">
  <img src="assets/fig2_teaser.png" alt="One position, four separate queries" width="100%">
  <br>
  <em><b>Figure 2: One position, four separate queries.</b> The 20k mixed adapter reconstructs all 361 intersections exactly (69.3% whole-board exact match across 300 games), yet misses the last-move marker, the human move, and KataGo's top candidate moves.</em>
</p>

---

## Key Findings

### 1. Finding a mark is not reading the board — and learned reading does not transfer to moves

- **Baselines:** Gemini 3.8 Flash localizes **300/300** last-move markers yet reconstructs only **4/300** full boards exactly; all four local 4B/8B baselines reconstruct **0/300**.
- **Controlled training (3 seeds):** Joint board+engine supervision (`B3`) lifts exact board reconstruction of Qwen3-VL-4B from 0% to **69.3 / 71.0 / 73.3%** across seeds 42/43/44 (and **72.2 ± 0.9%** on 1,000 new games), yet its image Hit@5 never exceeds a target-token-matched engine-only control (`B1-T`).
- **Strong downstream policy check:** Passing the mixed adapter's reconstructed boards to a strong fixed policy (KataGo at 4,096 visits) achieves **82.7%** acceptable moves vs. **71.0%** for board-only (`B2`) and **100%** for true boards — showing that the learned reading is informative, while the adapter itself fails to exploit it.

<p align="center">
  <img src="assets/fig3_perception.png" alt="Baselines and controlled training scaling" width="100%">
  <br>
  <em><b>Figure 3:</b> (a) Baselines find the salient last-move marker without reconstructing the 361-cell board. (b–c) Board reading scales steeply with data, while move agreement matches the token-matched engine-only control.</em>
</p>

| Model (Image Input, 300 Games) | Board EM (%) | Cell Acc. (%) | Marker (%) | Human (%) | Teacher Hit@5 (%) | Legal (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-4B | 0.0 | 5.0 | 3.3 | 0.0 | 1.3 | 27.7 |
| Qwen3-VL-8B | 0.0 | 0.6 | 0.3 | 0.0 | 1.3 | 27.7 |
| InternVL3.5-4B | 0.0 | 3.6 | 6.3 | 0.0 | 0.0 | 26.3 |
| InternVL3.5-8B | 0.0 | 0.2 | 3.7 | 0.3 | 0.7 | 26.0 |
| Qwen3.8-Flash | 0.0 | 3.2 | 70.7 | 2.3 | 2.0 | 45.0 |
| GPT-5.6 Terra | 5.7 | 36.5 | 87.0 | 8.3 | 11.0 | 85.7 |
| Gemini 3.8 Flash<sup>†</sup> | 1.3 | 38.5 | 100.0 | 23.7 | 31.0 | 96.0 |
| **Qwen3-VL-4B + 20k Mixed (B3, 3 seeds)** | **71.2 ± 2.0** | **97.4** | **0.0** | **4.3** | **12.8 ± 0.8** | **58.7** |
| **Qwen3-VL-4B + 20k Token Control (B1-T, 3 seeds)** | **0.0 ± 0.0** | **0.0** | **17.0** | **5.7** | **12.2 ± 1.7** | **60.3** |

<sub><sup>†</sup>One missing Gemini T4 response is retained as failure in fixed 300-game denominators. Adapter Board EM and Hit@5 show mean ± SD over seeds 42/43/44; remaining columns report seed 42 (see paper Table 12 &amp; Table 23).</sub>

### 2. Reading the board does not mean updating it — even with direct transition supervision

- On six disjoint tracking games (66 frames, 60 transitions), the 20k mixed adapter reads **65/66** fresh images exactly yet produces **0/60** exact updates, even when given the true previous board under a syntax-only decoder.
- Handing the model's own first-frame readings to a deterministic rule engine recovers **60/60** exact states and **233/233** changed intersections.
- Directly training 6 update adapters (`U-base`, `U-mixed`, 3 seeds) on 8,000 transition windows reaches only **~1%** exact updates on 600 held-out windows and **0–0.14%** on 240 capture/ko-enriched windows; training largely preserves unchanged cells and copies the stale board.

<p align="center">
  <img src="assets/fig6_tracking.png" alt="Exact recognition coexists with failed state updates" width="100%">
  <br>
  <em><b>Figure 6:</b> Exact visual recognition (65/66 fresh tracking frames) coexists with 0/60 exact state updates.</em>
</p>

<p align="center">
  <img src="assets/fig10_direct_update.png" alt="Direct update training does not teach updates" width="90%">
  <br>
  <em><b>Figure 10:</b> Six adapters directly trained on 8,000 transitions reach only ~1% exact updates on 600 representative and 240 capture/ko-enriched windows (3 seeds, mean ± SD).</em>
</p>

---

## Open-Source Benchmark & Training Data

All benchmark evaluation sets and nested training cohorts are publicly hosted on Hugging Face at **[`jiaxie/go-mllm-bench`](https://huggingface.co/datasets/jiaxie/go-mllm-bench)** (see [DATA_CARD.md](DATA_CARD.md) for full provenance, schemas, and D4-disjointness audits).

| Split | Path on HF | Scope | Purpose |
| --- | --- | --- | --- |
| Primary Benchmark | `benchmark/go_mllm_bench_300` | 300 games, 2,400 queries, 300 PNGs | Core 4-task × 3-view static evaluation |
| Extended Static | `benchmark/fresh_1000` | 1,000 disjoint games, 1,000 PNGs | Large-scale replication (Sec. 6 / App. E.3) |
| Palette Transfer | `benchmark/style_120` | 120 games × 3 palettes (360 PNGs) | Canonical / line-art / high-contrast shift |
| State Tracking | `benchmark/tracking_6` | 6 games, 66 frames, 60 transitions | Fresh reading vs. carry / reset / rule carry |
| Direct Update Eval | `benchmark/update_eval` | 600 rep. + 240 capture/ko windows | Held-out transition evaluation |
| Rule / History Probe | `benchmark/rule_history_120` | 60 parents (120 legal/illegal pairs) | Natural ko + self-capture legality contrasts |
| Visual Stress Tests | `benchmark/visual_stress` | Marker 120×4, Robust 12×11, Renderer 120×2 | Marker shape, D4/res/mono, renderer shift |
| Closed-Loop Starts | `benchmark/closedloop_5` | 5 frozen start positions + 24 Gemini logs | Closed-loop play &amp; transcript archive |
| Static SFT Training | `training/static_sft` | Nested 2k / 8k / 20k + 120 val, 20,120 PNGs | Controlled LoRA arms (`B1-E/U/T`, `B2`, `B3`) |
| Update SFT Training | `training/update_sft` | 8,000 train + 800 val windows | Direct update adapters (`U-base`, `U-mixed`) |

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/jiaqingxie/go-mllm-bench.git
cd go-mllm-bench
pip install -e ".[test,audit,dataset]"
```

For Qwen3-VL LoRA training and local BF16 GPU inference, install the pinned GPU overlays under `requirements/qwen3vl-train.txt` and `requirements/qwen3vl-overlay.txt`.

### 2. Download & Verify Datasets

Load directly with Hugging Face `datasets` (supports the interactive Dataset Viewer with rendered board images, Q, A, and actions across all 11 subsets):

```python
from datasets import load_dataset

bench = load_dataset("jiaxie/go-mllm-bench", "benchmark_300", split="test")
train_20k = load_dataset("jiaxie/go-mllm-bench", "train_static_sft", split="train_20k")
state_upd = load_dataset("jiaxie/go-mllm-bench", "state_updates", split="train")
```

Or download the full local dataset checkout for evaluation/LoRA scripts:

```bash
# Download benchmark splits only (~200 MB)
python scripts/download_dataset.py --subset benchmark --local-dir ./datasets/go-mllm-bench

# Download benchmark + all nested training cohorts (~2.4 GiB)
python scripts/download_dataset.py --subset all --local-dir ./datasets/go-mllm-bench

# Optional: extract the 20,120 training/val PNGs from Parquet for legacy JSONL training scripts
python ./datasets/go-mllm-bench/unpack_training_media.py --dataset-dir ./datasets/go-mllm-bench

# Verify SHA-256 checksums, Parquet viewer splits, and all record/image links
python scripts/verify_dataset.py --dataset-dir ./datasets/go-mllm-bench --require-all
```

### 3. Run Automated Unit Tests

```bash
pytest
```

### 4. Evaluate Models on Go-MLLM-Bench

Local Hugging Face inference (greedy BF16, frozen token budgets):

```bash
python scripts/run_frozen_matrix.py \
  --bundle ./datasets/go-mllm-bench/benchmark/go_mllm_bench_300 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --output ./outputs/qwen3vl4b_bench300.jsonl
```

OpenAI-compatible multimodal endpoint (pass `--dry-run` first to validate prompts and media paths without API calls):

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

### 5. Controlled Training, Dynamic Probes & Figure Reproduction

- **Nested 2k / 8k / 20k LoRA training:** `scripts/train_native_pilot.py`, `scripts/train_native_scale.py`, `scripts/train_native_20k.py`
- **Direct state-update training & rule-history evaluation:** `scripts/update_study/{train,eval,rule_eval}.py`
- **Higher-search KataGo relabeling & strong fixed-policy test:** `scripts/engine_eval/{engine_eval,run,analyze}.py`
- **Tracking, format controls, visual stress & closed-loop play:** `scripts/run_tracking_pilot.py`, `scripts/run_format_controls_20260926.py`, `scripts/run_visual_extension_20260914.py`, `scripts/run_closedloop_transfer_20260914.py`, `scripts/run_interface_repair_20260914.py`
- **Paper figures:** `cd scripts/figures && mkdir -p figures && python figure_source/plot_redesign.py`
- **24-episode Gemini closed-loop transcript archive:** unzip `transcripts/gemini_closedloop_24/go-play-transcripts.zip` and open `index.html` locally to inspect every prompt, board image, raw reply, and scoring outcome.

---

## Repository Structure

```text
├── assets/                  # README figure previews
├── src/go_mllm_bench/       # Core benchmark package: prompts, strict JSON schemas, Go rules, metrics, CLI
├── experiments/             # Agent environment, KataGo GTP wrapper, constrained trie decoding, probes
├── scripts/                 # Evaluation, LoRA training, update_study/, engine_eval/, figures/
├── configs/                 # KataGo engine config and Qwen3-VL LoRA training config
├── manifests/               # Frozen benchmark/training split manifests and audit records
├── transcripts/             # 24-episode Gemini closed-loop transcript archive
├── requirements/            # Pinned GPU overlay requirements
├── tests/                   # Unit tests for rules, scoring, prompts, and harnesses
├── DATA_CARD.md             # Full dataset datasheet and provenance record
├── CITATION.bib             # BibTeX citation file
└── LICENSE                  # MIT License (code) and dataset license notice
```

---

## Ethics & Reproducibility

- Human game records originate from [Joe's Go Database (JGDB)](https://pjreddie.com/projects/jgdb/), released into the public domain by its publisher. Player metadata are excluded.
- Board references are verified by full SGF replay and automated intersection audits; engine labels are finite-search KataGo outputs rather than human annotations of optimal play.
- Every benchmark and training split, prompt template, schema validator, and scoring harness used in the paper is released in this repository and on Hugging Face.

## Acknowledgements

We thank the maintainers of [KataGo](https://github.com/lightvector/KataGo), [Joe's Go Database (JGDB)](https://pjreddie.com/projects/jgdb/), and the open-source multimodal modeling community (Qwen3-VL and InternVL3.5). We also thank the ICLR 2027 reviewers for constructive feedback that motivated our multi-seed replication, direct update supervision, strong-policy, and teacher-sensitivity controls.

## Citation

If you find Go-MLLM-Bench useful in your research, please cite our ICLR 2027 paper (also available in [CITATION.bib](CITATION.bib)):

```bibtex
@inproceedings{xie2027gomllmbench,
  title     = {Go-MLLM-Bench: Perception, Decisions, and State Updates in 19$\times$19 Go},
  author    = {Jiaqing Xie and Ziheng Chi and Shifan Zhao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://github.com/jiaqingxie/go-mllm-bench}
}
```

## License

- **Code:** Released under the [MIT License](LICENSE).
- **Datasets:** Derived from public-domain JGDB human games, with rendered board images and KataGo-derived annotations released under **CC-BY-4.0** (see [DATA_CARD.md](DATA_CARD.md)).
