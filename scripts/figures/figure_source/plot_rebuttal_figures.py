"""Reproduce the Go-MLLM-Bench rebuttal figures strictly from raw CSV artifacts.

Reads only verified experiment summary CSVs (no synthetic data or RNG calls):
  - artifacts/rebuttal_20261112/statistics/original300_with_seeds_20261114_011707/seed_summary.csv
  - artifacts/rebuttal_20261112/update_analysis/snapshots/20261114T011712.707682Z/per_seed_and_arm_metrics.csv

Outputs (PDF + PNG):
  - figures/rebuttal_seed_replication.{pdf,png}
  - figures/rebuttal_direct_update.{pdf,png}
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REBUTTAL_ROOT = ROOT.parent / "rebuttal_20261112"
SEED_CSV = REBUTTAL_ROOT / "statistics/original300_with_seeds_20261114_011707/seed_summary.csv"
UPDATE_CSV = REBUTTAL_ROOT / "update_analysis/snapshots/20261114T011712.707682Z/per_seed_and_arm_metrics.csv"
FIG_DIR = ROOT / "figures"

BLUE = "#2673d1"
ORANGE = "#eb6834"
GREEN = "#14a874"
TEXT = "#1a1a1a"
GRID = "#e5e5e5"
SPINE = "#555555"


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.grid(axis="y", color=GRID, linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=8.0, length=3.0, width=0.7)


def plot_seed_replication() -> None:
    with SEED_CSV.open() as f:
        rows = {(r["group"], r["endpoint"]): r for r in csv.DictReader(f)}

    arms = [
        ("B2", "Board-only"),
        ("B3", "Mixed"),
        ("B1E", "Engine\n(E)"),
        ("B1U", "Engine\n(U)"),
        ("B1T", "Engine\n(T)"),
    ]
    cohorts = [
        ("2k", BLUE, "o", -0.22),
        ("8k", ORANGE, "s", 0.0),
        ("20k", GREEN, "^", 0.22),
    ]
    panels = [
        ("board:image/board_em", "(a) Exact board reading (image)", (-3.5, 76.0), [0, 20, 40, 60]),
        ("katago:image/hit", "(b) Engine agreement Hit@5 (image)", (0.8, 15.5), [2.5, 5.0, 7.5, 10.0, 12.5, 15.0]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.95), gridspec_kw={"wspace": 0.22})
    for ax, (endpoint, title, ylim, yticks) in zip(axes, panels):
        for i, (arm_code, _) in enumerate(arms):
            for coh, color, marker, dx in cohorts:
                key = (f"{coh}:{arm_code}", endpoint)
                if key not in rows:
                    continue
                r = rows[key]
                seeds = [100.0 * float(r[s]) for s in ("seed42", "seed43", "seed44")]
                mean_v = 100.0 * float(r["mean"])
                x = i + dx
                ax.scatter([x] * len(seeds), seeds, s=18, color=color, marker=marker,
                           alpha=0.55, edgecolors="none", zorder=3)
                ax.hlines(mean_v, x - 0.085, x + 0.085, colors=color, linewidths=2.2, zorder=4)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([label for _, label in arms], fontsize=8.0)
        ax.set_xlim(-0.55, len(arms) - 0.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel("% of 300 games", fontsize=8.5, color=TEXT)
        ax.set_title(title, loc="left", fontsize=9.5, pad=6, color=TEXT)
        style_ax(ax)

    handles = [
        plt.Line2D([], [], ls="", marker=m, color=c, markersize=5.5, label=lbl)
        for lbl, c, m, _ in cohorts
    ]
    fig.legend(
        handles=handles,
        title="Training cohort (dots: seeds 42/43/44; bar: mean)",
        title_fontsize=8.0,
        fontsize=8.0,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=3,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.28)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"rebuttal_seed_replication.{ext}"
        kwargs = {"dpi": 240} if ext == "png" else {"metadata": {"CreationDate": None, "ModDate": None}}
        fig.savefig(out, bbox_inches="tight", pad_inches=0.04, **kwargs)
    plt.close(fig)


def plot_direct_update() -> None:
    with UPDATE_CSV.open() as f:
        rows = list(csv.DictReader(f))

    lookup = {}
    for r in rows:
        if r["condition"] == "syntax" and r["stratum_type"] == "all" and r["stratum"] == "all":
            lookup.setdefault((r["panel"], r["arm"], r["metric"]), {})[r["seed"]] = r

    arms = [
        ("frozen-base", "Base"),
        ("frozen-B3", "Mixed"),
        ("U-base", "U-base"),
        ("U-B3", "U-mixed"),
    ]
    panels = [
        ("exact", "(a) Exact full board", (0.0, 3.0), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
        ("changed_cell_accuracy", "(b) Changed cells correct", (0.0, 10.0), [0, 2, 4, 6, 8, 10]),
        ("unchanged_cell_accuracy", "(c) Unchanged cells kept", (0.0, 105.0), [0, 20, 40, 60, 80, 100]),
        ("stale_copy_on_changed", "(d) Previous board copied", (0.0, 105.0), [0, 20, 40, 60, 80, 100]),
    ]
    datasets = [
        ("representative600", "Representative (600 / 120 games)", BLUE, -0.18),
        ("enriched240", "Capture/ko-enriched (240 / 102 games)", ORANGE, 0.18),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.55), gridspec_kw={"wspace": 0.32})
    width = 0.34
    xs = np.arange(len(arms))

    for ax_idx, (ax, (metric, title, ylim, yticks)) in enumerate(zip(axes, panels)):
        for ds_key, ds_label, color, dx in datasets:
            means, err_lo, err_hi = [], [], []
            for arm_key, _ in arms:
                bucket = lookup[(ds_key, arm_key, metric)]
                row = bucket.get("mean3") or next(iter(bucket.values()))
                val = 100.0 * float(row["value"])
                sd = 100.0 * float(row["sample_sd"]) if row.get("sample_sd") else 0.0
                means.append(val)
                # Clip symmetric +/- SD error bars to valid percentage range [0, 100].
                err_lo.append(min(val, sd))
                err_hi.append(min(100.0 - val, sd))
            bar_x = xs + dx
            ax.bar(bar_x, means, width=width, color=color, edgecolor="none",
                   label=ds_label if ax_idx == 0 else None, zorder=3)
            # Draw error bars only for multi-seed trained arms (non-zero SD).
            for bx, m, lo, hi in zip(bar_x, means, err_lo, err_hi):
                if hi > 0.0 or lo > 0.0:
                    ax.errorbar(
                        bx, m, yerr=[[lo], [hi]], fmt="none",
                        ecolor="#111111", elinewidth=1.05, capsize=2.2, capthick=1.0, zorder=4,
                    )
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in arms], fontsize=7.6, rotation=18, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.55, len(arms) - 0.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_title(title, loc="left", fontsize=8.8, pad=6, color=TEXT)
        if ax_idx == 0:
            ax.set_ylabel("% (syntax-only decoding)", fontsize=8.4, color=TEXT)
        style_ax(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        handlelength=1.4,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.87, bottom=0.25)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"rebuttal_direct_update.{ext}"
        kwargs = {"dpi": 240} if ext == "png" else {"metadata": {"CreationDate": None, "ModDate": None}}
        fig.savefig(out, bbox_inches="tight", pad_inches=0.04, **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    plot_seed_replication()
    plot_direct_update()
    print("Wrote rebuttal_seed_replication.{pdf,png} and rebuttal_direct_update.{pdf,png}")
