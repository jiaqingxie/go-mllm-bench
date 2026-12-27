"""Main-text result figures (2026-09-26 layout revision).

Every plotted value is transcribed from an existing accepted table in
tables/*.tex or from a count stated in the manuscript text; no new
results are introduced. Appendix figures (appendix_*) read the audited
per-game records already summarized by tables/*.tex; their aggregates are
asserted against those tables. Run from the manuscript directory:

    python figure_source/plot_redesign.py
"""
import json

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, INK2, GRID = "#8c8b86", "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def clean(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(f"figures/{name}.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- data
# tables/main_rows.tex: Board EM, Marker (image input, 300 games)
BASELINES = [  # (label, board EM %, marker %)
    ("Gemini 3.8 Flash", 1.3, 100.0),
    ("GPT-5.6 Terra", 5.7, 87.0),
    ("Qwen3.8-Flash", 0.0, 70.7),
    ("InternVL3.5-8B", 0.0, 3.7),
    ("InternVL3.5-4B", 0.0, 6.3),
    ("Qwen3-VL-8B", 0.0, 0.3),
    ("Qwen3-VL-4B", 0.0, 3.3),
]
# tables/adapted300_rows.tex: Board EM % and teacher Hit@5 % by cohort
COHORT = [2, 8, 20]
B2_EM, B3_EM, B1T_EM = [0.0, 1.3, 47.0], [0.0, 13.3, 69.3], [None, 0.0, 0.0]
B2_HIT, B3_HIT, B1T_HIT = [1.3, 1.3, 1.3], [10.0, 9.0, 13.7], [None, 13.3, 13.7]
BASE_HIT, UNIFORM_HIT = 1.3, 1.95
# tables/modality_rows.tex: teacher Hit@5 % by state access
MODALITY = [  # (label, image, matrix, SGF, partial coverage)
    ("Gemini 3.8 Flash", 31.0, 29.3, 22.7, False),
    ("GPT-5.6 Terra", 11.0, 5.3, 12.0, False),
    ("Qwen3.8-Flash", 2.0, 3.0, 4.0, False),
    ("InternVL3.5-8B", 0.7, 0.7, 1.0, False),
    ("InternVL3.5-4B", 0.0, 0.3, 0.7, False),
    ("Qwen3-VL-8B", 1.3, 1.3, 1.3, False),
    ("Qwen3-VL-4B", 1.3, 1.3, 1.3, False),
]
# tables/format_image_main_rows.tex: (valid, hits) /300 per output contract
FORMAT = [
    ("Base", [(300, 4), (300, 4), (293, 14)]),
    ("20k mixed", [(295, 41), (300, 38), (300, 26)]),
    ("20k engine\ntoken ctrl.", [(300, 41), (300, 34), (300, 35)]),
]
ARMS = ["Full T4", "Move + example", "Move, no example"]
# tables/format_tracking_main_rows.tex: raw -> syntax-constrained
TRACK = [  # (label, valid raw, valid syn /60, changed raw, changed syn /233)
    ("Base", 60, 60, 0, 0),
    ("20k mixed", 4, 60, 1, 11),
    ("20k engine\ntoken ctrl.", 59, 60, 0, 0),
]


# ------------------------------------------------ Figure: perception
def perception():
    fig, axes = plt.subplots(
        1, 3, figsize=(5.5, 1.6),
        gridspec_kw={"width_ratios": [1.45, 1, 1], "wspace": 0.42})

    ax = axes[0]
    ys = range(len(BASELINES))[::-1]
    for y, (name, em, mk) in zip(ys, BASELINES):
        ax.plot([em, mk], [y, y], color=GRID, lw=2.2, zorder=1,
                solid_capstyle="round")
        ax.scatter(mk, y, s=22, color=BLUE, zorder=3, lw=0.8, ec="white")
        ax.scatter(em, y, s=22, color=ORANGE, marker="D", zorder=3,
                   lw=0.8, ec="white")
    ax.annotate("300/300", (100, ys[0]), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=6.5,
                color=INK2)
    ax.annotate("4/300", (1.3, ys[0]), xytext=(4, 5),
                textcoords="offset points", ha="left", fontsize=6.5,
                color=INK2)
    ax.set_yticks(list(ys), [b[0] for b in BASELINES])
    ax.set_xlim(-4, 106)
    ax.set_ylim(-0.6, len(BASELINES) - 0.1)
    ax.set_xlabel("Accuracy on 300 images (%)")
    ax.set_title("(a) Baselines: marker vs. board", pad=12)
    clean(ax)
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", color=BLUE, ms=4.5,
               label="Last-move marker"),
        Line2D([], [], ls="", marker="D", color=ORANGE, ms=4,
               label="Exact board (361 cells)")],
        loc="lower right", bbox_to_anchor=(1.02, 0.02), handletextpad=0.2,
        borderaxespad=0.2)

    def cohort_panel(ax, series, title, ylabel, ymax):
        for vals, color, marker, label, dy in series:
            xs = [c for c, v in zip(COHORT, vals) if v is not None]
            vs = [v for v in vals if v is not None]
            ax.plot(xs, vs, color=color, lw=1.6, marker=marker, ms=4.2,
                    mec="white", mew=0.7, zorder=3)
            ax.annotate(label, (xs[-1], vs[-1]), xytext=(5, dy),
                        textcoords="offset points", va="center",
                        fontsize=6.5, color=INK)
        ax.set_xscale("log")
        ax.set_xticks(COHORT, ["2k", "8k", "20k"])
        ax.minorticks_off()
        ax.set_xlim(1.7, 36)
        ax.set_ylim(-ymax * 0.04, ymax)
        ax.set_xlabel("Training games")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=12)
        clean(ax, "y")

    cohort_panel(axes[1], [
        (B3_EM, BLUE, "o", "Mixed\n69.3", 0),
        (B2_EM, AQUA, "s", "Board\n47.0", 0),
        (B1T_EM, ORANGE, "D", "Engine\n0.0", 2),
    ], "(b) Dense recovery", "Exact boards (%)", 80)

    ax = axes[2]
    ax.axhline(UNIFORM_HIT, color=GRAY, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(1.8, UNIFORM_HIT + 0.5, "uniform legal 1.95", fontsize=6,
            color=INK2, va="bottom")
    cohort_panel(ax, [
        (B3_HIT, BLUE, "o", "Mixed", 5),
        (B1T_HIT, ORANGE, "D", "Engine\n(token)", -8),
        (B2_HIT, AQUA, "s", "Board", 0),
    ], "(c) Policy endpoint", "Teacher Hit@5 (%)", 17)
    ax.annotate("41/300 each", (20, 13.7), xytext=(0, 7),
                textcoords="offset points", ha="right", fontsize=6.3,
                color=INK2)
    save(fig, "results_perception")


# ------------------------------------------------ Figure: decisions
def decisions():
    fig, axes = plt.subplots(
        1, 2, figsize=(5.5, 1.6),
        gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.34})

    ax = axes[0]
    ys = list(range(len(MODALITY)))[::-1]
    for y, (name, im, mx, sgf, partial) in zip(ys, MODALITY):
        lo, hi = min(im, mx, sgf), max(im, mx, sgf)
        ax.plot([lo, hi], [y, y], color=GRID, lw=2.2, zorder=1,
                solid_capstyle="round")
        ax.scatter(sgf, y, s=20, color=AQUA, marker="s", zorder=3,
                   lw=0.7, ec="white")
        ax.scatter(mx, y, s=22, color=ORANGE, marker="D", zorder=4,
                   lw=0.7, ec="white")
        ax.scatter(im, y, s=24, color=BLUE, marker="o", zorder=5,
                   lw=0.7, ec="white")
    g = ys[0]
    # Gemini paired matrix - image interval [-6.7, 3.3] around the image score
    ax.errorbar(29.3, g - 0.32, xerr=[[29.3 - (31.0 - 6.7)], [(31.0 + 3.3) - 29.3]],
                fmt="none", ecolor=ORANGE, elinewidth=0.8, capsize=1.8)
    ax.text(29.3, g - 0.62, "matrix$-$image 95% CI", fontsize=6,
            color=INK2, va="top", ha="center")
    ax.axvline(UNIFORM_HIT, color=GRAY, lw=0.8, ls=(0, (2, 2)), zorder=0)
    labels = [m[0] + (r"$^{\ddagger}$" if m[4] else "") for m in MODALITY]
    ax.set_yticks(ys, labels)
    ax.set_xlim(-1.5, 40)
    ax.set_ylim(-0.6, len(MODALITY) - 0.3)
    ax.set_xlabel("Teacher Hit@5 on 300 games (%)")
    ax.set_title("(a) Exact state access", pad=4)
    clean(ax)
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", color=BLUE, ms=4.5, label="Image"),
        Line2D([], [], ls="", marker="D", color=ORANGE, ms=4,
               label="True matrix"),
        Line2D([], [], ls="", marker="s", color=AQUA, ms=4,
               label="SGF history")],
        loc="lower right", handletextpad=0.2, borderaxespad=0.2)

    ax = axes[1]
    width = 0.26
    colors = [BLUE, ORANGE, AQUA]
    hatches = [None, None, "////"]
    for i, (name, arms) in enumerate(FORMAT):
        for j, (valid, hits) in enumerate(arms):
            x = i + (j - 1) * (width + 0.03)
            ax.bar(x, hits, width, color=colors[j], zorder=3,
                   hatch=hatches[j], ec="white", lw=0)
            ax.text(x, hits + 0.8, str(hits), ha="center", va="bottom",
                    fontsize=6.3, color=INK)
    ax.set_xticks(range(len(FORMAT)), [f[0] for f in FORMAT])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylim(0, 60)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("Teacher hits /300 (image)")
    ax.set_title("(b) Output contract", pad=4)
    clean(ax, "y")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, hatch=h, ec="white",
                                     lw=0)
                       for c, h in zip(colors, hatches)],
              labels=ARMS, loc="upper left", ncol=2, handlelength=1.1,
              handletextpad=0.35, borderaxespad=0.1, columnspacing=0.8)
    save(fig, "results_decisions")


# ------------------------------------------------ Figure: tracking control
def tracking():
    fig, axes = plt.subplots(1, 2, figsize=(2.7, 1.25), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    ys = list(range(len(TRACK)))[::-1]
    specs = [(1, 2, 60, "(a) Valid boards /60"),
             (3, 4, 233, "(b) Changed points /233")]
    for ax, (ir, isyn, denom, title) in zip(axes, specs):
        for y, row in zip(ys, TRACK):
            raw, syn = row[ir], row[isyn]
            if syn != raw:
                ax.annotate("", (syn, y), (raw, y), arrowprops=dict(
                    arrowstyle="-|>", color=GRAY, lw=0.9,
                    shrinkA=3, shrinkB=3, mutation_scale=6), zorder=2)
            ax.scatter(raw, y, s=20, facecolor="white", ec=INK2, lw=0.9,
                       zorder=3)
            ax.scatter(syn, y, s=20, color=BLUE, ec="white", lw=0.6,
                       zorder=4)
            txt = f"{raw}$\\to${syn}" if raw != syn else f"{syn}"
            ax.annotate(txt, (max(raw, syn), y), xytext=(0, 5.5),
                        textcoords="offset points", ha="right" if
                        max(raw, syn) > denom * 0.6 else "left",
                        fontsize=6.3, color=INK)
        ax.set_xlim(-denom * 0.06, denom * 1.06)
        ax.set_xticks([0, denom])
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_ylim(-0.5, len(TRACK) - 0.35)
        clean(ax)
    axes[0].set_yticks(ys, [t[0] for t in TRACK])
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, ms=4.3,
               label="Raw decoding"),
        Line2D([], [], ls="", marker="o", color=BLUE, ms=4.3,
               label="Syntax-only decoder")],
        loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.2),
        handletextpad=0.1, columnspacing=0.9)
    save(fig, "results_tracking_control")


# ------------------------------------------------ Appendix: dataset coverage
def appendix_dataset():
    d = json.load(open("figure_source/plot_data.json"))["dataset"]
    black, white = d["phase_side_counts"]
    assert sum(black) == sum(white) == 150 and d["candidate_counts"] == [21, 26, 30, 41, 182]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 1.5),
                                  gridspec_kw={"width_ratios": [1, 1.25, 1], "wspace": 0.42})
    x = range(3)
    a.bar(x, black, 0.62, color=INK2, zorder=2, label="Black to play")
    a.bar(x, white, 0.62, bottom=black, color="white", edgecolor=INK2, lw=0.6, zorder=2,
          label="White to play")
    for i, (k, w) in enumerate(zip(black, white)):
        a.text(i, k / 2, k, ha="center", va="center", color="white", fontsize=6.5)
        a.text(i, k + w / 2, w, ha="center", va="center", color=INK, fontsize=6.5)
    a.set(xticks=list(x), xticklabels=["Opening", "Middle", "Late"], ylim=(0, 138),
          yticks=[0, 50, 100], ylabel="Positions")
    a.legend(loc="upper center", ncol=2, handlelength=0.8, columnspacing=0.6,
             borderaxespad=0, fontsize=6)
    clean(a, "y")
    a.set_title("(a) Phase × side")
    e, n = d["stone_hist_edges"], d["stone_hist_counts"]
    b.bar(e[:-1], n, width=20, align="edge", color=BLUE, edgecolor="white", lw=0.6, zorder=2)
    b.set(xlim=(0, 280), xticks=[0, 80, 160, 240], xlabel="Stones on board", ylabel="Positions")
    clean(b, "y")
    b.set_title("(b) Occupancy")
    bars = c.bar(range(1, 6), d["candidate_counts"], 0.62, color=AQUA, zorder=2)
    c.bar_label(bars, padding=1.5, fontsize=6.5, color=INK)
    c.set(xticks=range(1, 6), ylim=(0, 215), yticks=[0, 100, 200],
          xlabel="Teacher candidates", ylabel="Positions")
    clean(c, "y")
    c.set_title("(c) Hit@5 list length")
    save(fig, "appendix_dataset")


# ------------------------------------------------ Appendix: adapter endpoints
def appendix_heatmap():
    rows = [r.replace("\\\\", "").split("&") for r in open("tables/adapted300_rows.tex")
            if r.strip()]
    labels = [r[0].strip() for r in rows]
    vals = [[float(v) for v in r[1:7]] for r in rows]
    cols = ["Board EM", "Cell acc.", "Marker", "Human", "Hit@5", "Legal"]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#bcd6f3", BLUE, "#123f73"])
    fig, ax = plt.subplots(figsize=(4.3, 2.75))
    im = ax.imshow(vals, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.3,
                    color="white" if v > 55 else INK)
    ax.set_xticks(range(6), cols)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if lab.endswith("B3"):
            t.set_fontweight("bold")
            t.set_color(BLUE)
    for y in (0.5, 4.5, 9.5):
        ax.axhline(y, color="white", lw=2.2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 50, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=0)
    cb.set_label("% of 300 positions", fontsize=6.5)
    save(fig, "appendix_adapter_heatmap")


# ------------------------------------------------ Appendix: closed-loop survival
def appendix_survival():
    d = json.load(open("figure_source/closedloop_transfer.json"))["models"]
    models = [("B0", "Base", GRAY), ("B3", "20k mixed", BLUE), ("B1T", "20k engine-only", ORANGE)]
    modes = [("vision", "Vision"), ("legality", "Legality feedback"),
             ("ledger", "Rule-maintained state"), ("oracle", "Oracle state")]
    # tables/closedloop_transfer_rows.tex: mean accepted plies per model and mode
    table = {"vision": (1.7, 1.5, 1.1), "legality": (1.7, 2.5, 5.5),
             "ledger": (0.0, 1.3, 0.0), "oracle": (4.5, 2.5, 4.1)}
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.45), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    for ax, (mode, title) in zip(axes, modes):
        for k, (slug, name, col) in enumerate(models):
            plies = [e["accepted_plies"] for e in d[slug]["episodes"] if e["mode"] == mode]
            assert len(plies) == 10 and not any(e["completed"] for e in d[slug]["episodes"])
            assert round(sum(plies) / 10, 1) == table[mode][k]
            xs = range(0, 47)
            ax.step(xs, [sum(p >= t for p in plies) / 10 for t in xs], where="post",
                    color=col, lw=1.1, label=name, zorder=3 - k * 0.1)
        ax.set(xlim=(0, 46), ylim=(-0.03, 1.05), xticks=[0, 15, 30, 45])
        ax.set_title(title, fontsize=7)
        clean(ax, "y")
    axes[0].set(yticks=[0, 0.5, 1], ylabel="Episodes reaching\n≥ t accepted plies")
    fig.supxlabel("Accepted plies t (both sides); no episode completes", fontsize=7,
                  y=-0.12)
    axes[2].legend(loc="upper right", handlelength=1.2, fontsize=6)
    save(fig, "appendix_closedloop_survival")


# ------------------------------------------------ Appendix: interface repair
def appendix_repair():
    # tables/repair_interface_rows.tex: exact boards /120 (source, dynamic)
    render = {"Base": (0, 0), "20k mixed": (85, 0)}
    # tables/repair_play_rows.tex: mean accepted plies (vision, oracle) per constraint
    plies = {"Base": {"raw": (3.3, 3.9), "syntax": (4.1, 4.3), "legal": (103.4, 103.5)},
             "20k mixed": {"raw": (1.9, 2.5), "syntax": (2.5, 2.7), "legal": (102.7, 103.3)}}
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.55),
                               gridspec_kw={"width_ratios": [0.82, 1.78], "wspace": 0.36})
    for i, (m, (src, dyn)) in enumerate(render.items()):
        for dx, v, col, lab in ((-0.17, src, BLUE, "Source renderer"),
                                (0.17, dyn, ORANGE, "Gameplay renderer")):
            a.bar(i + dx, 100 * v / 120, 0.32, color=col, zorder=2, label=lab if i == 0 else None)
            a.text(i + dx, 100 * v / 120 + 2, f"{v}", ha="center", va="bottom", fontsize=6.3)
    a.set(xticks=[0, 1], xticklabels=list(render), ylim=(0, 125), yticks=[0, 50, 100],
          ylabel="Exact boards (%)")
    a.legend(loc="upper left", handlelength=0.8, fontsize=6, borderaxespad=0.2)
    clean(a, "y")
    a.set_title("(a) Recognition (count /120)")
    arms = ["raw", "syntax", "legal"]
    names = {"raw": "Raw", "syntax": "Coordinate trie", "legal": "Legal-move trie"}
    for i, m in enumerate(plies):
        for j, (st, hatch) in enumerate((("vision", None), ("oracle", "////"))):
            bar_idx = i * 2 + j
            xs = [k + (bar_idx - 1.5) * 0.215 for k in range(3)]
            ys = [plies[m][arm][j] for arm in arms]
            col = GRAY if m == "Base" else BLUE
            b.bar(xs, ys, 0.195, color=col if hatch is None else "white", edgecolor=col,
                  hatch=hatch, lw=0.6, zorder=2, label=f"{m}, {st}")
            for x, y in zip(xs, ys):
                if y >= 50:
                    # Stagger tall-bar labels onto two tiers so adjacent 5-char numbers never overlap.
                    dy = 2.0 if (bar_idx % 2 == 0) else 13.5
                    if bar_idx % 2 == 1:
                        b.plot([x, x], [y + 1.2, y + dy - 1.2], color=GRID, lw=0.6, zorder=1)
                    b.text(x, y + dy, f"{y:.1f}", ha="center", va="bottom",
                           fontsize=5.3, color=INK2)
                else:
                    b.text(x, y + 2, f"{y:.1f}", ha="center", va="bottom",
                           fontsize=5.6, color=INK2)
    b.set(xticks=range(3), xticklabels=[names[a_] for a_ in arms], ylim=(0, 134),
          yticks=[0, 50, 100], ylabel="Mean accepted plies")
    b.legend(loc="upper left", ncol=2, handlelength=1, columnspacing=0.8, fontsize=6)
    clean(b, "y")
    b.set_title("(b) Execution, 10 episodes per bar")
    plt.rcParams["hatch.linewidth"] = 0.5
    save(fig, "appendix_repair")


# ------------------------------------------------ shared Go board
COLS = "ABCDEFGHJKLMNOPQRST"


def go_board(ax, grid, lw=0.3):
    from matplotlib.patches import Circle, Rectangle
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 18.7)
    ax.set_ylim(19.3, -0.7)
    ax.axis("off")
    ax.add_patch(Rectangle((-0.6, -0.6), 19.2, 19.2, fc="#ecdcb8", ec="none", zorder=0))
    for i in range(19):
        ax.plot([0, 18], [i, i], color="#7d7160", lw=lw, zorder=1)
        ax.plot([i, i], [0, 18], color="#7d7160", lw=lw, zorder=1)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if v != ".":
                ax.add_patch(Circle((j, i), 0.44, fc=INK if v == "B" else "white",
                                    ec=INK, lw=0.35, zorder=2))


# ------------------------------------------------ Figure 1: one position, four queries
def teaser():
    from matplotlib.patches import Rectangle
    c = json.load(open("figure_source/visual_cases_20260919.json"))["static"]
    r = {k: json.loads(v) for k, v in c["responses"].items()}
    assert r["board"]["board"] == c["board"] and c["last_move"] == "M2"
    # tables/adapted300_rows.tex, 20k B3 row: Board EM, Marker, Human, Hit@5 (%)
    agg = ["69.3", "0.0", "4.3", "13.7"]
    cols = "ABCDEFGHJKLMNOPQRST"
    fig = plt.figure(figsize=(5.5, 2.35))
    ax = fig.add_axes([0.0, 0.0, 0.43, 1.0])
    go_board(ax, c["board"], lw=0.35)
    def at(move):
        return cols.index(move[0]), 19 - int(move[1:])
    marks = {"M2": (AQUA, "o", 90), "E10": (ORANGE, "s", 70), "N1": (BLUE, "D", 55)}
    for move, (col, mk, sz) in marks.items():
        ax.scatter(*at(move), s=sz, facecolors="none", edgecolors=col, marker=mk,
                   linewidths=1.5, zorder=4)
    for j in (0, 9, 18):
        ax.text(j, 19.1, cols[j], ha="center", va="top", fontsize=6, color=INK2)
    for i in (0, 9, 18):
        ax.text(-0.9, i, 19 - i, ha="right", va="center", fontsize=6, color=INK2)

    t = fig.add_axes([0.46, 0.0, 0.54, 1.0])
    t.axis("off")
    t.set_xlim(0, 1)
    t.set_ylim(0, 1)
    t.text(0, 0.965, "20k mixed adapter, four separate image queries", fontsize=7.2,
           va="center", color=INK2)
    t.text(1, 0.965, "all 300", fontsize=7.2, va="center", ha="right", color=INK2)
    rows = [
        ("T1  Dense state", None, "361 / 361 cells", None, "correct board", True, BLUE),
        ("T2  Last-move marker", "E10", r["last_move"]["last_move"], "M2", c["last_move"],
         False, AQUA),
        ("T3  Human move", "N1", r["human"]["human_next_move"], None, c["human_next_move"],
         False, ORANGE),
        ("T4  Teacher move", "N1", r["katago"]["best_move"], None,
         " ".join(c["target"]["top_moves"]), False, INK),
    ]
    metric = ["Board EM", "Marker", "Human", "Hit@5"]
    h, top = 0.215, 0.905
    for k, (task, m_ans, ans, m_ref, ref, ok, col) in enumerate(rows):
        yb = top - (k + 1) * h + 0.02
        yc = yb + (h - 0.03) / 2
        t.add_patch(Rectangle((0, yb), 1, h - 0.03, fc="#f5f4f0", ec="none"))
        t.add_patch(Rectangle((0, yb), 0.012, h - 0.03, fc=col, ec="none"))
        t.text(0.04, yc + 0.045, task, fontsize=7.6, weight="bold", va="center")
        x = 0.04
        if m_ans:
            mk = marks[m_ans]
            t.scatter(x + 0.012, yc - 0.045, s=16, marker=mk[1], facecolors="none",
                      edgecolors=mk[0], linewidths=1)
            x += 0.035
        t.text(x, yc - 0.045, ans, va="center", fontsize=7.6,
               family="Courier" if m_ans else None, weight="bold",
               color=INK if ok else ORANGE)
        t.text(0.3, yc - 0.045, "vs", va="center", fontsize=6.5, color=INK2)
        x = 0.36
        if m_ref:
            mk = marks[m_ref]
            t.scatter(x + 0.012, yc - 0.045, s=20, marker=mk[1], facecolors="none",
                      edgecolors=mk[0], linewidths=1)
            x += 0.035
        t.text(x, yc - 0.045, ref, va="center", fontsize=7.6,
               family="Courier" if m_ans else None, color=INK2)
        t.text(0.745, yc, "\u2713" if ok else "\u2717", fontsize=11, va="center",
               ha="center", color=AQUA if ok else ORANGE, family="DejaVu Sans")
        t.text(0.975, yc + 0.04, f"{agg[k]}%", fontsize=9, weight="bold", va="center",
               ha="right")
        t.text(0.975, yc - 0.05, metric[k], fontsize=6.3, va="center", ha="right",
               color=INK2)
    save(fig, "teaser_position")


# ------------------------------------------------ Figure: tracking case and exact states
def tracking_case():
    c = json.load(open("figure_source/visual_cases_20260919.json"))["tracking"]
    t = json.load(open("figure_source/transfer_adapted_tracking.json"))["models"]
    fig = plt.figure(figsize=(5.5, 1.62))
    for k, (grid, title) in enumerate(((c["previous_board"], "True previous board"),
                                       (c["current_board"], "After 12 supplied plies"))):
        ax = fig.add_axes([0.0 + k * 0.19, 0.04, 0.175, 0.8])
        go_board(ax, grid, lw=0.15)
        ax.set_title(title, fontsize=6.8, weight="normal", loc="center", pad=2)
        if k:
            for i, j in c["changed_points"]:
                ax.scatter(j, i, s=16, marker="s", facecolors="none", edgecolors=AQUA,
                           linewidths=0.8, zorder=4)
    fig.text(0.18, 0.44, "\u2192", fontsize=10, ha="center", va="center", color=INK2,
             family="DejaVu Sans")
    bad = json.loads(c["neural_response"])["board"][1]
    q = fig.add_axes([0.395, 0.04, 0.24, 0.8])
    q.axis("off")
    q.set_xlim(0, 1)
    q.set_ylim(0, 1)
    q.text(0, 1.0, "20k mixed, saved update", fontsize=6.8, va="top")
    q.text(0, 0.8, "Row 2, verbatim:", fontsize=6.3, va="top", color=INK2)
    q.text(0, 0.64, '"' + bad + '"', fontsize=5.3, va="top", family="Courier", color=ORANGE)
    q.text(0, 0.48, f"{len(bad)} characters; 19 required.", fontsize=6.3, va="top",
           color=ORANGE)
    q.text(0, 0.3, "JSON parses; the board\nschema fails. No row\nis padded or repaired.",
           fontsize=6.3, va="top", color=INK2, linespacing=1.3)
    ax = fig.add_axes([0.745, 0.2, 0.255, 0.64])
    keys = ["B0", "8k:B3:seed42", "20k:B2:seed42", "20k:B3:seed42"]
    labels = ["Base", "8k mixed", "20k board", "20k mixed"]
    conds = [("fresh_image", 66, BLUE, "o", "Fresh image /66"),
             ("carry_from_image", 60, ORANGE, "s", "Neural carry /60"),
             ("oracle_reset_1", 60, INK2, "^", "True prior state /60")]
    for d, (cond, n, col, mk, lab) in enumerate(conds):
        v = [t[k]["conditions"][cond]["change_sensitive"]["exact"] for k in keys]
        if cond != "fresh_image":
            assert v == [0, 0, 0, 0]
        ys = [y + (d - 1) * 0.22 for y in range(4)]
        ax.scatter([100 * x / n for x in v], ys, s=12, color=col, marker=mk, lw=0,
                   zorder=3, label=lab)
        if cond == "fresh_image":
            for x, y in zip(v, ys):
                ax.text(100 * x / n + 5, y, f"{x}", fontsize=6, va="center", color=col)
    assert [t[k]["conditions"]["fresh_image"]["change_sensitive"]["exact"]
            for k in keys][-1] == 65
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.set(xlim=(-4, 118), xticks=[0, 50, 100], xlabel="Exact states (%)")
    ax.tick_params(axis="y", length=0)
    clean(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, 1.36), ncol=1, fontsize=5.8,
              handletextpad=0.2, borderaxespad=0, labelspacing=0.2)
    save(fig, "results_tracking_case")


# ------------------------------------------------ Figure: all adapters, all endpoints
def results_heatmap():
    rows = [r.replace("\\\\", "").split("&") for r in open("tables/adapted300_rows.tex")
            if r.strip()]
    labels = [r[0].strip() for r in rows]
    vals = [[float(v) for v in r[1:7]] for r in rows]
    assert labels[0] == "Base" and labels[-2:] in (["20k B3", "20k B1T"], ["20k B3", "20k B1-T"])
    ends = ["Board EM", "Cell acc.", "Marker", "Human", "Hit@5", "Legal"]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#bcd6f3", BLUE, "#123f73"])
    fig, ax = plt.subplots(figsize=(5.5, 1.75))
    tv = [list(c) for c in zip(*vals)]
    im = ax.imshow(tv, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(tv):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.8,
                    color="white" if v > 55 else INK)
    short = [lab.split()[-1].replace("Base", "Base") for lab in labels]
    ax.set_xticks(range(len(labels)), short, fontsize=6.3)
    ax.set_yticks(range(6), ends, fontsize=6.5)
    for t, lab in zip(ax.get_xticklabels(), labels):
        if lab.endswith("B3"):
            t.set_color(BLUE)
    groups = [(0, 0, ""), (1, 4, "2k games"), (5, 9, "8k games"), (10, 14, "20k games")]
    for a, b, g in groups:
        ax.text((a + b) / 2, -0.95, g, ha="center", va="bottom", fontsize=6.5, color=INK2)
    for x in (0.5, 4.5, 9.5):
        ax.axvline(x, color="white", lw=2.2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.012, ticks=[0, 50, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=0)
    cb.set_label("% of 300", fontsize=6)
    save(fig, "results_adapter_heatmap")


if __name__ == "__main__":
    teaser()
    results_heatmap()
    tracking_case()
    perception()
    decisions()
    tracking()
    appendix_dataset()
    appendix_heatmap()
    appendix_survival()
    appendix_repair()
