#!/usr/bin/env python3
"""
Renders the paper's three Evaluation/Implementation figures from the
intermediate JSON produced by parse_logs.py:

  - fig_llc_signature.{png,pdf}    : Gen1 LLC miss-ratio signature per layer
                                      per model (Evaluation, Section 2 / Fig. 2)
  - fig_confusion_matrix.{png,pdf} : leave-one-out 1-NN confusion matrix by
                                      bitmap Hamming distance (Evaluation,
                                      Section 3 / Fig. 3) -- recomputed here
                                      with the same logic as classify.py so
                                      the figure and the printed numbers never
                                      drift apart
  - fig_mechanism.{png,pdf}        : schematic of the marker-triggered
                                      flush/run/reload/decode pipeline
                                      (Implementation, Fig. 1) -- this one is
                                      a hand-drawn diagram of the mechanism
                                      described in the Implementation section,
                                      not derived from log data

Usage:
    python3 make_figures.py --out-dir ./out --fig-dir ./figures
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe, fixed categorical order (Okabe-Ito derived)
COLORS = {
    "CNN": "#0072B2",
    "MLP": "#E69F00",
    "ResNet": "#009E73",
    "Transformer": "#D55E00",
}
MODELS = ["CNN", "MLP", "ResNet", "Transformer"]

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})


def hamming_norm(a, b):
    diff = 0
    n = 0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        n += 1
        if x != y:
            diff += 1
    if n == 0:
        return None, 0
    return diff / n, n


def fig_llc_signature(out_dir, fig_dir):
    with open(f"{out_dir}/llc_tables.json") as f:
        llc = json.load(f)

    max_layers = max(len(llc[m]) for m in MODELS)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    n_models = len(MODELS)
    width = 0.19
    x = np.arange(max_layers)

    for mi, m in enumerate(MODELS):
        rows = llc[m]
        vals = [r.get("miss_ratio_mean") for r in rows] + [None] * (max_layers - len(rows))
        offs = (mi - (n_models - 1) / 2) * width
        xs = x + offs
        ys = [v if v is not None else 0 for v in vals]
        ax.bar(xs, ys, width=width, color=COLORS[m], label=m, zorder=3)
        for xi, v in zip(xs, vals):
            if v is not None:
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Layer {i}" for i in range(max_layers)])
    ax.set_ylabel("Mean LLC miss ratio\n(misses / references at layer-end marker)")
    ax.set_title("Gen1 LLC miss-ratio signature by layer and model", fontsize=10, loc="left")
    ax.set_ylim(0, max(0.62, ax.get_ylim()[1]))
    ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_llc_signature.pdf", bbox_inches="tight")
    fig.savefig(f"{fig_dir}/fig_llc_signature.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_confusion_matrix(out_dir, fig_dir):
    with open(f"{out_dir}/sweep_vectors.json") as f:
        vectors = json.load(f)

    n = len(vectors)
    conf = np.zeros((4, 4), dtype=int)
    midx = {m: i for i, m in enumerate(MODELS)}

    for i in range(n):
        qi = vectors[i]
        best = None
        for j in range(n):
            if j == i:
                continue
            d, ncmp = hamming_norm(qi["vec"], vectors[j]["vec"])
            if d is None or ncmp < 16:
                continue
            if best is None or d < best[0]:
                best = (d, j)
        if best is None:
            continue
        conf[midx[qi["model"]], midx[vectors[best[1]]["model"]]] += 1

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(conf, cmap="Blues", vmin=0)
    ax.set_xticks(range(4)); ax.set_xticklabels(MODELS, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(MODELS, fontsize=8)
    ax.set_xlabel("Predicted (nearest neighbor)")
    ax.set_ylabel("True model")
    ax.set_title("Leave-one-out 1-NN classification\nby bitmap Hamming distance", fontsize=9)
    row_sums = conf.sum(axis=1, keepdims=True)
    for i in range(4):
        for j in range(4):
            v = conf[i, j]
            pct = 100 * v / row_sums[i, 0] if row_sums[i, 0] else 0
            color = "white" if v > conf.max() * 0.6 else "#222222"
            ax.text(j, i, f"{v}\n({pct:.0f}%)", ha="center", va="center", fontsize=7.5, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_confusion_matrix.pdf", bbox_inches="tight")
    fig.savefig(f"{fig_dir}/fig_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_mechanism(fig_dir):
    fig, ax = plt.subplots(figsize=(6.6, 2.1))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.3)
    ax.axis("off")

    box_w, box_h, gap = 2.0, 1.3, 0.4
    step = box_w + gap
    x0_start = 0.3
    y0 = 0.7
    steps = [
        "START marker fires\n(EPT violation on\nblocked 2MB page)",
        "Flush probe line\n(clflush) +\narm LLC counters",
        "Victim layer\nruns, touches its\nweight matrix",
        "END marker fires:\nreload + time,\nread LLC counters",
    ]
    for i, label in enumerate(steps):
        x0 = x0_start + i * step
        rect = plt.Rectangle((x0, y0), box_w, box_h, fill=False, edgecolor="#333333", linewidth=1.1, zorder=2)
        ax.add_patch(rect)
        ax.text(x0 + box_w/2, y0 + box_h/2, label, ha="center", va="center", fontsize=7.6, zorder=3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x0 + box_w + gap - 0.08, y0 + box_h/2), xytext=(x0 + box_w + 0.08, y0 + box_h/2),
                        arrowprops=dict(arrowstyle="-|>", color="#333333", linewidth=1.1))

    ax.text(5.3, 0.4,
            "reload ≥ 400 cycles → bit=1 (hit, victim touched this cache line)   |   "
            "reload < 400 cycles → bit=0 (miss)",
            ha="center", va="center", fontsize=7.0, color="#444444")

    fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_mechanism.pdf", bbox_inches="tight")
    fig.savefig(f"{fig_dir}/fig_mechanism.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./out", help="directory holding llc_tables.json / sweep_vectors.json from parse_logs.py")
    ap.add_argument("--fig-dir", default="./figures", help="directory to write the rendered figures to")
    args = ap.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)

    fig_llc_signature(args.out_dir, args.fig_dir)
    fig_confusion_matrix(args.out_dir, args.fig_dir)
    fig_mechanism(args.fig_dir)

    print("Wrote figures to", args.fig_dir)
    print(os.listdir(args.fig_dir))


if __name__ == "__main__":
    main()
