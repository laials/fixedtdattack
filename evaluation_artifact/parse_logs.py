#!/usr/bin/env python3
"""
Parses the four per-model Gen2 attack logs (CNN, MLP, ResNet, Transformer)
and produces two intermediate JSON files used by classify.py and
make_figures.py:

  - llc_tables.json    : per-layer Gen1 LLC reference/miss counter summary
                         (Evaluation, Section 2 / Table 2)
  - sweep_vectors.json : per-layer 64-bit bitmap sweeps, for the Hamming-
                         distance nearest-neighbor classification
                         (Evaluation, Section 3 / Table 3)

Expected input: raw stdout/tee logs from `attack` (pocs/2-cldemote-attack.c),
one file per model, containing both:
  - gen2 decode lines:  "layer=<L> offset=<O> reload=<R> -> bit=<B>"
  - gen1 trace lines:   "<seq> <cum_ts> <delta_ts> 0x<gpa> <MARKER> <llc_refs> <llc_misses> <baseline_cyc> <post_cyc>"
ANSI color codes in the log are stripped automatically.

Usage:
    python3 parse_logs.py --logs-dir ./logs --out-dir ./out

Expects ./logs/cnn_gen2.txt, mlp_gen2.txt, resnet_gen2.txt, transformer_gen2.txt
(override individual paths with --cnn/--mlp/--resnet/--transformer if named
differently).
"""
import argparse
import json
import os
import re
import statistics
from collections import defaultdict

# Layer index -> marker name, per model, in the order the attack's own
# layer_idx = (marker_table_idx / 2) - 1 numbering uses (verified against
# marker_name() and the layer_idx computation in 2-cldemote-attack.c, and
# against the victim_numpy_*.py scripts' own marker declaration order).
MARKER_ORDER = {
    "CNN": ["CONV_END", "POOL_END", "FC1_END"],
    "MLP": ["L1_END", "L2_END", "L3_END"],
    "ResNet": ["BLOCK1_END", "BLOCK2_END", "CLASSIFIER_END"],
    "Transformer": ["QKV_END", "ATTENTION_END", "FFN_END", "CLASSIFIER_END"],
}

GEN2_RE = re.compile(r"layer=(\d+) offset=(\d+) reload=(\d+) -> bit=(\d)")
# seq  cum_ts  delta_ts  GPA  MARKER  llc_refs  llc_misses  baseline_cyc  post_cyc
TRACE_RE = re.compile(
    r"^\d+\s+\d+\s+\d+\s+0x[0-9a-f]+\s+([A-Z0-9_]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$"
)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

MIN_RESOLVED_FOR_SWEEP = 32  # of 64 offsets, for a sweep to count as usable


def parse_one_log(model, path):
    with open(path, "r", errors="replace") as f:
        lines = [ANSI_RE.sub("", l).strip() for l in f.readlines()]

    per_layer_last_offset = {}
    per_layer_trial_idx = {}
    sweeps = defaultdict(lambda: defaultdict(dict))  # sweeps[layer][trial_idx] = {offset: bit}

    for l in lines:
        m = GEN2_RE.search(l)
        if not m:
            continue
        layer, offset, _reload_c, bit = (
            int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        )
        last = per_layer_last_offset.get(layer, -1)
        if offset < last:
            per_layer_trial_idx[layer] = per_layer_trial_idx.get(layer, 0) + 1
        per_layer_last_offset[layer] = offset
        tidx = per_layer_trial_idx.get(layer, 0)
        sweeps[layer][tidx][offset] = bit

    llc_by_marker = defaultdict(lambda: {"refs": [], "misses": [], "baseline": [], "post": []})
    for l in lines:
        m = TRACE_RE.match(l)
        if not m:
            continue
        marker, refs, misses, baseline, post = (
            m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
        )
        llc_by_marker[marker]["refs"].append(refs)
        llc_by_marker[marker]["misses"].append(misses)
        llc_by_marker[marker]["baseline"].append(baseline)
        llc_by_marker[marker]["post"].append(post)

    markers = MARKER_ORDER[model]
    llc_table = []
    for layer_idx, marker in enumerate(markers):
        d = llc_by_marker.get(marker)
        if not d or not d["refs"]:
            llc_table.append({"layer": layer_idx, "marker": marker, "n": 0})
            continue
        llc_table.append({
            "layer": layer_idx,
            "marker": marker,
            "n": len(d["refs"]),
            "refs_mean": round(statistics.mean(d["refs"]), 1),
            "refs_median": statistics.median(d["refs"]),
            "misses_mean": round(statistics.mean(d["misses"]), 1),
            "misses_median": statistics.median(d["misses"]),
            "miss_ratio_mean": round(statistics.mean(d["misses"]) / statistics.mean(d["refs"]), 4)
                if statistics.mean(d["refs"]) > 0 else None,
            "post_minus_baseline_mean": round(
                statistics.mean([p - b for p, b in zip(d["post"], d["baseline"])]), 1
            ),
        })

    sweep_vectors = []
    for layer, trials in sweeps.items():
        if layer >= len(markers):
            continue
        for tidx, offmap in trials.items():
            vec = [offmap.get(o) for o in range(64)]
            n_resolved = sum(1 for b in vec if b is not None)
            if n_resolved >= MIN_RESOLVED_FOR_SWEEP:
                sweep_vectors.append({
                    "model": model, "layer": layer, "trial": tidx,
                    "vec": vec, "n_resolved": n_resolved,
                })

    return llc_table, sweep_vectors, {layer: len(trials) for layer, trials in sweeps.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default="./logs")
    ap.add_argument("--out-dir", default="./out")
    ap.add_argument("--cnn", default=None)
    ap.add_argument("--mlp", default=None)
    ap.add_argument("--resnet", default=None)
    ap.add_argument("--transformer", default=None)
    args = ap.parse_args()

    paths = {
        "CNN": args.cnn or os.path.join(args.logs_dir, "cnn_gen2.txt"),
        "MLP": args.mlp or os.path.join(args.logs_dir, "mlp_gen2.txt"),
        "ResNet": args.resnet or os.path.join(args.logs_dir, "resnet_gen2.txt"),
        "Transformer": args.transformer or os.path.join(args.logs_dir, "transformer_gen2.txt"),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    all_llc = {}
    all_vectors = []

    for model, path in paths.items():
        if not os.path.exists(path):
            print(f"[skip] {model}: {path} not found")
            continue
        llc_table, sweep_vectors, trial_counts = parse_one_log(model, path)
        all_llc[model] = llc_table
        all_vectors.extend(sweep_vectors)
        print(f"{model}: per-layer sweep counts {trial_counts}, "
              f"{len(sweep_vectors)} usable sweep vectors")
        for row in llc_table:
            print(" ", row)

    with open(os.path.join(args.out_dir, "llc_tables.json"), "w") as f:
        json.dump(all_llc, f, indent=2)
    with open(os.path.join(args.out_dir, "sweep_vectors.json"), "w") as f:
        json.dump(all_vectors, f)

    print(f"\nWrote {args.out_dir}/llc_tables.json and {args.out_dir}/sweep_vectors.json "
          f"({len(all_vectors)} total sweep vectors).")


if __name__ == "__main__":
    main()
