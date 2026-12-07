#!/usr/bin/env python3
"""
Leave-one-out 1-nearest-neighbor classification of per-layer bitmap sweeps
by normalized Hamming distance (Evaluation, Section 3 / Table 3 / Figure 3).

Reads ./out/sweep_vectors.json (produced by parse_logs.py) and prints the
confusion matrix and overall/per-model accuracy reported in the paper.

Usage:
    python3 classify.py --out-dir ./out
"""
import argparse
import json
import statistics
from collections import defaultdict

MODELS = ["CNN", "MLP", "ResNet", "Transformer"]
MIN_OVERLAP = 16  # minimum number of offsets resolved in both samples to compare


def hamming_norm(a, b):
    """Normalized Hamming distance over positions resolved in BOTH vectors.
    Returns (distance, n_compared); distance is None if there is no overlap."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./out")
    args = ap.parse_args()

    with open(f"{args.out_dir}/sweep_vectors.json") as f:
        vectors = json.load(f)

    n = len(vectors)
    correct = 0
    total = 0
    confusion = defaultdict(lambda: defaultdict(int))
    margins = []

    for i in range(n):
        qi = vectors[i]
        best = None
        second = None
        for j in range(n):
            if j == i:
                continue
            vj = vectors[j]
            d, ncmp = hamming_norm(qi["vec"], vj["vec"])
            if d is None or ncmp < MIN_OVERLAP:
                continue
            if best is None or d < best[0]:
                second = best
                best = (d, j)
            elif second is None or d < second[0]:
                second = (d, j)
        if best is None:
            continue
        total += 1
        pred_model = vectors[best[1]]["model"]
        true_model = qi["model"]
        confusion[true_model][pred_model] += 1
        if pred_model == true_model:
            correct += 1
            if second is not None:
                margins.append(second[0] - best[0])

    print(f"Leave-one-out 1-NN classification over {total} sweep-vector samples (of {n} total)")
    print(f"Overall accuracy: {correct}/{total} = {100*correct/total:.1f}%\n")

    print("Confusion matrix (rows=true, cols=predicted):")
    print("           " + "  ".join(f"{m:>11}" for m in MODELS))
    for true_m in MODELS:
        row = confusion[true_m]
        print(f"{true_m:>10} " + "  ".join(f"{row.get(m,0):>11}" for m in MODELS))

    print()
    for m in MODELS:
        row = confusion[m]
        tot_m = sum(row.values())
        corr_m = row.get(m, 0)
        pct = 100 * corr_m / tot_m if tot_m else 0.0
        print(f"{m}: {corr_m}/{tot_m} = {pct:.1f}%")

    if margins:
        print(f"\nMean separation margin (2nd-best minus best normalized Hamming "
              f"distance) on correct calls: {statistics.mean(margins):.4f}")


if __name__ == "__main__":
    main()
