# Evaluation Artifact

This folder reproduces the Evaluation section's Section 2 (Gen1 LLC
per-layer signature) and Section 3 (Hamming-distance nearest-neighbor
classification) results from the raw attack logs. It does not reproduce
Section 1 (bitmap reproducibility across repeated trials), which is reported
directly from logged per-trial reproducibility percentages rather than
derived by a script.

## What is (and is not) included here

This folder contains the three analysis scripts used to produce the
Evaluation tables and figures:

- `parse_logs.py` — parses the four raw per-model attack logs into two
  intermediate JSON files.
- `classify.py` — runs the leave-one-out 1-nearest-neighbor classification
  (Section 3) and prints the confusion matrix and accuracy figures.
- `make_figures.py` — renders the three paper figures (LLC signature,
  confusion matrix, mechanism schematic) from the JSON intermediates.

This folder also includes the two pieces of source material the scripts
operate on:

- `logs/` — the four raw per-model attack logs (`cnn_gen2.txt`, `mlp_gen2.txt`,
  `resnet_gen2.txt`, `transformer_gen2.txt`) that produced the Evaluation
  section's Section 2 and 3 numbers.
- `victims/` — the four victim DNN scripts (`victim_numpy_cnn.py`,
  `victim_numpy_mlp.py`, `victim_numpy_resnet.py`, `victim_numpy_transformer.py`)
  that generate the signal the logs in `logs/` capture.

It does **not** include the attacker-side binary or kernel-module
instrumentation that produced these logs — that is already tracked
elsewhere in this repository (`pocs/2-cldemote-attack.c`, `tdxutils/`).

All files in `logs/` and `victims/` were checked for personally-identifying
strings (name, username, institution, email) before inclusion here; none
were found. The repository itself is anonymized separately, at the git/URL
level, via the anonymization step described in the paper's Open Science
appendix.

## Pipeline

```
victim scripts (./victims/*.py)  ──[run on the TD guest, generates the
                                     signal captured by the attack binary]
                                              │
raw logs (./logs/*.txt)  ◄───────────────────┘
        │
        ▼
  parse_logs.py  ──────────────►  out/llc_tables.json
        │                          out/sweep_vectors.json
        ▼
  classify.py  (reads out/sweep_vectors.json)
        │        ──► confusion matrix + accuracy, printed to stdout
        │
  make_figures.py  (reads out/llc_tables.json, out/sweep_vectors.json)
        │        ──► figures/fig_llc_signature.{png,pdf}
        │             figures/fig_confusion_matrix.{png,pdf}
        │             figures/fig_mechanism.{png,pdf}
```

## Usage

```bash
pip install matplotlib numpy

python3 parse_logs.py --logs-dir ./logs --out-dir ./out
python3 classify.py --out-dir ./out
python3 make_figures.py --out-dir ./out --fig-dir ./figures
```

### Expected log format

Each `./logs/<model>_gen2.txt` is the raw stdout (or `tee`'d output) of
running the attacker's `attack` binary (`pocs/2-cldemote-attack.c`) against
that model's victim script, containing both of the following line formats,
interleaved as they are produced (ANSI color codes, if present, are
stripped automatically):

```
layer=<L> offset=<O> reload=<R> -> bit=<B>
<seq> <cum_ts> <delta_ts> 0x<gpa> <MARKER_NAME> <llc_refs> <llc_misses> <baseline_cyc> <post_cyc>
```

If a model's log file is not found, `parse_logs.py` skips that model and
continues (printed as `[skip] <model>: <path> not found`) rather than
failing the whole run.

### Mapping to the paper

| Script output | Paper location |
|---|---|
| `out/llc_tables.json` | Evaluation §2, per-layer LLC reference/miss table |
| `figures/fig_llc_signature.png` | Evaluation §2, Figure 2 |
| `out/sweep_vectors.json` | Evaluation §3, input to the 1-NN classifier |
| `classify.py` stdout (confusion matrix, accuracy) | Evaluation §3, confusion-matrix table and overall accuracy figure |
| `figures/fig_confusion_matrix.png` | Evaluation §3, Figure 3 |
| `figures/fig_mechanism.png` | Implementation, Figure 1 |

### Thresholds used (stated explicitly, since they affect the reported numbers)

- A sweep (one full offset-0..63 pass over one layer of one trial) is kept
  only if at least 32 of its 64 offsets resolved to a bit — `MIN_RESOLVED_FOR_SWEEP`
  in `parse_logs.py`.
- Two sweeps are only compared in the 1-NN classifier if they have at least
  16 resolved offsets in common — `MIN_OVERLAP` in `classify.py`.
- Gen2 bit decoding uses a 400-cycle reload-latency threshold, applied
  upstream of these scripts, inside the attacker binary itself
  (`pocs/2-cldemote-attack.c`), not in this folder's scripts.

These thresholds are methodological choices, not measured constants; the
paper's Evaluation §"Limitations" notes that they affect the reported
accuracy and classification numbers.
