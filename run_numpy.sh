#!/usr/bin/env bash
# Reproduces every number in the manuscript with the NumPy implementation (no GPU or PyTorch needed).
# Usage: bash run_numpy.sh /path/to/cogbeacon_raw [work_dir]      Every step is resumable: rerun the script after an interruption.
set -euo pipefail
ROOT="$1"; export CAFT_WORK="${2:-./work}"; HERE="$(cd "$(dirname "$0")" && pwd)"; N="$HERE/numpy_impl"
mkdir -p "$CAFT_WORK"
[ -f "$CAFT_WORK/rounds.pkl" ] || python "$HERE/data_pipeline.py" --root "$ROOT" --out "$CAFT_WORK/rounds.pkl"
# 1) matched design and reference models
export BENCH="$CAFT_WORK/bench"; python "$N/classical_run.py"
# 2) five-seed run of gated and concatenation fusion with standard training
for m in std_gated std_concat; do python "$N/neural_run.py" $m 42 43 44 45 46; done
python "$HERE/evaluate.py" --bench "$BENCH"
# 3) architecture selection on validation participants only (rules/SELECTION_RULE.md)
mkdir -p "$CAFT_WORK/select"; cp "$BENCH/design.csv" "$CAFT_WORK/select/"
for m in std_gated std_gatedme; do BENCH="$CAFT_WORK/select" python "$N/neural_run.py" $m 42 43 44; done
python "$N/select_eval.py" | tee "$CAFT_WORK/selection_result.txt"
# 4) ten-seed run with standard training
export BENCH="$CAFT_WORK/final"; mkdir -p "$BENCH/preds"
cp "$CAFT_WORK/bench/"{design.csv,windows_meta.npz,config.json} "$BENCH/"; cp -r "$CAFT_WORK/bench/preds/"{rf_*,lr_*} "$BENCH/preds/"
for m in std_gated std_concat std_gatednoq; do python "$N/neural_run.py" $m 42 43 44 45 46 47 48 49 50 51; done
python "$HERE/evaluate.py" --bench "$BENCH"
# 5) gate-weight and contact-score analyses on the standard-training models
python "$N/post_np.py" attention corruption contact
# 6) equal-data comparisons and attention test on all seeds (rules/EQUAL_DATA_RULE.md); position-only reference; contact-score check
python "$N/equal_data.py"
python "$N/position_only.py" "$BENCH/design.csv" "$BENCH/position_only.json"
python "$N/contact_check.py" "$CAFT_WORK/rounds.pkl" "$BENCH/contact_check.json"
# 7) degradation benchmark: CAFT and its variants, reference models (rules/BENCHMARK_RULE.md)
python "$N/benchmark.py" train 42 43 44 45 46 47 48 49 50 51
python "$N/benchmark_refs.py"
python "$N/benchmark.py" eval 42 43 44 45 46 47 48 49 50 51
# 8) attention test on CAFT (addendum in rules/EQUAL_DATA_RULE.md)
python "$N/attn_caft.py" run; python "$N/attn_caft.py" eval
# 9) training-scheme comparison: modality dropout, Gaussian noise, real rounds only (rules/SCHEME_RULE.md)
python "$N/scheme.py" train; python "$N/scheme.py" eval
# 10) training on all rounds (rules/DENSE_RULE.md); the slowest step
python "$N/dense.py" train; python "$N/dense.py" refs; python "$N/dense.py" eval
echo "Done. Result files are in $BENCH"
