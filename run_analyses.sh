#!/usr/bin/env bash
# Runs the further analyses, after run_numpy.sh. Every step is resumable.
# Usage: bash run_analyses.sh /path/to/cogbeacon_raw ./work /path/to/universe_bands /path/to/universe_task_windows /path/to/fatigueset /path/to/universe_root
set -euo pipefail
ROOT="$1"; export CAFT_WORK="$2"; UB="$3"; UT="$4"; FS="$5"; UR="$6"; HERE="$(cd "$(dirname "$0")" && pwd)"; N="$HERE/numpy_impl"
export BENCH="$CAFT_WORK/final"
# Prediction analyses, baselines and families, indicator ablations (rules/PREDICTION_ANALYSES_RULE.md, BASELINES_FAMILIES_RULE.md, INDICATOR_ABLATIONS_RULE.md)
python "$N/prediction_analyses.py" "$CAFT_WORK" "$BENCH/prediction_analyses.json"
python "$N/baselines_families.py" train $(python -c "import sys; sys.path.insert(0, '$N'); import baselines_families as R; print(' '.join(list(R.CAFTS) + list(R.TAB) + list(R.SEQ)))")
python "$N/baselines_families_eval.py" "$BENCH/baselines_families.json"
python "$N/indicator_ablations.py" fps_std fps_qa nofc_std nofc_qa gate_rm feat_rm caft_c3 T5 T7 T15 caft_qa_s2 caft_s2
python "$N/indicator_ablations_impl.py" forward && python "$N/indicator_ablations_impl.py" train     # PyTorch predictions read by indicator_ablations_eval (C7)
python "$N/indicator_ablations_eval.py" "$BENCH/indicator_ablations.json"
# signal-quality references read by indicator_ablations_light (C4)
mkdir -p "$CAFT_WORK/quality"
python "$N/quality_refs.py" cogbeacon "$ROOT/eeg" "$CAFT_WORK/rounds.pkl" "$CAFT_WORK/quality/q2_cogbeacon.pkl"
python "$N/quality_refs.py" fatigueset "$FS" "$CAFT_WORK/quality/q2_fatigueset.pkl"
python "$N/universe_quality_refs.py" "$UR" "$CAFT_WORK/quality/universe_q2"
python -c "import glob, pandas as pd; pd.concat([pd.read_csv(f) for f in sorted(glob.glob('$CAFT_WORK/quality/universe_q2/*_q2.csv'))]).to_pickle('$CAFT_WORK/quality/q2_universe.pkl')"
python "$N/indicator_ablations_light.py" "$BENCH/indicator_ablations_light.json"
# UNIVERSE substitution benchmark (rules/UNIVERSE_SUBSTITUTION_RULE.md); online normalization (rules/FIXED_BANK_RULE.md, D5)
python "$N/universe_substitution.py" "$UB" "$UT" "$CAFT_WORK/quality/universe_substitution.json"
UNORM=online python "$N/universe_substitution.py" "$UB" "$UT" "$CAFT_WORK/quality/universe_substitution_online.json"
# Fixed test bank (rules/FIXED_BANK_RULE.md): fixed bank, donor ablation, corrected facial quality, full stream, overlap, occlusion
python "$N/fixed_bank.py" facial "$ROOT/face_keypoints"
python "$N/fixed_bank.py" train caft_qa caft blind_qa concat_qa concat caft_drop caft_gauss caft_real don_random don_good \
       f2_caft_qa f2_caft rf_perf rf_all rf_all_qa lr_all
mkdir -p "$BENCH/fixed_bank"
python "$N/fixed_bank_eval.py" "$BENCH/fixed_bank.json" "$BENCH/fixed_bank"
python "$N/fixed_bank_attn.py" "$BENCH/fixed_bank_attn.json"
# Corrected configuration (rules/CORRECTED_CONFIG_RULE.md): corrected configuration as primary, Holm families, horizon-specific stream, temporal sensitivity
python "$N/fixed_bank.py" train f2_blind_qa f2_concat_qa f2_concat f2_caft_drop f2_caft_gauss f2_caft_real f2_don_random f2_don_good \
       f2_rf_perf f2_rf_all f2_rf_all_qa f2_rf_facial f2_lr_facial f2_rf_eeg+facial f2_lr_all
mkdir -p "$BENCH/corrected_config"
python "$N/corrected_config_eval.py" "$BENCH/corrected_config.json" "$BENCH/corrected_config"
python "$N/corrected_config_attn.py" "$BENCH/corrected_config_attn.json"
python "$N/corrected_config_stream_cal.py" "$BENCH/corrected_config" "$BENCH/corrected_config_stream_calibrated.json"
# Second seed set and degradation families in the corrected configuration (rules/CORRECTED_FAMILIES_RULE.md)
python "$N/fixed_bank.py" train f2_caft_qa_s2 f2_caft_s2
CONFIG=corrected python "$N/baselines_families.py" train caft_qa caft rf_perf
CONFIG=corrected python "$N/corrected_families_eval.py" "$BENCH/corrected_config/oof_predictions_corrected.npz" "$BENCH/corrected_families.json"
# Training donors chosen on the raw contact level (rules/RAW_DONOR_RULE.md)
python "$N/fixed_bank.py" train f2_don_raw
python "$N/raw_donor_eval.py" "$BENCH/corrected_config/oof_predictions_corrected.npz" "$BENCH/raw_donor.json"
# Form of the training replacement on UNIVERSE (rules/UNIVERSE_SCHEMES_RULE.md)
python "$N/universe_schemes.py" "$UB" "$UT" "$CAFT_WORK/quality/universe_schemes.json"
UNORM=online python "$N/universe_schemes.py" "$UB" "$UT" "$CAFT_WORK/quality/universe_schemes_online.json"
UPRED=1 UARCH=base,gate USEEDS=2,3,4,5,6 python "$N/universe_schemes.py" "$UB" "$UT" "$CAFT_WORK/quality/universe_schemes_s2.json"
python "$N/universe_schemes_seeds.py" "$CAFT_WORK/quality/universe_schemes_seeds.json" "5=$CAFT_WORK/quality/universe_schemes_s2_pred.npz"
python "$N/figures_main.py" "$BENCH/corrected_config" "$BENCH/corrected_config"
echo "Done."
