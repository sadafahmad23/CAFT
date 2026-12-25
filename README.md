# CAFT: Contact-Aware Fusion Transformer

Code, analysis rules and result files for the manuscript
"Contact-Aware Multimodal Fusion of Neural, Behavioral and Performance Signals for Robust Cognitive Fatigue Monitoring in Digital Health".

Contact: Dr. Sadaf Ahmad, Manar Al Janoub College, Jazan, Saudi Arabia (sadafahmad23@gmail.com). See `CITATION.cff`.

## What is here

| Path | Content |
|---|---|
| `data_pipeline.py`, `design.py` | Parsing of the CogBeacon release; matched lead-one design, window summaries, causal normalization |
| `numpy_impl/` | NumPy implementation used for every number in the manuscript (model, training, evaluation) |
| `models.py`, `run_all.py`, `run_benchmark.py`, `attention_test.py` | PyTorch implementation of the same model (needed only for those scripts) |
| `rules/` | Analysis rules, each written before its stage was run |
| `results/` | Result files behind the tables and figures |
| `run_numpy.sh`, `run_analyses.sh` | Scripts that run all stages in order (main analyses; further analyses) |
| `DATA_CHECKSUMS.md` | Dataset versions and checksums |

## Reproducing the manuscript numbers

No GPU is needed. PyTorch is needed only for the UNIVERSE benchmark (`universe_substitution.py`) and the PyTorch implementation.

```bash
pip install -r requirements.txt
bash run_numpy.sh /path/to/cogbeacon_raw ./work
```

`cogbeacon_raw` is the extracted release of
https://github.com/MikeMpapa/CogBeacon-MultiModal_Dataset_for_Cognitive_Fatigue
(folders `eeg/`, `face_keypoints/`, `fatigue_self_report/`, `user_performance/`).
Expect 77 sessions, 20 participant identifiers and 6,972 rounds after parsing, and 68 cases, 204 controls,
34 sessions and 15 participants in the matched design.

The full run takes several hours on a laptop CPU; training on all rounds (step 10) is the slowest stage.
Every step writes one file per fold and seed and skips files that exist, so the script can be rerun after an interruption.

## Model names in the scripts and result files

| Name in files | Model in the manuscript |
|---|---|
| `f2_caft_qa` | CAFT (proposed), corrected configuration (facial features from valid frames; valid-frame share as facial indicator): gated fusion with quality indicators, degradation training with real device-flagged rounds |
| `f2_*` | Any model below in the corrected configuration (main text) |
| `caft_qa` | CAFT in the frame-count configuration (Supplementary Material) |
| `blind_qa` | CAFT without quality inputs |
| `concat_qa` | Concatenation fusion with degradation training |
| `caft`, `std_gated` | Gated fusion with standard training |
| `concat`, `std_concat` | Concatenation fusion with standard training |
| `std_gatednoq` | Gate without quality inputs, standard training |
| `caft_drop`, `caft_gauss`, `caft_real` | Gated fusion trained with modality dropout, Gaussian noise only, real poor-contact rounds only |
| `don_random`, `don_good` | CAFT with training replacements drawn at random or from the best-contact rounds |
| `rf_*`, `lr_*` | Random forest and logistic regression references (`perf` = task features) |
| `*_qa` on a reference | Reference fitted with degradation training |
| `*_dense` | Model trained on all rounds |

## Result files and where they are used

| File in `results/final/` | Manuscript |
|---|---|
| `corrected_config.json` | Main text, corrected configuration: fixed-bank ROC-AUC of every model, Holm-adjusted confirmatory families, sensitivity at 80% specificity, full stream and calibration, overlap sensitivity (Tables 6, 7, 8 and 10; rule `rules/CORRECTED_CONFIG_RULE.md`) |
| `corrected_config/` | Out-of-fold predictions of every corrected-configuration model on all 161 conditions (`oof_predictions_corrected.npz`), full-stream predictions with calibrated probabilities, thresholds and alerts (`stream_<model>.csv`), reliability data and figure data (Figs. 4 and 5) |
| `corrected_config_attn.json` | Temporal sensitivity test of the corrected CAFT (Table 11) |
| `benchmark.json` | Frame-count configuration: clean and degraded ROC-AUC, paired contrasts, gate weights (Supplementary Tables S1, S2, S5; Figs. S1, S2) |
| `scheme.json` | Training-scheme comparison (Supplementary Table S3) |
| `attn_caft.json`, `equal_data.json` | Attention test over ten seeds (Supplementary Table S7, Fig. S3); equal-data comparisons |
| `contact_check.json`, `gate_vs_contact.json` | Contact score against raw EEG variability; gate weight against contact score |
| `position_only.json` | Position-only reference |
| `dense.json` | Training on all rounds (Section 5.9) |
| `prediction_analyses.json` | Participant-level ROC-AUC, leave-one-participant-out influence, Holm and Benjamini-Hochberg adjustment, calibration, position of controls, intervals for Figure 4 (Section 5.9, Supplementary Table S6; rule `rules/PREDICTION_ANALYSES_RULE.md`) |
| `baselines_families.json` | Further baselines (boosted trees, GRU, LSTM, TCN) and further degradation families (Supplementary Table S4; rule `rules/BASELINES_FAMILIES_RULE.md`) |
| `electrode.json`, `electrode_np.json` | Electrode-level variant of the EEG branch, PyTorch and reference implementation (Section 5.9; rule `rules/ELECTRODE_RULE.md`) |
| `consistency_checks.json` | Frame count against round duration, facial features separately, per-seed stability (Supplementary Section S3; `rules/CONSISTENCY_CHECKS.md`; `numpy_impl/consistency_checks.py`) |
| `indicator_ablations.json`, `indicator_ablations_light.json` | Facial variants, indicator ablations, wrong indicators at test time, participant-level indicator test, late-fusion baseline, window length, second seed set, implementation agreement (Section 5.9 and Supplementary Section S3; rule `rules/INDICATOR_ABLATIONS_RULE.md`; scripts `indicator_ablations*.py`) |
| `quality/universe_mechanism_gonogo.json` | Task decoding on UNIVERSE by contact level (Supplementary Section S2; rule `rules/UNIVERSE_MECHANISM_RULE.md`; `universe_mechanism.py`) |
| `results.json`, `table_models.csv` | Ten-seed run with standard training |
| `design.csv` | The matched windows (session, participant, rounds, label) |

Files in `results/quality/` hold the characterization of the contact indicator (Tables 4 and 5, Fig. 3): `cogbeacon.json` (per electrode, CogBeacon), `fatigueset.json` (band-power stream, FatigueSet), `fatigueset_raw.json` (raw waveform, FatigueSet), `universe.json` (raw waveform, UNIVERSE: all recordings, laboratory, everyday life), `universe_feasibility.json` (feasibility check for a fatigue benchmark on UNIVERSE) and `a4.json` (fatigue estimate by natural contact quality).

`results/selection_result.txt` holds the architecture selection on validation participants, and `results/bench/` the five-seed run.

Key values (corrected configuration, fixed test bank): CAFT pooled ROC-AUC 0.731 on clean recordings and 0.717 under real channel
degradation (0.696 for the same model with standard training).

## Contact-indicator analyses

```bash
python numpy_impl/quality.py cogbeacon /path/to/cogbeacon_raw/eeg ./work/rounds.pkl ./work/quality/cogbeacon.json
python numpy_impl/quality.py fatigueset /path/to/fatigueset ./work/quality/fatigueset.json
python numpy_impl/quality.py fatigueset_raw /path/to/fatigueset /path/to/fatigueset ./work/quality/fatigueset_raw.json
CAFT_WORK=./work BENCH=./work/final python numpy_impl/quality_windows.py ./work/quality/a4.json
```

FatigueSet is available from https://www.esense.io/datasets/fatigueset. The rule for these analyses is `rules/MEASUREMENT_RULE.md`.

UNIVERSE (https://doi.org/10.5281/zenodo.10371068) is first reduced to 10 s windows, then analysed:

```bash
python numpy_impl/universe_extract.py /path/to/universe ./work/universe_windows
python numpy_impl/universe_quality.py ./work/universe_windows ./work/quality/universe.json
python numpy_impl/universe_feasibility.py ./work/universe_windows ./work/quality/universe_feasibility.json
```

`universe_extract.py` needs pandas and writes, per recording, a table of windows over the whole recording and, for laboratory sessions, a table of windows inside each labelled task. The contact analysis uses the windows of the raw `Muse.csv` recordings: for laboratory sessions the time-corrected files contain padding rows, so their whole-recording windows are computed from `Muse.csv` (the `load_muse` reader in the same script). `universe_feasibility.py` needs scikit-learn. The rule, written before the corpus was opened, and its outcome are in `rules/UNIVERSE_FEASIBILITY_RULE.md`.

## Notes

- Facial frame files are ordered by their numeric frame index (`data_pipeline.load_facial_summary`).
- Intervals are participant-cluster bootstrap intervals with 2,000 resamples; contrasts are paired over the same resamples.
- The PyTorch scripts implement the same model; because random-number streams differ between libraries,
  a PyTorch run reproduces the numbers within seed-to-seed variation only.
- `make_synthetic.py` writes a small synthetic data set with the layout of the release, for testing the pipeline without the data.

## Data

The CogBeacon data are not redistributed here; obtain them from the link above under the terms of their authors.

## Feature distortion and the FatigueSet feasibility check

```bash
python numpy_impl/fs_windows.py /path/to/fatigueset ./work/quality/fs_windows.pkl
python numpy_impl/fs_feasibility.py ./work/quality/fs_windows.pkl ./work/quality/fs_feasibility.json
python numpy_impl/distortion.py ./work/universe_windows ./work/quality/fs_windows.pkl ./work/quality/distortion.json
```

`distortion.json` holds the change in raw-waveform band power at reduced contact (Table 5; rule `rules/DISTORTION_RULE.md`). `fs_feasibility.json` holds the feasibility check for a fatigue benchmark on FatigueSet (rule and outcome in `rules/FATIGUESET_RULE.md`).

`fs_blocks.py` and `fs_feas.py` are the block-level analysis of FatigueSet (self-report split, device band-power stream); its output is `results/quality/fs_block_level.txt`. Run `fs_blocks.py /path/to/fatigueset` and then `fs_feas.py` in the same folder.

## Further analyses

```bash
export BENCH=./work/final CAFT_WORK=./work
python numpy_impl/prediction_analyses.py ./work ./work/final/prediction_analyses.json     # analyses of the saved predictions
python numpy_impl/baselines_families.py train <model> [...]                      # further baselines and degradation families (resumable)
python numpy_impl/baselines_families_eval.py ./work/final/baselines_families.json
python numpy_impl/quality_refs.py cogbeacon /path/to/cogbeacon/eeg ./work/rounds.pkl ./work/quality/q2_cogbeacon.pkl
python numpy_impl/quality_refs.py fatigueset /path/to/fatigueset ./work/quality/q2_fatigueset.pkl
python numpy_impl/quality_refs.py summarise ...                              # see the usage line of the script; -> quality_refs.json (Section 5.1)
python numpy_impl/electrode.py build /path/to/cogbeacon/eeg
python numpy_impl/electrode.py train tcaft && python numpy_impl/electrode.py train hcaft && python numpy_impl/electrode.py eval ./work/final/electrode.json
python numpy_impl/electrode_np.py train hcaft_np && python numpy_impl/electrode_np.py train hcaft_np_std && python numpy_impl/electrode_np.py eval ./work/final/electrode_np.json
```

`universe_quality_refs.py` computes the same signal-quality references on the UNIVERSE recordings.

UNIVERSE substitution benchmark (Section 5.6, Table 9; rule `rules/UNIVERSE_SUBSTITUTION_RULE.md`): `universe_bands.py` writes log band powers and contact levels per 10 s window for every UNIVERSE recording (`python numpy_impl/universe_bands.py <universe_root> <out_dir>`), and `universe_substitution.py` runs the stop rules, the six models and the bootstrap (`python numpy_impl/universe_substitution.py <bands_dir> <task_windows_dir> results/universe_substitution.json`). Results: `results/universe_substitution.json`. Each rule file in `rules/` was written before the analysis it governs was run and records the outcome.

Fixed test bank (Section 5.5, Table 8 and Supplementary Table S8; rule and outcome in `rules/FIXED_BANK_RULE.md`): `fixed_bank.py` scores every model
and seed on one fixed test-degradation bank per held-out participant, retrains CAFT with randomly drawn and with good-contact training
replacements, rebuilds the facial features from valid frames only, and writes full-stream predictions; `fixed_bank_eval.py` writes the
contrasts, calibration, full-stream and overlap results (`results/final/fixed_bank.json`), the reliability-diagram data, the out-of-fold
predictions of every model (`results/final/fixed_bank/oof_predictions.npz`) and the full-stream predictions (`stream_predictions.csv`);
`fixed_bank_attn.py` compares attention with occlusion (`results/final/fixed_bank_attn.json`). `UNORM=online python numpy_impl/universe_substitution.py ...`
repeats the UNIVERSE benchmark with online normalization (`results/universe_substitution_online.json`).

Form of the training replacement on UNIVERSE (Section 5.6, Supplementary Table S10; rule and outcome in `rules/UNIVERSE_SCHEMES_RULE.md`): `universe_schemes.py`
trains each architecture with real poor-contact windows, electrode dropout, Gaussian noise or random windows (`results/universe_schemes.json`, `results/universe_schemes_online.json`);
`universe_schemes_seeds.py` scores the second seed set (`results/universe_schemes_seeds.json`). Donors chosen on the raw contact level (Supplementary Section S5; rule
`rules/RAW_DONOR_RULE.md`): `fixed_bank.py train f2_don_raw`, then `raw_donor_eval.py` (`results/final/raw_donor.json`).

Second seed set and degradation families in the corrected configuration (Section 5.5, Supplementary Table S11; rule and outcome in `rules/CORRECTED_FAMILIES_RULE.md`):
`fixed_bank.py train f2_caft_qa_s2 f2_caft_s2`, `CONFIG=corrected baselines_families.py train caft_qa caft rf_perf`, then `corrected_families_eval.py` (`results/final/corrected_families.json`).

Supplementary Table S1, rows with degradation training: `table_s1_check.py` and `table_s1_neural.py` recompute the values at the validation-selected cutoff (`results/final/table_s1_check.json`).

`run_analyses.sh` runs the further analyses in order after `run_numpy.sh`. `requirements.txt` pins the versions used; the
neural results depend on the floating-point environment, and with other versions they reproduce the reported values within
seed-to-seed variation. `DATA_CHECKSUMS.md` gives the dataset versions and checksums.

Corrected configuration (main text; rule and outcome in `rules/CORRECTED_CONFIG_RULE.md`): the corrected configuration is the primary one. `fixed_bank.py train f2_...`
retrains every compared model on the corrected windows, `corrected_config_eval.py` scores them on the fixed test bank with the Holm-adjusted
confirmatory families and writes the horizon-specific full-stream evaluation with released calibrated probabilities and alerts
(`results/final/corrected_config.json`, `results/final/corrected_config/`), `corrected_config_attn.py` runs the temporal sensitivity test of the corrected CAFT
from its saved weights (`results/final/corrected_config_attn.json`), `corrected_config_stream_cal.py` writes the full-stream discrimination from the calibrated probabilities next to the
uncalibrated scores (`results/final/corrected_config_stream_calibrated.json`, Table 10), and `figures_main.py` draws Figures 4 and 5. In `corrected_config/`, `stream_caft_qa.csv`
and `stream_rf_perf.csv` are the frame-count configuration under the same horizon rule.

## Manuscript numbers

The folder `manuscript/` holds the template of the main text (`main_text.tpl.md`), the same template with its table rows written out (`main_text.gen.md`) and `fill.py`, which writes
every number of the CogBeacon comparisons, the full stream and the temporal sensitivity test into the text from the result files above.
`main_text.md` is the filled text, with every expression resolved to its value. `traceability.csv` lists each filled value with the expression, the value and the file and key it was read from. To regenerate the
filled text: `python manuscript/fill.py results manuscript/main_text.gen.md out.md index.csv`.
