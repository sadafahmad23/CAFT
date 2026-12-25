# Second seed set and further degradation families in the corrected configuration
Written 24 Dec 2026, 21:14 (Asia/Riyadh), before any of these models was trained or scored. Seen before: the same analyses in the
frame-count configuration, and CORRECTED_CONFIG_RULE.md. Reported whatever it shows; the results replace the frame-count values in the main text.

S  Second seed set: f2_caft_qa and f2_caft trained with seeds 52 to 61, scored on the fixed test bank of CORRECTED_CONFIG_RULE.md.
F  Families J, C, A, H, V and T of BASELINES_FAMILIES_RULE.md, unchanged, on the corrected windows: caft_qa and caft (standard training)
   (seeds 42 to 51) and rf_perf (seeds 42 to 46); the other models stay in the frame-count configuration to limit computing time.
Contrast of interest: CAFT minus standard training, mean ROC-AUC over the conditions of each family, participant-cluster bootstrap
intervals (2,000 resamples). Also CAFT minus rf_perf on T, and CAFT minus standard training on T.

## Outcome (24 Dec 2026; numpy_impl/corrected_families_eval.py; results/final/corrected_families.json)
S: gain on the second seed set +0.028 (0.014 to 0.042) under real degradation (CAFT 0.696, standard training 0.668; clean 0.703 and 0.672);
all twenty seeds +0.025 (0.013 to 0.038) (CAFT 0.711; clean 0.722). F: J +0.018 (0.007 to 0.032), C +0.020 (0.008 to 0.036), A +0.013
(0.002 to 0.025), H +0.025 (0.015 to 0.039), V +0.020 (0.008 to 0.035). T: CAFT 0.648, standard training 0.642 (+0.006, -0.005 to 0.023),
rf_perf 0.565 (CAFT +0.083, 0.027 to 0.138).
