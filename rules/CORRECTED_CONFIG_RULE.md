# Corrected-configuration rule (written 22 Dec 2026, 20:40, before any of these runs)

The corrected facial-quality configuration (FIXED_BANK_RULE.md, D2: facial features from
valid frames, valid-frame share as the facial indicator) becomes the primary CAFT configuration; the frame-count configuration is kept
as a sensitivity analysis. Results are reported whatever they show. Design, folds, seeds, hyperparameters, degradation conditions and
bootstrap as in FIXED_BANK_RULE.md; all CogBeacon comparisons are scored on the D4-style fixed test bank built from the corrected windows.

## E1 Corrected-configuration comparisons (pre-specified, confirmatory)
Models retrained on the corrected windows: blind_qa (no quality inputs), concat_qa, concat, caft (standard training), caft_drop,
caft_gauss, caft_real, don_random, don_good (10 seeds); rf_perf, rf_all, rf_all_qa, rf_facial, lr_facial, rf_eeg+facial (5 seeds); lr_all.
Primary endpoint: ROC-AUC under real degradation (mean over the D1 conditions). Confirmatory family, Holm-adjusted together:
E-H1 CAFT - standard training > 0; E-H2 CAFT - concatenation fusion with degradation training > 0; E-H3 CAFT - no quality inputs > 0.
Donor family, Holm-adjusted together: E-H4 poor - random > 0; E-H5 poor - good > 0. A hypothesis is supported when its Holm-adjusted
one-sided bootstrap p < 0.05 (p = share of resamples with difference <= 0). All other contrasts are exploratory.
Effect size in practical terms: sensitivity at 80% specificity (threshold set per condition on the pooled predictions) under real
degradation, CAFT and standard training.

## E2 Full stream with horizon-specific outcomes
As D3, with the corrected CAFT and corrected standard training (10 seeds) and rf_perf. A window enters the lead-L evaluation only if
round t + L exists in its session. False alerts are alerts on lead-1 windows whose outcome is observed and negative. Released: calibrated
stream probabilities and alert decisions per model.

## E3 Temporal sensitivity of the corrected CAFT
As D0b and the published attention test (all rounds eligible, and final round excluded), on the saved weights of the corrected CAFT:
participants whose attention-guided change exceeds the random change (k = 1, 2, 3), Wilcoxon one-sided p, and the occlusion reference.

## E4 Donor counts
For every fold of each bank: sampled donor occurrences (rounds counted once per window they appear in) and unique donor rounds
(distinct session and round).

## Outcome (recorded 22 Dec 2026 after the runs; results/final/corrected_config.json, corrected_config_attn.json)
E1: on the fixed bank with the corrected configuration, CAFT 0.731 clean and 0.717 under real degradation. E-H1 (vs standard training)
+0.020 (0.008 to 0.035), Holm p < 0.001, supported; E-H2 (vs concatenation with degradation training) +0.026 (0.010 to 0.049), Holm
p = 0.001, supported; E-H3 (vs no quality inputs) -0.001 (-0.018 to 0.014), not supported. Donor family: E-H4 poor - random +0.004
(-0.007 to 0.017), E-H5 poor - good +0.006 (-0.007 to 0.017), Holm p = 0.35 each, neither supported. Modality dropout and real rounds
alone reached the same robustness as CAFT (differences +0.001 and -0.003); Gaussian noise alone was lower (+0.016, 0.003 to 0.030).
Sensitivity at 80% specificity under real degradation: 0.49 (CAFT) vs 0.45 (standard training), +0.04 (0.01 to 0.08).
E2: full stream lead 1, CAFT ROC-AUC 0.725, PR-AUC 0.046; leads 2 and 3, 0.662 and 0.579; calibrated ECE 0.004; at the validation
threshold 1.5 alerts per 100 rounds (1.3 false), window sensitivity 0.10, specificity 0.986, alert before 13% of the 77 reports.
E3: final round excluded, attention-guided masking changed predictions more than random masking in 15, 15 and 14 of 15 participants
(k = 1, 2, 3; Wilcoxon p < 0.001 each); all rounds eligible, 14, 11 and 8 of 15 (p < 0.001, 0.006, 0.068); single seeds varied.
