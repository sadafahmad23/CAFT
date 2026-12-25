# Analyses of the saved predictions (no retraining)
Written 15 Dec 2026, 23:00 (Asia/Riyadh), before any of these quantities was computed. All use the per-window probabilities saved by the degradation benchmark (benchmark) and change no model.
Models: CAFT (caft_qa), the same model with standard training (caft), concatenation with degradation training
(concat_qa), CAFT without quality inputs (blind_qa), task random forest (rf_perf), all-feature random forest (rf_all).
Primary endpoint as before: mean ROC-AUC over the 80 real-replacement conditions (D1).

R1 Participant level (descriptive). ROC-AUC per participant with at least one case and one control, clean and on
   the primary endpoint: macro mean, median, interquartile range; number of participants in whom CAFT is at least as
   high as standard training on the primary endpoint; Wilcoxon signed-rank test of the participant differences.
R2 Influence. The pooled contrasts CAFT - standard training and CAFT - concatenation (primary endpoint) recomputed
   with each participant left out in turn: range, and whether the sign holds in all 15.
R3 Calibration and operating point, clean recordings, ensemble probability: Brier score, expected calibration error
   (10 equal-width bins), calibration slope and intercept (logistic regression of the label on the logit), and
   sensitivity, specificity and MCC at the mean validation cutoff of each fold. The case share of 25% is set by the
   matched design, so these are not deployment estimates.
R4 Control selection. Clean ROC-AUC and the contrast CAFT - standard training (primary endpoint) with the controls
   restricted to those before their fatigue report, and to those after it.
R5 Multiplicity. Confirmatory family = the pre-specified hypotheses: H1 (CAFT - standard training, primary endpoint),
   H2 (contact score against raw EEG variability on CogBeacon), H3 (attention against random masking, final round
   excluded, k = 1, 2, 3). Holm correction over these five p-values; H1 uses the two-sided participant-cluster
   bootstrap p-value (2,000 resamples). All other paired contrasts are exploratory and are given with
   Benjamini-Hochberg adjusted bootstrap p-values.
R6 Intervals for figures: participant-cluster bootstrap intervals for the ROC-AUC at each degradation level
   (Figure 4) and fold-level bootstrap intervals for the mean gate weights (Figure 6).
Everything is reported whatever it shows.
