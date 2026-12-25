# FatigueSet second-corpus rule
Written 15 Dec 2026, 21:30 (Asia/Riyadh).
Correction to this header, added the same evening before any analysis under this rule was run: an earlier feasibility
analysis of FatigueSet exists in this project (12 Dec 2026, scripts fs_blocks.py and fs_feas.py). It used one row per
measurement block, the device band-power stream, and a median split of the self-reported mental fatigue score, with
leave-one-participant-out forests and logistic regressions. So labels and signals of this corpus had already been
related once, with a different unit (block), label (self-report split) and EEG source (device stream, later found to
stop updating at poor fit). The rule below was written without consulting that result, and it differs from that
analysis in unit (10 s windows), label (experimental block 2 against block 0) and EEG source (raw waveform). Both
analyses are reported.

## Design
Corpus: 12 participants, 3 sessions each; 35 sessions contain raw EEG. Each session has three measurement blocks
(0 baseline, 1 after physical activity, 2 after the mental-fatigue task), each with a fatigue survey followed by the
choice reaction time (CRT) and N-back tasks.
Windows: consecutive 10 s windows from the first CRT trial to the last N-back trial of a block (exp_task_switch trials
are included in the period if the file carries the same block index and lies in it).
Label: 1 for windows of block 2 (induced mental fatigue), 0 for windows of block 0 (baseline). Block 1 is not used for
training or the primary test; it is scored afterwards as a secondary description.
Modalities per window, matching the three signal groups of the title:
 neural: log band powers (delta, theta, alpha, beta, gamma) and raw SD per electrode from the raw EEG;
 behavioral: blink count, jaw-clench count, SD and mean of head acceleration magnitude and of gyroscope magnitude;
 performance: trials in the window, mean response time, share correct, task (CRT or N-back);
 quality (gate input only, as on CogBeacon): mean and maximum of the fit indicator over electrodes.
Features are standardised within participant using block-0-and-2 windows without labels.
Evaluation: leave-one-participant-out (12 folds), two validation participants inside each fold, pooled window-level
ROC-AUC with participant-cluster bootstrap intervals (2,000 resamples); block-level AUC (mean prediction per block)
is reported as well.

## Feasibility (run first, with reference models only)
A. Manipulation check: the mental fatigue score of block 2 exceeds that of block 0 in at least 75% of sessions.
B. Learnable: the reference model chosen by validation participants (logistic regression or random forest on neural,
   behavioral, performance, or all three) reaches a pooled window-level AUC of at least 0.65 with an interval that
   excludes 0.5.
C. Contact confound (reported, not a gate): AUC of a model on the quality indicators alone. If it is within 0.02 of
   the chosen model or above it, the label is confounded with contact on this corpus, and every later result is given
   with and without quality inputs, with the version without quality inputs as the primary one.
D. Material for degradation: at least 200 block-0-or-2 windows with one electrode or more not at the good level
   (fit mean > 1.05), spread over at least 8 participants.
GO if A, B and D are met. Otherwise NO-GO: FatigueSet stays an indicator corpus only and the manuscript is unchanged.

## Benchmark (only after GO)
Models: the gated fusion model with standard training and with quality-conditioned degradation training (CAFT), the
concatenation model with both trainings, CAFT without quality inputs, and the reference models; sequences of the
windows of one task period, same hyperparameter rule as on CogBeacon (no tuning on test participants), 10 seeds.
Degradation: the EEG modality of held-out windows is replaced in 20, 50, 80 or 100% of windows by real poor-contact
windows (an electrode not at the good level; drawn from training participants), 10 draws, identical for all models.
Primary endpoint: mean pooled AUC over the four levels with real replacements.
H-FS1: degradation training minus standard training on the primary endpoint is positive with a participant-cluster
bootstrap interval that excludes 0.
H-FS2: gated fusion minus concatenation, both with degradation training, on the primary endpoint (same criterion).
Clean AUC of every model is reported with intervals; no superiority over reference models is claimed unless the
paired interval excludes 0. All results are reported whatever they are.
EEG-only degradation is used because the fit indicator exists for the EEG channel only.

## Outcome (15 Dec 2026)
A met: block 2 above block 0 in 31 of 35 sessions (sign test p = 3.5e-6); median score 17.1, 24.6, 33.5 for blocks 0, 1, 2.
B NOT met: model chosen by validation participants, pooled window AUC 0.585 (0.540-0.635), block-level 0.599; below 0.65.
  Single models: RF all 0.646 (0.600-0.692), LR all 0.633 (0.570-0.706), LR neural 0.611, RF neural 0.607,
  behavioral 0.50-0.55, performance 0.49-0.53. 829 windows, 35 sessions, 12 participants.
C: quality indicators alone 0.542 (0.477-0.625).
D met: 528 windows (64%) with an electrode not at the good level, in all 12 participants.
Decision by the rule: NO-GO. FatigueSet stays an indicator corpus; no fatigue benchmark is run on it.
Earlier analysis of 12 Dec (block level, self-report split, device stream; re-run unchanged on 15 Dec to recover its
output): no feature group exceeded the position-only reference (0.584 global split, 0.658 personal split).
