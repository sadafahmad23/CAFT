# Training donors selected on the raw device contact level (CogBeacon, corrected configuration)
Written 24 Dec 2026, 19:38 (Asia/Riyadh), before any model of this comparison was fitted. Reported whatever it shows.

Reason. The poor-quality training pools of CAFT take the worst decile of the session-normalised indicators, while the test bank takes
EEG donors on the raw contact level (2.0 or more). This run replaces the training pools by pools chosen on the raw indicators.
Model f2_don_raw: as f2_caft_qa in every setting (gate, inputs, seeds 42 to 51, folds, real and Gaussian replacements), except that
real EEG donors are training-participant rounds with raw mean contact >= 2.0 (training-fold 90th percentile of raw contact if fewer than
50 such rounds) and real facial donors are the rounds at or below the training-fold 10th percentile of the raw valid-frame share.
Scored on the same fixed test bank. Check: lr_all and lr_facial, which are deterministic, must reproduce their released predictions.
Contrasts, primary endpoint (ROC-AUC under real degradation), exploratory, participant-cluster bootstrap intervals:
 f2_don_raw - f2_caft (standard training); f2_don_raw - f2_caft_qa (session-normalised pools); f2_don_raw - f2_caft_drop (dropout);
 f2_don_raw - f2_don_random. f2_caft_qa remains the proposed model.

## Outcome (24 Dec 2026; numpy_impl/raw_donor_eval.py; results/final/raw_donor.json)
lr_all and lr_facial reproduced their released predictions exactly. f2_don_raw: 0.723 clean, 0.712 under real degradation; minus standard
training +0.016 (0.005 to 0.029); minus f2_caft_qa -0.004 (-0.014 to 0.004); minus dropout -0.003 (-0.012 to 0.002); minus random 0.000 (-0.009 to 0.009).
