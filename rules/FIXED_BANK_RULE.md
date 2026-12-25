# Fixed-bank rule (written 22 Dec 2026, before any of these analyses was run)

Results are reported whatever they show. Unless stated otherwise:
CogBeacon matched lead-one design (272 windows, 15 participants), leave-one-participant-out with the same validation
split as before (RB.split_val, n_val 3), hyperparameters unchanged, neural seeds 42-51, forest seeds 42-46, participant-cluster
bootstrap with 2,000 resamples (seed 0), 95% percentile intervals. "Real degraded" = mean pooled ROC-AUC over the D1
conditions (EEG and facial, rates 0.25-1.0, ten draws).

## D4 Fixed test-degradation bank (every other CogBeacon result is scored on it)
- One bank per held-out participant, independent of model and seed. Donor rounds come from the window rounds of the 14
  other design participants (training and validation together).
- EEG donors: rounds whose raw mean Muse contact level (eeg_h_mean in rounds.pkl, 1 good to 4 off) is 2.0 or more; if a fold has
  fewer than 100 such rounds, the rounds at or above that fold's 90th percentile of raw contact. Facial donors: rounds at or below
  the 10th percentile of the facial quality value (frame count; in D2, the valid-frame share). Donors enter with their normalized
  features, as before. D2 (Gaussian SD 3) conditions as before. Bank random streams depend only on the fold, condition and draw.
- Models retrained (training unchanged) and scored on the bank: caft_qa, caft, blind_qa, concat_qa, concat, caft_drop, caft_gauss,
  caft_real (10 seeds); rf_perf, rf_all, rf_all_qa (5 seeds), lr_all (1 seed). Validation-participant predictions and model weights of
  caft_qa and caft are saved.
- Report donor counts and raw-contact distribution per fold, and the headline contrasts on the bank: caft_qa - caft, caft_qa - blind_qa,
  caft_qa - concat_qa, caft_qa - rf_perf, caft_qa - caft_real (real degraded and clean).

## D1 Donor ablation (training-time donor pool only; scored on the D4 bank)
- Variants of caft_qa that differ only in the D1 training donors: poor (reference, as published), random (rounds drawn uniformly from
  all training rounds), good (EEG rounds at or below the 10th percentile of contact; facial rounds at or above the 90th percentile of
  facial quality). D2 augmentation unchanged. 10 seeds each.
- DD-H1: poor - random > 0 under real degradation (interval above zero). DD-H2: poor - good > 0. Also reported on clean windows.

## D2 Corrected facial quality
- Per round from the raw keypoint files: frames n, valid frames v (a frame is invalid if every coordinate is zero or not finite),
  valid share q = v/n (0 if n = 0); displacement mean and SD computed only between consecutive valid frames (0 if fewer than 2).
  The facial features become (displacement mean, displacement SD, valid share); the valid share is the facial quality indicator.
- Report: share of invalid frames; frames per unit of perf_Time (camera-rate and unit check); within-session Spearman correlation of
  the valid share and of frame count with perf_Time; facial-only logistic-regression ROC-AUC (valid share alone, displacement alone).
- caft_qa and caft retrained on the corrected windows (10 seeds), scored on a D4-style bank built from the corrected windows.
- F-H1: caft_qa - caft > 0 under real degradation with the corrected indicator. Clean ROC-AUC reported.

## D3 Full-stream monitoring
- Stream windows: every 10-round window ending at round t >= 10 in all 77 sessions (all 20 participants). Label at lead L (1, 2, 3):
  positive if a new fatigue press occurs at round t + L. Lead 1 is primary.
- Training unchanged (matched design). The held-out participant's stream is scored by its fold model; participants outside the 15
  are scored by the mean over the 15 fold models. Models: caft_qa and caft (10 seeds), rf_perf (5 seeds).
- Calibration: Platt scaling fitted only on the validation participants' predictions (matched windows for matched metrics;
  their stream windows for stream metrics), applied to the test predictions.
- Metrics: ROC-AUC, PR-AUC (with prevalence), Brier score and Brier skill score against the prevalence reference, expected calibration
  error (10 equal-width bins), calibration intercept and slope, reliability diagram; before and after calibration.
- Alerts: threshold chosen on the validation participants' stream windows by best F1; report alerts per 100 rounds, per hour (if
  perf_Time is in seconds; otherwise per 100 rounds only), window sensitivity and specificity, and event sensitivity (share of
  reports with an alert in any of the windows ending 1 to 3 rounds before the report).
- Contrasts with intervals: caft_qa - rf_perf (stream ROC-AUC and PR-AUC, lead 1). Descriptive; no directional hypothesis.

## D0 Saved-prediction and model analyses
- D0a Overlap: share of matched control windows sharing rounds with their case window; re-score CAFT clean and real degraded, the
  degradation-training gain and CAFT - rf_perf (i) with overlapping controls removed and (ii) keeping only controls whose window ends
  20 or more rounds from the case window's end.
- D0b Attention: with the saved caft_qa weights, per-round occlusion importance (change in prediction when that round is masked, same
  masking as the attention test); Spearman agreement of attention and occlusion rankings per window; prediction change for masking the
  top-k (k = 1, 2, 3) rounds by attention, by occlusion and at random.

## D5 UNIVERSE online normalization
- Same benchmark as UNIVERSE_SUBSTITUTION_RULE.md, except that each recording's reference for an electrode is its first 30 windows
  (in time order) below poor contact at that electrode; task windows that start before the end of that reference interval are dropped
  (count reported). Report all six models, U-H1 to U-H3 and the online - retrospective difference for every model.

## Outcome (22 Dec 2026; fixed_bank.py, fixed_bank_eval.py, fixed_bank_attn.py; results/final/fixed_bank.json,
results/final/fixed_bank_attn.json, results/universe_substitution_online.json)
Implementation notes fixed before results were seen: stream predictions computed in chunks of 500 windows (memory); rounds with
missing raw contact are never donors. The analyses were first run on 22 Dec and rerun in full from the public CogBeacon archives
(DATA_CHECKSUMS.md) for this package; the rerun reproduced every CogBeacon value. The UNIVERSE online run was repeated with a newer
PyTorch release, which changed U-H2 in the third decimal (values below are from the delivered file).
D4 bank: EEG donors raw contact >= 2.0 in 14 of 15 folds (102 to 123 rounds); in the fold of the participant who contributed most of
these rounds the 90th-percentile fallback was used (615 rounds). Real degraded ROC-AUC: CAFT 0.705, standard training 0.677, task
forest 0.726. caft_qa - caft +0.028 (0.007, 0.054); - caft_gauss +0.014 (0.005, 0.024); - caft_drop +0.010 (-0.002, 0.020);
- caft_real +0.010 (-0.004, 0.023); - rf_perf -0.021 (-0.066, 0.031).
D1: DD-H1 poor - random +0.012 (0.000, 0.025; lower bound 5e-5): supported, marginally. DD-H2 poor - good +0.005 (-0.008, 0.018): not supported.
D2: 16.4% of frames invalid; perf_Time unit not verifiable (4.3 frames per unit), so alerts per hour are not reported; within-session
rho with perf_Time: valid share -0.09, frame count 0.84. Facial LR: valid share alone 0.410, frame count alone 0.676. Corrected CAFT
clean 0.731, real degraded 0.717; standard training 0.709 and 0.696; F-H1 gain +0.020 (0.008, 0.035): supported.
D3: 6,279 stream windows, 77 reports (1.2%), 20 participants. Lead 1: CAFT ROC-AUC 0.720, PR-AUC 0.031; task forest 0.699, 0.038;
differences ROC +0.022 (-0.021, 0.059), PR -0.007 (-0.024, 0.006). Leads 2/3: 0.669/0.601. Calibrated stream ECE 0.004. Alerts:
2.9 per 100 rounds (2.8 false), window sensitivity 0.13, specificity 0.97, event sensitivity 0.21 (forest 3.7 per 100 rounds, 0.21).
Matched calibration: raw Brier 0.208 (skill -0.108, ECE 0.20, intercept -1.01); after validation-only Platt scaling 0.169 (skill
+0.097, ECE 0.032); forest 0.163 (skill +0.129).
D0a: 77 of 204 controls share rounds with their case window. Without them CAFT 0.752 clean, 0.743 degraded, gain +0.038 (0.012, 0.068).
With a 20-round gap only 13 controls remain (every model near 0.6).
D0b: masking changes for top-1/2/3 rounds: attention 0.035/0.061/0.084, random 0.032/0.056/0.079, occlusion 0.196/0.199/0.200;
median Spearman attention-occlusion 0.08.
D5: no task window fell in a reference interval. Degraded: base 0.550, pool+deg 0.719, gate+deg 0.719 (0.688, 0.750); U-H1 +0.000
(-0.004, 0.004): not supported; U-H2 +0.170 (0.145, 0.193) and U-H3 +0.087 (0.069, 0.104): supported; replaced-electrode gate weight
0.029, lower than clean in 22/22.
