# Indicator ablations: targeted experiments
Written 17 Dec 2026, 22:05 (Asia/Riyadh), before any of these analyses was run. Seen before writing: the
checks of 16 Dec (CONSISTENCY_CHECKS.md) and all earlier results. Everything is reported whatever it shows.
Unless stated: reference NumPy implementation, seeds 42-51, same folds and validation participants as the benchmark,
pooled ROC-AUC with participant-cluster bootstrap (2,000), "real" = mean over the real-replacement conditions.

C1 Facial channel without the frame count, and with a duration-normalised indicator.
   fps = frames / round duration, normalised causally within session like every other feature.
   fps models: the frame count is replaced by fps as facial feature and as gate indicator; the facial replacement
   pool is the lowest decile of fps among training rounds (duration-normalised quality). Standard and degradation training.
   nofc models: as fps models, but the third facial feature and the facial indicator are set to zero at every model
   input (the facial channel carries the two movement features only). Standard and degradation training.
   Reported: clean and real ROC-AUC of the four models; degradation-training gain within each pair;
   difference from CAFT on clean windows. Hypothesis C1-H: the degradation-training gain under real degradation is
   positive with an interval above zero in both pairs.
C2 Where the indicators enter. gate-only removal (indicators stay in the modality features, gate receives none) and
   feature-only removal (indicators go to the gate only), both with degradation training; compared with CAFT and with
   the model without any indicator (blind_qa, already run). Hypothesis C2-H: none of the three removals lowers the
   ROC-AUC of CAFT with an interval below zero (the indicators are not what carries the result).
C3 Wrong indicators at test time, CAFT retrained (must reproduce the saved predictions): (a) shuffled: indicator
   values permuted over all rounds of the test participant, on clean windows and under real degradation;
   (b) missing: indicators set to the session mean (zero); (c) stale: features degraded, indicators left at their
   clean values; (d) false alarm: clean features, indicators replaced by pool values at the same rates.
   Reported: ROC-AUC and paired difference from the correct-indicator ROC-AUC of the matching feature condition.
C4 Participant-level inference for the indicator-signal relationship. Per corpus: session value = median over
   electrodes of the Spearman correlation between contact level and raw SD (units with both levels present, at least
   five each side, as before); participant value = median of that participant's sessions; two-sided sign test over
   participants. Hypothesis C4-H: more than 75% of participants positive and p < 0.05 on each corpus.
C5 Deterministic quality-weighted late fusion of the three unimodal forests (saved predictions): weight of a channel
   = 1 - share of its rounds beyond the training-pool threshold of its indicator; task weight 1; against equal weights.
   Reported clean and real; paired difference weighted - equal, and CAFT - weighted.
C6 Window length. CAFT (degradation training) and the task forest with the last 5 and the last 7 rounds of the same
   272 windows, and with 15 rounds on the windows that have 15 rounds of history (their number is reported, and the
   10-round models are rescored on that subset). Clean and real ROC-AUC. Descriptive.
C7 Implementations. (a) the NumPy weights of one trained CAFT are loaded into the PyTorch model and the logits are
   compared on all windows; (b) if they agree to 1e-4, the PyTorch model is trained from the NumPy initial weights for
   ten seeds and its pooled clean ROC-AUC is compared with 0.716. Descriptive.
C8 Reporting additions from saved predictions: bootstrap intervals for PR-AUC, F1, sensitivity, specificity and Brier
   score (CAFT, standard training, task forest); intervals for Table 8; parameter counts and scoring time of CAFT, GRU,
   LSTM, TCN; raw (un-normalised) contact level of the rounds in the EEG replacement pool; share of post-report rounds
   in both pools.

## Addendum, 17 Dec 2026, 23:55 - written after C1-C8 were run and seen, before C9 was run
C7 showed that the two implementations agree (same weights: logits equal to 4e-8; PyTorch trained from the NumPy initial
weights: 0.719 against 0.716, r = 0.992). The lower PyTorch result of the electrode test (0.690) therefore came from a
different set of initial weights, which makes the dependence on the seed set a question in itself.
C9 Replication on a second seed set. CAFT with degradation training and with standard training are trained on seeds
   52-61 (same folds; validation participants follow the seed as before). Reported: clean and real ROC-AUC of both
   ten-seed ensembles, the degradation-training gain on the new set, and the same for the 20-seed ensembles.
   Hypothesis C9-H (replication of H1): the gain under real degradation on seeds 52-61 is positive with an interval
   above zero.
