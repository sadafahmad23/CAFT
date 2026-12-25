# Experiments with retraining: further baselines and harder degradation
Written 15 Dec 2026, 23:20 (Asia/Riyadh), before any of these models was trained or any new condition was scored.
Same windows, folds, validation participants, seeds, class weighting, early stopping and cutoff rule as the benchmark.

## B1 Further baselines (scored on the original clean and 160 degradation conditions, identical draws)
Tabular: XGBoost on the window summaries of all features and of the task features (300 trees, depth 3, learning rate
0.05, subsample 0.8, column sample 0.8, class-weighted; no tuning; 5 seeds; refit on training plus validation
participants as for the forests).
Sequence models on the concatenated per-round features (48 values): GRU, LSTM (one layer, 64 units, last state) and a
temporal convolutional network (three causal layers, kernel 3, dilations 1, 2, 4, 64 channels), dropout 0.1, same
optimiser settings as CAFT, 10 seeds, each with standard training and with quality-conditioned degradation training.
Reported: clean ROC-AUC and the primary endpoint (mean over the 80 real-replacement conditions) with
participant-cluster bootstrap intervals, and CAFT minus each baseline.
H-B1: for each of GRU, LSTM and TCN, degradation training minus standard training on the primary endpoint is positive
with an interval that excludes 0. This tests whether the training scheme transfers beyond the CAFT architecture.

## B2 Harder and unseen degradation (CAFT, standard training, concatenation with degradation training, CAFT without
quality inputs, task forest, all-feature forest, and the B1 sequence models)
J  joint: EEG and facial rounds both replaced by real poor-quality rounds, 25, 50, 75, 100% of rounds, 10 draws.
C  contiguous: one modality, a block of consecutive rounds replaced by real poor-quality rounds, same rates, 10 draws.
A  absent: all rounds of EEG, of facial, or of both set to the session mean (zeros after normalisation), no flag.
H  heavy-tailed noise: one modality, rounds replaced by 3 x Student-t (2 d.f.) noise with indicators at the flagged
   level, same rates, 10 draws. Not used in any training scheme.
V  independent pool: as the original real-replacement condition, with the replacement rounds drawn from the
   validation participants of the fold, which contribute no training rounds and no training pool.
T  task channel: task-performance rounds replaced by Gaussian noise (SD 3), same rates, 10 draws. No model was
   trained on this, and no device indicator exists for this channel.
Endpoint per family: mean pooled ROC-AUC over its conditions. Contrasts with participant-cluster bootstrap intervals:
CAFT minus standard training, CAFT minus concatenation (degradation training), CAFT minus CAFT without quality
inputs, CAFT minus task forest, on every family.
H-B2: CAFT minus standard training is positive with an interval excluding 0 on J, C, H and V.
Family T is descriptive: it shows what the benchmark costs a model that relies on the task channel.
Determinism check: the retrained models must reproduce the saved clean and original-condition probabilities.
Everything is reported whatever it shows.
