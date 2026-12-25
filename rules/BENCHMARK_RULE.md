# Degradation-benchmark rule (written before the experiment was run)

Question. When a channel is degraded, does contact-aware fusion keep more of its
discrimination than (a) the same gate with the quality indicators removed and
(b) concatenation fusion?

Fixed before running
- Data, windows, folds, validation split, hyper-parameters, seeds (42-51): unchanged.
- Quality indicators: headset contact score (mean, SD) and facial frame count.
- Degradation of one modality in a fraction r of the ten rounds of a window
  (rounds chosen uniformly without replacement):
  D1 real: the modality's features in the round are replaced by those of a real round
     of the fold's training participants with poor recording quality (EEG: contact
     score in the worst decile; facial: frame count in the lowest decile).
  D2 synthetic: the features are replaced by N(0, 3^2) noise (z-units) and the
     indicators are set to the training 95th percentile (contact) or 5th percentile
     (frame count).
  The indicators always describe the degraded round (matched indicators).
- Quality-conditioned training (suffix _qa): each training window is degraded with
  probability 0.5 (modality EEG or facial, r in {0.25, 0.5, 0.75, 1.0}, type D1 or D2,
  all uniform). Early stopping and the decision cutoff use the clean validation set,
  as before.
- Models: caft_qa (gate with indicators), blind_qa (gate; indicators removed from the
  gate input and from the modality features), concat_qa (concatenation fusion),
  and caft, concat trained without degradation (as in the main run).
- Test: every held-out window, r in {0, 0.25, 0.5, 0.75, 1.0}, modality EEG or facial,
  D1 and D2, ten draws per condition, identical draws for all models. Ten-seed
  ensemble probabilities; pooled ROC-AUC averaged over draws.
- Primary endpoint: mean pooled ROC-AUC over r > 0 and both modalities under D1.
  Secondary: the same under D2; each modality separately; clean ROC-AUC (r = 0).
- Contrasts (paired participant-cluster bootstrap, 2,000 resamples):
  caft_qa - blind_qa, caft_qa - concat_qa, caft_qa - caft.
  A contrast is supported when its 95% interval excludes zero.
- All results are reported whatever their direction.

## Addendum (written after the neural results, before the reference models were scored)
- Reference models are scored on the same degraded test windows (same draws): rf_all,
  lr_all, rf_facial, lr_facial, rf_eeg+facial, rf_perf, fitted as in the main run
  (training + validation participants; random forests with seeds 42-46, logistic
  regression with seed 42). Window summaries are recomputed from the degraded windows.
- rf_all_qa and lr_all_qa are fitted on the clean training windows plus one degraded
  copy of each (modality, r and type drawn as in quality-conditioned training).
- Added contrasts: caft_qa minus each reference model, on every endpoint.
