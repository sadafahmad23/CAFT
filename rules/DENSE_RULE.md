# Dense-training rule (written before any dense-trained model was fitted)

Question. Does training on every round of the training participants, instead of only the
matched windows, lift the model above the task-feature random forest on the unchanged
matched test windows?

Fixed before fitting
- Test set, folds, validation participants, early stopping (validation loss on the matched
  validation windows), cutoff rule, model and hyper-parameters: unchanged.
- Dense training windows: every 10-round window of every session of the participants that
  are neither the test participant nor validation participants in the fold (the five
  participants without matched windows are included), provided no press lies inside the
  window. Label 1: a press occurs one to three rounds after the window ends. Label 0: no
  press within five rounds of the window's last round. Other windows are not used.
- Models: caft_dense, caft_qa_dense (with the degradation augmentation); seeds
  42-46 (five, for compute time). Reference models with the same dense training data:
  rf_perf_dense, rf_all_dense (seeds 42-46).
- Comparators already fitted on matched windows: caft (ten seeds), rf_perf, rf_all.
- Endpoint: pooled ROC-AUC on the 272 matched test windows, seed-ensemble probabilities.
- Contrasts (paired participant-cluster bootstrap, 2,000 resamples): each dense neural model
  minus rf_perf, minus rf_perf_dense, minus caft.
- Success: a dense neural model exceeds both rf_perf and rf_perf_dense with 95% intervals
  that exclude zero. All results are reported whatever their direction.
