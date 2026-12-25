# Training-scheme comparison (rule written 12 Dec 2026, before any run)

Question: does training on real device-flagged poor-contact rounds give more robustness than the
established alternatives?

Models (identical architecture: gated fusion with quality indicators; identical hyperparameters, folds,
validation participants, seeds 42-51, test conditions and draws as in the degradation benchmark):
- caft        standard training (already run)
- caft_drop   modality dropout: with probability 0.5 one of EEG/facial is set to zero in every round of
              the window, indicators included (Neverova et al.)
- caft_gauss  Gaussian-noise augmentation only: the degradation augmentation with every replacement synthetic
- caft_real   the degradation augmentation with every replacement a real poor-contact round
- caft_qa     the proposed scheme as in the manuscript (real and synthetic with equal probability; already run)

The proposed model stays caft_qa whatever the outcome; caft_real is reported as a component.
Primary outcome: mean pooled ROC-AUC over the real-degradation conditions (D1_all). Secondary: clean, D1_facial, D2_all.
Claim rule: the proposed scheme is stated to exceed an alternative only when the paired participant-bootstrap
95% interval of the difference on D1_all excludes zero. Otherwise the result is reported as the numbers with intervals.
All four contrasts (caft_qa minus caft_drop, caft_gauss, caft_real; caft_real minus caft_drop) are reported.
