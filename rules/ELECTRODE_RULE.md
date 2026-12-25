# Electrode-level reliability gate (hierarchical variant)
Written 16 Dec 2026, 01:00 (Asia/Riyadh), before the per-electrode features were built or any model was trained.
Motivation: the contact indicator is specific to the electrode (Table 8), while CAFT receives its mean and SD only.

Features: for each of the four electrodes, mean and SD per round of the 15 band streams, the raw signal and the
contact indicator (34 values), from the same raw files, with the same causal normalisation and the same windows.
Models (both in PyTorch, same folds, validation participants, seeds 42-51, optimiser, early stopping, class weights):
 tCAFT  the published PyTorch definition of CAFT on the aggregated EEG features;
 hCAFT  identical except for the EEG branch: a shared electrode encoder plus an electrode embedding gives one token
        per electrode; a linear score on [token, that electrode's contact mean and SD] gives reliability weights
        (softmax over electrodes); the EEG token is the weighted sum. The modality gate and encoder are unchanged.
Both use quality-conditioned degradation training with the same events: a degraded EEG round is replaced, in both
representations, by the same real poor-contact round of a training participant (or by noise with flagged indicators).
Selection (validation participants only, as in SELECTION_RULE.md): mean validation ROC-AUC on clean windows over
folds and seeds. hCAFT replaces CAFT as the proposed model only if its mean validation ROC-AUC is higher; if it is
adopted, the whole benchmark is repeated for it before any claim is made.
Reported whatever the selection: pooled test ROC-AUC (clean; mean over real-replacement conditions) of both models
with participant-cluster bootstrap intervals and their paired difference.
Mechanism test H-E: on held-out clean windows, within each participant, the Spearman correlation between an
electrode's reliability weight and its contact indicator over rounds and electrodes is negative in more than 75% of
participants (two-sided sign test p < 0.05): the gate gives less weight to an electrode when its contact is worse.

## Addendum, 16 Dec 2026, 01:45 — written after the PyTorch comparison above was run and seen
Outcome of the rule above: hCAFT selected (validation 0.723 against 0.713); test clean 0.717 against 0.690,
difference +0.027 (0.004, 0.054); real replacement 0.711 against 0.690, +0.021 (0.003, 0.044); H-E met (13/15, p 0.007,
median rho -0.04). The PyTorch port of CAFT is 0.026 below the reference NumPy CAFT reported in the manuscript (0.716),
so the comparison above does not show that hCAFT improves on the reported model.
Like-for-like test, fixed before it is run: the electrode-level EEG branch is added to the reference NumPy
implementation (hcaft_np: same seeds, folds, validation participants, initialisation of all shared layers, training loop,
degradation training, and the same test degradation draws as the benchmark). hCAFT replaces CAFT in the manuscript only if
the paired difference hcaft_np - caft_qa in pooled ROC-AUC has a participant-cluster bootstrap interval above zero on
clean windows or on real replacement, and is not below zero on the other. Otherwise CAFT stays the proposed model and
the electrode-level gate is reported as a tested extension with its mechanism result. A standard-training version
(hcaft_np_std) is trained as well so that the degradation-training gain can be stated for the hierarchical model.

## Outcome of the like-for-like test, 16 Dec 2026 (results/electrode_np.json)
hcaft_np clean 0.707, real replacement 0.704; caft_qa 0.716 and 0.709. hcaft_np - caft_qa: -0.009 (-0.031, 0.016) clean,
-0.005 (-0.021, 0.012) real replacement. Decision by the rule: CAFT stays the proposed model.
H-E in the reference implementation: negative in 2 of 15 participants (median rho +0.08), the opposite sign to the PyTorch
run (13 of 15 negative, median rho -0.04). The direction of the electrode weights is therefore not stable across
implementations and no mechanism claim is made. Degradation-training gain for the hierarchical variant:
+0.009 (-0.007, 0.034) on real replacement, not supported.
