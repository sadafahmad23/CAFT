# UNIVERSE: contact-aware fusion where the neural channel carries the signal (substitution benchmark)
Written 18 Dec 2026, 00:35 (Asia/Riyadh), before the band powers of the everyday-life recordings were extracted and before
any model of this test was fitted. Seen before: the go/no-go of 17 Dec (task identity from EEG 0.790; intermediate contact
does not lower decoding; only 56 poor-contact task windows) and everything earlier. Reported whatever it shows.

Data. Test and training windows: the 10 s main-task windows of the lab recordings (four tasks, as on 17 Dec), 20 features =
log10 band power (5 bands) x 4 electrodes, with the mean contact level (HSI) of each electrode. Donor windows: 10 s windows
of all recordings, lab and everyday-life, from the new extraction (universe_bands.py, same band-power code).
Standardisation. Every feature is expressed relative to its own recording: (x - median) / (1.4826 MAD), median and MAD
taken over the windows of that recording in which that electrode is not at poor contact (mean HSI < 2.5); a recording needs
30 such windows for an electrode, otherwise it gives no donors for that electrode and, if a lab recording, is excluded.
Donor pool of an electrode: windows in which that electrode is at poor contact (mean HSI >= 3.5) with at least 1,024 valid
samples; a donor carries its five standardised band powers and its contact level.
Folds: 11 folds of two participants (participants sorted, index mod 11); three validation participants per fold for early
stopping; donors for training and for testing a fold come from that fold's training participants only.
Benchmark: clean test windows, and the same windows with one or with two randomly chosen electrodes replaced by donors of the
same electrode, five draws each. Primary endpoint: macro one-vs-rest ROC-AUC averaged over the ten degraded conditions.
Participant-cluster bootstrap, 2,000 resamples.

Stop rules (NO-GO, reported as such, no model comparison):
S0 fewer than 200 donor windows for any electrode, or donors from fewer than 8 participants.
S1 logistic regression on the standardised features: macro ROC-AUC below 0.65 or interval not above 0.60.
S2 for the base model, clean minus degraded ROC-AUC without an interval above zero (substitution costs nothing).

Models (PyTorch, two seeds averaged, at most 30 epochs, early stopping on validation loss):
 base        MLP on the 20 features
 base+deg    base trained with substitution: with probability 0.5 one electrode of a training window is replaced by a donor
 pool        shared electrode encoder, attention pooling over electrodes, no contact input
 pool+deg    pool trained with substitution
 gate        as pool, but the pooling score of an electrode also receives its contact level (contact-aware gate)
 gate+deg    gate trained with substitution, the donor's contact level given to the gate (contact-aware training and gate)
Hypotheses, on the primary endpoint:
 U-H1 the contact indicator in the gate: gate+deg - pool+deg > 0 with interval above zero.
 U-H2 the contact-aware system against the standard model: gate+deg - base > 0 with interval above zero.
 U-H3 substitution training alone: base+deg - base > 0 with interval above zero.
Also reported: clean ROC-AUC of all models; one- and two-electrode conditions separately; for gate+deg, the weight of a
replaced electrode against the weight of the same electrode in the clean window, by participant (sign test).

## Outcome (18 Dec 2026, 02:42; script numpy_impl/universe_substitution.py; results universe_substitution.json, _pred.npz)
Implementation notes fixed during the run, before any model was fitted: (1) the lab task windows lie on their own 10 s grid
(aligned to each task's start), so they keep their own band powers (same band code; values checked identical) and are
standardised with their recording's reference windows from the new extraction; (2) early stopping uses clean validation windows
(the rule did not say); (3) two participants have donor recordings but no lab task windows; their donors count as training donors.
S0 passed: donors TP9 2,067, AF7 1,802, AF8 1,859, TP10 2,502, all from 24 participants; 54-66% from everyday-life recordings.
S1 passed: logistic regression clean macro ROC-AUC 0.775 (0.738, 0.809). 18,945 test windows, 22 participants, four balanced tasks.
S2 passed: base clean 0.799 vs degraded 0.542; difference 0.256 (0.219, 0.288).
Degraded macro ROC-AUC (clean): base 0.542 (0.799); base+deg 0.712 (0.808); pool 0.765 (0.805); pool+deg 0.786 (0.811);
gate 0.763 (0.808); gate+deg 0.791 (0.814).
U-H1 gate+deg - pool+deg +0.005 (0.002, 0.008): supported (small). U-H2 gate+deg - base +0.249 (0.216, 0.277): supported.
U-H3 base+deg - base +0.170 (0.142, 0.195): supported. Gate without substitution training: gate - pool -0.002 (-0.008, 0.005).
Gate weight of a replaced electrode 0.011 vs 0.25 average; lower than the same electrode in the clean window in 22/22 participants
(sign test p = 4.8e-7). Outcome: GO; U-H1, U-H2 and U-H3 supported.
