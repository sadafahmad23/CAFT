# UNIVERSE: contact-aware fusion under naturally occurring contact loss (go/no-go, then test)
Written 17 Dec 2026, 22:10 (Asia/Riyadh), before any task-identity model was fitted on UNIVERSE. Seen before:
the indicator-signal results, the band-power distortion result and the failed hard-versus-easy feasibility test (0.550).
Data: 10 s main-task windows of the lab sessions (universe_task_windows), 20 EEG features = log band power
(delta..gamma) x 4 electrodes, standardised within recording; per-electrode contact level (mean HSI of the window).
Windows without an indicator are excluded. Target: which of the four tasks (arithmetix, n_back, stroop, sudoku) is being
performed; leave-one-participant-out; metric macro one-vs-rest ROC-AUC, participant-cluster bootstrap (2,000).
"Reduced-contact window": at least one electrode above the good level (mean HSI > 1.05); "good window": all four good.

GO needs G1 and G2 and G3.
G1 Signal: a logistic regression on the 20 EEG features reaches macro ROC-AUC >= 0.65 with the interval above 0.60.
G2 Not a proxy: macro ROC-AUC of (a) window time within the recording alone and (b) the four contact levels alone are
   both below the EEG model with the interval of the difference above zero, and (b) is below 0.60.
G3 Natural contact loss costs accuracy: for the G1 model, macro ROC-AUC on reduced-contact test windows is lower than on
   good test windows, with the interval of the difference (good - reduced) above zero; at least 12 participants have
   50 or more windows of each kind.
If NO-GO: reported as such; no model comparison is run.

If GO, models (PyTorch, three seeds, three validation participants for early stopping, same folds):
 base       MLP on the 20 EEG features
 base+ind   MLP on the 20 features and the four contact levels
 pool       shared electrode encoder, attention pooling over electrodes without contact input
 gate       shared electrode encoder, reliability weights from [electrode token, its contact level] (contact-aware gate)
 gate+deg   gate with quality-conditioned degradation training: with probability 0.5 one electrode of a training
            window is replaced by the same electrode of a real poor-contact training window, with its contact level
Primary endpoint: macro ROC-AUC on the reduced-contact test windows.
U-H1 (contact-aware gate): gate - pool > 0 with interval above zero on reduced-contact windows.
U-H2 (contact awareness overall): best of gate and gate+deg, chosen on validation participants, minus base > 0 with
     interval above zero on reduced-contact windows.
Also reported: all models on good windows, on all windows, and the mean reliability weight by contact level.

## Note, 17 Dec 2026, 22:40 - first run void
The first run of the go/no-go test kept only 312 windows: the loader took the logarithm of the band-power columns, which
are already logarithmic (Muse band powers), and dropped every window with a non-positive value. That run is void and its
numbers are not used. The loader now uses the columns as they are; the rule above is unchanged. Row position within the
recording replaces the time stamp as the time reference (the stamp is text).

## Outcome, 17 Dec 2026 (results/quality/universe_mechanism_gonogo.json)
NO-GO. 18,945 windows, 22 participants, 55% of windows with reduced contact.
G1 met: task identity from EEG band powers, macro ROC-AUC 0.790 (0.757 to 0.821).
G2 met: time alone 0.397, contact levels alone 0.579; EEG above both (differences +0.393 and +0.211, intervals above zero).
G3 not met: ROC-AUC 0.762 on good windows and 0.779 on reduced-contact windows; good - reduced = -0.017 (-0.059 to 0.032).
Natural contact loss in the lab task windows is almost entirely the intermediate level, and it did not lower task decoding
after standardisation within the recording. By the rule, no model comparison was run.
Post hoc, descriptive only: by worst electrode level, 8,465 good windows (0.762), 10,424 intermediate (0.779), 56 poor
(0.835; 0.225 to 0.994) - too few poor-contact task windows for a test.
