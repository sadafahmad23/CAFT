# UNIVERSE feasibility rule
Written 15 Dec 2026, 14:52 (Asia/Riyadh; 11:52 UTC), before the full extraction was opened.
Seen before writing: the log and window tables of one session (UN_101 Lab1) only: indicator value counts, raw-SD
descriptives, task list. No association between indicator and signal, and no task classification, has been computed.

Data: 10 s windows (2,560 samples at 256 Hz) written by universe_extract.py. Per electrode and window: indicator
level from the mean HSI (good <= 1.05, intermediate <= 2.5, poor > 2.5; same cut-offs as CogBeacon), raw SD.
Main tasks: arithmetix, n_back, stroop, sudoku, each easy and hard (label hard = 1, easy = 0). Lab sessions (Lab1, Lab2)
are used for F3 to F5; all sessions with data for F0 to F2.

F0 Integrity. At least 60 of 72 sessions extracted without failure, and in the Lab sessions at least 90% of the
   main-task segments located.
F1 Indicator varies. At least 10% of all session windows have one or more electrodes not at the good level, and at
   least half of the sessions contain both good and not-good windows at one electrode or more.
F2 Indicator tracks signal (replication of the raw-waveform test). Per session and electrode with both levels present
   (at least 5 windows each side), Spearman correlation between window mean HSI and raw SD over session windows; the
   session value is the median over its electrodes. Met if more than 75% of sessions with a value are positive and
   the two-sided sign test gives p < 0.05. Reported per electrode as well, with good/intermediate/poor median SD and
   ratios (participant-cluster bootstrap, 2,000 resamples).
F3 Task signal. Leave-one-participant-out, hard versus easy, on main-task windows, features standardised within
   participant: logistic regression and random forest on (a) EEG band powers, (b) wristband features, (c) both.
   Reference: window position within the task only. Met if the best of (a) to (c), chosen by inner validation
   participants and not by test AUC, has a pooled-participant AUC whose participant-cluster bootstrap interval
   excludes 0.5 and whose point value is at least 0.60.
F4 Reduced-contact data for the degradation benchmark. At least 12 participants each have 30 or more main-task windows
   with an electrode not at the good level and 30 or more with all electrodes good.
F5 Performance modality. The Psychopy logs give per-trial correctness and response time with a time reference that
   places trials in 10 s windows for at least 3 of the 4 tasks.

Decision. GO (full two-corpus replication) if F0, F1, F3, F4 and F5 are met. F2 is reported whatever its result and
decides only whether the indicator finding is claimed on a third corpus. If F3 or F4 fails: NO-GO for the benchmark;
UNIVERSE is then used for the indicator characterization alone, if F1 holds. If F5 alone fails: partial GO with two
modalities stated as such. No threshold is changed after the data are opened; anything added later is labelled post hoc.

## Outcome (15 Dec 2026, after the rule was fixed)
Deviations from the plan, all in extraction and none in thresholds: (1) the first extraction located only 231 of 368
main-task segments by sample matching and skipped the Wild layout; the second uses the time-corrected files, whose rows
the Labeled files index. (2) Session-level tests F1 and F2 use windows from the raw Muse.csv recordings (lab: first
extraction; Wild: second), because the time-corrected lab files contain padding rows (raw value 0, indicator 4) that are
not headset measurements. (3) In six lab sessions (UN_114 Lab1, UN_115 Lab1/Lab2, UN_117 Lab1/Lab2, UN_118 Lab1) the
time-corrected file has no indicator and its rows do not agree with Muse.csv (73 to 95%), so their task windows carry
no indicator; F4 is computed on the other 40 sessions.
F0 met: 129 recordings (46 lab, 83 Wild) of 24 participants, no failures; 364 of 368 main-task segments (99%).
F1 met: 49.7% of 68,034 windows have an electrode not at the good level; 129 of 129 recordings have both levels.
F2 met: 128 of 128 recordings positive, median rho 0.48, sign test p = 5.9e-39 (lab 46 of 46; Wild 82 of 82).
   Median raw SD good / intermediate / poor 14.7 / 38.5 / 713.4; ratios 2.6 (2.4-2.9) and 48.4 (37.7-55.2).
F3 NOT met: selected model pooled AUC 0.550 (0.517-0.582), below 0.60. Best single model LR EEG 0.574 (0.548-0.599).
   Position reference 0.493. Post hoc session-time reference 0.536 (0.476-0.600).
F4 met: 22 participants with at least 30 reduced-contact and 30 good-contact main-task windows.
F5 met: per-trial correctness with timing for arithmetic, Stroop and N-back in 44 of 46 lab sessions; none for Sudoku.
Decision by the rule: NO-GO for the benchmark; UNIVERSE is used for the indicator characterization alone.
