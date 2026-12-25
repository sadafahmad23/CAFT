# Quality-indicator characterization rule (written 14 Dec 2026, before any of these analyses was run)

Question: what does the device-reported contact indicator measure, per electrode, and does the finding hold on a second corpus and device?

## Part A - CogBeacon (Muse, 4 electrodes, raw EEG at 220 Hz, indicator `h` per electrode)
Unit: round x electrode. Contact value = mean of `h` over the round for that electrode.
Levels: good (mean <= 1.05), intermediate (1.05 < mean <= 2.5), poor (mean > 2.5).
Signal-quality quantity: SD of the raw EEG samples of that electrode within the round (primary);
1.4826 x median absolute deviation (secondary, robust to isolated spikes).
A1. Per electrode: median SD at each level; ratios intermediate/good and poor/good with participant-cluster
    bootstrap 95% intervals (2,000 resamples).
A2. Per electrode: within-session Spearman correlation between contact value and SD over rounds, in sessions where
    both take more than three distinct values; number of sessions with a positive correlation; Wilcoxon signed-rank test.
    The indicator is stated to track signal quality per electrode only for electrodes with Wilcoxon p < 0.05 and a positive median.
A3. Agreement: share of rounds in which the four electrodes have the same level; mean pairwise Cohen kappa of levels;
    share of consecutive-round pairs within a session in which an electrode changes level.
A4. Fatigue estimate by naturally occurring contact quality: the matched windows are split into "good contact"
    (window mean of the round-level contact score <= 1.05) and "reduced contact" (> 1.05). Pooled ROC-AUC of CAFT and of the
    standard-training model on the clean test predictions in each group, participant-cluster bootstrap intervals.
    Reported only if each group has at least 15 cases and 5 participants; otherwise stated as not estimable.
    A difference between groups or models is claimed only if its interval excludes zero.

## Part B - FatigueSet (Muse S, 4 electrodes, fit indicator 1/2/4 per electrode at 10 Hz)
The local subset holds absolute band power per electrode at 10 Hz (five bands, Bels), not the raw waveform, so the
quality quantity is the variability of band power: within non-overlapping 10 s windows, the SD of the mean of the five
band values for that electrode (primary). Fit value = mean fit in the window; levels as in Part A.
B1 (primary). Per session and electrode: Spearman correlation between fit value and the quality quantity over windows
    (more than three distinct values of each). Session value = mean over its electrodes. Number of positive sessions;
    Wilcoxon signed-rank test. The CogBeacon finding is stated to be replicated only if the median is positive and p < 0.05.
B2. Per electrode: median quality quantity at each level, ratios with participant-cluster bootstrap intervals;
    share of missing band-power samples at each level.
Windows with fewer than 50 valid band-power samples are excluded from B1 and counted in B2's missing share.

All results are reported whatever they are.

## Addendum to Part B (14 Dec 2026, written after B1/B2 on band power and before any raw FatigueSet waveform was read)
Outcome of B1 as specified: not replicated with band-power variability. The association has the opposite sign
(1 of 35 sessions positive): the band-power stream shows zero variability in 53% of poor-fit windows against 0.6% of
good-fit windows, i.e. the device stops updating band power when the fit is poor. This observation is post hoc and is
reported as such. Band-power variability is therefore not a measure of signal quality on this device.
B3 (new primary for the replication). The raw waveform (forehead_eeg_raw, 256 Hz, four electrodes) is read from the full
dataset. Quality quantity = SD of the raw samples of an electrode within non-overlapping 10 s windows, the same quantity
as in Part A; fit value and levels as before; windows with fewer than 500 valid raw samples are excluded.
Test as in B1: per session and electrode Spearman correlation between fit value and raw SD; session value = mean over
electrodes; number of positive sessions; Wilcoxon signed-rank test. Replication is stated only if the median is positive
and p < 0.05. Per-electrode medians by level and ratios with participant-cluster bootstrap intervals as in A1.
Both the band-power outcome and the raw-waveform outcome are reported whatever B3 gives.
