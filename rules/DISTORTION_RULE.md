# Feature-distortion rule (band powers under reduced contact)
Written 15 Dec 2026, 22:10 (Asia/Riyadh), before any band power was compared between contact levels on any corpus.
Question: by how much do the band-power features used by fatigue models change when the device reports reduced contact?
Data: 10 s windows with band powers computed from the raw waveform (Welch, 2 s segments; delta 1-4, theta 4-8,
alpha 8-13, beta 13-30, gamma 30-45 Hz) and the per-electrode contact indicator. UNIVERSE: main-task windows of the
40 laboratory sessions that carry the indicator; context = participant x session x task. FatigueSet: all windows of
each session (35 sessions); context = participant x session.
Levels per electrode and window: good (indicator mean <= 1.05), intermediate (<= 2.5), poor (> 2.5).
Quantity: within a context and electrode with at least 3 windows at good contact and 3 at the other level,
 shift = mean log10 band power at that level - mean at good contact (in Bel);
 standardised shift = shift / SD of the good-contact windows of that context and electrode.
Summary: median shift and median standardised shift per band over contexts and electrodes, intermediate and poor
separately, with participant-cluster bootstrap intervals (2,000 resamples); share of contexts with a positive shift.
Also the shift in relative band power (band share of the 1-45 Hz total), since models often use relative powers.
D1: at intermediate contact the median shift is positive in all five bands on both corpora (interval excludes 0).
Results are reported whatever they are. CogBeacon is added only if per-round band powers from its raw waveform can be
computed with the same definition; if not, the analysis is stated as two-corpus.
