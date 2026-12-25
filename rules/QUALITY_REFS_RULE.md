# Further signal-quality references for the contact indicator
Written 15 Dec 2026, 23:45 (Asia/Riyadh), before any of these quantities was computed on any corpus.
The indicator has so far been compared with the SD (and MAD) of the raw waveform. References beyond variability are added. Per electrode and unit (task round on CogBeacon, 10 s window on FatigueSet and UNIVERSE):
 mad      robust dispersion, 1.4826 x median absolute deviation
 outlier  share of samples more than 100 raw units from the unit median
 clip     share of samples at the limits of the converter (<= 1 or >= 1682 raw units)
 flat     share of zero first differences
 dvar     log10 variance of the first difference (high-frequency content)
 sent     spectral entropy of the 1 to 45 Hz periodogram, normalised to 0..1
Test, as for the SD: within each recording and electrode with at least 5 units at good contact and 5 not at good
contact, Spearman correlation of the indicator with the reference; the recording value is the median over electrodes.
Q2-H: for mad, outlier and dvar the recording values are positive in more than 75% of recordings with a two-sided sign
test p < 0.05, on each corpus. clip, flat and sent have no stated direction and are reported descriptively, with the
median of every reference at good, intermediate and poor contact. Reported whatever the result.

## UNIVERSE, 16 Dec 2026 (129 recordings, 272,136 electrode-windows; computed on the authors' PC with universe_quality_refs.py)
mad 121/128, outlier 128/128, dvar 127/128 recordings positive (sign p < 1e-27 each): Q2-H met on UNIVERSE.
Descriptive: clip 125/125 positive (median clipped share 0.32 at poor contact, 0 at good and intermediate);
flat 116/128; sent positive in 1/128 (spectral entropy falls as contact worsens, as on the other two corpora).
