# UNIVERSE: form of the training replacement where the neural channel carries the signal
Written 24 Dec 2026, 19:29 (Asia/Riyadh), before any model of this comparison was fitted. Seen before: the outcome of
UNIVERSE_SUBSTITUTION_RULE.md and of the training-scheme comparison on CogBeacon. Reported whatever it shows.

Data, windows, standardisation, folds, validation, test benchmark (real poor-contact donors, one or two electrodes, five draws),
endpoint, bootstrap, architectures (base, pool, gate), hyperparameters and seeds as in UNIVERSE_SUBSTITUTION_RULE.md.
Training schemes; in each, with probability 0.5 one random electrode of a training window is replaced:
 none    no replacement (standard training)
 real    a poor-contact window of the same electrode, with its contact level (the substitution training of the first rule)
 drop    electrode dropout: the five features set to zero (the recording median), contact level 4
 gauss   independent Gaussian noise, SD 3 in standardised units, contact level 4
 random  a window of the same electrode drawn from all windows of the training participants, with its contact level
Confirmatory family (contact-aware gate, primary endpoint, recording-level normalisation), Holm-adjusted, one-sided bootstrap p:
 V-H1 real - drop > 0;  V-H2 real - gauss > 0;  V-H3 real - random > 0.
Secondary: the same contrasts for base and pool, and all contrasts with online normalisation. Exploratory: pool - base without
replacement training (contribution of attention pooling alone). A second set of five seeds (2 to 6) checks seed dependence.

## Outcome (24 Dec 2026; script numpy_impl/universe_schemes.py; results universe_schemes.json, universe_schemes_online.json, universe_schemes_seeds.json)
Confirmatory family, contact-aware gate: V-H1 real - drop +0.010 (0.006 to 0.013), Holm p < 0.001; V-H2 real - gauss +0.004 (0.000 to 0.007),
Holm p = 0.020; V-H3 real - random +0.012 (0.008 to 0.015), Holm p < 0.001; all supported. Standard network: +0.166, +0.159 and +0.113.
Online normalisation, gate: real - drop +0.036 (0.020 to 0.054), real - gauss -0.004 (-0.017 to 0.006), real - random +0.013 (0.002 to 0.022).
Second seed set (run for base and gate only, to limit computing time), gate: real - drop +0.008 (0.004 to 0.013), real - gauss +0.001
(-0.002 to 0.003), real - random +0.008 (0.004 to 0.012). V-H2 therefore did not hold under online normalisation or in the second seed set.
Attention pooling alone against the standard network, no replacement training: +0.224 (0.193 to 0.253).
