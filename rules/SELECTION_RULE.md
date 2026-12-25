# Fusion selection rule (written before the selection runs)

Starting point: the five-seed run with standard training (`work/bench`), in which gated fusion did not exceed
the task-feature random forest and its difference from concatenation fusion had an interval that includes zero.
On the released pipeline these values are: gated fusion 0.694, concatenation fusion 0.675
(difference +0.020, 95% CI -0.019 to 0.071), task-feature random forest 0.726.

Candidates (fixed): C0 = gated fusion as specified; C1 = C0 with one temporal encoder layer per modality before the gate.
Selection data: VALIDATION participants only (the 3 validation participants of every leave-one-participant-out fold),
seeds 42-44, run in `work/select`. Criterion: mean over folds x seeds of the validation ROC-AUC
(folds whose validation set lacks a class are skipped).
Rule: choose C1 if its criterion exceeds that of C0; otherwise keep C0. Test predictions in `work/select` are not read.
Final run (once): the selected model, its concatenation counterpart and its gate without quality inputs, ten seeds,
from an empty folder, reported whatever the outcome. The five-seed run of C0 is also reported.

Note: the rule was fixed before any selection run. The pipeline was later rerun in full after the facial frame files
were ordered by their numeric index; the rule and all settings were applied unchanged, and the values above and in
`results/` are those of that run.
