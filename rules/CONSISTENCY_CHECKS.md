# Consistency checks, 16 Dec 2026
Each was stated before it was run and is reported whatever the result (numpy_impl/consistency_checks.py -> results/final/consistency_checks.json).
1. Facial frame count against round duration: within-session Spearman correlation; duration and frames per second of the
   lowest-decile frame-count rounds (the facial replacement pool) against all rounds.
2. Clean pooled ROC-AUC of the facial logistic regression with all three facial features, with the two displacement
   features, and with the frame count alone (same folds).
3. Per-seed stability: for each of the ten seeds, the degradation-training gain and the gate-minus-concatenation
   difference under real replacement.
Outcome: frame count follows duration (median within-session rho 0.84); pool rounds are the shortest rounds (median 1 s
against 2 s) with a higher frame rate; ROC-AUC 0.714 / 0.585 / 0.702; degradation-training gain positive in 8 of 10 seeds
(mean +0.020); gate minus concatenation positive in 6 of 10 seeds (mean +0.012, range -0.042 to +0.084).
The manuscript wording was changed accordingly: the facial replacement rounds are described as the shortest rounds.
