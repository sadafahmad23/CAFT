"""Position-only reference: logistic regression on the final round index of each window,
leave-one-participant-out, participant-cluster bootstrap (2,000 resamples).
Needs only the design table.  Usage: python position_only.py path/to/design.csv [out.json]"""
import sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

d = pd.read_csv(sys.argv[1])
y, pid, x = d.label.values, d.participant_id.values, d.end_round.values.astype(float)[:, None]
p = np.zeros(len(y))
for u in np.unique(pid):
    te = pid == u
    p[te] = LogisticRegression(class_weight='balanced', max_iter=2000).fit(x[~te], y[~te]).predict_proba(x[te])[:, 1]
rng = np.random.RandomState(0); by = {k: np.where(pid == k)[0] for k in np.unique(pid)}; v = []
for _ in range(2000):
    s = np.concatenate([by[k] for k in rng.choice(list(by), len(by))])
    if 0 < y[s].sum() < len(s): v.append(roc_auc_score(y[s], p[s]))
case = d[d.label == 1].set_index('set_id').end_round
off = d[d.label == 0].end_round - d[d.label == 0].set_id.map(case)
out = dict(model='logistic regression on end_round', roc_auc=float(roc_auc_score(y, p)),
           roc_auc_ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
           controls_after_case=int((off > 0).sum()), controls_before_case=int((off < 0).sum()),
           mean_signed_offset_rounds=float(off.mean()))
print(json.dumps(out, indent=1))
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)
