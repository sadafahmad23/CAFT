"""A4 of rules/MEASUREMENT_RULE.md: ROC-AUC of CAFT and of the standard-training model on matched windows with
good and with naturally reduced contact. Run after benchmark.py. Usage: python quality_windows.py out.json"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as S
N = S.N; win = N.load_windows(); y = win['y'].astype(int); pid = np.array(win['pid']); pids = sorted(set(pid))
c0 = [i for i, c in enumerate(S.conditions()) if c[0] == 'clean'][0]; ens = {}
for m in ('caft_qa', 'caft'):
    acc = np.zeros(len(y))
    for seed in range(42, 52):
        for p in pids:
            z = np.load(f'{S.OUT}/benchmark/{m}/seed{seed}/{p}.npz'); acc[z['idx']] += z['probs'][c0]
    ens[m] = acc / 10
des = pd.read_csv(os.path.join(os.environ['BENCH'], 'design.csv'))
R = pd.read_pickle(os.path.join(os.environ['CAFT_WORK'], 'rounds.pkl')).set_index(['session_id', 'round'])
assert (des.label.values == y).all()
wc = np.array([np.nanmean([R.eeg_h_mean.get((s, r), np.nan) for r in range(e - 9, e + 1)]) for s, e in zip(des.session_id, des.end_round)])
grp = np.where(wc <= 1.05, 'good', 'reduced'); out = {'groups': {}}; by = {p: np.where(pid == p)[0] for p in pids}; rng = np.random.RandomState(0)
for g in ('good', 'reduced'):
    m = grp == g; d = dict(n_windows=int(m.sum()), n_cases=int(y[m].sum()), n_participants=int(len(set(pid[m]))))
    if d['n_cases'] >= 15 and d['n_participants'] >= 5:
        for mod in ens:
            bs = []
            for _ in range(2000):
                ix = np.concatenate([by[p] for p in rng.choice(pids, len(pids), replace=True)]); ix = ix[grp[ix] == g]
                if len(set(y[ix])) == 2: bs.append(roc_auc_score(y[ix], ens[mod][ix]))
            d[mod] = dict(auc=float(roc_auc_score(y[m], ens[mod][m])), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    else: d['status'] = 'not estimable under the rule'
    out['groups'][g] = d
rng = np.random.RandomState(1); dd = []
for _ in range(2000):
    ix = np.concatenate([by[p] for p in rng.choice(pids, len(pids), replace=True)]); j = ix[grp[ix] == 'reduced']
    if len(set(y[j])) == 2 and len(set(y[ix[grp[ix] == 'good']])) == 2: dd.append(roc_auc_score(y[j], ens['caft_qa'][j]) - roc_auc_score(y[j], ens['caft'][j]))
out['reduced_caft_minus_standard'] = dict(ci=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))])
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(json.dumps(out, indent=1))
