"""Table S1 rows that table_models.csv does not hold (frame-count configuration, clean windows): ROC-AUC and PR-AUC from the released fixed-bank
predictions (condition 0), precision, recall and F1 at the validation-selected cutoff averaged over seeds.
Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/table_s1_check.py <fixed_bank/oof_predictions.npz> <out.json>"""
import sys, os, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import benchmark as S, design as D, fixed_bank as R
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
N, RB, HP = S.N, S.RB, S.HP; win = R.windows('ref'); y = win['y'].astype(int); pids = sorted(set(win['pid'])); z = np.load(sys.argv[1])
def feats(x, fs): return np.concatenate([D.summary_features(x[m]) for m in RB.FEATURE_SETS[fs]], 1)
def row(e, c):
    p = e >= c; tp = int((p & (y == 1)).sum()); return dict(roc_auc=float(AUC(y, e)), pr_auc=float(AP(y, e)), precision=tp / int(p.sum()), recall=tp / int(y.sum()), f1=2 * tp / int(p.sum() + y.sum()))
def split(seed, k, pid):
    pool = [p for p in pids if p != pid]; vp = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
    return np.where(np.isin(win['pid'], [p for p in pool if p not in vp]))[0], np.where(np.isin(win['pid'], list(vp)))[0], np.where(win['pid'] == pid)[0]
out = {}
C = np.zeros((5, len(y)))                                            # rf_all_qa: cutoffs from the model fitted without the validation participants
for si, seed in enumerate(range(42, 47)):
    for k, pid in enumerate(pids):
        tr, va, te = split(seed, k, pid); P = S.pools(win, tr); rng = np.random.RandomState(seed + 100000 + k); x, q, yt = N.sub(win, tr); xa = {m: a.copy() for m, a in x.items()}; qa = q.copy()
        for b in range(len(yt)):
            mod = S.MODS[rng.randint(2)]; r = S.RATES[1 + rng.randint(4)]; typ = S.TYPES[rng.randint(2)]
            xs, _ = S.degrade({m: a[b:b + 1] for m, a in xa.items()}, qa[b:b + 1], mod, r, typ, P, rng)
            for m in xa: xa[m][b] = xs[m][0]
        xv, _, yv = N.sub(win, va); m1 = RB.classical('rf', seed).fit(np.concatenate([feats(x, 'all'), feats(xa, 'all')]), np.concatenate([yt, yt]))
        C[si, te] = RB.best_f1_cutoff(yv, m1.predict_proba(feats(xv, 'all'))[:, 1])
out['rf_all_qa'] = row(z['rf_all_qa'][0].astype(float), C.mean(0))
e = np.zeros(len(y)); c = np.zeros(len(y))
for k, pid in enumerate(pids):
    tr, va, te = split(42, k, pid); F = lambda i: feats(N.sub(win, i)[0], 'eeg'); c[te] = RB.best_f1_cutoff(y[va], RB.classical('lr', 42).fit(F(tr), y[tr]).predict_proba(F(va))[:, 1])
    fit = np.concatenate([tr, va]); e[te] = RB.classical('lr', 42).fit(F(fit), y[fit]).predict_proba(F(te))[:, 1]
out['lr_eeg'] = row(e, c)
out['concat_qa'] = {'roc_auc': float(AUC(y, z['concat_qa'][0])), 'pr_auc': float(AP(y, z['concat_qa'][0]))}
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for k, v in out.items(): print(k, {a: round(b, 3) for a, b in v.items()})
