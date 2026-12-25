"""Cutoff-based values of Table S1 for the degradation-trained models (frame-count configuration, clean windows).
Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/table_s1_neural.py train <model> [...] | eval <fixed_bank/oof_predictions.npz> <out.json>"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import benchmark as S, design as D, fixed_bank as R
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
N, RB, HP = S.N, S.RB, S.HP; win = R.windows('ref'); y = win['y'].astype(int); pids = sorted(set(win['pid'])); W = os.path.join(S.OUT, 'table_s1')
os.makedirs(W, exist_ok=True)
def split(seed, k, pid):
    pool = [p for p in pids if p != pid]; vp = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
    return np.where(np.isin(win['pid'], [p for p in pool if p not in vp]))[0], np.where(np.isin(win['pid'], list(vp)))[0], np.where(win['pid'] == pid)[0]
def feats(x): return np.concatenate([D.summary_features(x[m]) for m in RB.FEATURE_SETS['all']], 1)
def aug(idx, P, rng):
    x, q, yt = N.sub(win, idx); xa = {m: a.copy() for m, a in x.items()}
    for b in range(len(yt)):
        mod = S.MODS[rng.randint(2)]; r = S.RATES[1 + rng.randint(4)]; typ = S.TYPES[rng.randint(2)]
        xs, _ = S.degrade({m: a[b:b + 1] for m, a in xa.items()}, q[b:b + 1], mod, r, typ, P, rng)
        for m in xa: xa[m][b] = xs[m][0]
    return np.concatenate([feats(x), feats(xa)]), np.concatenate([yt, yt])
def run(name, seed):
    path = f'{W}/{name}_{seed}.npz'
    if os.path.exists(path): return
    e = np.zeros(len(y)); c = np.zeros(len(y))
    for k, pid in enumerate(pids):
        tr, va, te = split(seed, k, pid); P = S.pools(win, tr)
        if name == 'lr_all_qa':
            X, t = aug(tr, P, np.random.RandomState(seed + 100000 + k)); xv, _, yv = N.sub(win, va); c[te] = RB.best_f1_cutoff(yv, RB.classical('lr', seed).fit(X, t).predict_proba(feats(xv))[:, 1])
            X, t = aug(np.concatenate([tr, va]), P, np.random.RandomState(seed + 200000 + k)); e[te] = RB.classical('lr', seed).fit(X, t).predict_proba(feats(N.sub(win, te)[0]))[:, 1]
        else:
            fusion, gate_q, augment, blind = S.MODELS[name]; m, c[te] = S.fit(win, tr, va, fusion, gate_q, augment, blind, seed, P); x, q, _ = N.sub(win, te)
            if blind: x, q = S.blind_inputs(x, q)
            e[te] = N.predict(m, x, q)
    np.savez(path, e=e, c=c); print(name, seed, flush=True)
if sys.argv[1] == 'train':
    for n in sys.argv[2:]:
        for s in ([42] if n.startswith('lr') else range(42, 52)): run(n, s)
else:
    z = np.load(sys.argv[2]); out = json.load(open(sys.argv[3])) if os.path.exists(sys.argv[3]) else {}
    for n in ('caft_qa', 'blind_qa', 'concat_qa', 'lr_all_qa'):
        if not all(os.path.exists(f'{W}/{n}_{q}.npz') for q in ([42] if n.startswith('lr') else range(42, 52))): print('incomplete', n); continue
        F = [np.load(f'{W}/{n}_{s}.npz') for s in ([42] if n.startswith('lr') else range(42, 52))]; e = np.mean([f['e'] for f in F], 0); c = np.mean([f['c'] for f in F], 0); p = e >= c; tp = int((p & (y == 1)).sum())
        out[n] = dict(roc_auc=float(AUC(y, e)), pr_auc=float(AP(y, e)), precision=tp / int(p.sum()), recall=tp / int(y.sum()), f1=2 * tp / int(p.sum() + y.sum()))
        if n in z.files: out[n]['max_abs_difference_from_released'] = float(np.abs(e - z[n][0]).max())
        print(n, {a: round(b, 4) for a, b in out[n].items()})
    json.dump(out, open(sys.argv[3], 'w'), indent=1)
