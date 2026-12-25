"""UNIVERSE: contact-aware fusion under naturally occurring contact loss (UNIVERSE_MECHANISM_RULE.md).
Usage: universe_mechanism.py gonogo <task_windows_dir> <out.json> | universe_mechanism.py models <task_windows_dir> <out.json>"""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import rankdata
EL = ['TP9', 'AF7', 'AF8', 'TP10']; BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']; TASKS = ['arithmetix', 'n_back', 'stroop', 'sudoku']

def load(d):
    fs = [f for f in sorted(glob.glob(os.path.join(d, '*.csv'))) if os.path.getsize(f) > 5]; D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    D['base'] = D['task'].astype(str).str.replace(r'_(easy|hard).*$', '', regex=True); D = D[D.base.isin(TASKS)].copy(); n0 = len(D)
    D = D.dropna(subset=[f'hsi_{e}' for e in EL] + [f'{b}_{e}' for e in EL for b in BANDS]); D['rec'] = D.participant + '_' + D.session
    F = [f'{b}_{e}' for e in EL for b in BANDS]; X = D[F].to_numpy(float).copy()   # Muse band powers, already logarithmic
    for r, ix in D.groupby('rec').indices.items(): X[ix] = (X[ix] - X[ix].mean(0)) / (X[ix].std(0) + 1e-9)
    H = D[[f'hsi_{e}' for e in EL]].to_numpy(float); t = D.groupby('rec')['row_first'].transform(lambda s: (s - s.min()) / max(s.max() - s.min(), 1e-9)).to_numpy()
    y = D.base.map({k: i for i, k in enumerate(TASKS)}).to_numpy(); pid = D.participant.to_numpy(); print('windows', n0, 'with indicator and features', len(D), 'participants', len(set(pid)), 'class counts', np.bincount(y).tolist(), flush=True)
    return X.reshape(len(D), 4, 5), H, t, y, pid          # X: electrode-major (4 electrodes x 5 bands)

def macro_auc(P, y):
    a = []
    for c in range(P.shape[1]):
        yy = (y == c).astype(int); n1 = yy.sum()
        if 0 < n1 < len(yy): a.append((rankdata(P[:, c])[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1)))
    return float(np.mean(a)) if a else np.nan

def boot(fn, pid, n=2000, seed=0):
    rng = np.random.RandomState(seed); ps = sorted(set(pid)); by = {p: np.where(pid == p)[0] for p in ps}; out = []
    for _ in range(n):
        ix = np.concatenate([by[p] for p in rng.choice(ps, len(ps))]); v = fn(ix)
        if np.all(np.isfinite(v)): out.append(v)
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)

def lopo_lr(Z, y, pid):
    from sklearn.linear_model import LogisticRegression
    P = np.zeros((len(y), 4))
    for p in sorted(set(pid)):
        te = pid == p; m = LogisticRegression(max_iter=300, C=1.0).fit(Z[~te], y[~te]); P[np.ix_(te, m.classes_)] = m.predict_proba(Z[te])
    return P

def gonogo(d, dst):
    X, H, t, y, pid = load(d); red = (H > 1.05).any(1); res = {'n_windows': int(len(y)), 'n_participants': len(set(pid)), 'reduced_share': float(red.mean())}
    P = {'eeg': lopo_lr(X.reshape(len(y), -1), y, pid), 'time': lopo_lr(np.c_[t, t ** 2], y, pid), 'contact': lopo_lr(H, y, pid)}; np.savez(dst.replace('.json', '_lr.npz'), **P, y=y, pid=pid, red=red)
    al = np.arange(len(y))
    for k in P:
        ci = boot(lambda ix: macro_auc(P[k][ix], y[ix]), pid); res[k] = {'auc': macro_auc(P[k], y), 'ci': ci.tolist()}
    for k in ('time', 'contact'):
        ci = boot(lambda ix: macro_auc(P['eeg'][ix], y[ix]) - macro_auc(P[k][ix], y[ix]), pid); res[f'eeg - {k}'] = {'delta': res['eeg']['auc'] - res[k]['auc'], 'ci': ci.tolist()}
    f = lambda ix: macro_auc(P['eeg'][ix][~red[ix]], y[ix][~red[ix]]) - macro_auc(P['eeg'][ix][red[ix]], y[ix][red[ix]])
    res['eeg_good'] = macro_auc(P['eeg'][~red], y[~red]); res['eeg_reduced'] = macro_auc(P['eeg'][red], y[red]); res['good - reduced'] = {'delta': res['eeg_good'] - res['eeg_reduced'], 'ci': boot(f, pid).tolist()}
    res['participants_with_50_each'] = int(sum(((pid == p) & red).sum() >= 50 and ((pid == p) & ~red).sum() >= 50 for p in set(pid)))
    G1 = res['eeg']['auc'] >= 0.65 and res['eeg']['ci'][0] > 0.60; G2 = res['eeg - time']['ci'][0] > 0 and res['eeg - contact']['ci'][0] > 0 and res['contact']['auc'] < 0.60
    G3 = res['good - reduced']['ci'][0] > 0 and res['participants_with_50_each'] >= 12; res['G1'], res['G2'], res['G3'] = bool(G1), bool(G2), bool(G3); res['decision'] = 'GO' if (G1 and G2 and G3) else 'NO-GO'
    json.dump(res, open(dst, 'w'), indent=1); print(json.dumps(res, indent=1))

if __name__ == '__main__':
    {'gonogo': gonogo}[sys.argv[1]](*sys.argv[2:])
