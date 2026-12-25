"""Evaluation of the indicator-ablation training runs (C1-C3, C6, C7). Usage: indicator_ablations_eval.py <out.json>"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S, design as D
from scipy.stats import rankdata
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP
win = N.load_windows(); y = win['y'].astype(int); pid = win['pid']; pids = sorted(set(pid)); by = {p: np.where(pid == p)[0] for p in pids}
conds = [c for c in S.conditions() if c[0] in ('clean', 'D1')]; R = list(range(1, len(conds))); RE = [i for i in R if conds[i][1] == 'eeg']; RF = [i for i in R if conds[i][1] == 'facial']
rng = np.random.RandomState(0); BOOT = [np.concatenate([by[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]; BOOT = [ix for ix in BOOT if 0 < y[ix].sum() < len(ix)]; al = np.arange(len(y))
def aucs(P, yy):
    r = rankdata(P, axis=1); n1 = yy.sum(); return (r[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
def load(name, root='ablations', n=None, extra=False):
    n = n or len(conds); a = np.full((n, len(y)), np.nan); a[:] = 0; seen = np.zeros(len(y)); ex = None; names = None
    for s in range(42, 52):
        for p in pids:
            f = f'{OUT}/{root}/{name}/seed{s}/{p}.npz'
            if not os.path.exists(f): continue
            z = np.load(f, allow_pickle=True); idx = z['keep'] if 'keep' in z.files else z['idx']; a[:, idx] += z['probs'][:n] / 10
            if s == 42: seen[idx] = 1
            if extra:
                if ex is None: ex = np.zeros((z['extra'].shape[0], len(y))); names = [str(v) for v in z['extra_names']]
                ex[:, z['idx']] += z['extra'] / 10
    return (a, ex, names) if extra else (a, seen.astype(bool))
def stat(fn, B=BOOT):
    b = np.array([fn(ix) for ix in B]); return [float(fn(al))] + np.percentile(b, [2.5, 97.5]).tolist()
cl = lambda a: (lambda ix: float(aucs(a[:1, ix], y[ix])[0])); re = lambda a, rows=R: (lambda ix: float(aucs(a[np.ix_(rows, ix)], y[ix]).mean()))
diff = lambda f, g: (lambda ix: f(ix) - g(ix)); res = {}
CA = load('caft_qa', 'benchmark')[0]; CS = load('caft', 'benchmark')[0]; BL = load('blind_qa', 'benchmark')[0]
# C1
M = {k: load(k)[0] for k in ('fps_std', 'fps_qa', 'nofc_std', 'nofc_qa')}; res['C1'] = {k: {'clean': stat(cl(a)), 'real': stat(re(a)), 'real_eeg': stat(re(a, RE)), 'real_facial': stat(re(a, RF))} for k, a in M.items()}
for v in ('fps', 'nofc'):
    res['C1'][f'{v}: degradation training gain'] = {'clean': stat(diff(cl(M[v + '_qa']), cl(M[v + '_std']))), 'real': stat(diff(re(M[v + '_qa']), re(M[v + '_std']))), 'real_eeg': stat(diff(re(M[v + '_qa'], RE), re(M[v + '_std'], RE))), 'real_facial': stat(diff(re(M[v + '_qa'], RF), re(M[v + '_std'], RF)))}
    res['C1'][f'{v}_qa - caft_qa (clean)'] = stat(diff(cl(M[v + '_qa']), cl(CA)))
res['C1']['C1-H met'] = bool(all(res['C1'][f'{v}: degradation training gain']['real'][1] > 0 for v in ('fps', 'nofc')))
# C2
G = {'gate_rm': load('gate_rm')[0], 'feat_rm': load('feat_rm')[0], 'both_rm': BL}; res['C2'] = {'caft_qa': {'clean': stat(cl(CA)), 'real': stat(re(CA))}}
for k, a in G.items(): res['C2'][k] = {'clean': stat(cl(a)), 'real': stat(re(a)), 'caft_qa - this (clean)': stat(diff(cl(CA), cl(a))), 'caft_qa - this (real)': stat(diff(re(CA), re(a)))}
res['C2']['C2-H met'] = bool(all(res['C2'][k][f'caft_qa - this ({c})'][1] <= 0 for k in G for c in ('clean', 'real')))
# C3
a3, ex, names = load('caft_c3', extra=True); assert np.abs(a3 - CA).max() < 1e-9; res['C3'] = {'reproduces_saved_predictions_max_abs_diff': float(np.abs(a3 - CA).max())}
rows = lambda kind, clean: [i for i, nme in enumerate(names) if nme.split('|')[0] == kind and (nme.split('|')[1] == 'clean') == clean]
for kind in ('shuffled', 'missing'):
    r0 = rows(kind, True); r1 = rows(kind, False); fc = lambda ix, r0=r0: float(aucs(ex[np.ix_(r0, ix)], y[ix]).mean()); fr = lambda ix, r1=r1: float(aucs(ex[np.ix_(r1, ix)], y[ix]).mean())
    res['C3'][kind] = {'clean': stat(fc), 'real': stat(fr), 'minus correct (clean)': stat(diff(fc, cl(CA))), 'minus correct (real)': stat(diff(fr, re(CA)))}
r1 = rows('stale', False); fr = lambda ix: float(aucs(ex[np.ix_(r1, ix)], y[ix]).mean()); res['C3']['stale (features degraded, indicators clean)'] = {'real': stat(fr), 'minus correct (real)': stat(diff(fr, re(CA)))}
r1 = rows('false_alarm', False); fr = lambda ix: float(aucs(ex[np.ix_(r1, ix)], y[ix]).mean()); res['C3']['false alarm (features clean, indicators poor)'] = {'auc': stat(fr), 'minus correct (clean)': stat(diff(fr, cl(CA)))}
# C6
res['C6'] = {}
def rf_task(T):
    X = D.summary_features(win['X']['perf'][:, -T:]) if T <= 10 else None; return X
import indicator_ablations as C
for T in (5, 7, 10, 15):
    if T == 10: a, seen = CA, np.ones(len(y), bool); w = win
    else: a, seen = load(f'T{T}'); w = C.win_T(T)
    keep = np.where(seen)[0]; Bk = [ix[np.isin(ix, keep)] for ix in BOOT]; Bk = [ix for ix in Bk if 0 < y[ix].sum() < len(ix)]
    X = D.summary_features(w['X']['perf']); pr = np.zeros(len(y)); kk = w.get('keep', np.arange(len(y)))
    for s in (42, 43, 44, 45, 46):
        for p in pids:
            te = np.where(w['pid'] == p)[0]; tr = np.where(w['pid'] != p)[0]; pr[kk[te]] += RB.classical('rf', s).fit(X[tr], w['y'][tr]).predict_proba(X[te])[:, 1] / 5
    fa = lambda ix: float(aucs(a[:1, ix], y[ix])[0]); fb = lambda ix: float(aucs(a[np.ix_(R, ix)], y[ix]).mean()); fr = lambda ix: float(aucs(pr[None, ix], y[ix])[0])
    st = lambda fn: [float(fn(keep))] + np.percentile([fn(ix) for ix in Bk], [2.5, 97.5]).tolist()
    res['C6'][f'T={T}'] = {'windows': int(len(keep)), 'cases': int(y[keep].sum()), 'caft_clean': st(fa), 'caft_real': st(fb), 'rf_task_clean': st(fr)}
    if T == 15: res['C6']['T=10 on the T=15 windows'] = {'caft_clean': [float(aucs(CA[:1, keep], y[keep])[0])], 'caft_real': [float(aucs(CA[np.ix_(R, keep)], y[keep]).mean())]}
# C7
tp = np.zeros(len(y))
for s in range(42, 52):
    for p in pids:
        z = np.load(f'{OUT}/ablations/torch_npinit/seed{s}/{p}.npz'); tp[z['idx']] += z['probs'][0] / 10
ft = lambda ix: float(aucs(tp[None, ix], y[ix])[0]); res['C7'] = {'pytorch_from_numpy_init_clean': stat(ft), 'numpy_clean': stat(cl(CA)), 'pytorch - numpy': stat(diff(ft, cl(CA))), 'correlation_of_ensemble_probabilities': float(np.corrcoef(tp, CA[0])[0, 1])}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res))
