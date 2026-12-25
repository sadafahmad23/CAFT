"""Evaluation of baselines_families.py outputs (BASELINES_FAMILIES_RULE.md). Usage: BENCH=.../final python baselines_families_eval.py <out.json>"""
import sys, os, json, numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import baselines_families as R
OUT = R.OUT; meta = np.load(f'{OUT}/windows_meta.npz', allow_pickle=True); y = meta['y'].astype(int); pid = meta['pid']; pids = sorted(set(pid))
conds = [('B',) + tuple(c) for c in R.BASE] + list(R.EX)
SETS = {'clean': [0], 'D1': [i for i, c in enumerate(conds) if c[0] == 'B' and c[1] == 'D1'], 'D2': [i for i, c in enumerate(conds) if c[0] == 'B' and c[1] == 'D2']}
SETS.update({f: [i for i, c in enumerate(conds) if c[0] == f] for f in 'JCAHVT'}); SETS['A_eeg'] = [i for i, c in enumerate(conds) if c[:2] == ('A', 'eeg')]; SETS['A_facial'] = [i for i, c in enumerate(conds) if c[:2] == ('A', 'facial')]; SETS['A_both'] = [i for i, c in enumerate(conds) if c[:2] == ('A', 'both')]
SETS = {k: np.array(v) for k, v in SETS.items()}
MODELS = list(R.CAFTS) + list(R.TAB) + list(R.SEQ); P = {}
for m in MODELS:
    seeds = [42, 43, 44, 45, 46] if m in R.TAB else list(range(42, 52)); ok = [s for s in seeds if all(os.path.exists(f'{OUT}/stage3/{m}/seed{s}/{p}.npz') for p in pids)]
    if len(ok) < len(seeds): print('incomplete', m, len(ok)); continue
    acc = np.zeros((len(conds), len(y)))
    for s in ok:
        for p in pids:
            z = np.load(f'{OUT}/stage3/{m}/seed{s}/{p}.npz'); acc[:, z['idx']] += z['probs'] / len(ok)
    P[m] = acc
def aucs(Pm, yy):
    r = rankdata(Pm, axis=1); n1 = yy.sum(); return (r[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
A = {m: aucs(P[m], y) for m in P}; res = {'summary': {m: {s: float(A[m][ix].mean()) for s, ix in SETS.items()} for m in P}, 'ci': {}, 'contrasts': {}}
rng = np.random.RandomState(0); by = {p: np.where(pid == p)[0] for p in pids}; B = 2000; boot = {m: {s: np.full(B, np.nan) for s in SETS} for m in P}
for b in range(B):
    ix = np.concatenate([by[p] for p in rng.choice(pids, len(pids))])
    if y[ix].sum() in (0, len(ix)): continue
    for m in P:
        a = aucs(P[m][:, ix], y[ix])
        for s, cx in SETS.items(): boot[m][s][b] = a[cx].mean()
ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
for m in P: res['ci'][m] = {s: ci(boot[m][s]) for s in SETS}
pairs = [('caft_qa', m) for m in P if m != 'caft_qa'] + [(f'{a}_qa', a) for a in ('gru', 'lstm', 'tcn') if f'{a}_qa' in P and a in P]
for a, b in pairs:
    res['contrasts'][f'{a} - {b}'] = {s: {'delta': res['summary'][a][s] - res['summary'][b][s], 'ci': ci(boot[a][s] - boot[b][s])} for s in SETS}
# determinism check against the saved benchmark predictions
chk = {}
for m in ('caft_qa', 'caft', 'concat_qa', 'blind_qa', 'rf_perf', 'rf_all'):
    if m in P:
        d = 0.0
        for s in ([42, 43, 44, 45, 46] if m in R.TAB else range(42, 52)):
            for p in pids: d = max(d, float(np.abs(np.load(f'{OUT}/stage3/{m}/seed{s}/{p}.npz')['probs'][:161] - np.load(f'{OUT}/benchmark/{m}/seed{s}/{p}.npz')['probs']).max()))
        chk[m] = d
res['max_abs_difference_from_saved_benchmark'] = chk
json.dump(res, open(sys.argv[1], 'w'), indent=1); S_ = ['clean', 'D1', 'J', 'C', 'H', 'V', 'T', 'A_eeg', 'A_facial', 'A_both']
print('model'.ljust(11), ' '.join(s.rjust(8) for s in S_))
for m in P: print(m.ljust(11), ' '.join(f"{res['summary'][m][s]:8.3f}" for s in S_))
for k, v in res['contrasts'].items(): print(k.ljust(22), ' '.join(f"{s}:{v[s]['delta']:+.3f}({v[s]['ci'][0]:+.3f},{v[s]['ci'][1]:+.3f})" for s in ('clean', 'D1', 'J', 'C', 'H', 'V', 'T')))
print('determinism', chk)
