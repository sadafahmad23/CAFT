"""Contrasts of CORRECTED_FAMILIES_RULE.md: second seed set on the fixed test bank and degradation families in the corrected configuration.
Usage: CAFT_WORK=./work BENCH=./work/final CONFIG=corrected python numpy_impl/corrected_families_eval.py <oof_predictions_corrected.npz> <out.json>"""
import sys, os, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import fixed_bank_eval as E, baselines_families as F
z = np.load(sys.argv[1]); y = z['y'].astype(int); pid = z['pid']; boot = E.Boot(pid); n = len(y); ci = E.ci; res = {'rule': 'CORRECTED_FAMILIES_RULE.md'}
assert len(E.files('f2_caft_qa_s2')) == len(E.files('f2_caft_s2')) == 150
def con(a, b, s): return {'delta': a[0][s] - b[0][s], 'ci': ci(a[1][s] - b[1][s])}
s2 = {m: E.ens(m + '_s2', n) for m in ('f2_caft_qa', 'f2_caft')}; S2 = {m: E.summ(P, y, boot) for m, P in s2.items()}
TW = {m: E.summ((z[m].astype(float) + s2[m]) / 2, y, boot) for m in s2}
for tag, D in (('second_seed_set', S2), ('twenty_seeds', TW)):
    res[tag] = {'auc': {m: D[m][0] for m in D}, 'gain': {s: con(D['f2_caft_qa'], D['f2_caft'], s) for s in E.SEL}}
conds = [('B',) + tuple(c) for c in F.BASE] + list(F.EX); SETS = {f: np.array([i for i, c in enumerate(conds) if c[0] == f]) for f in 'JCAHVT'}
SETS['clean'] = np.array([0]); G = {}
for m in ('caft_qa', 'caft', 'rf_perf'):
    fs = glob.glob(f'{F.OUT}/{F.DIR}/{m}/seed*/*.npz'); ns = 5 if m == 'rf_perf' else 10; assert len(fs) == 15 * ns, (m, len(fs)); P = np.zeros((len(conds), n))
    for f in fs: q = np.load(f); P[:, q['idx']] += q['probs'] / ns
    A = E.auc_rows(P, y); b = {s: np.zeros(E.B) for s in SETS}
    for i, ix in enumerate(boot.ix):
        a = E.auc_rows(P[:, ix], y[ix])
        for s, cx in SETS.items(): b[s][i] = a[cx].mean()
    G[m] = ({s: float(A[cx].mean()) for s, cx in SETS.items()}, b)
res['families'] = {'auc': {m: G[m][0] for m in G}, 'caft - standard': {s: con(G['caft_qa'], G['caft'], s) for s in SETS}, 'caft - rf_perf': {s: con(G['caft_qa'], G['rf_perf'], s) for s in SETS}, 'standard - rf_perf': {s: con(G['caft'], G['rf_perf'], s) for s in SETS}}
json.dump(res, open(sys.argv[2], 'w'), indent=1)
r = lambda c: f"{c['delta']:+.3f} ({c['ci'][0]:.3f}, {c['ci'][1]:.3f})"
for t in ('second_seed_set', 'twenty_seeds'): print(t, {m: {k: round(v, 3) for k, v in a.items()} for m, a in res[t]['auc'].items()}, {s: r(c) for s, c in res[t]['gain'].items()})
print({m: {k: round(v, 3) for k, v in a.items()} for m, a in res['families']['auc'].items()})
for k in ('caft - standard', 'caft - rf_perf', 'standard - rf_perf'): print(k, {s: r(c) for s, c in res['families'][k].items()})
