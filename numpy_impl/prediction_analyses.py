"""Analyses R1 to R6 on saved predictions (PREDICTION_ANALYSES_RULE.md). Usage: python prediction_analyses.py <work dir> <out.json>"""
import sys, os, json, numpy as np
from scipy.stats import rankdata, wilcoxon
W, DST = sys.argv[1], sys.argv[2]; F = f'{W}/final'
meta = np.load(f'{F}/windows_meta.npz', allow_pickle=True); y = meta['y'].astype(int); pid = meta['pid']; sid = meta['set_id']; er = meta['end_round']; pids = sorted(set(pid))
RATES = [0.25, 0.5, 0.75, 1.0]; conds = [('clean', 'none', 0.0, 0)] + [(t, m, r, d) for t in ('D1', 'D2') for m in ('eeg', 'facial') for r in RATES for d in range(10)]
D1 = np.array([i for i, c in enumerate(conds) if c[0] == 'D1']); SEEDS = lambda m: [42, 43, 44, 45, 46] if m.startswith('rf') else list(range(42, 52))
def load(m):
    acc = np.zeros((len(conds), len(y))); cut = np.zeros(len(y)); G = {}; ns = len(SEEDS(m))
    for s in SEEDS(m):
        for p in pids:
            z = np.load(f'{F}/benchmark/{m}/seed{s}/{p}.npz'); acc[:, z['idx']] += z['probs'] / ns; cut[z['idx']] += float(z['cutoff']) / ns; G.setdefault(p, np.zeros((len(conds), 3))); G[p] += z['gates'] / ns
    return acc, cut, G
M = ['caft_qa', 'caft', 'concat_qa', 'blind_qa', 'rf_perf', 'rf_all']; P = {}; CUT = {}; GT = {}
for m in M: P[m], CUT[m], GT[m] = load(m)
def aucs(Pm, yy):
    r = rankdata(Pm, axis=1); n1 = yy.sum(); return (r[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
prim = lambda m, ix: float(aucs(P[m][np.ix_(D1, ix)], y[ix]).mean()); clean = lambda m, ix: float(aucs(P[m][:1, ix], y[ix])[0])
ALLI = np.arange(len(y)); by = {p: np.where(pid == p)[0] for p in pids}; out = {}
rng = np.random.RandomState(0); BOOT = [np.concatenate([by[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]
def bdiff(a, b, f, ix_filter=None):
    d = []
    for ix in BOOT:
        if ix_filter is not None: ix = ix[ix_filter[ix]]
        if y[ix].sum() in (0, len(ix)): continue
        d.append(f(a, ix) - (f(b, ix) if b else 0))
    d = np.array(d); p = 2 * min((d <= 0).mean(), (d >= 0).mean()); return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], float(max(p, 1 / len(d)))
# R1
ok = [p for p in pids if 0 < y[by[p]].sum() < len(by[p])]; r1 = {'n_participants': len(ok)}
for m in ('caft_qa', 'caft', 'rf_perf'):
    for nm, f in (('clean', clean), ('primary', prim)):
        v = np.array([f(m, by[p]) for p in ok]); r1[f'{m}|{nm}'] = {'macro': float(v.mean()), 'median': float(np.median(v)), 'iqr': [float(np.percentile(v, 25)), float(np.percentile(v, 75))], 'per_participant': [round(float(x), 3) for x in v]}
d = np.array(r1['caft_qa|primary']['per_participant']) - np.array(r1['caft|primary']['per_participant'])
r1['caft_qa_vs_caft_primary'] = {'participants_at_least_as_high': int((d >= 0).sum()), 'participants_higher': int((d > 0).sum()), 'median_difference': float(np.median(d)), 'wilcoxon_p': float(wilcoxon(d).pvalue)}; out['R1'] = r1
# R2
r2 = {}
for a, b in (('caft_qa', 'caft'), ('caft_qa', 'concat_qa')):
    v = [prim(a, np.where(pid != p)[0]) - prim(b, np.where(pid != p)[0]) for p in pids]; r2[f'{a} - {b}'] = {'full': prim(a, ALLI) - prim(b, ALLI), 'min': float(min(v)), 'max': float(max(v)), 'positive_in': int(sum(x > 0 for x in v)), 'n': len(v)}
out['R2'] = r2
# R3
r3 = {}
for m in M:
    p = np.clip(P[m][0], 1e-6, 1 - 1e-6); bins = np.minimum((p * 10).astype(int), 9); ece = sum((bins == k).mean() * abs(y[bins == k].mean() - p[bins == k].mean()) for k in range(10) if (bins == k).any())
    lg = np.log(p / (1 - p)); a_, b_ = 0.0, 1.0
    for _ in range(200):
        q = 1 / (1 + np.exp(-(a_ + b_ * lg))); g = np.array([(q - y).sum(), ((q - y) * lg).sum()]); w = q * (1 - q); H = np.array([[w.sum(), (w * lg).sum()], [(w * lg).sum(), (w * lg * lg).sum()]]); st = np.linalg.solve(H, g); a_ -= st[0]; b_ -= st[1]
    yh = (P[m][0] >= CUT[m]).astype(int); tp = ((yh == 1) & (y == 1)).sum(); tn = ((yh == 0) & (y == 0)).sum(); fp = ((yh == 1) & (y == 0)).sum(); fn = ((yh == 0) & (y == 1)).sum()
    r3[m] = {'brier': float(((p - y) ** 2).mean()), 'ece': float(ece), 'slope': float(b_), 'intercept': float(a_), 'sensitivity': float(tp / (tp + fn)), 'specificity': float(tn / (tn + fp)), 'mcc': float((tp * tn - fp * fn) / np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))}
out['R3'] = r3
# R4
case_end = {s: er[(sid == s) & (y == 1)][0] for s in set(sid)}; before = np.array([(y[i] == 1) or (er[i] < case_end[sid[i]]) for i in ALLI]); after = np.array([(y[i] == 1) or (er[i] > case_end[sid[i]]) for i in ALLI]); r4 = {}
for nm, flt in (('controls_before_report', before), ('controls_after_report', after)):
    ix = np.where(flt)[0]; ci, pv = bdiff('caft_qa', 'caft', prim, flt)
    r4[nm] = {'n_windows': int(len(ix)), 'n_controls': int((y[ix] == 0).sum()), 'clean': {m: clean(m, ix) for m in ('caft_qa', 'caft', 'rf_perf')}, 'primary': {m: prim(m, ix) for m in ('caft_qa', 'caft', 'rf_perf')}, 'caft_qa - caft': {'delta': prim('caft_qa', ix) - prim('caft', ix), 'ci': ci, 'p': pv}}
out['R4'] = r4
# R5
ci1, p1 = bdiff('caft_qa', 'caft', prim); at = json.load(open(f'{F}/attn_caft.json')); cc = json.load(open(f'{F}/contact_check.json'))
conf = {'H1 degradation training': p1, 'H2 contact indicator': cc['wilcoxon_p']}; conf.update({f'H3 attention k={k}': at[f'caft_qa|k={k}|excluding_final_round']['wilcoxon_p'] for k in (1, 2, 3)})
o = sorted(conf, key=conf.get); adj = {}; run = 0
for i, k in enumerate(o): run = max(run, min(1.0, conf[k] * (len(o) - i))); adj[k] = run
out['R5'] = {'confirmatory': {k: {'p': conf[k], 'holm': adj[k]} for k in conf}, 'H1_ci': ci1}
ex = {}
for a, b, f, nm in [('caft_qa', 'concat_qa', prim, 'primary'), ('caft_qa', 'concat_qa', clean, 'clean'), ('caft_qa', 'blind_qa', prim, 'primary'), ('caft_qa', 'blind_qa', clean, 'clean'), ('caft_qa', 'caft', clean, 'clean'), ('caft_qa', 'rf_perf', prim, 'primary'), ('caft_qa', 'rf_perf', clean, 'clean'), ('caft_qa', 'rf_all', prim, 'primary'), ('caft_qa', 'rf_all', clean, 'clean')]:
    ci, pv = bdiff(a, b, f); ex[f'{a} - {b} | {nm}'] = {'delta': f(a, ALLI) - f(b, ALLI), 'ci': ci, 'p': pv}
ks = sorted(ex, key=lambda k: ex[k]['p']); n = len(ks); run = 1.0
for i in range(n - 1, -1, -1): run = min(run, ex[ks[i]]['p'] * n / (i + 1)); ex[ks[i]]['bh'] = run
out['R5']['exploratory'] = ex
# R6
r6 = {'curves': {}, 'gates': {}}
for m in ('caft_qa', 'caft', 'rf_perf'):
    for mod in ('eeg', 'facial'):
        for r in RATES:
            cx = np.array([i for i, c in enumerate(conds) if c[0] == 'D1' and c[1] == mod and c[2] == r]); f = lambda mm, ix: float(aucs(P[mm][np.ix_(cx, ix)], y[ix]).mean()); ci, _ = bdiff(m, None, f); r6['curves'][f'{m}|{mod}|{r}'] = {'auc': f(m, ALLI), 'ci': ci}
w = np.array([len(by[p]) for p in pids], float); r_ = np.random.RandomState(1)
for nm, cx in (('clean', [0]), ('eeg_full', [i for i, c in enumerate(conds) if c[:3] == ('D1', 'eeg', 1.0)]), ('facial_full', [i for i, c in enumerate(conds) if c[:3] == ('D1', 'facial', 1.0)])):
    g = np.array([GT['caft_qa'][p][cx].mean(0) for p in pids]); mean = (g * w[:, None]).sum(0) / w.sum(); bs = []
    for _ in range(2000):
        j = r_.choice(len(pids), len(pids)); bs.append((g[j] * w[j, None]).sum(0) / w[j].sum())
    r6['gates'][nm] = {'mean': mean.round(4).tolist(), 'lo': np.percentile(bs, 2.5, axis=0).round(4).tolist(), 'hi': np.percentile(bs, 97.5, axis=0).round(4).tolist()}
out['R6'] = r6
json.dump(out, open(DST, 'w'), indent=1)
for k in ('R1', 'R2', 'R3', 'R4', 'R5'): print(k, json.dumps({a: (b if not isinstance(b, dict) or 'per_participant' not in b else {x: b[x] for x in b if x != 'per_participant'}) for a, b in out[k].items()})[:2600])
print('gates', out['R6']['gates'])
