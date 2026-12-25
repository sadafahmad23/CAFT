"""Consistency checks (CONSISTENCY_CHECKS.md). Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/consistency_checks.py <out.json>"""
import sys, os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S, design as D
from scipy.stats import rankdata, spearmanr
N, RB = S.N, S.RB; W = os.environ.get('CAFT_WORK', './work'); out = {}
d = pd.read_pickle(f'{W}/rounds.pkl'); d = d[np.isfinite(d.perf_Time) & np.isfinite(d.facial_n_frames) & (d.perf_Time > 0)].copy(); d['fps'] = d.facial_n_frames / d.perf_Time
r = [spearmanr(g.perf_Time, g.facial_n_frames).correlation for _, g in d.groupby('session_id') if len(g) > 10 and g.facial_n_frames.nunique() > 1 and g.perf_Time.nunique() > 1]
lo = d[d.facial_n_frames <= d.facial_n_frames.quantile(0.1)]
out['frames_vs_duration'] = {'rounds': int(len(d)), 'sessions': len(r), 'median_within_session_rho': float(np.nanmedian(r)), 'pooled_rho': float(spearmanr(d.perf_Time, d.facial_n_frames).correlation),
    'pool_rounds': int(len(lo)), 'pool_median_duration_s': float(lo.perf_Time.median()), 'all_median_duration_s': float(d.perf_Time.median()), 'pool_median_fps': float(lo.fps.median()), 'all_median_fps': float(d.fps.median()), 'zero_frame_rounds': int((d.facial_n_frames == 0).sum())}
win = N.load_windows(); y = win['y'].astype(int); pid = win['pid']; pids = sorted(set(pid)); by = {p: np.where(pid == p)[0] for p in pids}
def auc(p, yy):
    n1 = yy.sum(); return float((rankdata(p)[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1)))
rng = np.random.RandomState(0); B = [np.concatenate([by[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]; F = win['X']['facial']; out['facial_lr'] = {}
for nm, cols in (('all', [0, 1, 2]), ('displacement', [0, 1]), ('frame_count', [2])):
    X = D.summary_features(F[:, :, cols]); pr = np.zeros(len(y))
    for p in pids:
        tr = np.where(pid != p)[0]; pr[by[p]] = RB.classical('lr', 42).fit(X[tr], y[tr]).predict_proba(X[by[p]])[:, 1]
    b = [auc(pr[ix], y[ix]) for ix in B if 0 < y[ix].sum() < len(ix)]; out['facial_lr'][nm] = {'auc': auc(pr, y), 'ci': np.percentile(b, [2.5, 97.5]).tolist()}
conds = list(S.conditions()); D1 = [i for i, c in enumerate(conds) if c[0] == 'D1']; ps = {}
for m in ('caft_qa', 'caft', 'concat_qa'):
    ps[m] = []
    for s in range(42, 52):
        a = np.zeros((len(conds), len(y)))
        for p in pids:
            z = np.load(f'{S.OUT}/benchmark/{m}/seed{s}/{p}.npz'); a[:, z['idx']] = z['probs'][:len(conds)]
        ps[m].append(np.mean([auc(a[c], y) for c in D1]))
for nm, a, b in (('degradation_training_gain', 'caft_qa', 'caft'), ('gate_minus_concatenation', 'caft_qa', 'concat_qa')):
    dlt = np.array(ps[a]) - np.array(ps[b]); out['per_seed_' + nm] = {'values': dlt.round(4).tolist(), 'positive': int((dlt > 0).sum()), 'mean': float(dlt.mean()), 'min': float(dlt.min()), 'max': float(dlt.max())}
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(json.dumps(out, indent=1))
