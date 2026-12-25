import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
d = pd.read_pickle('blocks.pkl').replace([np.inf, -np.inf], np.nan); pids = sorted(d.pid.unique())
G = {'eeg': [c for c in d if c.startswith('eeg_')], 'beh': [c for c in d if c.startswith('beh_')], 'perf': [c for c in d if c.startswith('perf_')], 'q': [c for c in d if c.startswith('q_')], 'wrist': [c for c in d if c.startswith('wr_')], 'pos': ['block']}
G['title'] = G['eeg'] + G['beh'] + G['perf'] + G['q']; G['all'] = G['title'] + G['wrist']
# participant-wise standardisation of features (uses no labels)
z = d.copy(); feats = G['all']
z[feats] = d.groupby('pid')[feats].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
labels = {'global_median': (d.mental > d.mental.median()).astype(int), 'personal_median': (d.mental > d.groupby('pid').mental.transform('median')).astype(int)}
def run(X, y, kind, seed=0):
    p = np.zeros(len(y))
    for pid in pids:
        te = (d.pid == pid).values; tr = ~te
        m = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(500, min_samples_leaf=2, class_weight='balanced', random_state=seed, n_jobs=2)) if kind == 'rf' else make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.3, class_weight='balanced', max_iter=2000))
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p
rng = np.random.RandomState(0); by = {p: np.where(d.pid == p)[0] for p in pids}
idxs = [np.concatenate([by[p] for p in rng.choice(pids, len(pids), replace=True)]) for _ in range(2000)]
def ci(y, p):
    b = [roc_auc_score(y[ix], p[ix]) for ix in idxs if 0 < y[ix].sum() < len(ix)]; return np.percentile(b, 2.5), np.percentile(b, 97.5)
for ln, y in labels.items():
    y = y.values; print(f'\n== label {ln}: positives {y.sum()} of {len(y)}; by block', pd.Series(y).groupby(d.block.values).mean().round(2).to_dict())
    for src, D in (('raw', d), ('participant-standardised', z)):
        for g in ['pos', 'eeg', 'beh', 'perf', 'q', 'wrist', 'title', 'all']:
            if g == 'pos' and src != 'raw': continue
            for kind in (['lr'] if g == 'pos' else ['rf', 'lr']):
                X = D[G[g]].values.astype(float); p = run(X, y, kind) if kind == 'lr' else np.mean([run(X, y, 'rf', s) for s in range(3)], 0)
                lo, hi = ci(y, p); print(f'  {src[:4]:4s} {g:6s} {kind}  AUC {roc_auc_score(y, p):.3f} ({lo:.3f}, {hi:.3f})')
