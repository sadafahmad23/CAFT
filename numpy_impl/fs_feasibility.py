"""Feasibility checks A to D of FATIGUESET_RULE.md. Usage: python fs_feasibility.py <fs_windows.pkl> <out.json>"""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
E = ['TP9', 'AF7', 'AF8', 'TP10']
NEU = [f'{b}_{e}' for b in ['delta', 'theta', 'alpha', 'beta', 'gamma'] for e in E] + ['sd_' + e for e in E]
BEH = ['blinks', 'clenches', 'acc_sd', 'acc_mean', 'gyro_sd', 'gyro_mean']; PER = ['n_trials', 'rt_mean', 'correct', 'task_nback']; Q = ['q_mean', 'q_max']

def main(src, dst):
    D = pd.read_pickle(src); T = D[D.kind == 'task'].copy(); T['sid'] = T.participant + '_' + T.session; out = {}
    B = T.groupby(['sid', 'block']).mental.first().unstack(); up = int((B[2] > B[0]).sum()); n = int(B[[0, 2]].dropna().shape[0])
    out['A'] = {'sessions': n, 'block2_above_block0': up, 'share': up / n, 'sign_p': float(binomtest(up, n, 0.5).pvalue), 'median_block': {int(k): float(v) for k, v in B.median().items()}}
    Z = T[T.block.isin([0, 2])].copy(); Z['y'] = (Z.block == 2).astype(int); Z['sd_log'] = 0
    for e in E: Z['sd_' + e] = np.log10(Z['sd_' + e] + 1e-6)
    for c in NEU + BEH + PER + Q:
        g = Z.groupby('participant')[c]; Z[c] = ((Z[c] - g.transform('mean')) / (g.transform('std') + 1e-9)).fillna(0).clip(-6, 6)
    P = np.array(sorted(Z.participant.unique())); pid = Z.participant.values; y = Z.y.values; rng = np.random.RandomState(0)
    FS = {'neural': NEU, 'behavioral': BEH, 'performance': PER, 'all': NEU + BEH + PER}
    mk = lambda k: LogisticRegression(C=0.3, max_iter=1000) if k == 'lr' else RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=2, random_state=0)
    C = [(k, f) for k in ('lr', 'rf') for f in FS]; pred = {c: np.full(len(Z), np.nan) for c in C}; sel = np.full(len(Z), np.nan); qonly = sel.copy(); chosen = []
    for p in P:
        te = pid == p; va = np.isin(pid, rng.choice(P[P != p], 2, replace=False)); tr = ~te & ~va; best = None
        for c in C:
            X = Z[FS[c[1]]].values; a = roc_auc_score(y[va], mk(c[0]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
            if best is None or a > best[0]: best = (a, c)
            pred[c][te] = mk(c[0]).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        sel[te] = pred[best[1]][te]; chosen.append('-'.join(best[1])); qonly[te] = LogisticRegression().fit(Z[Q].values[~te], y[~te]).predict_proba(Z[Q].values[te])[:, 1]
    idx = {p: np.flatnonzero(pid == p) for p in P}; blk = Z.sid + '_' + Z.block.astype(str)
    def res(s):
        r = np.random.RandomState(1); b = []
        for _ in range(2000):
            ii = np.concatenate([idx[p] for p in r.choice(P, len(P))]); b.append(roc_auc_score(y[ii], s[ii]))
        g = pd.DataFrame({'b': blk.values, 's': s, 'y': y}).groupby('b').mean()
        return {'auc': float(roc_auc_score(y, s)), 'ci': [float(x) for x in np.percentile(b, [2.5, 97.5])], 'block_auc': float(roc_auc_score(g.y, g.s)), 'n_blocks': int(len(g)),
                'participants_above_half': int(sum(roc_auc_score(y[idx[p]], s[idx[p]]) > 0.5 for p in P))}
    out['B'] = {'n_windows': int(len(Z)), 'n_participants': int(len(P)), 'n_sessions': int(Z.sid.nunique()), 'selected': res(sel), 'chosen_per_fold': pd.Series(chosen).value_counts().to_dict(), 'models': {'-'.join(c): res(pred[c]) for c in C}}
    out['C'] = {'quality_only': res(qonly)}
    Z['notgood'] = (T.loc[Z.index, ['fit_' + e for e in E]].max(axis=1) > 1.05).values
    out['D'] = {'windows_not_good': int(Z.notgood.sum()), 'share': float(Z.notgood.mean()), 'participants_with_any': int(Z.groupby('participant').notgood.any().sum()), 'share_by_block': {int(k): float(v) for k, v in Z.groupby('block').notgood.mean().items()}}
    json.dump(out, open(dst, 'w'), indent=1); print(json.dumps(out)[:3000])

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
