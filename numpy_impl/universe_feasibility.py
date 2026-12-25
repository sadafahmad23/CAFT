"""Feasibility check F3 of UNIVERSE_FEASIBILITY_RULE.md: hard versus easy tasks, leave-one-participant-out.
Usage: python universe_feasibility.py <dir with *Lab*_task_windows.csv from universe_extract.py> <out.json>"""
import sys, glob, os, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
E = ['TP9', 'AF7', 'AF8', 'TP10']

def main(src, dst):
    T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(src, '*Lab*_task_windows.csv'))) if os.path.getsize(f) > 5], ignore_index=True)
    MAIN = [f'{t}_{d}' for t in ['arithmetix', 'n_back', 'stroop', 'sudoku'] for d in ['easy', 'hard']]
    Z = T[T.task.isin(MAIN)].copy(); Z['y'] = Z.task.str.endswith('hard').astype(int); Z['sid'] = Z.participant + '_' + Z.session
    EEG = [f'{b}_{e}' for b in ['delta', 'theta', 'alpha', 'beta', 'gamma'] for e in E]
    WR = [c for c in ['eda_mean', 'eda_sd', 'eda_slope', 'hr_mean', 'hr_sd', 'temp_mean', 'temp_sd', 'wacc_mean', 'wacc_sd', 'bvp_sd'] if c in Z]
    Z['pos'] = Z.k / Z.K; Z['stime'] = Z.groupby('sid').row_first.transform(lambda x: (x - x.min()) / (x.max() - x.min() + 1))
    for c in EEG + WR:
        g = Z.groupby('participant')[c]; Z[c] = ((Z[c] - g.transform('mean')) / (g.transform('std') + 1e-9)).fillna(0).clip(-6, 6)
    P = np.array(sorted(Z.participant.unique())); rng = np.random.RandomState(0); FS = {'eeg': EEG, 'wrist': WR, 'both': EEG + WR}
    mk = lambda kind: LogisticRegression(C=1.0, max_iter=500) if kind == 'lr' else RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_samples=0.5, n_jobs=2, random_state=0)
    C = [(k, f) for k in ('lr', 'rf') for f in FS]; pred = {c: np.full(len(Z), np.nan) for c in C}; sel = np.full(len(Z), np.nan); ref = sel.copy(); ref2 = sel.copy(); chosen = []
    pid = Z.participant.values; y = Z.y.values
    for p in P:
        te = pid == p; val = rng.choice(P[P != p], 3, replace=False); va = np.isin(pid, val); tr = ~te & ~va; trall = ~te; best = None
        for c in C:
            X = Z[FS[c[1]]].values; a = roc_auc_score(y[va], mk(c[0]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
            if best is None or a > best[0]: best = (a, c)
            pred[c][te] = mk(c[0]).fit(X[trall], y[trall]).predict_proba(X[te])[:, 1]
        sel[te] = pred[best[1]][te]; chosen.append('-'.join(best[1]))
        for r_, cols in ((ref, ['pos']), (ref2, ['pos', 'stime'])): r_[te] = LogisticRegression().fit(Z[cols].values[trall], y[trall]).predict_proba(Z[cols].values[te])[:, 1]
    idx = {p: np.flatnonzero(pid == p) for p in P}
    def res(s):
        r = np.random.RandomState(1); b = []
        for _ in range(2000):
            ii = np.concatenate([idx[p] for p in r.choice(P, len(P))]); b.append(roc_auc_score(y[ii], s[ii]))
        pp = [roc_auc_score(y[idx[p]], s[idx[p]]) for p in P]
        return {'auc': float(roc_auc_score(y, s)), 'ci': [float(x) for x in np.percentile(b, [2.5, 97.5])], 'participants_above_half': int(sum(a > 0.5 for a in pp)), 'n_participants': int(len(P))}
    out = {'n_windows': int(len(Z)), 'n_sessions': int(Z.sid.nunique()), 'selected': res(sel), 'chosen_per_fold': pd.Series(chosen).value_counts().to_dict(),
           'models': {'-'.join(c): res(pred[c]) for c in C}, 'reference_position': res(ref), 'posthoc_reference_session_time': res(ref2),
           'selected_by_task': {t: float(roc_auc_score(y[Z.task.str.startswith(t).values], sel[Z.task.str.startswith(t).values])) for t in ['arithmetix', 'n_back', 'stroop', 'sudoku']}}
    json.dump(out, open(dst, 'w'), indent=1); print(json.dumps({k: out[k] for k in ('n_windows', 'selected', 'reference_position', 'posthoc_reference_session_time', 'selected_by_task')}))

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
