"""Contact indicator against raw EEG variability on UNIVERSE (10 s windows written by universe_extract.py from the raw
Muse.csv recordings). Usage: python universe_quality.py <dir with *_session_windows.csv> <out.json>
Levels from the window mean of the indicator: good <= 1.05, intermediate <= 2.5, poor > 2.5 (as on CogBeacon)."""
import sys, glob, os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest
E = ['TP9', 'AF7', 'AF8', 'TP10']; B = 2000

def kappa(a, b):
    c = pd.crosstab(a, b).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0).to_numpy(float); n = c.sum()
    po = np.trace(c) / n; pe = (c.sum(0) * c.sum(1)).sum() / n ** 2; return float((po - pe) / (1 - pe))

def block(D, seed=0):
    out = {'n_recordings': int(D.sid.nunique()), 'n_participants': int(D.participant.nunique()), 'n_windows': int(len(D)), 'hours': float(len(D) / 360),
           'share_windows_not_good': float((D[['lv_' + e for e in E]].max(1) > 0).mean())}
    rows = [(sid, e, spearmanr(g['hsi_' + e], g['sd_' + e]).correlation) for sid, g in D.groupby('sid') for e in E if (g['lv_' + e] == 0).sum() >= 5 and (g['lv_' + e] > 0).sum() >= 5]
    R = pd.DataFrame(rows, columns=['sid', 'e', 'rho']); sv = R.groupby('sid').rho.median()
    out['B3'] = {'n_sessions': int(len(sv)), 'n_positive': int((sv > 0).sum()), 'median_rho': float(sv.median()), 'sign_p': float(binomtest(int((sv > 0).sum()), len(sv), 0.5).pvalue), 'wilcoxon_p': float(wilcoxon(sv).pvalue)}
    out['B3_per_electrode'] = {e: {'n_sessions': int(len(r)), 'n_positive': int((r > 0).sum()), 'median_rho': float(r.median()), 'wilcoxon_p': float(wilcoxon(r).pvalue)} for e, r in ((e, R[R.e == e].rho) for e in E)}
    P = D.participant.unique(); rng = np.random.RandomState(seed)
    A = {p: {(e, l): g.loc[g['lv_' + e] == l, 'sd_' + e].values for e in E for l in (0, 1, 2)} for p, g in D.groupby('participant')}
    def med(ps, es): return [float(np.median(np.concatenate([A[p][(e, l)] for p in ps for e in es]))) if sum(len(A[p][(e, l)]) for p in ps for e in es) else np.nan for l in (0, 1, 2)]
    out['B3_levels'] = {}
    for es, nm in [(E, 'all')] + [([e], e) for e in E]:
        m = med(P, es); b = np.array([med(rng.choice(P, len(P)), es) for _ in range(B)])
        out['B3_levels'][nm] = {'median': m, 'n': [int(sum((D['lv_' + e] == l).sum() for e in es)) for l in (0, 1, 2)], 'ratio_intermediate': m[1] / m[0], 'ratio_intermediate_ci': [float(x) for x in np.nanpercentile(b[:, 1] / b[:, 0], [2.5, 97.5])],
                                 'ratio_poor': m[2] / m[0], 'ratio_poor_ci': [float(x) for x in np.nanpercentile(b[:, 2] / b[:, 0], [2.5, 97.5])]}
    out['share_windows_all_same_level'] = float((D[['lv_' + e for e in E]].nunique(1) == 1).mean())
    out['pairwise_kappa'] = {f'{a}-{b}': kappa(D['lv_' + a], D['lv_' + b]) for i, a in enumerate(E) for b in E[i + 1:]}
    out['share_consecutive_windows_level_change'] = float(pd.concat([g[['lv_' + e for e in E]].diff().abs().sum(axis=1).iloc[1:] > 0 for _, g in D.groupby('sid')]).mean())
    return out

def main(src, dst):
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(src, '*_session_windows.csv'))) if os.path.getsize(f) > 5], ignore_index=True)
    S['sid'] = S.participant + '_' + S.session; S['kind'] = np.where(S.session.str.startswith('Lab'), 'lab', 'wild'); S = S.dropna(subset=['hsi_' + e for e in E])
    for e in E: S['lv_' + e] = np.where(S['hsi_' + e] <= 1.05, 0, np.where(S['hsi_' + e] <= 2.5, 1, 2))
    out = {'all': block(S), 'lab': block(S[S.kind == 'lab']), 'wild': block(S[S.kind == 'wild'])}
    json.dump(out, open(dst, 'w'), indent=1)
    for k, v in out.items(): print(k, v['n_recordings'], v['n_windows'], v['B3'], [round(x, 1) for x in v['B3_levels']['all']['median']], round(v['B3_levels']['all']['ratio_poor'], 1), [round(x, 1) for x in v['B3_levels']['all']['ratio_poor_ci']])
    print(out['all']['pairwise_kappa'], out['all']['share_windows_all_same_level'], out['all']['share_consecutive_windows_level_change'])

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
