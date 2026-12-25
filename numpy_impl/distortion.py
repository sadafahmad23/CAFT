"""Band-power shift under reduced contact (DISTORTION_RULE.md).
Usage: python distortion.py <universe task windows dir> <fs_windows.pkl> <out.json>"""
import sys, glob, os, json, numpy as np, pandas as pd
E = ['TP9', 'AF7', 'AF8', 'TP10']; BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']

def long(D, ind, ctx):
    rows = []
    for e in E:
        d = pd.DataFrame({'participant': D.participant.values, 'ctx': D[ctx].astype(str).agg('|'.join, axis=1).values + '|' + e, 'q': D[ind + e].values})
        P = np.column_stack([10 ** D[f'{b}_{e}'].values for b in BANDS]); tot = P.sum(1)
        for i, b in enumerate(BANDS): d[b] = D[f'{b}_{e}'].values; d['rel_' + b] = P[:, i] / tot
        rows.append(d)
    L = pd.concat(rows, ignore_index=True).dropna(); L['lv'] = np.where(L.q <= 1.05, 0, np.where(L.q <= 2.5, 1, 2)); return L

def shifts(L):
    out = []
    for (c, p), g in L.groupby(['ctx', 'participant']):
        g0 = g[g.lv == 0]
        if len(g0) < 3: continue
        for lv in (1, 2):
            g1 = g[g.lv == lv]
            if len(g1) < 3: continue
            r = {'participant': p, 'ctx': c, 'lv': lv}
            for b in BANDS:
                r[b] = g1[b].mean() - g0[b].mean(); r['z_' + b] = r[b] / (g0[b].std() + 1e-9); r['rel_' + b] = g1['rel_' + b].mean() - g0['rel_' + b].mean()
            out.append(r)
    return pd.DataFrame(out)

def summ(S, B=2000):
    res = {}; rng = np.random.RandomState(0)
    for lv, nm in ((1, 'intermediate'), (2, 'poor')):
        s = S[S.lv == lv]; P = s.participant.unique(); grp = {p: s[s.participant == p] for p in P}; r = {'n_contexts': int(len(s)), 'n_participants': int(len(P))}
        if len(s) == 0: res[nm] = r; continue
        boots = [pd.concat([grp[p] for p in rng.choice(P, len(P))]) for _ in range(B)]
        for pre in ('', 'z_', 'rel_'):
            for b in BANDS:
                k = pre + b; r[k] = {'median': float(s[k].median()), 'ci': [float(x) for x in np.percentile([x[k].median() for x in boots], [2.5, 97.5])], 'share_positive': float((s[k] > 0).mean())}
        res[nm] = r
    return res

def main(udir, fsp, dst):
    T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(udir, '*Lab*_task_windows.csv'))) if os.path.getsize(f) > 5], ignore_index=True)
    MAIN = [f'{t}_{d}' for t in ['arithmetix', 'n_back', 'stroop', 'sudoku'] for d in ['easy', 'hard']]; T = T[T.task.isin(MAIN)].dropna(subset=['hsi_TP9'])
    F = pd.read_pickle(fsp)
    out = {'universe': summ(shifts(long(T, 'hsi_', ['participant', 'session', 'task']))), 'fatigueset': summ(shifts(long(F, 'fit_', ['participant', 'session'])))}
    json.dump(out, open(dst, 'w'), indent=1)
    for c, v in out.items():
        for lv, r in v.items():
            print(c, lv, 'contexts', r['n_contexts'], 'participants', r['n_participants'])
            if r['n_contexts']:
                for pre in ('', 'z_', 'rel_'): print('   ', pre or 'bel', ' '.join(f"{b} {r[pre + b]['median']:+.3f} ({r[pre + b]['ci'][0]:+.3f},{r[pre + b]['ci'][1]:+.3f}) {100 * r[pre + b]['share_positive']:.0f}%" for b in BANDS))

if __name__ == '__main__': main(*sys.argv[1:4])
