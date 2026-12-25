"""Indicator-ablation analyses that need no training (INDICATOR_ABLATIONS_RULE.md, C4, C5, C8). Usage: indicator_ablations_light.py <out.json>"""
import sys, os, json, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S
from scipy.stats import rankdata, spearmanr, binomtest
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP; W = os.environ.get('CAFT_WORK', './work'); res = {}
# ---- C4 participant-level inference
res['C4'] = {}
for corpus in ('cogbeacon', 'fatigueset', 'universe'):
    q = pd.read_pickle(f'{W}/quality/q2_{corpus}.pkl'); q['lvl'] = np.where(q.q <= 1.05, 0, 1); sess = {}
    for (s, e), g in q.groupby(['session', 'electrode']):
        if (g.lvl == 0).sum() >= 5 and (g.lvl == 1).sum() >= 5:
            r = spearmanr(g.q, g.sd).correlation
            if np.isfinite(r): sess.setdefault(s, []).append(r)
    sv = {s: float(np.median(v)) for s, v in sess.items()}; pmap = q.drop_duplicates('session').set_index('session').pid.astype(str).to_dict(); part = {}
    for s, v in sv.items(): part.setdefault(pmap[s], []).append(v)
    pv = np.array([np.median(v) for v in part.values()]); pos = int((pv > 0).sum())
    res['C4'][corpus] = {'sessions': len(sv), 'sessions_positive': int(sum(v > 0 for v in sv.values())), 'participants': len(pv), 'participants_positive': pos, 'median_rho': float(np.median(pv)), 'min_rho': float(pv.min()), 'sign_p': float(binomtest(pos, len(pv), 0.5).pvalue)}
# ---- shared for C5 / C8
win = N.load_windows(); y = win['y'].astype(int); pid = win['pid']; pids = sorted(set(pid)); by = {p: np.where(pid == p)[0] for p in pids}; conds = list(S.conditions()); D1 = [i for i, c in enumerate(conds) if c[0] == 'D1']
rng = np.random.RandomState(0); BOOT = [np.concatenate([by[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]; BOOT = [ix for ix in BOOT if 0 < y[ix].sum() < len(ix)]; al = np.arange(len(y))
def auc(p, yy):
    n1 = yy.sum(); return float((rankdata(p)[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1)))
def load(name, root='benchmark', want_cut=False):
    seeds = [s for s in range(42, 52) if os.path.exists(f'{OUT}/{root}/{name}/seed{s}')]; a = np.zeros((len(conds), len(y))); cut = np.zeros(len(y))
    for s in seeds:
        for p in pids:
            z = np.load(f'{OUT}/{root}/{name}/seed{s}/{p}.npz'); a[:, z['idx']] += z['probs'][:len(conds)] / len(seeds); cut[z['idx']] += float(z['cutoff']) / len(seeds) if 'cutoff' in z.files else 0
    return (a, cut) if want_cut else a
def summ(fn):
    b = np.array([fn(ix) for ix in BOOT]); return [float(fn(al))] + np.percentile(b, [2.5, 97.5]).tolist()
# ---- C5 deterministic quality-weighted late fusion
U = {m: load(f'rf_{m}') for m in ('eeg', 'facial', 'perf')}; Wt = {m: np.ones((len(conds), len(y))) for m in ('eeg', 'facial')}
for k, p in enumerate(pids):
    te = by[p]; pool = [q_ for q_ in pids if q_ != p]; thr = {'eeg': [], 'facial': []}
    for s in [42, 43, 44, 45, 46]:
        val_p = RB.split_val(pool, s * 1000 + k, HP['n_val']); tr = np.where(np.isin(pid, [q_ for q_ in pool if q_ not in val_p]))[0]; P = S.pools(win, tr)
        e = win['X']['eeg'][tr].reshape(-1, 36)[:, 10]; f = win['X']['facial'][tr].reshape(-1, 3)[:, 2]; thr['eeg'].append(np.quantile(e, 0.9)); thr['facial'].append(np.quantile(f, 0.1))
        if s == 42: P42 = P
    te_x, te_q, _ = N.sub(win, te)
    for c, (typ, mod, r, dr) in enumerate(conds):
        if typ == 'clean': qd = te_q
        else: _, qd = S.degrade(te_x, te_q, mod, r, typ, P42, np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr))
        Wt['eeg'][c, te] = 1 - (qd[:, :, 0] >= np.mean(thr['eeg'])).mean(1); Wt['facial'][c, te] = 1 - (qd[:, :, 2] <= np.mean(thr['facial'])).mean(1)
LF = {'equal': (U['eeg'] + U['facial'] + U['perf']) / 3, 'weighted': (Wt['eeg'] * U['eeg'] + Wt['facial'] * U['facial'] + U['perf']) / (Wt['eeg'] + Wt['facial'] + 1)}
CA = load('caft_qa'); M = dict(LF, caft_qa=CA, rf_perf=U['perf'])
f_clean = lambda a: (lambda ix: auc(a[0, ix], y[ix])); f_real = lambda a: (lambda ix: float(np.mean([auc(a[c, ix], y[ix]) for c in D1[::2]])))
res['C5'] = {'mean_weight_clean': {m: float(Wt[m][0].mean()) for m in Wt}, 'mean_weight_real_full': {m: float(np.mean([Wt[m][c].mean() for c in D1 if conds[c][1] == m and conds[c][2] == 1.0])) for m in Wt}}
for nm, a in M.items(): res['C5'][nm] = {'clean': summ(f_clean(a)), 'real': summ(f_real(a))}
for a_, b_ in (('weighted', 'equal'), ('caft_qa', 'weighted'), ('caft_qa', 'equal')):
    res['C5'][f'{a_} - {b_}'] = {'clean': summ(lambda ix: f_clean(M[a_])(ix) - f_clean(M[b_])(ix)), 'real': summ(lambda ix: f_real(M[a_])(ix) - f_real(M[b_])(ix))}
# ---- C8 intervals for threshold metrics, PR-AUC, Brier (clean)
def prauc(p, yy):
    o = np.argsort(-p, kind='stable'); tp = np.cumsum(yy[o]); prec = tp / np.arange(1, len(yy) + 1); return float((prec * yy[o]).sum() / yy.sum())
res['C8'] = {'metrics': {}}
for nm in ('caft_qa', 'caft', 'rf_perf'):
    a, cut = load(nm, want_cut=True); p = a[0]; d = (p >= cut).astype(int)
    def mets(ix):
        yy, dd, pp = y[ix], d[ix], p[ix]; tp = ((dd == 1) & (yy == 1)).sum(); fp = ((dd == 1) & (yy == 0)).sum(); fn = ((dd == 0) & (yy == 1)).sum(); tn = ((dd == 0) & (yy == 0)).sum()
        return [prauc(pp, yy), 2 * tp / max(2 * tp + fp + fn, 1), tp / max(tp + fn, 1), tn / max(tn + fp, 1), float(np.mean((pp - yy) ** 2))]
    b = np.array([mets(ix) for ix in BOOT]); pt = mets(al); lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    res['C8']['metrics'][nm] = {k: [float(pt[i]), float(lo[i]), float(hi[i])] for i, k in enumerate(['pr_auc', 'f1', 'sensitivity', 'specificity', 'brier'])}
# raw contact of pool rounds; share of post-report rounds in the pools (all rounds of the 34 design sessions)
df = pd.read_pickle(f'{W}/rounds.pkl'); import design as D
dfn = D.causal_normalize(df, ['eeg_h_mean', 'facial_n_frames']); des = pd.read_csv(f'{OUT}/design.csv'); ds = dfn[dfn.session_id.isin(set(des.session_id))].copy(); raw = df.loc[ds.index]
pe = ds.eeg_h_mean >= ds.eeg_h_mean.quantile(0.9); pf = ds.facial_n_frames <= ds.facial_n_frames.quantile(0.1)
first = raw[raw.press_count > 0].groupby('session_id')['round'].min() if 'press_count' in raw else None
post = raw['round'] > raw.session_id.map(first)
res['C8']['pools'] = {'eeg_pool_rounds': int(pe.sum()), 'eeg_pool_raw_contact_median': float(raw.eeg_h_mean[pe].median()), 'eeg_pool_share_raw_contact_above_1': float((raw.eeg_h_mean[pe] > 1.0).mean()), 'eeg_pool_share_raw_contact_at_least_2': float((raw.eeg_h_mean[pe] >= 2.0).mean()),
                    'all_rounds_share_raw_contact_above_1': float((raw.eeg_h_mean > 1.0).mean()), 'eeg_pool_share_post_report': float(post[pe].mean()), 'facial_pool_share_post_report': float(post[pf].mean()), 'all_rounds_share_post_report': float(post.mean())}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
