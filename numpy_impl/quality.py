"""Characterization of the device-reported contact indicator (MEASUREMENT_RULE.md).
Usage: quality.py cogbeacon <eeg_root> <rounds.pkl> <out.json>   |   quality.py fatigueset <root> <out.json>"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from scipy import stats
LEV = ['good', 'intermediate', 'poor']
def level(v): return np.where(v <= 1.05, 0, np.where(v <= 2.5, 1, 2))
def kappa(a, b):
    po = np.mean(a == b); pe = sum(np.mean(a == k) * np.mean(b == k) for k in range(3)); return (po - pe) / (1 - pe) if pe < 1 else np.nan
def boot_ratio(d, col, pid, B=2000, seed=0):
    """median of `col` at each level, ratios to the good level, participant-cluster bootstrap."""
    rng = np.random.RandomState(seed); pids = sorted(d[pid].unique()); by = {p: d[d[pid] == p] for p in pids}
    med = lambda x: [float(x.loc[x.lev == k, col].median()) if (x.lev == k).any() else np.nan for k in range(3)]
    m = med(d); r = np.full((B, 2), np.nan)
    for b in range(B):
        s = pd.concat([by[p] for p in rng.choice(pids, len(pids), replace=True)]); mm = med(s)
        r[b] = [mm[1] / mm[0], mm[2] / mm[0]]
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return dict(median=m, n=[int((d.lev == k).sum()) for k in range(3)], ratio_intermediate=m[1] / m[0], ratio_intermediate_ci=ci(r[:, 0]),
                ratio_poor=m[2] / m[0], ratio_poor_ci=ci(r[:, 1]))
def within(d, key, x, y):
    rs = []
    for _, g in d.groupby(key):
        g = g.dropna(subset=[x, y])
        if g[x].nunique() > 3 and g[y].nunique() > 3:
            r = stats.spearmanr(g[x], g[y]).correlation
            if np.isfinite(r): rs.append(r)
    rs = np.array(rs)
    return dict(n_sessions=int(len(rs)), n_positive=int((rs > 0).sum()), median_rho=float(np.median(rs)) if len(rs) else None,
                wilcoxon_p=float(stats.wilcoxon(rs).pvalue) if len(rs) > 5 else None), rs

def cogbeacon(root, rounds_pkl, out):
    meta = pd.read_pickle(rounds_pkl)[['session_id', 'participant_id']].drop_duplicates(); pid = dict(zip(meta.session_id, meta.participant_id)); rows = []
    for sess in sorted(os.listdir(root)):
        for fn in os.listdir(os.path.join(root, sess)):
            try: rnd = int(fn.split('_')[-1])
            except ValueError: continue
            raw, h = [], []
            for line in open(os.path.join(root, sess, fn)):
                p = line.split()
                if len(p) != 5: continue
                try: v = [float(x) for x in p[1:]]
                except ValueError: continue
                if p[0] == 'eeg': raw.append(v)
                elif p[0] == 'h': h.append(v)
            if len(raw) < 50 or not h: continue
            raw = np.array(raw); h = np.array(h).mean(0)
            for e in range(4):
                x = raw[:, e]; rows.append(dict(session=sess, pid=pid.get(sess, sess), round=rnd, electrode=e + 1, contact=h[e], sd=x.std(),
                                                 mad=1.4826 * np.median(np.abs(x - np.median(x)))))
    d = pd.DataFrame(rows); d['lev'] = level(d.contact.values); d.to_pickle(os.path.join(os.path.dirname(out), 'cogbeacon_round_electrode.pkl'))
    res = dict(n_round_electrodes=int(len(d)), n_sessions=int(d.session.nunique()), n_participants=int(d.pid.nunique()), A1={}, A1_mad={}, A2={}, A2_mad={})
    for e in range(1, 5):
        de = d[d.electrode == e]
        res['A1'][e] = boot_ratio(de, 'sd', 'pid'); res['A1_mad'][e] = boot_ratio(de, 'mad', 'pid', B=500)
        res['A2'][e] = within(de, 'session', 'contact', 'sd')[0]; res['A2_mad'][e] = within(de, 'session', 'contact', 'mad')[0]
    res['A1']['all'] = boot_ratio(d, 'sd', 'pid'); res['A2']['all'] = within(d.groupby(['session', 'round'], as_index=False).agg(contact=('contact', 'mean'), sd=('sd', 'mean')), 'session', 'contact', 'sd')[0]
    w = d.pivot_table(index=['session', 'round'], columns='electrode', values='lev').dropna().astype(int)
    res['A3'] = dict(share_rounds_all_same_level=float((w.nunique(axis=1) == 1).mean()),
                     mean_pairwise_kappa=float(np.mean([kappa(w[a].values, w[b].values) for a, b in itertools.combinations(range(1, 5), 2)])),
                     pairwise_kappa={f'{a}-{b}': float(kappa(w[a].values, w[b].values)) for a, b in itertools.combinations(range(1, 5), 2)},
                     share_rounds_by_level={e: [float((d[d.electrode == e].lev == k).mean()) for k in range(3)] for e in range(1, 5)})
    ch = []
    for e in range(1, 5):
        for _, g in d[d.electrode == e].sort_values('round').groupby('session'):
            l = g.lev.values; ch.append((l[1:] != l[:-1]).mean() if len(l) > 1 else np.nan)
    res['A3']['share_consecutive_rounds_level_change'] = float(np.nanmean(ch))
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1)[:3500])

def fatigueset(root, out):
    rows = []; E = ['TP9', 'AF7', 'AF8', 'TP10']
    for p in sorted(x for x in os.listdir(root) if x.isdigit()):
        for s in sorted(os.listdir(os.path.join(root, p))):
            dd = os.path.join(root, p, s)
            try:
                fit = pd.read_csv(os.path.join(dd, 'muse_device_fit.csv')); bands = [pd.read_csv(os.path.join(dd, f'forehead_eeg_{b}_abs.csv')) for b in ('alpha', 'beta', 'delta', 'gamma', 'theta')]
            except Exception as ex: print('skip', p, s, ex); continue
            for df_ in [fit] + bands:
                for c in E: df_[c] = pd.to_numeric(df_[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
            t0 = fit.timestamp.min(); fit['w'] = ((fit.timestamp - t0) // 10000).astype(int)
            n = min(len(b) for b in bands); bp = np.nanmean(np.stack([b[E].values[:n] for b in bands]), 0) if n else None
            anynan = np.any(np.stack([np.isnan(b[E].values[:n]) for b in bands]), 0); bw = ((bands[0].timestamp.values[:n] - t0) // 10000).astype(int)
            fw = fit.groupby('w')[E].mean()
            for wi in np.unique(bw):
                if wi not in fw.index: continue
                m = bw == wi
                for j, e in enumerate(E):
                    x = bp[m, j]; x = x[~anynan[m, j]]; f = fw.loc[wi, e]
                    if not np.isfinite(f): continue
                    rows.append(dict(session=f'{p}_{s}', pid=p, electrode=e, fit=f, n_valid=int(len(x)), n_tot=int(m.sum()), q=float(np.std(x)) if len(x) >= 50 else np.nan,
                                     power=float(np.mean(x)) if len(x) >= 50 else np.nan))
    d = pd.DataFrame(rows); d['lev'] = level(d.fit.values); d.to_pickle(os.path.join(os.path.dirname(out), 'fatigueset_window_electrode.pkl'))
    res = dict(n_window_electrodes=int(len(d)), n_sessions=int(d.session.nunique()), n_participants=int(d.pid.nunique()), B1_per_electrode={}, B2={}, missing_share={})
    per = []
    for e in E:
        de = d[d.electrode == e]; r, rs = within(de, 'session', 'fit', 'q'); res['B1_per_electrode'][e] = r
        res['B2'][e] = boot_ratio(de.dropna(subset=['q']), 'q', 'pid', B=1000)
        res['missing_share'][e] = [float(1 - de[de.lev == k].n_valid.sum() / max(de[de.lev == k].n_tot.sum(), 1)) for k in range(3)]
        for sname, g in de.groupby('session'):
            g = g.dropna(subset=['q'])
            if g.fit.nunique() > 3 and g.q.nunique() > 3:
                rr = stats.spearmanr(g.fit, g.q).correlation
                if np.isfinite(rr): per.append((sname, rr))
    sv = pd.DataFrame(per, columns=['session', 'rho']).groupby('session').rho.mean().values
    res['B1'] = dict(n_sessions=int(len(sv)), n_positive=int((sv > 0).sum()), median_rho=float(np.median(sv)), wilcoxon_p=float(stats.wilcoxon(sv).pvalue))
    res['B2']['all'] = boot_ratio(d.dropna(subset=['q']), 'q', 'pid', B=1000); res['level_share'] = [float((d.lev == k).mean()) for k in range(3)]
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1)[:3500])



def fatigueset_raw(root, rawroot, out):
    """B3: raw-waveform replication (addendum to MEASUREMENT_RULE.md)."""
    rows = []; E = ['TP9', 'AF7', 'AF8', 'TP10']
    for p in sorted(x for x in os.listdir(root) if x.isdigit()):
        for s in sorted(os.listdir(os.path.join(root, p))):
            rp = os.path.join(rawroot, p, s, 'forehead_eeg_raw.csv')
            if not os.path.exists(rp) or os.path.getsize(rp) < 1000: print('no raw', p, s); continue
            fit = pd.read_csv(os.path.join(root, p, s, 'muse_device_fit.csv')); raw = pd.read_csv(rp)
            for df_ in (fit, raw):
                for c in E: df_[c] = pd.to_numeric(df_[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
            fit['w'] = fit.timestamp // 10000; raw['w'] = raw.timestamp // 10000
            fw = fit.groupby('w')[E].mean(); g = raw.groupby('w')[E]; sd = g.std(ddof=0); n = g.count()
            mad = g.agg(lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))))
            for wi in sd.index.intersection(fw.index):
                for e in E:
                    if n.loc[wi, e] >= 500 and np.isfinite(fw.loc[wi, e]):
                        rows.append(dict(session=f'{p}_{s}', pid=p, electrode=e, fit=fw.loc[wi, e], sd=sd.loc[wi, e], mad=mad.loc[wi, e]))
    d = pd.DataFrame(rows); d['lev'] = level(d.fit.values); d.to_pickle(os.path.join(os.path.dirname(out), 'fatigueset_raw_window_electrode.pkl'))
    res = dict(n_window_electrodes=int(len(d)), n_sessions=int(d.session.nunique()), n_participants=int(d.pid.nunique()), B3_per_electrode={}, B3_levels={}, B3_levels_mad={})
    per = []
    for e in E:
        de = d[d.electrode == e]; res['B3_per_electrode'][e] = within(de, 'session', 'fit', 'sd')[0]
        res['B3_levels'][e] = boot_ratio(de, 'sd', 'pid', B=1000); res['B3_levels_mad'][e] = boot_ratio(de, 'mad', 'pid', B=300)
        for sname, g in de.groupby('session'):
            if g.fit.nunique() > 3 and g.sd.nunique() > 3:
                rr = stats.spearmanr(g.fit, g.sd).correlation
                if np.isfinite(rr): per.append((sname, rr))
    sv = pd.DataFrame(per, columns=['session', 'rho']).groupby('session').rho.mean().values
    res['B3'] = dict(n_sessions=int(len(sv)), n_positive=int((sv > 0).sum()), median_rho=float(np.median(sv)), wilcoxon_p=float(stats.wilcoxon(sv).pvalue))
    res['B3_levels']['all'] = boot_ratio(d, 'sd', 'pid', B=1000); res['level_share'] = [float((d.lev == k).mean()) for k in range(3)]
    json.dump(res, open(out, 'w'), indent=1)
    f = lambda x: [round(v, 2) if v == v else None for v in x]
    print('B3', res['B3'])
    for e in E: print(e, res['B3_per_electrode'][e])
    for e, a in res['B3_levels'].items(): print(e, 'n', a['n'], 'median SD', f(a['median']), 'interm/good', round(a['ratio_intermediate'], 2), f(a['ratio_intermediate_ci']), 'poor/good', round(a['ratio_poor'], 2), f(a['ratio_poor_ci']))


if __name__ == '__main__':
    {'cogbeacon': cogbeacon, 'fatigueset': fatigueset, 'fatigueset_raw': fatigueset_raw}[sys.argv[1]](*sys.argv[2:])
