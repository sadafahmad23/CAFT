"""Further signal-quality references (QUALITY_REFS_RULE.md).
Usage: quality_refs.py cogbeacon <eeg_root> <rounds.pkl> <out.pkl> | quality_refs.py fatigueset <root> <out.pkl> [<root holding muse_device_fit.csv>] | quality_refs.py summarise <out.json> <name=pkl> [...]"""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr, binomtest
E = ['TP9', 'AF7', 'AF8', 'TP10']; REFS = ['sd', 'mad', 'outlier', 'clip', 'flat', 'dvar', 'sent']

def refs(x, fs):
    x = x[np.isfinite(x)]
    if len(x) < 100: return None
    med = np.median(x); d = np.diff(x); P = np.abs(np.fft.rfft(x - x.mean())) ** 2; f = np.fft.rfftfreq(len(x), 1 / fs); p = P[(f >= 1) & (f <= 45)]; p = p / (p.sum() + 1e-12)
    return dict(sd=float(x.std()), mad=float(1.4826 * np.median(np.abs(x - med))), outlier=float((np.abs(x - med) > 100).mean()), clip=float(((x <= 1) | (x >= 1682)).mean()),
                flat=float((d == 0).mean()), dvar=float(np.log10(d.var() + 1e-9)), sent=float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))) if len(p) > 1 else np.nan)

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
                try: v = [float(z) for z in p[1:]]
                except ValueError: continue
                if p[0] == 'eeg': raw.append(v)
                elif p[0] == 'h': h.append(v)
            if len(raw) < 100 or not h: continue
            raw = np.array(raw); h = np.array(h).mean(0)
            for e in range(4):
                r = refs(raw[:, e], 220.0)
                if r: r.update(session=sess, pid=pid.get(sess, sess), unit=rnd, electrode=E[e], q=float(h[e])); rows.append(r)
    pd.DataFrame(rows).to_pickle(out); print('cogbeacon', len(rows))

def fatigueset(root, out, fitroot=None):
    rows = []
    for p in sorted(z for z in os.listdir(root) if z.isdigit()):
        for s in sorted(os.listdir(os.path.join(root, p))):
            rp = os.path.join(root, p, s, 'forehead_eeg_raw.csv'); fp = os.path.join(fitroot or root, p, s, 'muse_device_fit.csv')
            if not (os.path.exists(rp) and os.path.getsize(rp) > 1000 and os.path.exists(fp)): continue
            fit = pd.read_csv(fp, low_memory=False); raw = pd.read_csv(rp, low_memory=False)
            for d_ in (fit, raw):
                for c in ['timestamp'] + E: d_[c] = pd.to_numeric(d_[c], errors='coerce')
            fit = fit.dropna(subset=['timestamp']); raw = raw.dropna(subset=['timestamp']); fw = fit.groupby(fit.timestamp // 10000)[E].mean()
            for wi, g in raw.groupby(raw.timestamp // 10000):
                if wi not in fw.index or len(g) < 500: continue
                for e in E:
                    r = refs(g[e].to_numpy(float), 256.0)
                    if r and np.isfinite(fw.loc[wi, e]): r.update(session=f'{p}_{s}', pid=p, unit=int(wi), electrode=e, q=float(fw.loc[wi, e])); rows.append(r)
            print(p, s, flush=True)
    pd.DataFrame(rows).to_pickle(out); print('fatigueset', len(rows))

def summarise(dst, *pairs):
    out = {}
    for pr in pairs:
        name, path = pr.split('='); D = pd.read_pickle(path); D['lv'] = np.where(D.q <= 1.05, 0, np.where(D.q <= 2.5, 1, 2)); res = {'n_units': int(len(D)), 'n_recordings': int(D.session.nunique())}
        for ref in REFS:
            rows = []
            for (s, e), g in D.groupby(['session', 'electrode']):
                if (g.lv == 0).sum() >= 5 and (g.lv > 0).sum() >= 5 and g[ref].nunique() > 1:
                    r = spearmanr(g.q, g[ref]).correlation
                    if np.isfinite(r): rows.append((s, r))
            sv = pd.DataFrame(rows, columns=['s', 'r']).groupby('s').r.median() if rows else pd.Series(dtype=float); n = len(sv); pos = int((sv > 0).sum())
            res[ref] = {'n': n, 'positive': pos, 'negative': int((sv < 0).sum()), 'median_rho': float(sv.median()) if n else None, 'sign_p': float(binomtest(pos, n, 0.5).pvalue) if n else None,
                        'median_by_level': [float(D.loc[D.lv == l, ref].median()) if (D.lv == l).any() else None for l in (0, 1, 2)], 'mean_by_level': [float(D.loc[D.lv == l, ref].mean()) if (D.lv == l).any() else None for l in (0, 1, 2)]}
        out[name] = res
    json.dump(out, open(dst, 'w'), indent=1)
    for k, v in out.items():
        print(k, v['n_units'], v['n_recordings'])
        for ref in REFS: r = v[ref]; print(f"   {ref:8s} {r['positive']}/{r['n']} rho {r['median_rho']:.2f} p {r['sign_p']:.1e} med {[None if x is None else round(x, 4) for x in r['median_by_level']]} mean {[None if x is None else round(x, 4) for x in r['mean_by_level']]}")

if __name__ == '__main__': {'cogbeacon': cogbeacon, 'fatigueset': fatigueset, 'summarise': summarise}[sys.argv[1]](*sys.argv[2:])
