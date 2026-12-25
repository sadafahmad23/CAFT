"""FatigueSet 10 s windows for the second-corpus benchmark (FATIGUESET_RULE.md).
Usage: python fs_windows.py <fatigueset root> <out.pkl> [<second root holding forehead_acc/gyro, jaw clenches>]"""
import sys, os, numpy as np, pandas as pd
E = ['TP9', 'AF7', 'AF8', 'TP10']; FS = 256.0; BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}

def bandpowers(x):
    x = x[np.isfinite(x)]
    if len(x) < 1024: return [np.nan] * 5
    n = 512; segs = [x[i:i + n] for i in range(0, len(x) - n + 1, n // 2)]; w = np.hanning(n)
    P = np.mean([np.abs(np.fft.rfft((s - s.mean()) * w)) ** 2 for s in segs], 0) / (FS * (w ** 2).sum()); f = np.fft.rfftfreq(n, 1 / FS)
    return [float(np.log10(P[(f >= lo) & (f < hi)].mean() + 1e-12)) for lo, hi in BANDS.values()]

def rd(roots, p, s, name):
    for r in roots:
        f = os.path.join(r, p, s, name)
        if os.path.exists(f) and os.path.getsize(f) > 40:
            d = pd.read_csv(f, low_memory=False)
            if 'timestamp' in d:
                for c in d.columns: d[c] = pd.to_numeric(d[c], errors='coerce')
            return d.dropna(subset=['timestamp']) if 'timestamp' in d else d
    return None

def feats(t0, t1, eeg, fit, blink, jaw, acc, gyro, trials):
    r = {}; a, b = np.searchsorted(eeg.timestamp.values, [t0, t1]); X = eeg.iloc[a:b]
    for e in E:
        x = X[e].to_numpy(float); r['sd_' + e] = float(np.nanstd(x)) if len(x) > 10 else np.nan
        for nm, v in zip(BANDS, bandpowers(x)): r[f'{nm}_{e}'] = v
    a, b = np.searchsorted(fit.timestamp.values, [t0, t1]); F = fit.iloc[a:b]
    for e in E: r['fit_' + e] = float(F[e].mean()) if len(F) else np.nan
    r['q_mean'] = float(np.nanmean([r['fit_' + e] for e in E])) if len(F) else np.nan; r['q_max'] = float(np.nanmax([r['fit_' + e] for e in E])) if len(F) else np.nan
    for nm, d in (('blinks', blink), ('clenches', jaw)):
        r[nm] = int(((d.timestamp >= t0) & (d.timestamp < t1)).sum()) if d is not None else 0
    for nm, d, c in (('acc', acc, ['ax', 'ay', 'az']), ('gyro', gyro, ['gx', 'gy', 'gz'])):
        if d is None: r[nm + '_sd'] = r[nm + '_mean'] = np.nan; continue
        a, b = np.searchsorted(d.timestamp.values, [t0, t1]); m = np.sqrt((d.iloc[a:b][c].to_numpy(float) ** 2).sum(1))
        r[nm + '_sd'] = float(m.std()) if len(m) > 5 else np.nan; r[nm + '_mean'] = float(m.mean()) if len(m) > 5 else np.nan
    if trials is not None:
        T = trials[(trials.t >= t0) & (trials.t < t1)]; r['n_trials'] = int(len(T)); rt = pd.to_numeric(T.responseTime, errors='coerce')
        r['rt_mean'] = float(rt.mean()) if rt.notna().any() else np.nan; r['correct'] = float(T.isCorrectResponse.mean()) if len(T) else np.nan
        r['task_nback'] = float((T.task == 'nback').mean()) if len(T) else np.nan
    return r

def main(roots, out):
    rows = []
    for p in [f'{i:02d}' for i in range(1, 13)]:
        for s in ['01', '02', '03']:
            eeg = rd(roots, p, s, 'forehead_eeg_raw.csv'); fit = rd(roots, p, s, 'muse_device_fit.csv'); mk = rd(roots, p, s, 'exp_markers.csv')
            if eeg is None or fit is None or mk is None: print('skip', p, s); continue
            eeg = eeg.sort_values('timestamp'); fit = fit.sort_values('timestamp'); t_exp = float(mk.loc[mk.eventMarker == 'start_experiment', 'utcTime'].iloc[0])
            blink = rd(roots, p, s, 'muse_blinks.csv'); jaw = rd(roots, p, s, 'muse_jaw_clenches.csv'); acc = rd(roots, p, s, 'forehead_acc.csv'); gyro = rd(roots, p, s, 'forehead_gyro.csv')
            acc = acc.sort_values('timestamp') if acc is not None else None; gyro = gyro.sort_values('timestamp') if gyro is not None else None
            crt = rd(roots, p, s, 'exp_crt.csv'); nb = rd(roots, p, s, 'exp_nback.csv'); fat = rd(roots, p, s, 'exp_fatigue.csv')
            tr = pd.concat([crt.assign(task='crt', tend=crt.trialStartTime + 3), nb.assign(task='nback', tend=nb.trialEndTime)], ignore_index=True)
            tr['t'] = t_exp + 1000 * tr.trialStartTime; tr['te'] = t_exp + 1000 * tr.tend
            for blk, g in tr.groupby('measurementBlock'):
                a, b = g.t.min(), g.te.max(); k = 0
                while a + 10000 * (k + 1) <= b + 1:
                    r = feats(a + 10000 * k, a + 10000 * (k + 1), eeg, fit, blink, jaw, acc, gyro, g)
                    r.update(participant=p, session=s, block=int(blk), k=k, kind='task', mental=float(fat.mentalFatigueScore.iloc[int(blk)]) if fat is not None and len(fat) > blk else np.nan, physical=float(fat.physicalFatigueScore.iloc[int(blk)]) if fat is not None and len(fat) > blk else np.nan); rows.append(r); k += 1
            a0, b0 = eeg.timestamp.iloc[0], eeg.timestamp.iloc[-1]
            for k in range(int((b0 - a0) // 10000)):
                r = feats(a0 + 10000 * k, a0 + 10000 * (k + 1), eeg, fit, blink, jaw, acc, gyro, None); r.update(participant=p, session=s, block=-1, k=k, kind='pool'); rows.append(r)
            print(p, s, 'ok', flush=True)
    D = pd.DataFrame(rows); D.to_pickle(out); print(D.groupby('kind').size().to_dict(), D[D.kind == 'task'].groupby('block').size().to_dict())

if __name__ == '__main__': main([sys.argv[1]] + sys.argv[3:], sys.argv[2])
