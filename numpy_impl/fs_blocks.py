"""FatigueSet feasibility: one row per measurement block (survey + CRT + N-back), 12 participants x 3 sessions x 3 blocks."""
import os, sys, glob, numpy as np, pandas as pd
ROOT = sys.argv[1]; rows = []
def rd(p):
    if not (os.path.exists(p) and os.path.getsize(p) > 0): return pd.DataFrame()
    d = pd.read_csv(p, low_memory=False)
    if 'timestamp' in d: d['timestamp'] = pd.to_numeric(d['timestamp'], errors='coerce'); d = d.dropna(subset=['timestamp'])
    return d
for sdir in sorted(glob.glob(f'{ROOT}/*/*/')):
    pid, ses = sdir.rstrip('/').split('/')[-2:]
    mk = rd(sdir + 'exp_markers.csv'); t0 = float(mk.loc[mk.eventMarker == 'start_experiment', 'utcTime'].iloc[0])
    fat = rd(sdir + 'exp_fatigue.csv'); crt = rd(sdir + 'exp_crt.csv'); nb = rd(sdir + 'exp_nback.csv')
    S = {k: rd(sdir + f'{k}.csv') for k in ['forehead_eeg_alpha_abs', 'forehead_eeg_beta_abs', 'forehead_eeg_delta_abs', 'forehead_eeg_gamma_abs', 'forehead_eeg_theta_abs',
                                              'forehead_acc', 'forehead_gyro', 'muse_blinks', 'muse_jaw_clenches', 'muse_device_fit', 'muse_device_touch', 'wrist_eda', 'wrist_hr', 'wrist_skin_temperature']}
    for m in sorted(fat.measurementNumber.unique()):
        c = crt[crt.measurementBlock == m]; n = nb[nb.measurementBlock == m]
        if len(c) == 0: continue
        a = t0 + 1000 * c.trialStartTime.min(); b = t0 + 1000 * (n.trialEndTime.max() if len(n) else c.trialStartTime.max() + 3)
        if not np.isfinite(b): b = t0 + 1000 * (c.trialStartTime.max() + 3)
        r = dict(pid=pid, ses=ses, block=int(m), mental=float(fat.loc[fat.measurementNumber == m, 'mentalFatigueScore'].iloc[0]), physical=float(fat.loc[fat.measurementNumber == m, 'physicalFatigueScore'].iloc[0]), dur=(b - a) / 1000)
        seg = lambda d: d[(d.timestamp >= a) & (d.timestamp <= b)] if len(d) else d
        bands = {}
        for k in ['alpha', 'beta', 'delta', 'gamma', 'theta']:
            d = seg(S[f'forehead_eeg_{k}_abs']); bands[k] = d
            for e in ['TP9', 'AF7', 'AF8', 'TP10']:
                v = pd.to_numeric(d[e], errors='coerce').values if len(d) else np.array([np.nan]); r[f'eeg_{k}_{e}_mean'] = np.nanmean(v); r[f'eeg_{k}_{e}_sd'] = np.nanstd(v)
        for e in ['TP9', 'AF7', 'AF8', 'TP10']:
            r[f'eeg_ta_{e}'] = r[f'eeg_theta_{e}_mean'] - r[f'eeg_alpha_{e}_mean']; r[f'eeg_tab_{e}'] = r[f'eeg_theta_{e}_mean'] + r[f'eeg_alpha_{e}_mean'] - 2 * r[f'eeg_beta_{e}_mean']
        mins = max((b - a) / 60000, 1e-6)
        r['beh_blink_rate'] = len(seg(S['muse_blinks'])) / mins; r['beh_jaw_rate'] = len(seg(S['muse_jaw_clenches'])) / mins
        for k, cols in (('acc', ['ax', 'ay', 'az']), ('gyro', ['gx', 'gy', 'gz'])):
            d = seg(S[f'forehead_{k}']); mag = np.sqrt((d[cols].apply(pd.to_numeric, errors='coerce') ** 2).sum(axis=1)) if len(d) else pd.Series([np.nan])
            r[f'beh_{k}_sd'] = mag.std(); r[f'beh_{k}_mean'] = mag.mean()
        rt = c.responseTime.astype(float); r.update(perf_crt_rt=rt.mean(), perf_crt_rt_sd=rt.std(), perf_crt_acc=c.isCorrectResponse.mean(), perf_crt_slow=(rt > 1.5 * rt.median()).mean())
        if len(n):
            tg = n[n.correctResponse.astype(str) != 'None']; r.update(perf_nb_acc=n.isCorrectResponse.mean(), perf_nb_hit=tg.isCorrectResponse.mean() if len(tg) else np.nan, perf_nb_rt=pd.to_numeric(n.responseTime, errors='coerce').mean())
        f = seg(S['muse_device_fit'])
        for e in ['TP9', 'AF7', 'AF8', 'TP10']: r[f'q_fit_{e}'] = f[e].mean() if len(f) else np.nan
        r['q_fit_bad'] = (f[['TP9', 'AF7', 'AF8', 'TP10']] > 1).values.mean() if len(f) else np.nan
        tch = seg(S['muse_device_touch']); r['q_touch'] = tch.is_touching.mean() if len(tch) else np.nan
        e_ = seg(S['wrist_eda']); r['wr_eda'] = e_.eda.mean() if len(e_) else np.nan; r['wr_eda_sd'] = e_.eda.std() if len(e_) else np.nan
        h = seg(S['wrist_hr']); r['wr_hr'] = h.hr.mean() if len(h) else np.nan; tt = seg(S['wrist_skin_temperature']); r['wr_temp'] = tt.temp.mean() if len(tt) else np.nan
        rows.append(r)
d = pd.DataFrame(rows); d.to_pickle(sys.argv[2]); print(d.shape, d.pid.nunique(), d.groupby('block').size().to_dict(), 'dur', d.dur.describe()[['min', '50%', 'max']].round(0).to_dict())
print('missing', d.isna().mean().sort_values(ascending=False).head(6).round(2).to_dict()); print('fit bad fraction', d.q_fit_bad.describe().round(3).to_dict())
