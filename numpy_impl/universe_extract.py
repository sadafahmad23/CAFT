"""Reduces the UNIVERSE recordings to small per-window tables.
Usage:  python universe_extract.py <universe_root> <out_dir> [participant] [session]
Example (one session):  python universe_extract.py /path/to/universe ./work/universe_windows UN_101 Lab1
Reads Raw/Muse/Muse.csv (Mind Monitor export with RAW_*, HSI_*, accelerometer, gyroscope) and the per-task files in
Labeled/. Writes, per session, a table of 10 s windows over the whole recording and a table of 10 s windows inside
each labelled task. Finished sessions are skipped, so the script can be re-run after an interruption."""
import sys, os, glob, json, shutil, time, zipfile
import numpy as np, pandas as pd

E = ['TP9', 'AF7', 'AF8', 'TP10']; W = 2560; FS = 256.0
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}

def find_col(cols, name):
    low = {c.lower().strip(): c for c in cols}
    return low.get(name.lower())

def load_muse(path, log):
    head = pd.read_csv(path, nrows=5); cols = list(head.columns); log['muse_columns'] = cols
    want = ['TimeStamp'] + [f'RAW_{e}' for e in E] + [f'HSI_{e}' for e in E] + ['HeadBandOn'] + [f'Accelerometer_{a}' for a in 'XYZ'] + [f'Gyro_{a}' for a in 'XYZ']
    use = {w: find_col(cols, w) for w in want}; log['missing_columns'] = [w for w, c in use.items() if c is None]
    df = pd.read_csv(path, usecols=[c for c in use.values() if c is not None], low_memory=False)
    df = df.rename(columns={c: w for w, c in use.items() if c is not None})
    ts = df['TimeStamp'].astype(str) if 'TimeStamp' in df else pd.Series([''] * len(df))
    out = {}
    for w in want[1:]:
        out[w] = pd.to_numeric(df[w], errors='coerce').to_numpy(dtype=np.float64 if w == 'RAW_TP9' else np.float32) if w in df else None
    keep = np.isfinite(out['RAW_TP9'])
    for w in out:
        if out[w] is not None: out[w] = out[w][keep]
    out['TimeStamp'] = ts.to_numpy()[keep]; log['rows_total'] = int(len(df)); log['rows_with_raw'] = int(keep.sum())
    for e in E:
        h = out[f'HSI_{e}']
        if h is not None:
            v, c = np.unique(h[np.isfinite(h)], return_counts=True); log[f'hsi_values_{e}'] = {str(float(a)): int(b) for a, b in zip(v[:12], c[:12])}
    return out

def mad(x):
    m = np.nanmedian(x); return 1.4826 * np.nanmedian(np.abs(x - m))

def bandpowers(x):
    x = x[np.isfinite(x)]
    if len(x) < 1024: return [np.nan] * len(BANDS)
    n = 512; segs = [x[i:i + n] for i in range(0, len(x) - n + 1, n // 2)]
    win = np.hanning(n); P = np.mean([np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2 for s in segs], 0) / (FS * (win ** 2).sum())
    f = np.fft.rfftfreq(n, 1 / FS)
    return [float(np.log10(P[(f >= lo) & (f < hi)].mean() + 1e-12)) for lo, hi in BANDS.values()]

def window_row(M, a, b, bands=False):
    r = {'row_start': int(a), 'n_rows': int(b - a), 't_first': M['TimeStamp'][a] if a < len(M['TimeStamp']) else ''}
    for e in E:
        x = M[f'RAW_{e}'][a:b]; ok = np.isfinite(x)
        r[f'sd_{e}'] = float(np.nanstd(x)) if ok.sum() > 10 else np.nan; r[f'mad_{e}'] = float(mad(x)) if ok.sum() > 10 else np.nan
        r[f'nvalid_{e}'] = int(ok.sum())
        h = M[f'HSI_{e}']
        if h is not None:
            hh = h[a:b]; hh = hh[np.isfinite(hh)]
            r[f'hsi_{e}'] = float(hh.mean()) if len(hh) else np.nan; r[f'hsimax_{e}'] = float(hh.max()) if len(hh) else np.nan
        if bands:
            for name, v in zip(BANDS, bandpowers(x.astype(np.float64))): r[f'{name}_{e}'] = v
    hb = M['HeadBandOn']
    if hb is not None: r['headband_on'] = float(np.nanmean(hb[a:b])) if b > a else np.nan
    for pre, nm in (('Accelerometer', 'acc'), ('Gyro', 'gyro')):
        if M[f'{pre}_X'] is not None:
            mag = np.sqrt(sum(M[f'{pre}_{c}'][a:b].astype(np.float64) ** 2 for c in 'XYZ'))
            r[f'{nm}_sd'] = float(np.nanstd(mag)) if len(mag) else np.nan; r[f'{nm}_mean'] = float(np.nanmean(mag)) if len(mag) else np.nan
    return r

def e4_feats(tdir, k, K):
    r = {}
    for nm, fn in (('eda', 'e4_EDA.pickle'), ('hr', 'e4_HR.pickle'), ('temp', 'e4_TEMP.pickle'), ('wacc', 'e4_ACC_MAG.pickle'), ('bvp', 'e4_BVP.pickle')):
        p = os.path.join(tdir, fn)
        if not os.path.exists(p): continue
        try: s = np.asarray(pd.read_pickle(p), dtype=np.float64)
        except Exception: continue
        a, b = int(len(s) * k / K), int(len(s) * (k + 1) / K); x = s[a:b]
        if len(x) < 2: continue
        r[f'{nm}_mean'] = float(np.nanmean(x)); r[f'{nm}_sd'] = float(np.nanstd(x))
        if nm == 'eda': r['eda_slope'] = float(np.polyfit(np.arange(len(x)), x, 1)[0]) if np.all(np.isfinite(x)) else np.nan
    return r

def load_stretched(path, log):
    """Time-corrected headset file: same rows as Muse.csv; the Labeled files index its rows."""
    cols = list(pd.read_csv(path, nrows=5).columns); log['stretched_columns'] = cols
    ren = {'ACC_X_MUSE': 'Accelerometer_X', 'ACC_Y_MUSE': 'Accelerometer_Y', 'ACC_Z_MUSE': 'Accelerometer_Z'}
    want = ['TimeStamp'] + [f'RAW_{e}' for e in E] + [f'HSI_{e}' for e in E] + ['HeadBandOn'] + list(ren) + [f'Gyro_{a}' for a in 'XYZ']
    use = [c for c in want if c in cols]; log['missing_columns'] = [c for c in want if c not in cols]
    df = pd.read_csv(path, usecols=use, low_memory=False).rename(columns=ren)
    M = {'TimeStamp': df['TimeStamp'].astype(str).to_numpy() if 'TimeStamp' in df else np.array([''] * len(df))}
    for w in [f'RAW_{e}' for e in E] + [f'HSI_{e}' for e in E] + ['HeadBandOn'] + [f'Accelerometer_{a}' for a in 'XYZ'] + [f'Gyro_{a}' for a in 'XYZ']:
        M[w] = pd.to_numeric(df[w], errors='coerce').to_numpy(dtype=np.float64 if w.startswith('RAW') else np.float32) if w in df else None
    log['rows_total'] = int(len(df))
    for e in E:
        h = M[f'HSI_{e}']
        if h is not None:
            v, c = np.unique(h[np.isfinite(h)], return_counts=True); log[f'hsi_values_{e}'] = {str(float(x)): int(y) for x, y in zip(v[:12], c[:12])}
    return M

def take(M, idx):
    return {k: (v[idx] if v is not None else None) for k, v in M.items()}

def session_rows(M, pid, sess):
    keep = np.flatnonzero(np.isfinite(M['RAW_TP9'])); C = take(M, keep); rows = []
    for a in range(0, len(keep) - W + 1, W):
        r = window_row(C, a, a + W); r.update(participant=pid, session=sess, win=a // W, row_first=int(keep[a])); rows.append(r)
    return rows

def process(sdir, pid, sess, out):
    tag = f'{pid}_{sess}'; done = os.path.join(out, f'{tag}.done')
    lp = os.path.join(out, f'{tag}_log.json')
    redo = os.path.exists(lp) and any(c.startswith('HSI') for c in json.load(open(lp)).get('missing_columns', []))
    if os.path.exists(done) and not redo: print('skip', tag); return
    spath = os.path.join(sdir, 'Raw', 'Stretched', 'stretched_muse.csv')
    if not os.path.exists(spath): print('no stretched_muse.csv', tag); return
    t0 = time.time(); log = {'session': tag, 'bytes': os.path.getsize(spath)}
    M = load_stretched(spath, log); n = len(M['RAW_TP9'])
    if M['HSI_TP9'] is None:
        # the time-corrected file of this session lacks the indicator: take it from Muse.csv, which has the same rows
        mp = os.path.join(sdir, 'Raw', 'Muse', 'Muse.csv'); hc = [f'HSI_{e}' for e in E] + ['HeadBandOn']
        cols = list(pd.read_csv(mp, nrows=5).columns); use = [c for c in hc + ['RAW_TP9'] if c in cols]
        d = pd.read_csv(mp, usecols=use, low_memory=False); r = pd.to_numeric(d['RAW_TP9'], errors='coerce').to_numpy(dtype=np.float64)
        log['hsi_source'] = 'Muse.csv'; log['muse_rows'] = int(len(d))
        if len(d) == n:
            both = np.isfinite(r) & np.isfinite(M['RAW_TP9']); log['row_agree'] = round(float(np.mean(np.isclose(r[both], M['RAW_TP9'][both], atol=0.01))), 4) if both.any() else None
            if log['row_agree'] is not None and log['row_agree'] >= 0.99:
                for c in use[:-1]: M[c] = pd.to_numeric(d[c], errors='coerce').to_numpy(dtype=np.float32)
                log['missing_columns'] = [c for c in log['missing_columns'] if c not in use]
                for e in E:
                    h = M[f'HSI_{e}']; v, c = np.unique(h[np.isfinite(h)], return_counts=True); log[f'hsi_values_{e}'] = {str(float(x)): int(y) for x, y in zip(v[:12], c[:12])}
        del d
    # whole-recording windows come from the raw Muse.csv: the time-corrected file holds padding rows (raw 0, indicator 4)
    mraw = os.path.join(sdir, 'Raw', 'Muse', 'Muse.csv'); rows = []
    if os.path.exists(mraw):
        mlog = {}; R = load_muse(mraw, mlog); log['muse_rows_with_raw'] = mlog['rows_with_raw']
        for a in range(0, len(R['RAW_TP9']) - W + 1, W):
            r = window_row(R, a, a + W); r.update(participant=pid, session=sess, win=a // W); rows.append(r)
        del R
    else: rows = session_rows(M, pid, sess)
    pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}_session_windows.csv'), index=False)
    trows = []; log['tasks'] = {}
    for tdir in sorted(glob.glob(os.path.join(sdir, 'Labeled', '*'))):
        task = os.path.basename(tdir); p = os.path.join(tdir, 'muse_TP9_RAW.pickle')
        if not os.path.exists(p): continue
        try: s = pd.read_pickle(p); idx = np.asarray(s.index, dtype=np.int64); seg = np.asarray(s, dtype=np.float64)
        except Exception as ex: log['tasks'][task] = f'unreadable: {ex}'; continue
        if len(idx) == 0 or idx.min() < 0 or idx.max() >= n: log['tasks'][task] = {'n': int(len(idx)), 'agree': None, 'note': 'index outside file'}; continue
        ref = M['RAW_TP9'][idx]; agree = float(np.mean(np.isclose(ref, seg, atol=0.01, equal_nan=True)))
        log['tasks'][task] = {'n': int(len(idx)), 'first': int(idx[0]), 'last': int(idx[-1]), 'agree': round(agree, 4)}
        if agree < 0.99: continue
        C = take(M, idx); K = len(idx) // W
        for k in range(K):
            r = window_row(C, k * W, (k + 1) * W, bands=True); r.update(participant=pid, session=sess, task=task, k=k, K=K, row_first=int(idx[k * W])); r.update(e4_feats(tdir, k, K)); trows.append(r)
    pd.DataFrame(trows).to_csv(os.path.join(out, f'{tag}_task_windows.csv'), index=False)
    meta = os.path.join(out, 'meta', tag); os.makedirs(meta, exist_ok=True)
    for f in [os.path.join(sdir, 'Task_Labels.csv')] + glob.glob(os.path.join(sdir, 'Raw', 'Psychopy', '*.csv')):
        if os.path.exists(f) and os.path.getsize(f) < 20e6: shutil.copy(f, meta)
    log['seconds'] = round(time.time() - t0, 1); log['session_windows'] = len(rows); log['task_windows'] = len(trows)
    json.dump(log, open(os.path.join(out, f'{tag}_log.json'), 'w'), indent=1); open(done, 'w').write('ok')
    bad = [t for t, v in log['tasks'].items() if not isinstance(v, dict) or not v.get('agree') or v['agree'] < 0.99]
    print(f'done {tag}: {len(rows)} session windows, {len(trows)} task windows, {log["seconds"]} s, missing columns: {log["missing_columns"]}, tasks not aligned: {len(bad)}', flush=True)

def process_wild(sdir, pid, out):
    """Everyday-life recordings: whole-recording windows only (indicator and raw signal)."""
    for mpath in sorted(glob.glob(os.path.join(sdir, 'Raw', '*', 'Muse', 'Muse.csv'))):
        rec = os.path.basename(os.path.dirname(os.path.dirname(mpath))); sess = f'Wild{rec}'; tag = f'{pid}_{sess}'; done = os.path.join(out, f'{tag}.done')
        if os.path.exists(done): print('skip', tag); continue
        try:
            t0 = time.time(); log = {'session': tag, 'bytes': os.path.getsize(mpath)}; M = load_muse(mpath, log); rows = []
            for a in range(0, len(M['RAW_TP9']) - W + 1, W):
                r = window_row(M, a, a + W); r.update(participant=pid, session=sess, win=a // W); rows.append(r)
            pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}_session_windows.csv'), index=False)
            log['seconds'] = round(time.time() - t0, 1); log['session_windows'] = len(rows)
            json.dump(log, open(os.path.join(out, f'{tag}_log.json'), 'w'), indent=1); open(done, 'w').write('ok')
            print(f'done {tag}: {len(rows)} session windows, {log["seconds"]} s, missing columns: {log["missing_columns"]}', flush=True)
        except Exception as ex:
            print('FAILED', tag, repr(ex), flush=True); open(os.path.join(out, f'{tag}_error.txt'), 'w').write(repr(ex))

def main():
    root, out = sys.argv[1], sys.argv[2]; only_p = sys.argv[3] if len(sys.argv) > 3 else None; only_s = sys.argv[4] if len(sys.argv) > 4 else None
    os.makedirs(out, exist_ok=True); found = 0
    for pdir in sorted(glob.glob(os.path.join(root, '**', 'UN_1[0-9][0-9]'), recursive=True)):
        pid = os.path.basename(pdir)
        if only_p and pid != only_p: continue
        for sess in ('Lab1', 'Lab2', 'Wild'):
            if only_s and sess != only_s: continue
            sdir = os.path.join(pdir, sess)
            if os.path.isdir(sdir):
                found += 1
                try: process_wild(sdir, pid, out) if sess == 'Wild' else process(sdir, pid, sess, out)
                except Exception as ex:
                    print('FAILED', pid, sess, repr(ex), flush=True); open(os.path.join(out, f'{pid}_{sess}_error.txt'), 'w').write(repr(ex))
    print('sessions found:', found)
    zp = os.path.abspath(out).rstrip('\\/') + '.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(out):
            for f in fs: z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), out))
    print('packed', zp, round(os.path.getsize(zp) / 1e6, 1), 'MB')

if __name__ == '__main__':
    main()
