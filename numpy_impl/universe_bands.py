"""Band powers and contact level per 10 s window and electrode for every UNIVERSE recording (UNIVERSE_SUBSTITUTION_RULE.md).
Usage: python universe_bands.py <universe_root> <out_dir>     Self-contained and resumable.
One CSV per recording: window index, and for each electrode the mean contact level (HSI), the number of valid samples
and log10 band power (delta, theta, alpha, beta, gamma), computed exactly as for the task windows."""
import sys, os, glob, zipfile, time
import numpy as np, pandas as pd
E = ['TP9', 'AF7', 'AF8', 'TP10']; FS = 256.0; W = 2560
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}

def find_col(cols, name):
    low = {c.lower().strip(): c for c in cols}; return low.get(name.lower())

def load(path):
    cols = list(pd.read_csv(path, nrows=5).columns); want = [f'RAW_{e}' for e in E] + [f'HSI_{e}' for e in E]; use = {w: find_col(cols, w) for w in want}
    df = pd.read_csv(path, usecols=[c for c in use.values() if c is not None], low_memory=False).rename(columns={c: w for w, c in use.items() if c is not None})
    M = {w: (pd.to_numeric(df[w], errors='coerce').to_numpy(dtype=np.float64) if w in df else None) for w in want}
    keep = np.isfinite(M['RAW_TP9'])
    return {w: (v[keep] if v is not None else None) for w, v in M.items()}

def bandpowers(x):
    x = x[np.isfinite(x)]
    if len(x) < 1024: return [np.nan] * len(BANDS)
    n = 512; segs = [x[i:i + n] for i in range(0, len(x) - n + 1, n // 2)]
    win = np.hanning(n); P = np.mean([np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2 for s in segs], 0) / (FS * (win ** 2).sum())
    f = np.fft.rfftfreq(n, 1 / FS)
    return [float(np.log10(P[(f >= lo) & (f < hi)].mean() + 1e-12)) for lo, hi in BANDS.values()]

def one(mpath, pid, sess, out):
    tag = f'{pid}_{sess}'; dst = os.path.join(out, f'{tag}_bands.csv')
    if os.path.exists(dst): print('skip', tag); return
    t0 = time.time(); M = load(mpath); rows = []
    for a in range(0, len(M['RAW_TP9']) - W + 1, W):
        r = {'participant': pid, 'session': sess, 'win': a // W, 'row_start': a}
        for e in E:
            x = M[f'RAW_{e}'][a:a + W] if M[f'RAW_{e}'] is not None else np.full(W, np.nan); r[f'nvalid_{e}'] = int(np.isfinite(x).sum())
            h = M[f'HSI_{e}']; hh = h[a:a + W][np.isfinite(h[a:a + W])] if h is not None else np.array([]); r[f'hsi_{e}'] = float(hh.mean()) if len(hh) else np.nan; r[f'hsimax_{e}'] = float(hh.max()) if len(hh) else np.nan
            for name, v in zip(BANDS, bandpowers(x)): r[f'{name}_{e}'] = v
        rows.append(r)
    pd.DataFrame(rows).to_csv(dst + '.tmp', index=False); os.replace(dst + '.tmp', dst); print(f'done {tag}: {len(rows)} windows, {time.time() - t0:.0f} s', flush=True)

def main(root, out):
    os.makedirs(out, exist_ok=True)
    for pdir in sorted(glob.glob(os.path.join(root, '**', 'UN_1[0-9][0-9]'), recursive=True)):
        pid = os.path.basename(pdir)
        jobs = [(os.path.join(pdir, s, 'Raw', 'Muse', 'Muse.csv'), s) for s in ('Lab1', 'Lab2')] + [(m, 'Wild' + os.path.basename(os.path.dirname(os.path.dirname(m)))) for m in sorted(glob.glob(os.path.join(pdir, 'Wild', 'Raw', '*', 'Muse', 'Muse.csv')))]
        for mpath, sess in jobs:
            if not os.path.exists(mpath): continue
            try: one(mpath, pid, sess, out)
            except Exception as ex: print('FAILED', pid, sess, repr(ex), flush=True)
    zp = os.path.abspath(out).rstrip('\\/') + '.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(out, '*_bands.csv')): z.write(f, os.path.basename(f))
    print('packed', zp, round(os.path.getsize(zp) / 1e6, 1), 'MB')

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
