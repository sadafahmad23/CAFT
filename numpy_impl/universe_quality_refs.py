"""Further signal-quality references per 10 s window and electrode on UNIVERSE (QUALITY_REFS_RULE.md).
Usage: python universe_quality_refs.py <universe_root> <out_dir>     Resumable; needs universe_extract.py in the same folder."""
import sys, os, glob, zipfile, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from universe_extract import load_muse, E, W

def refs(x, fs=256.0):
    x = x[np.isfinite(x)]
    if len(x) < 100: return None
    med = np.median(x); d = np.diff(x); P = np.abs(np.fft.rfft(x - x.mean())) ** 2; f = np.fft.rfftfreq(len(x), 1 / fs); p = P[(f >= 1) & (f <= 45)]; p = p / (p.sum() + 1e-12)
    return dict(sd=float(x.std()), mad=float(1.4826 * np.median(np.abs(x - med))), outlier=float((np.abs(x - med) > 100).mean()), clip=float(((x <= 1) | (x >= 1682)).mean()),
                flat=float((d == 0).mean()), dvar=float(np.log10(d.var() + 1e-9)), sent=float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))))

def one(mpath, pid, sess, out):
    tag = f'{pid}_{sess}'; dst = os.path.join(out, f'{tag}_q2.csv')
    if os.path.exists(dst): print('skip', tag); return
    t0 = time.time(); M = load_muse(mpath, {}); rows = []
    for a in range(0, len(M['RAW_TP9']) - W + 1, W):
        for e in E:
            h = M[f'HSI_{e}']
            if h is None: continue
            hh = h[a:a + W]; hh = hh[np.isfinite(hh)]; r = refs(M[f'RAW_{e}'][a:a + W].astype(np.float64))
            if r and len(hh): r.update(session=tag, pid=pid, unit=a // W, electrode=e, q=float(hh.mean())); rows.append(r)
    pd.DataFrame(rows).to_csv(dst + '.tmp', index=False); os.replace(dst + '.tmp', dst); print(f'done {tag}: {len(rows)} rows, {time.time() - t0:.0f} s', flush=True)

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
        for f in glob.glob(os.path.join(out, '*_q2.csv')): z.write(f, os.path.basename(f))
    print('packed', zp, round(os.path.getsize(zp) / 1e6, 1), 'MB')

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
