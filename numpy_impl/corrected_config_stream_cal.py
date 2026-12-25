"""Full-stream discrimination from the calibrated probabilities (the ones the alerts use), next to the uncalibrated scores.
Reads results/final/corrected_config/stream_<model>.csv. Usage: python numpy_impl/corrected_config_stream_cal.py <corrected_config dir> <out.json>"""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import rankdata


def auc(p, y):
    n1 = y.sum(); n0 = len(y) - n1; return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(p, y):
    o = np.argsort(-p, kind='stable'); yy = y[o]; tp = np.cumsum(yy); return float((tp / np.arange(1, len(y) + 1) * yy).sum() / max(yy.sum(), 1))


def main(d, dst):
    res = {}
    for m in ('f2_caft_qa', 'f2_caft', 'f2_rf_perf'):
        s = pd.read_csv(os.path.join(d, f'stream_{m}.csv')); s = s[s.observed_lead1 == 1]; y = s.y_lead1.values.astype(int)
        r = {}
        for tag, col in (('uncalibrated', 'probability'), ('calibrated', 'calibrated_probability')):
            p = s[col].values; ref = y.mean() * (1 - y.mean()); b = float(((p - y) ** 2).mean())
            r[tag] = dict(roc_auc=auc(p, y), pr_auc=ap(p, y), brier=b, brier_skill=1 - b / ref)
        res[m] = r
    json.dump(res, open(dst, 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
