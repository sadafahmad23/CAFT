"""Figures 4 and 5 of the manuscript from the released result files.
Usage: python numpy_impl/figures_main.py <results/final/corrected_config dir> <out_dir>
Figure 4: pooled ROC-AUC against the share of rounds replaced by real poor-quality rounds (fixed test bank), corrected configuration.
Figure 5: reliability of CAFT probabilities, matched windows (equal-width bins) and full stream at lead one (decile bins)."""
import sys, os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import rankdata

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size': 9,
                     'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
                     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'legend.frameon': False, 'axes.titlelocation': 'left'})
SERIES = [('f2_caft_qa', 'CAFT', '#C0392B', '-', 'o', 2.0), ('f2_caft', 'Standard training', '#2C3E50', '--', 's', 1.2),
          ('f2_rf_perf', 'RF, task', '#7F8C8D', ':', '^', 1.2), ('f2_lr_facial', 'LR, facial', '#2471A3', '-.', 'D', 1.2)]


def auc_rows(P, y):
    r = rankdata(P, axis=1); n1 = y.sum(); n0 = len(y) - n1; return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def fig4(d, out):
    z = np.load(os.path.join(d, 'oof_predictions_corrected.npz')); y = z['y'].astype(int); pid = z['pid']
    conds = [eval(c) for c in z['conditions']]; rates = [0.25, 0.5, 0.75, 1.0]
    ps = sorted(set(pid)); by = {p: np.where(pid == p)[0] for p in ps}; rng = np.random.RandomState(0)
    boot = [np.concatenate([by[p] for p in rng.choice(ps, len(ps))]) for _ in range(2000)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True); res = {}
    for ai, (mod, title) in enumerate((('eeg', 'EEG rounds replaced'), ('facial', 'Facial rounds replaced'))):
        ax = axs[ai]
        for key, lab, col, ls, mk, lw in SERIES:
            P = z[key]; A = auc_rows(P, y); xs = [0] + [100 * r for r in rates]
            ys = [A[0]] + [A[[i for i, c in enumerate(conds) if c[0] == 'D1' and c[1] == mod and c[2] == r]].mean() for r in rates]
            ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=lw, ms=3.5, label=lab, zorder=3 if key == 'f2_caft_qa' else 2)
            res[f'{key}|{mod}'] = [float(v) for v in ys]
            if key in ('f2_caft_qa', 'f2_caft'):
                lo, hi = [], []
                for r in [None] + rates:
                    cx = [0] if r is None else [i for i, c in enumerate(conds) if c[0] == 'D1' and c[1] == mod and c[2] == r]
                    bs = [auc_rows(P[cx][:, ix], y[ix]).mean() for ix in boot]; lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
                ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
        ax.set_title(title); ax.set_xlabel('Rounds replaced by real poor-quality rounds (%)'); ax.set_xticks([0, 25, 50, 75, 100])
        ax.text(-0.16, 1.06, 'ab'[ai], transform=ax.transAxes, fontweight='bold', fontsize=10)
    axs[0].set_ylabel('Pooled ROC-AUC'); axs[0].set_ylim(0.5, 0.82)
    axs[0].legend(loc='lower center', ncol=2, handlelength=2.6, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(out, 'Fig4.png')); fig.savefig(os.path.join(out, 'Fig4.tif'), dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close(fig)
    return res


def fig5(d, out):
    rel = json.load(open(os.path.join(d, 'reliability_corrected.json')))['f2_caft_qa']
    s = pd.read_csv(os.path.join(d, 'stream_f2_caft_qa.csv')); s = s[s.observed_lead1 == 1]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axs[0]; ax.plot([0, 1], [0, 1], color='#999999', lw=0.8, ls='--', zorder=1)
    for key, lab, col, mk in (('matched_raw', 'Class-weighted output', '#7F8C8D', 's'), ('matched_cal', 'Platt-calibrated', '#C0392B', 'o')):
        b = np.array(rel[key]); ax.plot(b[:, 0], b[:, 1], marker=mk, color=col, lw=1.2, ms=3.5, label=lab)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel('Predicted probability'); ax.set_ylabel('Observed share of cases')
    ax.set_title('Matched windows (25% cases)'); ax.legend(loc='upper left'); ax.set_aspect('equal')
    ax.text(-0.2, 1.06, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)
    ax = axs[1]; q = pd.qcut(s.calibrated_probability, 10, labels=False, duplicates='drop'); g = s.groupby(q)
    px = g.calibrated_probability.mean().values; oy = g.y_lead1.mean().values; n = g.size().values
    zc = 1.96; den = 1 + zc ** 2 / n; cen = (oy + zc ** 2 / (2 * n)) / den; hw = zc * np.sqrt(oy * (1 - oy) / n + zc ** 2 / (4 * n ** 2)) / den
    lo, hi = cen - hw, cen + hw; m = max(px.max(), hi.max()) * 1.08  # Wilson 95% intervals
    ax.plot([0, m], [0, m], color='#999999', lw=0.8, ls='--')
    ax.errorbar(px, oy, yerr=[oy - lo, hi - oy], fmt='o-', color='#C0392B', ms=3.5, lw=1.2, capsize=1.5, elinewidth=0.8)
    ax.set_xlim(0, m); ax.set_ylim(-0.0015, m); ax.set_xlabel('Calibrated predicted probability'); ax.set_ylabel('Observed report rate')
    ax.set_title('Full stream, one round before a report'); ax.set_aspect('equal')
    ax.text(-0.2, 1.06, 'b', transform=ax.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'Fig5.png')); fig.savefig(os.path.join(out, 'Fig5.tif'), dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close(fig)
    return dict(stream_deciles=[[float(a), float(b), int(c)] for a, b, c in zip(px, oy, n)])


if __name__ == '__main__':
    d, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    r = {'fig4': fig4(d, out), 'fig5': fig5(d, out)}; json.dump(r, open(os.path.join(out, 'figure_data.json'), 'w'), indent=1); print('figures written')
