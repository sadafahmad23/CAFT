"""Does the headset contact score track EEG signal quality?  Within each session, Spearman
correlation between the per-round contact score (higher = poorer contact) and the per-round
SD of the raw EEG; the session correlations are tested with a Wilcoxon signed-rank test.
Usage: python contact_check.py path/to/rounds.pkl [out.json]"""
import sys, json
import numpy as np, pandas as pd
from scipy import stats
df = pd.read_pickle(sys.argv[1]); rs = []
for _, g in df.groupby('session_id'):
    g = g.dropna(subset=['eeg_h_mean', 'eeg_raw_std'])
    if g['eeg_h_mean'].nunique() > 3 and g['eeg_raw_std'].nunique() > 3:
        r = stats.spearmanr(g['eeg_h_mean'], g['eeg_raw_std']).correlation
        if np.isfinite(r): rs.append(r)
rs = np.array(rs); good = df[df.eeg_h_mean <= 1.05]; poor = df[df.eeg_h_mean >= 2]
out = dict(n_sessions_with_varying_contact=int(len(rs)), median_rho=float(np.median(rs)), n_positive=int((rs > 0).sum()),
           wilcoxon_p=float(stats.wilcoxon(rs).pvalue), rounds_good_contact=int(len(good)), rounds_poor_contact=int(len(poor)),
           median_raw_sd_good=float(good.eeg_raw_std.median()), median_raw_sd_poor=float(poor.eeg_raw_std.median()))
print(json.dumps(out, indent=1))
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)
