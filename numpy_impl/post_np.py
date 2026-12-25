"""Post-hoc analyses on the saved seed-42 fold models (NumPy port).
1) attention_test.py, unchanged logic (k=2, 30 random subsets, all rounds / excluding final round,
   participant-level Wilcoxon and exact sign-flip test).
2) Modality corruption: test-time corruption, Gaussian noise (SD 1, on z-scored features) added to one modality,
   ROC-AUC loss for gated vs concat, paired participant-cluster bootstrap of the difference in loss.
3) Gate weight against contact: per round, Spearman correlation between the EEG gate weight and the headset quality score
   (Muse horseshoe mean; higher = poorer contact), within participant, then a participant-level test.
"""
import sys, os, json, pickle, itertools, zlib
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import neural_run as N
from caft_np import CAFTnp

OUT = N.OUT; HP = N.HP; K, N_RANDOM = 2, 30
win = N.load_windows(); pids = sorted(set(win['pid'])); dims = {m: a.shape[2] for m, a in win['X'].items()}
y_all = win['y']


def load_model(name, pid):
    fusion = 'gated' if name.startswith('std_gated') else 'concat'
    m = CAFTnp(dims, q_dim=3, d_model=HP['d_model'], n_heads=HP['n_heads'], n_layers=HP['n_layers'],
               dropout=HP['dropout'], fusion=fusion, seed=0, gate_q=('noq' not in name), mod_enc=name.endswith('me') or name.endswith('menoq'))
    m.load(pickle.load(open(f'{OUT}/models/{name}/{pid}.pkl', 'rb'))); return m


def prob(model, x, q):
    return N.predict(model, x, q)


def signflip_p(d):
    d = np.asarray(d); obs = d.mean(); n = len(d)
    if n <= 18:
        means = [(d * np.array(s)).mean() for s in itertools.product([1, -1], repeat=n)]
    else:
        r = np.random.RandomState(0); means = [(d * r.choice([1, -1], n)).mean() for _ in range(20000)]
    return float((np.array(means) >= obs - 1e-12).mean())


def attention_test(name='std_gated'):
    gen = np.random.RandomState(0); rows = []
    for pid in pids:
        model = load_model(name, pid); idx = np.where(win['pid'] == pid)[0]
        x, q, _ = N.sub(win, idx); B, Tn = q.shape[:2]

        def p_mask(mask=None):
            xm = {m: v.copy() for m, v in x.items()}; qm = q.copy()
            if mask is not None:
                for b in range(B):
                    for v in xm.values(): v[b, mask[b]] = 0
                    qm[b, mask[b]] = 0
            return prob(model, xm, qm)
        base = p_mask(); attn = model.final_attention()
        for tag, allowed in (('all_rounds', Tn), ('excluding_final_round', Tn - 1)):
            top = np.argsort(-attn[:, :allowed], axis=1)[:, :K]
            d_attn = np.abs(base - p_mask(top))
            d_rand = np.mean([np.abs(base - p_mask(np.stack([gen.permutation(allowed)[:K] for _ in range(B)])))
                              for _ in range(N_RANDOM)], axis=0)
            for b in range(B):
                rows.append(dict(pid=pid, variant=tag, d_attn=float(d_attn[b]), d_rand=float(d_rand[b]),
                                 top_includes_final=bool((top[b] == Tn - 1).any())))
    r = pd.DataFrame(rows); r['diff'] = r.d_attn - r.d_rand; out = {}
    for tag, g in r.groupby('variant'):
        per_p = g.groupby('pid')['diff'].mean()
        w = stats.wilcoxon(per_p.values, alternative='greater') if (per_p != 0).any() else None
        out[tag] = dict(n_windows=int(len(g)), n_participants=int(len(per_p)), k=K, n_random=N_RANDOM,
                        mean_change_attention=float(g.d_attn.mean()), mean_change_random=float(g.d_rand.mean()),
                        pct_windows_attention_larger=float((g['diff'] > 0).mean()),
                        pct_participants_attention_larger=float((per_p > 0).mean()),
                        participant_wilcoxon_p=float(w.pvalue) if w else None,
                        participant_signflip_p=signflip_p(per_p.values),
                        pct_windows_top_includes_final=float(g.top_includes_final.mean()))
    os.makedirs(f'{OUT}/attention', exist_ok=True)
    r.to_csv(f'{OUT}/attention/per_window.csv', index=False)
    json.dump(out, open(f'{OUT}/attention/attention_test.json', 'w'), indent=1)
    return out


def boot_ci(stat, n=2000, seed=0):
    rng = np.random.RandomState(seed); by = {p: np.where(win['pid'] == p)[0] for p in pids}; v = []
    for _ in range(n):
        s = np.concatenate([by[p] for p in rng.choice(pids, len(pids))])
        if 0 < y_all[s].sum() < len(s): v.append(stat(s))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def corruption_test(n_draws=30, sd=1.0):
    preds = {}
    for name in ('std_gated', 'std_concat'):
        clean = np.zeros(len(y_all)); cor = {m: np.zeros(len(y_all)) for m in dims}
        for pid in pids:
            model = load_model(name, pid); idx = np.where(win['pid'] == pid)[0]
            x, q, _ = N.sub(win, idx); clean[idx] = prob(model, x, q)
            for m in dims:
                rng = np.random.RandomState(zlib.crc32(f'{m}|{pid}'.encode()))
                acc = []
                for _ in range(n_draws):
                    xm = {k: v.copy() for k, v in x.items()}; xm[m] = xm[m] + rng.normal(0, sd, xm[m].shape)
                    acc.append(prob(model, xm, q))
                cor[m][idx] = np.mean(acc, 0)
        preds[name] = (clean, cor)
    out = {}
    for m in dims:
        loss = {k: roc_auc_score(y_all, preds[k][0]) - roc_auc_score(y_all, preds[k][1][m]) for k in preds}
        stat = lambda s: ((roc_auc_score(y_all[s], preds['std_concat'][0][s]) - roc_auc_score(y_all[s], preds['std_concat'][1][m][s]))
                          - (roc_auc_score(y_all[s], preds['std_gated'][0][s]) - roc_auc_score(y_all[s], preds['std_gated'][1][m][s])))
        out[m] = dict(loss_gated=loss['std_gated'], loss_concat=loss['std_concat'],
                      concat_minus_gated_loss=loss['std_concat'] - loss['std_gated'], ci=boot_ci(stat))
    out['clean_auc_seed42'] = {k: roc_auc_score(y_all, preds[k][0]) for k in preds}
    out['settings'] = dict(noise_sd=sd, n_draws=n_draws, models='seed-42 fold models', quality_inputs='unchanged')
    return out


def gate_contact_test():
    cfg_mods = list(dims); j = cfg_mods.index('eeg'); per_p = {}
    for pid in pids:
        model = load_model('std_gated', pid); idx = np.where(win['pid'] == pid)[0]
        x, q, _ = N.sub(win, idx); prob(model, x, q)
        g = model.last_gate[..., j].ravel(); hq = q[..., 0].ravel()      # eeg_h_mean (z-scored within session)
        if np.std(hq) > 0 and np.std(g) > 0:
            per_p[pid] = stats.spearmanr(g, hq).correlation
    rho = np.array(list(per_p.values()))
    w = stats.wilcoxon(rho)
    return dict(n_participants=len(rho), median_rho=float(np.median(rho)), mean_rho=float(rho.mean()),
                n_negative=int((rho < 0).sum()), wilcoxon_two_sided_p=float(w.pvalue),
                per_participant=dict(zip(per_p, map(float, rho))),
                note='quality score: Muse horseshoe mean, higher = poorer contact; expected sign if the gate works: negative')


if __name__ == '__main__':
    what = sys.argv[1:] or ['attention', 'corruption', 'contact']
    res = {}
    if 'attention' in what: res['attention'] = attention_test()
    if 'corruption' in what: res['modality_corruption'] = corruption_test()
    if 'contact' in what: res['gate_vs_contact'] = gate_contact_test()
    for k in ('modality_corruption', 'gate_vs_contact'):
        if k in res: json.dump(res[k], open(f'{OUT}/{k}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1, default=float))
