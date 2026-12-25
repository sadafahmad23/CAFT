"""E3 (rules/CORRECTED_CONFIG_RULE.md): temporal sensitivity test of the corrected CAFT, on its saved weights (both variants of the
published attention test, with the occlusion reference). Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/corrected_config_attn.py <out.json>"""
import sys, os, json, pickle, numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S, fixed_bank as R, equal_data as F, post_np as P
N = S.N


def main(dst, name='f2_caft_qa'):
    win = R.windows('f2'); pids = sorted(set(win['pid'])); rows = []
    for seed in range(42, 52):
        gen = np.random.RandomState(seed)
        for pid in pids:
            model = S.make(win, 'gated', True, seed); model.load(pickle.load(open(f'{R.DST}/{name}/seed{seed}/{pid}_w.pkl', 'rb')))
            te = np.where(win['pid'] == pid)[0]; x, q, _ = N.sub(win, te); B, Tn = q.shape[:2]
            def pm(mask):
                xm = {m: v.copy() for m, v in x.items()}; qm = q.copy()
                for b in range(B):
                    for v in xm.values(): v[b, mask[b]] = 0
                    qm[b, mask[b]] = 0
                return N.predict(model, xm, qm)
            base = N.predict(model, x, q); attn = model.final_attention()
            stored = np.load(f'{R.DST}/{name}/seed{seed}/{pid}.npz')['probs'][0]; assert np.abs(base - stored).max() < 1e-5
            occ = np.stack([np.abs(base - pm([[t]] * B)) for t in range(Tn)], 1)
            rho = float(np.nanmean([stats.spearmanr(attn[b], occ[b])[0] for b in range(B)]))
            for k in (1, 2, 3):
                for tag, allowed in (('all_rounds', Tn), ('excluding_final_round', Tn - 1)):
                    top = np.argsort(-attn[:, :allowed], axis=1)[:, :k]; da = np.abs(base - pm(top)).mean()
                    dr = np.mean([np.abs(base - pm(np.stack([gen.permutation(allowed)[:k] for _ in range(B)]))) for _ in range(F.N_RANDOM)])
                    do = np.abs(base - pm(np.argsort(-occ[:, :allowed], axis=1)[:, :k])).mean()
                    rows.append(dict(seed=seed, pid=pid, k=k, variant=tag, d_attn=float(da), d_rand=float(dr), d_occ=float(do), rho=rho))
        print('seed', seed, flush=True)
    r = pd.DataFrame(rows); r['diff'] = r.d_attn - r.d_rand; out = {}
    for (k, tag), g in r.groupby(['k', 'variant']):
        pp = g.groupby('pid')[['diff', 'd_attn', 'd_occ', 'rho']].mean()
        out[f'k={k}|{tag}'] = dict(participants_attention_larger=int((pp['diff'] > 0).sum()), wilcoxon_p=float(stats.wilcoxon(pp['diff'], alternative='greater').pvalue),
            signflip_p=P.signflip_p(pp['diff'].values), mean_change_attention=float(g.d_attn.mean()), mean_change_random=float(g.d_rand.mean()),
            mean_change_occlusion=float(g.d_occ.mean()), median_spearman_attention_occlusion=float(pp.rho.median()),
            participants_larger_per_seed=[int((s.groupby('pid')['diff'].mean() > 0).sum()) for _, s in g.groupby('seed')])
    json.dump(out, open(dst, 'w'), indent=1)
    for k, v in out.items(): print(k, v['participants_attention_larger'], round(v['wilcoxon_p'], 4), round(v['mean_change_attention'], 4), round(v['mean_change_random'], 4), round(v['mean_change_occlusion'], 4))


if __name__ == '__main__':
    main(sys.argv[1])
