"""D0b (rules/FIXED_BANK_RULE.md): attention against occlusion on the saved caft_qa weights.
Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/fixed_bank_attn.py <out.json>"""
import sys, os, json, pickle, numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S, fixed_bank as R
N = S.N; NRAND = 10


def main(dst):
    win = N.load_windows(); pids = sorted(set(win['pid'])); rows = []
    for seed in range(42, 52):
        gen = np.random.RandomState(seed)
        for pid in pids:
            st = pickle.load(open(f'{R.DST}/caft_qa/seed{seed}/{pid}_w.pkl', 'rb')); model = S.make(win, 'gated', True, seed); model.load(st)
            te = np.where(win['pid'] == pid)[0]; x, q, _ = N.sub(win, te); Bn, Tn = q.shape[:2]
            def pm(mask):
                xm = {m: v.copy() for m, v in x.items()}; qm = q.copy()
                for b in range(Bn):
                    for v in xm.values(): v[b, mask[b]] = 0
                    qm[b, mask[b]] = 0
                return N.predict(model, xm, qm)
            base = N.predict(model, x, q); attn = model.final_attention()
            occ = np.stack([np.abs(base - pm([[t]] * Bn)) for t in range(Tn)], 1)
            rho = [stats.spearmanr(attn[b], occ[b])[0] for b in range(Bn)]
            for k in (1, 2, 3):
                da = np.abs(base - pm(np.argsort(-attn, 1)[:, :k])).mean(); do = np.abs(base - pm(np.argsort(-occ, 1)[:, :k])).mean()
                dr = np.mean([np.abs(base - pm(np.stack([gen.permutation(Tn)[:k] for _ in range(Bn)]))).mean() for _ in range(NRAND)])
                rows.append(dict(seed=seed, pid=pid, k=k, attn=float(da), occ=float(do), rand=float(dr), rho=float(np.nanmean(rho))))
        print('seed', seed, flush=True)
    import pandas as pd
    r = pd.DataFrame(rows); out = {}
    for k, g in r.groupby('k'):
        pp = g.groupby('pid')[['attn', 'occ', 'rand', 'rho']].mean()
        out[f'k={k}'] = dict(change_attention=float(g.attn.mean()), change_occlusion=float(g.occ.mean()), change_random=float(g.rand.mean()),
                             attention_share_of_occlusion=float(g.attn.mean() / g.occ.mean()), participants_attention_above_random=int((pp.attn > pp.rand).sum()),
                             wilcoxon_attention_vs_random_p=float(stats.wilcoxon(pp.attn - pp.rand, alternative='greater').pvalue),
                             participants_occlusion_above_attention=int((pp.occ > pp.attn).sum()), median_spearman_attention_occlusion=float(pp.rho.median()))
    json.dump(out, open(dst, 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
