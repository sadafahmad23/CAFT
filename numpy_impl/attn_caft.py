"""Attention-guided masking test on the proposed model (EQUAL_DATA_RULE.md addendum). Resumable per seed.
Usage: CAFT_WORK=./work python numpy_impl/attn_caft.py run 42 43 ... | eval"""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S
import equal_data as F
import post_np as P
N = S.N; RB = S.RB; HP = S.HP
OUT = os.path.join(os.environ.get('CAFT_WORK', './work'), 'final'); DST = f'{OUT}/attn_caft'; os.makedirs(DST, exist_ok=True)
NAME = 'caft_qa'; SEEDS = list(range(42, 52))


def run(seeds):
    win = N.load_windows(); pids = sorted(set(win['pid'])); fusion, gate_q, augment, blind = S.MODELS[NAME]
    for seed in seeds:
        path = f'{DST}/seed{seed}.csv'
        if os.path.exists(path): continue
        t0 = time.time(); gen = np.random.RandomState(seed); rows = []
        for k_, pid in enumerate(pids):
            te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]
            val_p = RB.split_val(pool, seed * 1000 + k_, HP['n_val'])
            va = np.where(np.isin(win['pid'], list(val_p)))[0]
            tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
            model, _ = S.fit(win, tr, va, fusion, gate_q, augment, blind, seed, S.pools(win, tr))
            x, q, _ = N.sub(win, te); B, Tn = q.shape[:2]

            def p_mask(mask=None):
                xm = {m: v.copy() for m, v in x.items()}; qm = q.copy()
                if mask is not None:
                    for b in range(B):
                        for v in xm.values(): v[b, mask[b]] = 0
                        qm[b, mask[b]] = 0
                return N.predict(model, xm, qm)
            base = p_mask(); attn = model.final_attention()
            stored = np.load(f'{OUT}/benchmark/{NAME}/seed{seed}/{pid}.npz')['probs'][0]
            dev = float(np.abs(base - stored).max()); assert dev < 1e-6, (seed, pid, dev)
            for k in (1, 2, 3):
                for tag, allowed in (('all_rounds', Tn), ('excluding_final_round', Tn - 1)):
                    top = np.argsort(-attn[:, :allowed], axis=1)[:, :k]
                    da = np.abs(base - p_mask(top)).mean()
                    dr = np.mean([np.abs(base - p_mask(np.stack([gen.permutation(allowed)[:k] for _ in range(B)])))
                                  for _ in range(F.N_RANDOM)])
                    rows.append(dict(model=NAME, seed=seed, pid=pid, k=k, variant=tag, d_attn=float(da), d_rand=float(dr)))
        pd.DataFrame(rows).to_csv(path, index=False); print(f'seed {seed} done ({time.time() - t0:.0f}s)', flush=True)


def evaluate():
    r = pd.concat([pd.read_csv(f'{DST}/seed{s}.csv') for s in SEEDS]); r['diff'] = r.d_attn - r.d_rand; out = {}
    for (k, tag), g in r.groupby(['k', 'variant']):
        per_p = g.groupby('pid')['diff'].mean().values
        per_seed = [int((s.groupby('pid')['diff'].mean() > 0).sum()) for _, s in g.groupby('seed')]
        w = stats.wilcoxon(per_p, alternative='greater')
        out[f'{NAME}|k={k}|{tag}'] = dict(n_seeds=int(g.seed.nunique()), n_participants=int(len(per_p)),
            mean_change_attention=float(g.d_attn.mean()), mean_change_random=float(g.d_rand.mean()),
            participants_attention_larger=int((per_p > 0).sum()), wilcoxon_p=float(w.pvalue), signflip_p=P.signflip_p(per_p),
            participants_larger_per_seed=per_seed)
    json.dump(out, open(f'{OUT}/attn_caft.json', 'w'), indent=1)
    for k, v in out.items(): print(k, f"{v['participants_attention_larger']}/15  attn {v['mean_change_attention']:.4f} rand {v['mean_change_random']:.4f}  wilcoxon {v['wilcoxon_p']:.4f} signflip {v['signflip_p']:.4f}  per-seed {v['participants_larger_per_seed']}")


if __name__ == '__main__':
    run([int(a) for a in sys.argv[2:]] or SEEDS) if sys.argv[1] == 'run' else evaluate()
