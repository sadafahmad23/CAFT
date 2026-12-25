"""Follow-up run (see EQUAL_DATA_RULE.md). Resumable: every fold writes one file and is skipped if present.

  A  neural models retrained on training + validation participants  -> preds/<name>full/
  B  RF/LR references fit on training participants only            -> preds/<ref>tr/
  C  attention-faithfulness test on all seeds and all three neural models

Usage:  BENCH=./work/final CAFT_WORK=./work python numpy_impl/equal_data.py [seed ...]
Output: $BENCH/equal_data.json
"""
import sys, os, json, pickle
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import design as D
import neural_run as N
import evaluate as E
from npt import weighted_ce, AdamW
from caft_np import CAFTnp

OUT, HP, RB = N.OUT, N.HP, N.RB
VARIANTS = {'std_gated': ('gated', True), 'std_concat': ('concat', True), 'std_gatednoq': ('gated', False)}
N_RANDOM = 30
SEEDS_RF = [int(s) for s in os.environ.get("RF_SEEDS", "42 43 44 45 46").split()]


def make(win, fusion, gate_q, seed):
    dims = {m: a.shape[2] for m, a in win['X'].items()}
    return CAFTnp(dims, q_dim=win['Q'].shape[2], d_model=HP['d_model'], n_heads=HP['n_heads'],
                  n_layers=HP['n_layers'], dropout=HP['dropout'], fusion=fusion, seed=seed, gate_q=gate_q)


def epoch(model, opt, win, idx, w, rng):
    perm = rng.permutation(idx)
    for i in range(0, len(perm), HP['batch']):
        xb, qb, yb = N.sub(win, perm[i:i + HP['batch']])
        opt.zero_grad(); weighted_ce(model.forward(xb, qb, train=True), yb, w).backward(); opt.step()


def class_w(y):
    p = y.mean(); return np.array([1.0, (1 - p) / max(p, 1e-4)])


def fit_two_phase(win, tr, va, te, fusion, gate_q, seed):
    """Phase 1 repeats neural_run.train_neural exactly and records the best epoch.
    Phase 2 retrains from the same seed on tr+va for that many epochs."""
    model = make(win, fusion, gate_q, seed); opt = AdamW(model.params(), lr=HP['lr'], wd=HP['weight_decay'])
    w = class_w(win['y'][tr]); xv, qv, yv = N.sub(win, va)
    best, state, left, best_ep, rng = float('inf'), None, HP['patience'], 0, np.random.RandomState(seed)
    for ep in range(1, HP['max_epochs'] + 1):
        epoch(model, opt, win, tr, w, rng)
        vl = float(weighted_ce(model.forward(xv, qv, train=False), yv, w).data)
        if vl < best - 1e-5:
            best, left, state, best_ep = vl, HP['patience'], model.state(), ep
        else:
            left -= 1
            if left <= 0: break
    model.load(state)
    cut = RB.best_f1_cutoff(yv, N.predict(model, xv, qv))
    xt, qt, _ = N.sub(win, te); p1 = N.predict(model, xt, qt)
    full = np.concatenate([tr, va])
    m2 = make(win, fusion, gate_q, seed); o2 = AdamW(m2.params(), lr=HP['lr'], wd=HP['weight_decay'])
    w2 = class_w(win['y'][full]); r2 = np.random.RandomState(seed)
    for _ in range(best_ep):
        epoch(m2, o2, win, full, w2, r2)
    return p1, N.predict(m2, xt, qt), cut, best_ep, state


def folds(win, seed):
    pids = sorted(set(win['pid']))
    for k, pid in enumerate(pids):
        te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]
        val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
        va = np.where(np.isin(win['pid'], list(val_p)))[0]
        tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
        yield pid, tr, va, te


def run_neural(win, seeds):
    for name, (fusion, gate_q) in VARIANTS.items():
        for seed in seeds:
            for pid, tr, va, te in folds(win, seed):
                path = f'{OUT}/preds/{name}full/seed{seed}/{pid}.npz'
                mpath = f'{OUT}/models_all/{name}/seed{seed}/{pid}.pkl'
                if os.path.exists(path) and os.path.exists(mpath): continue
                os.makedirs(os.path.dirname(path), exist_ok=True); os.makedirs(os.path.dirname(mpath), exist_ok=True)
                p1, p2, cut, best_ep, state = fit_two_phase(win, tr, va, te, fusion, gate_q, seed)
                old = f'{OUT}/preds/{name}/seed{seed}/{pid}.npz'
                if os.path.exists(old):       # phase 1 must reproduce the reported run
                    assert np.allclose(np.load(old)['probs'], p1, atol=1e-8), f'phase 1 differs from reported run: {old}'
                pickle.dump(state, open(mpath, 'wb'))
                np.savez(path, idx=te, probs=p2, y=win['y'][te], cutoff=cut, best_epoch=best_ep)
            print(f'done {name}full seed {seed}', flush=True)


def run_refs_train_only(win):
    S = {n: np.concatenate([D.summary_features(win['X'][m]) for m in mods], 1) for n, mods in RB.FEATURE_SETS.items()}
    y = win['y']
    jobs = [(f'rf_{fs}', s) for fs in RB.FEATURE_SETS for s in SEEDS_RF] + [(f'lr_{fs}', 42) for fs in RB.FEATURE_SETS]
    for name, seed in jobs:
        kind, fs = name.split('_', 1); X = S[fs]
        for pid, tr, va, te in folds(win, seed):
            path = f'{OUT}/preds/{name}tr/seed{seed}/{pid}.npz'
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            clf = RB.classical(kind, seed).fit(X[tr], y[tr])
            cut = RB.best_f1_cutoff(y[va], clf.predict_proba(X[va])[:, 1])
            np.savez(path, idx=te, probs=clf.predict_proba(X[te])[:, 1], y=y[te], cutoff=cut)
        print(f'done {name}tr seed {seed}', flush=True)


def contrast(y, pid, a, b):
    rng = np.random.RandomState(1)
    d = [E.safe_auc(y[i], a[i]) - E.safe_auc(y[i], b[i]) for i in E.boot_indices(pid, rng)]
    return dict(delta=float(roc_auc_score(y, a) - roc_auc_score(y, b)), ci=E.ci(d))


def summarise(win):
    y, pid, n = win['y'], win['pid'].astype(str), len(win['y'])
    ens = lambda name: E.load(OUT, name, n)[0].mean(0)
    auc = lambda p: float(roc_auc_score(y, p))
    def block(g, c, q, rp, ra):
        G, C, Q, RP, RA = ens(g), ens(c), ens(q), ens(rp), ens(ra)
        rng = np.random.RandomState(0)
        b = [E.safe_auc(y[i], G[i]) for i in E.boot_indices(pid, rng)]
        return dict(roc_auc={g: auc(G), c: auc(C), q: auc(Q), rp: auc(RP), ra: auc(RA)}, std_gated_ci=E.ci(b),
                    H1_gated_minus_rf_task=contrast(y, pid, G, RP), gated_minus_rf_all=contrast(y, pid, G, RA),
                    H2_gated_minus_concat=contrast(y, pid, G, C), gated_minus_noq=contrast(y, pid, G, Q))
    out = dict(A_all_models_on_train_plus_validation=block('std_gatedfull', 'std_concatfull', 'std_gatednoqfull', 'rf_perf', 'rf_all'))
    if os.path.isdir(f'{OUT}/preds/std_gated'):
        out['B_all_models_on_train_only'] = block('std_gated', 'std_concat', 'std_gatednoq', 'rf_perftr', 'rf_alltr')
    return out


def attention_all(win, seeds):
    import post_np as P
    pids = sorted(set(win['pid'])); gen = np.random.RandomState(0); rows = []
    for name, (fusion, gate_q) in VARIANTS.items():
        for seed in seeds:
            for pid in pids:
                model = make(win, fusion, gate_q, 0); model.load(pickle.load(open(f'{OUT}/models_all/{name}/seed{seed}/{pid}.pkl', 'rb')))
                idx = np.where(win['pid'] == pid)[0]; x, q, _ = N.sub(win, idx); B, Tn = q.shape[:2]

                def p_mask(mask=None):
                    xm = {m: v.copy() for m, v in x.items()}; qm = q.copy()
                    if mask is not None:
                        for b in range(B):
                            for v in xm.values(): v[b, mask[b]] = 0
                            qm[b, mask[b]] = 0
                    return N.predict(model, xm, qm)
                base = p_mask(); attn = model.final_attention()
                for k in (1, 2, 3):
                    for tag, allowed in (('all_rounds', Tn), ('excluding_final_round', Tn - 1)):
                        top = np.argsort(-attn[:, :allowed], axis=1)[:, :k]
                        da = np.abs(base - p_mask(top)).mean()
                        dr = np.mean([np.abs(base - p_mask(np.stack([gen.permutation(allowed)[:k] for _ in range(B)])))
                                      for _ in range(N_RANDOM)])
                        rows.append(dict(model=name, seed=seed, pid=pid, k=k, variant=tag, d_attn=float(da), d_rand=float(dr)))
        print(f'attention done {name}', flush=True)
    r = pd.DataFrame(rows); r['diff'] = r.d_attn - r.d_rand
    r.to_csv(f'{OUT}/attention_all_seeds.csv', index=False); out = {}
    for (name, k, tag), g in r.groupby(['model', 'k', 'variant']):
        per_p = g.groupby('pid')['diff'].mean().values            # averaged over seeds
        per_seed_pos = [int((s.groupby('pid')['diff'].mean() > 0).sum()) for _, s in g.groupby('seed')]
        w = stats.wilcoxon(per_p, alternative='greater') if (per_p != 0).any() else None
        out[f'{name}|k={k}|{tag}'] = dict(n_seeds=int(g.seed.nunique()), n_participants=int(len(per_p)),
            mean_change_attention=float(g.d_attn.mean()), mean_change_random=float(g.d_rand.mean()),
            participants_attention_larger=int((per_p > 0).sum()), wilcoxon_p=float(w.pvalue) if w else None,
            signflip_p=P.signflip_p(per_p), participants_larger_per_seed=per_seed_pos)
    return out


if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[1:]] or list(range(42, 52))
    win = N.load_windows()
    run_neural(win, seeds); run_refs_train_only(win)
    res = summarise(win); res['C_attention_all_seeds'] = attention_all(win, seeds)
    json.dump(res, open(f'{OUT}/equal_data.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'C_attention_all_seeds'}, indent=1))
    for k, v in res['C_attention_all_seeds'].items():
        if 'k=2' in k: print(k, v['participants_attention_larger'], 'of', v['n_participants'], 'Wilcoxon p', round(v['wilcoxon_p'], 4), 'sign-flip p', round(v['signflip_p'], 4))
    print(f'Saved {OUT}/equal_data.json')
