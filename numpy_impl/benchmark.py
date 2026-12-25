"""Degradation experiment (see BENCHMARK_RULE.md). Resumable: one file per fold and seed.
Usage:  BENCH=./work/final CAFT_WORK=./work python numpy_impl/benchmark.py train [seed ...]
        BENCH=./work/final CAFT_WORK=./work python numpy_impl/benchmark.py eval
"""
import sys, os, json, pickle, time
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import neural_run as N
from npt import weighted_ce, AdamW
from caft_np import CAFTnp
OUT, HP, RB = N.OUT, N.HP, N.RB
MODELS = {'caft_qa': ('gated', True, True, False), 'blind_qa': ('gated', False, True, True),
          'concat_qa': ('concat', True, True, False), 'caft': ('gated', True, False, False),
          'concat': ('concat', True, False, False)}        # fusion, gate_q, augment, blind
RATES = [0.0, 0.25, 0.5, 0.75, 1.0]; MODS = ['eeg', 'facial']; TYPES = ['D1', 'D2']; N_DRAWS = 10
IND = {'eeg': [10, 11], 'facial': [2]}       # indicator columns inside the modality features
QCOL = {'eeg': [0, 1], 'facial': [2]}        # the same indicators in Q


def pools(win, tr):
    """Poor-quality real rounds and indicator percentiles from the training participants."""
    P = {}
    e = win['X']['eeg'][tr].reshape(-1, win['X']['eeg'].shape[2]).astype(float)
    f = win['X']['facial'][tr].reshape(-1, win['X']['facial'].shape[2]).astype(float)
    P['eeg_pool'] = e[e[:, 10] >= np.quantile(e[:, 10], 0.9)]
    P['facial_pool'] = f[f[:, 2] <= np.quantile(f[:, 2], 0.1)]
    P['eeg_ind'] = np.quantile(e[:, [10, 11]], 0.95, axis=0)
    P['facial_ind'] = np.quantile(f[:, [2]], 0.05, axis=0)
    return P


def degrade(x, q, mod, r, typ, P, rng):
    """x: dict of (B,T,d) arrays, q: (B,T,3). Returns degraded copies."""
    x = {m: a.copy() for m, a in x.items()}; q = q.copy()
    B, Tn, d = x[mod].shape; n = int(round(r * Tn))
    for b in range(B):
        rounds = rng.choice(Tn, n, replace=False)
        if typ == 'D1':
            pool = P[mod + '_pool']; new = pool[rng.randint(0, len(pool), n)]
        else:
            new = rng.normal(0, 3.0, (n, d)); new[:, IND[mod]] = P[mod + '_ind']
        x[mod][b, rounds] = new
        q[b][np.ix_(rounds, QCOL[mod])] = new[:, IND[mod]]
    return x, q


def blind_inputs(x, q):
    x = {m: a.copy() for m, a in x.items()}
    for m in IND: x[m][:, :, IND[m]] = 0.0
    return x, np.zeros_like(q)


def make(win, fusion, gate_q, seed):
    dims = {m: a.shape[2] for m, a in win['X'].items()}
    return CAFTnp(dims, q_dim=win['Q'].shape[2], d_model=HP['d_model'], n_heads=HP['n_heads'],
                  n_layers=HP['n_layers'], dropout=HP['dropout'], fusion=fusion, seed=seed, gate_q=gate_q)


def fit(win, tr, va, fusion, gate_q, augment, blind, seed, P):
    """Same loop as neural_run.train_neural; augmentation uses its own random stream."""
    model = make(win, fusion, gate_q, seed); opt = AdamW(model.params(), lr=HP['lr'], wd=HP['weight_decay'])
    p = win['y'][tr].mean(); w = np.array([1.0, (1 - p) / max(p, 1e-4)])
    xv, qv, yv = N.sub(win, va)
    if blind: xv, qv = blind_inputs(xv, qv)
    best, state, left = float('inf'), None, HP['patience']
    rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
    for _ in range(HP['max_epochs']):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), HP['batch']):
            xb, qb, yb = N.sub(win, perm[i:i + HP['batch']])
            if augment:
                for b in range(len(yb)):
                    if arng.rand() < 0.5:
                        mod = MODS[arng.randint(2)]; r = RATES[1 + arng.randint(4)]; typ = TYPES[arng.randint(2)]
                        xs, qs = degrade({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                        for m in xb: xb[m][b] = xs[m][0]
                        qb[b] = qs[0]
            if blind: xb, qb = blind_inputs(xb, qb)
            opt.zero_grad(); weighted_ce(model.forward(xb, qb, train=True), yb, w).backward(); opt.step()
        vl = float(weighted_ce(model.forward(xv, qv, train=False), yv, w).data)
        if vl < best - 1e-5: best, left, state = vl, HP['patience'], model.state()
        else:
            left -= 1
            if left <= 0: break
    model.load(state)
    return model, RB.best_f1_cutoff(yv, N.predict(model, xv, qv))


def conditions():
    yield ('clean', 'none', 0.0, 0)
    for typ in TYPES:
        for mod in MODS:
            for r in RATES[1:]:
                for dr in range(N_DRAWS): yield (typ, mod, r, dr)


def train(seeds):
    win = N.load_windows(); pids = sorted(set(win['pid'])); conds = list(conditions())
    for name, (fusion, gate_q, augment, blind) in MODELS.items():
        for seed in seeds:
            t0 = time.time()
            for k, pid in enumerate(pids):
                path = f'{OUT}/benchmark/{name}/seed{seed}/{pid}.npz'
                if os.path.exists(path): continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]
                val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
                va = np.where(np.isin(win['pid'], list(val_p)))[0]
                tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
                P = pools(win, tr)
                model, cut = fit(win, tr, va, fusion, gate_q, augment, blind, seed, P)
                xt, qt, yt = N.sub(win, te); probs = np.zeros((len(conds), len(te))); gates = np.zeros((len(conds), 3))
                for c, (typ, mod, r, dr) in enumerate(conds):
                    if typ == 'clean': xd, qd = xt, qt
                    else:
                        crng = np.random.RandomState(1000003 * k + 10007 * TYPES.index(typ) + 1009 * MODS.index(mod) + 101 * int(r * 100) + dr)
                        xd, qd = degrade(xt, qt, mod, r, typ, P, crng)
                    if blind: xd, qd = blind_inputs(xd, qd)
                    probs[c] = N.predict(model, xd, qd)
                    if fusion == 'gated': gates[c] = model.last_gate.mean((0, 1))
                np.savez(path, idx=te, probs=probs, y=yt, cutoff=cut, gates=gates)
            print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)


def auc_rows(P, y):
    """ROC-AUC for every row of P (rows = conditions, columns = windows)."""
    r = rankdata(P, axis=1); n1 = y.sum(); n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(seeds):
    win = N.load_windows(); pids = sorted(set(win['pid'])); conds = list(conditions()); y = win['y'].astype(int)
    REFS = [r for r in ['rf_perf', 'rf_all', 'rf_all_qa', 'lr_all', 'lr_all_qa', 'rf_facial', 'lr_facial', 'rf_eeg+facial', 'rf_eeg', 'lr_eeg', 'lr_perf', 'lr_eeg+facial'] if os.path.isdir(f'{OUT}/benchmark/{r}')]
    ALL = list(MODELS) + REFS; rseeds = {r: ([42, 43, 44, 45, 46] if r.startswith('rf') else [42]) for r in REFS}
    ENS = {}
    for name in ALL:
        acc = np.zeros((len(conds), len(y))); G = np.zeros((len(conds), 3)); ns = 0
        for seed in rseeds.get(name, seeds):
            if not all(os.path.exists(f'{OUT}/benchmark/{name}/seed{seed}/{p}.npz') for p in pids): continue
            for p in pids:
                z = np.load(f'{OUT}/benchmark/{name}/seed{seed}/{p}.npz'); acc[:, z['idx']] += z['probs']; G += z['gates'] * len(z['idx']) / len(y)
            ns += 1
        ENS[name] = acc / ns; ENS[name + '|gate'] = G / ns; ENS[name + '|n'] = ns
    sel = lambda f: np.array([i for i, c in enumerate(conds) if f(c)])
    SETS = {'clean': sel(lambda c: c[0] == 'clean'),
            'D1_all': sel(lambda c: c[0] == 'D1'), 'D2_all': sel(lambda c: c[0] == 'D2'),
            'D1_eeg': sel(lambda c: c[0] == 'D1' and c[1] == 'eeg'), 'D1_facial': sel(lambda c: c[0] == 'D1' and c[1] == 'facial'),
            'D2_eeg': sel(lambda c: c[0] == 'D2' and c[1] == 'eeg'), 'D2_facial': sel(lambda c: c[0] == 'D2' and c[1] == 'facial')}
    res = {'n_seeds': {m: int(ENS[m + '|n']) for m in ALL}, 'curves': {}, 'summary': {}, 'contrasts': {}, 'gate_weights': {}}
    A = {m: auc_rows(ENS[m], y) for m in ALL}
    for m in ALL:
        res['curves'][m] = {'clean': float(A[m][0])}
        for typ in TYPES:
            for mod in MODS:
                res['curves'][m][f'{typ}|{mod}'] = [float(A[m][sel(lambda c: c[0] == typ and c[1] == mod and c[2] == r)].mean()) for r in RATES[1:]]
        res['summary'][m] = {s: float(A[m][ix].mean()) for s, ix in SETS.items()}
        if m in MODELS and MODELS[m][0] == 'gated':
            g = ENS[m + '|gate']
            res['gate_weights'][m] = {'clean': g[0].round(4).tolist()}
            for typ in TYPES:
                for mod in MODS:
                    res['gate_weights'][m][f'{typ}|{mod}|r=1'] = g[sel(lambda c: c[0] == typ and c[1] == mod and c[2] == 1.0)].mean(0).round(4).tolist()
    rng = np.random.RandomState(0); by = {p: np.where(win['pid'] == p)[0] for p in pids}; B = 2000
    boot = {m: {s: np.zeros(B) for s in SETS} for m in ALL}
    for b in range(B):
        ix = np.concatenate([by[p] for p in rng.choice(pids, len(pids), replace=True)])
        if y[ix].sum() in (0, len(ix)): continue
        for m in ALL:
            a = auc_rows(ENS[m][:, ix], y[ix])
            for s, cx in SETS.items(): boot[m][s][b] = a[cx].mean()
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for m in ALL: res['summary'][m + '|ci'] = {s: ci(boot[m][s]) for s in SETS}
    for a_, b_ in [('caft_qa', 'blind_qa'), ('caft_qa', 'concat_qa'), ('caft_qa', 'caft'), ('concat_qa', 'concat'), ('caft', 'concat')] + [('caft_qa', r) for r in REFS] + [('caft', r) for r in REFS if r in ('rf_all', 'rf_perf')]:
        res['contrasts'][f'{a_} - {b_}'] = {s: {'delta': res['summary'][a_][s] - res['summary'][b_][s], 'ci': ci(boot[a_][s] - boot[b_][s])} for s in SETS}
    json.dump(res, open(f'{OUT}/benchmark.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[2:]] or list(range(42, 52))
    train(seeds) if sys.argv[1] == 'train' else evaluate(seeds)
