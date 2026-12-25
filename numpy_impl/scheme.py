"""Training-scheme comparison (SCHEME_RULE.md). Usage: scheme.py train [names...] | eval"""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S
from npt import weighted_ce, AdamW
N, OUT, HP, RB = S.N, S.OUT, S.HP, S.RB
SCHEMES = ['caft_drop', 'caft_gauss', 'caft_real']; SEEDS = [int(s) for s in os.environ.get('SEEDS', '').split()] or list(range(42, 52))

def fit(win, tr, va, scheme, seed, P):
    model = S.make(win, 'gated', True, seed); opt = AdamW(model.params(), lr=HP['lr'], wd=HP['weight_decay'])
    p = win['y'][tr].mean(); w = np.array([1.0, (1 - p) / max(p, 1e-4)])
    xv, qv, yv = N.sub(win, va)
    best, state, left = float('inf'), None, HP['patience']
    rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
    for _ in range(HP['max_epochs']):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), HP['batch']):
            xb, qb, yb = N.sub(win, perm[i:i + HP['batch']])
            xb = {m: a.copy() for m, a in xb.items()}; qb = qb.copy()
            for b in range(len(yb)):
                if arng.rand() < 0.5:
                    mod = S.MODS[arng.randint(2)]; r = S.RATES[1 + arng.randint(4)]; arng.randint(2)
                    if scheme == 'caft_drop':
                        xb[mod][b] = 0.0; qb[b][:, S.QCOL[mod]] = 0.0
                    else:
                        typ = 'D1' if scheme == 'caft_real' else 'D2'
                        xs, qs = S.degrade({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                        for m in xb: xb[m][b] = xs[m][0]
                        qb[b] = qs[0]
            opt.zero_grad(); weighted_ce(model.forward(xb, qb, train=True), yb, w).backward(); opt.step()
        vl = float(weighted_ce(model.forward(xv, qv, train=False), yv, w).data)
        if vl < best - 1e-5: best, left, state = vl, HP['patience'], model.state()
        else:
            left -= 1
            if left <= 0: break
    model.load(state)
    return model, RB.best_f1_cutoff(yv, N.predict(model, xv, qv))

def train(names):
    win = N.load_windows(); pids = sorted(set(win['pid'])); conds = list(S.conditions())
    for name in names:
        for seed in SEEDS:
            t0 = time.time()
            for k, pid in enumerate(pids):
                path = f'{OUT}/benchmark/{name}/seed{seed}/{pid}.npz'
                if os.path.exists(path): continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]
                val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
                va = np.where(np.isin(win['pid'], list(val_p)))[0]
                tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
                P = S.pools(win, tr); model, cut = fit(win, tr, va, name, seed, P)
                xt, qt, yt = N.sub(win, te); probs = np.zeros((len(conds), len(te))); gates = np.zeros((len(conds), 3))
                for c, (typ, mod, r, dr) in enumerate(conds):
                    if typ == 'clean': xd, qd = xt, qt
                    else:
                        crng = np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr)
                        xd, qd = S.degrade(xt, qt, mod, r, typ, P, crng)
                    probs[c] = N.predict(model, xd, qd); gates[c] = model.last_gate.mean((0, 1))
                np.savez(path, idx=te, probs=probs, y=yt, cutoff=cut, gates=gates)
            print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)

def evaluate():
    win = N.load_windows(); pids = sorted(set(win['pid'])); conds = list(S.conditions()); y = win['y'].astype(int)
    ALL = ['caft', 'caft_drop', 'caft_gauss', 'caft_real', 'caft_qa']; ENS = {}
    for name in ALL:
        acc = np.zeros((len(conds), len(y)))
        for seed in SEEDS:
            for p in pids:
                z = np.load(f'{OUT}/benchmark/{name}/seed{seed}/{p}.npz'); acc[:, z['idx']] += z['probs']
        ENS[name] = acc / len(SEEDS)
    sel = lambda f: np.array([i for i, c in enumerate(conds) if f(c)])
    SETS = {'clean': sel(lambda c: c[0] == 'clean'), 'D1_all': sel(lambda c: c[0] == 'D1'), 'D2_all': sel(lambda c: c[0] == 'D2'),
            'D1_eeg': sel(lambda c: c[0] == 'D1' and c[1] == 'eeg'), 'D1_facial': sel(lambda c: c[0] == 'D1' and c[1] == 'facial')}
    res = {'summary': {m: {s: float(S.auc_rows(ENS[m], y)[ix].mean()) for s, ix in SETS.items()} for m in ALL}, 'contrasts': {}}
    rng = np.random.RandomState(0); by = {p: np.where(win['pid'] == p)[0] for p in pids}; B = 2000
    boot = {m: {s: np.zeros(B) for s in SETS} for m in ALL}
    for b in range(B):
        ix = np.concatenate([by[p] for p in rng.choice(pids, len(pids), replace=True)])
        for m in ALL:
            a = S.auc_rows(ENS[m][:, ix], y[ix])
            for s, cx in SETS.items(): boot[m][s][b] = a[cx].mean()
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for a_, b_ in [('caft_qa', 'caft_drop'), ('caft_qa', 'caft_gauss'), ('caft_qa', 'caft_real'), ('caft_real', 'caft_drop'), ('caft_drop', 'caft'), ('caft_gauss', 'caft'), ('caft_real', 'caft')]:
        res['contrasts'][f'{a_} - {b_}'] = {s: {'delta': res['summary'][a_][s] - res['summary'][b_][s], 'ci': ci(boot[a_][s] - boot[b_][s])} for s in SETS}
    json.dump(res, open(f'{OUT}/scheme.json', 'w'), indent=1)
    for m in ALL: print(m, {s: round(v, 3) for s, v in res['summary'][m].items()})
    for k, v in res['contrasts'].items(): print(k, {s: (round(v[s]['delta'], 3), [round(x, 3) for x in v[s]['ci']]) for s in ('clean', 'D1_all', 'D1_facial', 'D2_all')})

if __name__ == '__main__':
    train(sys.argv[2:] or SCHEMES) if sys.argv[1] == 'train' else evaluate()
