"""NumPy re-run of the neural part of run_benchmark.py (train_neural), identical protocol:
same windows, same validation split (split_val with seed*1000+k), same epoch permutation
(RandomState(seed)), early stopping on validation loss (patience 15, min delta 1e-5),
F1-optimal cutoff on validation participants, test predictions, gate weights.
Writes predictions in the same file format, so the released evaluate.py reads them unchanged.

Usage: python neural_run.py <model_name> <seed> [<seed> ...]
  model_name: std_gated | std_concat | std_gatednoq (gate without quality inputs)
"""
import sys, os, json, types, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, os.path.dirname(__file__))
import design as D
from npt import weighted_ce, AdamW
from caft_np import CAFTnp

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'run_benchmark.py')).read()
for s in ('import torch\n', 'import torch.nn as nn\n', 'from models import CAFT\n'):
    src = src.replace(s, '')
RB = types.ModuleType('RB'); exec(compile(src, 'run_benchmark.py', 'exec'), RB.__dict__)
HP = RB.HP
OUT = os.environ.get('BENCH', os.path.join(os.environ.get('CAFT_WORK', './work'), 'bench'))


def load_windows():
    cache = os.path.join(os.environ.get('CAFT_WORK', './work'), 'windows.pkl')
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    df = pd.read_pickle(os.path.join(os.environ.get('CAFT_WORK', './work'), 'rounds.pkl'))
    groups = D.feature_groups(df); dfn = D.causal_normalize(df, sum(groups.values(), []))
    des = pd.read_csv(f'{OUT}/design.csv', dtype={'participant_id': str})
    win = D.extract_windows(dfn, des, groups)
    pickle.dump(win, open(cache, 'wb')); return win


def predict(model, x, q):
    lg = model.forward(x, q, train=False).data
    e = np.exp(lg - lg.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True))[:, 1]


def sub(win, idx):
    return {m: a[idx].astype(np.float64) for m, a in win['X'].items()}, win['Q'][idx].astype(np.float64), win['y'][idx].astype(int)


def train_neural(win, tr, va, te, fusion, seed, gate_q=True, mod_enc=False):
    dims = {m: a.shape[2] for m, a in win['X'].items()}
    model = CAFTnp(dims, q_dim=win['Q'].shape[2], d_model=HP['d_model'], n_heads=HP['n_heads'],
                   n_layers=HP['n_layers'], dropout=HP['dropout'], fusion=fusion, seed=seed, gate_q=gate_q, mod_enc=mod_enc)
    opt = AdamW(model.params(), lr=HP['lr'], wd=HP['weight_decay'])
    p = win['y'][tr].mean(); w = np.array([1.0, (1 - p) / max(p, 1e-4)])
    xv, qv, yv = sub(win, va)
    best, best_state, left = float('inf'), None, HP['patience']
    rng = np.random.RandomState(seed)
    for _ in range(HP['max_epochs']):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), HP['batch']):
            xb, qb, yb = sub(win, perm[i:i + HP['batch']])
            opt.zero_grad(); L = weighted_ce(model.forward(xb, qb, train=True), yb, w); L.backward(); opt.step()
        vl = float(weighted_ce(model.forward(xv, qv, train=False), yv, w).data)
        if vl < best - 1e-5:
            best, left, best_state = vl, HP['patience'], model.state()
        else:
            left -= 1
            if left <= 0: break
    model.load(best_state)
    pv = predict(model, xv, qv); cut = RB.best_f1_cutoff(yv, pv); model.val_probs = pv
    xt, qt, _ = sub(win, te)
    probs = predict(model, xt, qt)
    gate = model.last_gate.mean(1) if fusion == 'gated' else None
    return probs, cut, model, gate


def main():
    name = sys.argv[1]; seeds = [int(s) for s in sys.argv[2:]] or [42, 43, 44, 45, 46]
    VARIANTS = {'std_gated': ('gated', True, False), 'std_concat': ('concat', True, False),
                'std_gatednoq': ('gated', False, False), 'std_gatedme': ('gated', True, True),
                'std_concatme': ('concat', True, True), 'std_gatedmenoq': ('gated', False, True)}
    fusion, gate_q, mod_enc = VARIANTS[name]
    win = load_windows(); pids = sorted(set(win['pid']))
    for seed in seeds:
        t0 = time.time()
        for k, pid in enumerate(pids):
            path = f'{OUT}/preds/{name}/seed{seed}/{pid}.npz'
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]
            val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
            va = np.where(np.isin(win['pid'], list(val_p)))[0]
            tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
            probs, cut, model, gate = train_neural(win, tr, va, te, fusion, seed, gate_q, mod_enc)
            if seed == 42:
                mp = f'{OUT}/models/{name}'; os.makedirs(mp, exist_ok=True)
                pickle.dump(model.state(), open(f'{mp}/{pid}.pkl', 'wb'))
            extra = {'gate': gate} if gate is not None else {}
            extra.update(val_idx=va, val_probs=model.val_probs, val_y=win['y'][va])
            np.savez(path, idx=te, probs=probs, y=win['y'][te], cutoff=cut, **extra)
        print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
