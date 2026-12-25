"""Dense training (see DENSE_RULE.md). Resumable.
Usage: BENCH=./work/final CAFT_WORK=./work python numpy_impl/dense.py train|refs|eval"""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import design as D
import benchmark as S
from npt import weighted_ce, AdamW
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP
WORK = os.environ.get('CAFT_WORK', './work'); SEEDS = [42, 43, 44, 45, 46]
NEURAL = {'caft_dense': False, 'caft_qa_dense': True}; REFS = {'rf_perf_dense': 'perf', 'rf_all_dense': 'all'}


def dense_windows(W=10, H=3, g=5):
    cache = os.path.join(WORK, 'dense_windows.pkl')
    if os.path.exists(cache): return pickle.load(open(cache, 'rb'))
    df = pd.read_pickle(os.path.join(WORK, 'rounds.pkl')); groups = D.feature_groups(df)
    dfn = D.causal_normalize(df, sum(groups.values(), [])); rows = []
    for sid, s in df.groupby('session_id'):
        rounds = sorted(s['round'].astype(int)); rset = set(rounds); presses = D.press_rounds(s); pid = s['participant_id'].iloc[0]
        for end in rounds:
            if not all(r in rset for r in range(end - W + 1, end + 1)): continue
            if any(end - W + 1 <= p <= end for p in presses): continue
            if any(end < p <= end + H for p in presses): lab = 1
            elif all(abs(end - p) > g for p in presses): lab = 0
            else: continue
            rows.append(dict(session_id=sid, participant_id=pid, end_round=end, label=lab, set_id=-1))
    win = D.extract_windows(dfn, pd.DataFrame(rows), groups, W)
    pickle.dump(win, open(cache, 'wb')); return win


def folds(win, seed):
    pids = sorted(set(win['pid']))
    for k, pid in enumerate(pids):
        pool = [p for p in pids if p != pid]; val_p = set(RB.split_val(pool, seed * 1000 + k, HP['n_val']))
        yield k, pid, np.where(win['pid'] == pid)[0], np.where(np.isin(win['pid'], list(val_p)))[0], {pid} | val_p


def fit_dense(dw, dtr, win, va, augment, seed):
    model = S.make(win, 'gated', True, seed); opt = AdamW(model.params(), lr=HP['lr'], wd=HP['weight_decay'])
    p = dw['y'][dtr].mean(); w = np.array([1.0, (1 - p) / max(p, 1e-4)])
    pv = win['y'][va].mean(); wv = np.array([1.0, (1 - pv) / max(pv, 1e-4)])
    xv, qv, yv = N.sub(win, va); P = S.pools(dw, dtr) if augment else None
    best, state, left = float('inf'), None, HP['patience']
    rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
    for _ in range(HP['max_epochs']):
        perm = rng.permutation(dtr)
        for i in range(0, len(perm), HP['batch']):
            xb, qb, yb = N.sub(dw, perm[i:i + HP['batch']])
            if augment:
                for b in range(len(yb)):
                    if arng.rand() < 0.5:
                        mod = S.MODS[arng.randint(2)]; r = S.RATES[1 + arng.randint(4)]; typ = S.TYPES[arng.randint(2)]
                        xs, qs = S.degrade({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                        for m in xb: xb[m][b] = xs[m][0]
                        qb[b] = qs[0]
            opt.zero_grad(); weighted_ce(model.forward(xb, qb, train=True), yb, w).backward(); opt.step()
        vl = float(weighted_ce(model.forward(xv, qv, train=False), yv, wv).data)
        if vl < best - 1e-5: best, left, state = vl, HP['patience'], model.state()
        else:
            left -= 1
            if left <= 0: break
    model.load(state); return model, RB.best_f1_cutoff(yv, N.predict(model, xv, qv))


def train():
    win = N.load_windows(); dw = dense_windows(); rev = os.environ.get('REVERSE') == '1'
    print('dense windows', len(dw['y']), 'positive', int(dw['y'].sum()), flush=True)
    items = list(NEURAL.items())[::-1] if rev else list(NEURAL.items())
    for name, augment in items:
        for seed in (SEEDS[::-1] if rev else SEEDS):
            t0 = time.time(); fl = list(folds(win, seed))
            for k, pid, te, va, excl in (fl[::-1] if rev else fl):
                path = f'{OUT}/dense/{name}/seed{seed}/{pid}.npz'
                if os.path.exists(path): continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                dtr = np.where(~np.isin(dw['pid'], list(excl)))[0]
                model, cut = fit_dense(dw, dtr, win, va, augment, seed)
                xt, qt, yt = N.sub(win, te); np.savez(path, idx=te, prob=N.predict(model, xt, qt), cutoff=cut)
            print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)


def refs():
    win = N.load_windows(); dw = dense_windows()
    F = lambda w, idx, fs: np.concatenate([D.summary_features(w['X'][m][idx].astype(float)) for m in RB.FEATURE_SETS[fs]], 1)
    for name, fs in REFS.items():
        for seed in SEEDS:
            for k, pid, te, va, excl in folds(win, seed):
                path = f'{OUT}/dense/{name}/seed{seed}/{pid}.npz'
                if os.path.exists(path): continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                dtr = np.where(~np.isin(dw['pid'], list(excl)))[0]
                cut = RB.best_f1_cutoff(win['y'][va], RB.classical('rf', seed).fit(F(dw, dtr, fs), dw['y'][dtr]).predict_proba(F(win, va, fs))[:, 1])
                dfit = np.where(dw['pid'] != pid)[0]                       # training + validation participants, as in the main run
                m = RB.classical('rf', seed).fit(F(dw, dfit, fs), dw['y'][dfit])
                np.savez(path, idx=te, prob=m.predict_proba(F(win, te, fs))[:, 1], cutoff=cut)
            print(f'done {name} seed {seed}', flush=True)


def evaluate():
    from scipy.stats import rankdata
    win = N.load_windows(); pids = sorted(set(win['pid'])); y = win['y'].astype(int)
    def ens(folder, name, seeds, key):
        p = np.zeros(len(y)); n = 0
        for s in seeds:
            if not all(os.path.exists(f'{OUT}/{folder}/{name}/seed{s}/{q}.npz') for q in pids): continue
            for q in pids:
                z = np.load(f'{OUT}/{folder}/{name}/seed{s}/{q}.npz'); p[z['idx']] += z[key][0] if key == 'probs' else z[key]
            n += 1
        return (p / n, n) if n else (None, 0)
    P = {}; ns = {}
    for name in list(NEURAL) + list(REFS): P[name], ns[name] = ens('dense', name, SEEDS, 'prob')
    for name, sd in [('caft', range(42, 52)), ('caft_qa', range(42, 52)), ('rf_perf', SEEDS), ('rf_all', SEEDS)]: P[name], ns[name] = ens('benchmark', name, sd, 'probs')
    P = {k: v for k, v in P.items() if v is not None}
    def auc(p, yy): r = rankdata(p); n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
    rng = np.random.RandomState(0); by = {q: np.where(win['pid'] == q)[0] for q in pids}
    boot = {k: [] for k in P}
    for b in range(2000):
        ix = np.concatenate([by[q] for q in rng.choice(pids, len(pids), replace=True)])
        for k in P: boot[k].append(auc(P[k][ix], y[ix]))
    boot = {k: np.array(v) for k, v in boot.items()}; ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res = {'n_seeds': {k: ns[k] for k in P}, 'roc_auc': {k: {'auc': float(auc(P[k], y)), 'ci': ci(boot[k])} for k in P}, 'contrasts': {}}
    for a in NEURAL:
        if a not in P: continue
        for b in ['rf_perf', 'rf_perf_dense', 'rf_all', 'rf_all_dense', 'caft', 'caft_qa']:
            if b in P: res['contrasts'][f'{a} - {b}'] = {'delta': float(auc(P[a], y) - auc(P[b], y)), 'ci': ci(boot[a] - boot[b])}
    json.dump(res, open(f'{OUT}/dense.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'train': train, 'refs': refs, 'eval': evaluate}[sys.argv[1]]()
