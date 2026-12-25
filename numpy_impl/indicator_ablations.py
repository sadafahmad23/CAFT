"""Indicator-ablation training runs (INDICATOR_ABLATIONS_RULE.md, C1-C3 and C6). Resumable.
Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/indicator_ablations.py <name> [<name> ...]
names: fps_std fps_qa nofc_std nofc_qa gate_rm feat_rm caft_c3 T5 T7 T15"""
import sys, os, time, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import design as D, benchmark as S
from npt import weighted_ce, AdamW
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP; W = os.environ.get('CAFT_WORK', './work')

def base_frames():
    df = pd.read_pickle(f'{W}/rounds.pkl'); groups = D.feature_groups(df); return df, groups

def win_fps():
    """Windows in which the facial frame count is replaced by frames per second of round duration."""
    df, groups = base_frames(); df = df.copy(); df['facial_n_frames'] = df['facial_n_frames'] / df['perf_Time'].where(df['perf_Time'] > 0)
    dfn = D.causal_normalize(df, sum(groups.values(), [])); des = pd.read_csv(f'{OUT}/design.csv', dtype={'participant_id': str})
    win = D.extract_windows(dfn, des, groups); ref = N.load_windows()
    assert (win['y'] == ref['y']).all() and np.allclose(win['X']['eeg'], ref['X']['eeg'], equal_nan=True) and np.allclose(win['X']['facial'][:, :, :2], ref['X']['facial'][:, :, :2], equal_nan=True)
    assert np.allclose(win['Q'][:, :, 2], win['X']['facial'][:, :, 2], equal_nan=True); return win

def win_T(T):
    ref = N.load_windows()
    if T < 10:
        w = dict(ref); w['X'] = {m: a[:, -T:] for m, a in ref['X'].items()}; w['Q'] = ref['Q'][:, -T:]; w['keep'] = np.arange(len(ref['y'])); return w
    df, groups = base_frames(); dfn = D.causal_normalize(df, sum(groups.values(), [])); des = pd.read_csv(f'{OUT}/design.csv', dtype={'participant_id': str})
    have = {s: set(g['round']) for s, g in dfn.groupby('session_id')}
    keep = np.array([i for i, r in enumerate(des.itertuples(index=False)) if all(k in have[r.session_id] for k in range(int(r.end_round) - T + 1, int(r.end_round) + 1))])
    w = D.extract_windows(dfn, des.iloc[keep].reset_index(drop=True), groups, W=T); assert (w['y'] == ref['y'][keep]).all() and np.allclose(w['X']['perf'][:, -10:], ref['X']['perf'][keep], equal_nan=True)
    w['keep'] = keep; return w

def m_nofc(x, q):
    x = {m: a.copy() for m, a in x.items()}; q = q.copy(); x['facial'][:, :, 2] = 0.0; q[:, :, 2] = 0.0; return x, q
def m_feat(x, q):
    x = {m: a.copy() for m, a in x.items()}
    for m in S.IND: x[m][:, :, S.IND[m]] = 0.0
    return x, q
ident = lambda x, q: (x, q)
#        windows, gate_q, augment, mask
SPEC = {'fps_std': ('fps', True, False, ident), 'fps_qa': ('fps', True, True, ident), 'nofc_std': ('fps', True, False, m_nofc), 'nofc_qa': ('fps', True, True, m_nofc),
        'gate_rm': ('ref', False, True, ident), 'feat_rm': ('ref', True, True, m_feat), 'caft_c3': ('ref', True, True, ident), 'caft_qa_s2': ('ref', True, True, ident), 'caft_s2': ('ref', True, False, ident), 'T5': (5, True, True, ident), 'T7': (7, True, True, ident), 'T15': (15, True, True, ident)}

def fit(win, tr, va, gate_q, augment, mask, seed, P):
    model = S.make(win, 'gated', gate_q, seed); opt = AdamW(model.params(), lr=HP['lr'], wd=HP['weight_decay'])
    p = win['y'][tr].mean(); w = np.array([1.0, (1 - p) / max(p, 1e-4)]); xv, qv, yv = N.sub(win, va); xv, qv = mask(xv, qv)
    best, state, left = float('inf'), None, HP['patience']; rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
    for _ in range(HP['max_epochs']):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), HP['batch']):
            xb, qb, yb = N.sub(win, perm[i:i + HP['batch']])
            if augment:
                for b in range(len(yb)):
                    if arng.rand() < 0.5:
                        mod = S.MODS[arng.randint(2)]; r = S.RATES[1 + arng.randint(4)]; typ = S.TYPES[arng.randint(2)]
                        xs, qs = S.degrade({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                        for m in xb: xb[m][b] = xs[m][0]
                        qb[b] = qs[0]
            xb, qb = mask(xb, qb); opt.zero_grad(); weighted_ce(model.forward(xb, qb, train=True), yb, w).backward(); opt.step()
        vl = float(weighted_ce(model.forward(xv, qv, train=False), yv, w).data)
        if vl < best - 1e-5: best, left, state = vl, HP['patience'], model.state()
        else:
            left -= 1
            if left <= 0: break
    model.load(state); return model

def c3_conditions(xt, qt, P, k, base):
    """Wrong-indicator conditions (C3). base: list of (cond, xd, qd) for clean and the real-replacement conditions."""
    out = []
    def setind(x, q, xi, qi):
        x = {m: a.copy() for m, a in x.items()}
        for m in S.IND: x[m][:, :, S.IND[m]] = xi[m][:, :, S.IND[m]]
        return x, qi.copy()
    for j, (c, xd, qd) in enumerate(base):
        rng = np.random.RandomState(777 + 1000 * k + j); B, Tn = qd.shape[:2]; perm = rng.permutation(B * Tn); xs = {m: a.copy() for m, a in xd.items()}; qs = qd.copy()
        for m in S.IND:
            for col, qc in zip(S.IND[m], S.QCOL[m]):
                v = xd[m][:, :, col].reshape(-1)[perm].reshape(B, Tn); xs[m][:, :, col] = v; qs[:, :, qc] = v
        out.append((('shuffled',) + c, xs, qs))
        z = {m: np.zeros_like(a) for m, a in xd.items()}; out.append((('missing',) + c, *setind(xd, qd, z, np.zeros_like(qd))))
        if c[0] != 'clean':
            out.append((('stale',) + c, *setind(xd, qd, xt, qt))); out.append((('false_alarm',) + c, *setind(xt, qt, xd, qd)))
    return out

def run(name):
    kind, gate_q, augment, mask = SPEC[name]; win = win_fps() if kind == 'fps' else N.load_windows() if kind == 'ref' else win_T(kind)
    pids = sorted(set(win['pid'])); allp = sorted(set(N.load_windows()['pid'])); conds = [c for c in S.conditions() if c[0] in ('clean', 'D1')]
    for seed in (range(52, 62) if name.endswith('_s2') else range(42, 52)):
        t0 = time.time()
        for pid in pids:
            k = allp.index(pid); path = f'{OUT}/ablations/{name}/seed{seed}/{pid}.npz'
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True); te = np.where(win['pid'] == pid)[0]; pool = [p for p in allp if p != pid]; val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
            va = np.where(np.isin(win['pid'], list(val_p)))[0]; tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]; P = S.pools(win, tr)
            model = fit(win, tr, va, gate_q, augment, mask, seed, P); xt, qt, yt = N.sub(win, te); base = []; probs = []
            for typ, mod, r, dr in conds:
                if typ == 'clean': xd, qd = xt, qt
                else: xd, qd = S.degrade(xt, qt, mod, r, typ, P, np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr))
                base.append(((typ, mod, r, dr), xd, qd)); probs.append(N.predict(model, *mask(xd, qd)))
            extra = c3_conditions(xt, qt, P, k, base) if name == 'caft_c3' else []
            ep = np.array([N.predict(model, x, q) for _, x, q in extra]) if extra else np.zeros((0, len(te)))
            np.savez(path, idx=te, probs=np.array(probs), y=yt, extra=ep, extra_names=np.array(['|'.join(map(str, c)) for c, _, _ in extra]), keep=win.get('keep', np.arange(len(win['y'])))[te])
        print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)

if __name__ == '__main__':
    for n in sys.argv[1:]: run(n)
    print('FINISHED', ' '.join(sys.argv[1:]), flush=True)
