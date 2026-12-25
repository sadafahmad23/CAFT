"""Electrode-level reliability gate (ELECTRODE_RULE.md).
Usage: electrode.py build <eeg_root> | electrode.py train tcaft|hcaft | electrode.py eval <out.json>     (CAFT_WORK / BENCH as elsewhere)"""
import sys, os, json, pickle, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import design as D
import benchmark as S
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP
WORK = os.environ.get('CAFT_WORK', './work'); STREAMS = ['a', 'b', 'd', 'g', 't', 'Aa', 'Ab', 'Ad', 'Ag', 'At', 'as', 'bs', 'ds', 'gs', 'ts', 'eeg', 'h']; NE = 4; NF = 2 * len(STREAMS)

def build(root):
    rows = []
    for sess in sorted(os.listdir(root)):
        for fn in os.listdir(os.path.join(root, sess)):
            try: rnd = int(fn.split('_')[-1])
            except ValueError: continue
            acc = {s: [] for s in STREAMS}
            for line in open(os.path.join(root, sess, fn)):
                p = line.split()
                if len(p) == 5 and p[0] in acc:
                    try: acc[p[0]].append([float(z) for z in p[1:]])
                    except ValueError: pass
            r = {'session_id': sess, 'round': rnd}
            for s in STREAMS:
                a = np.array(acc[s]) if acc[s] else np.full((1, 4), np.nan)
                for e in range(NE): r[f'e{e}_{s}_mean'] = np.nanmean(a[:, e]); r[f'e{e}_{s}_std'] = np.nanstd(a[:, e])
            rows.append(r)
    E = pd.DataFrame(rows); df = pd.read_pickle(f'{WORK}/rounds.pkl')[['session_id', 'round']].merge(E, on=['session_id', 'round'], how='left')
    cols = [f'e{e}_{s}_{k}' for e in range(NE) for s in STREAMS for k in ('mean', 'std')]; print('rounds', len(df), 'without electrode data', int(df[cols[0]].isna().sum()))
    dfn = D.causal_normalize(df, cols); des = pd.read_csv(f'{OUT}/design.csv', dtype={'participant_id': str}); key = {(s, r): i for i, (s, r) in enumerate(zip(dfn.session_id, dfn['round']))}
    X = np.zeros((len(des), 10, NE, NF), np.float32)
    for i, (s, e) in enumerate(zip(des.session_id, des.end_round)):
        X[i] = dfn.iloc[[key[(s, r)] for r in range(int(e) - 9, int(e) + 1)]][cols].to_numpy(np.float32).reshape(10, NE, NF)
    win = N.load_windows(); assert (win['y'] == des.label.values).all() and len(win['y']) == len(des)
    # agreement check: electrode-mean of the contact feature against the aggregated contact feature is not expected to be equal after normalisation; report correlation
    c = np.corrcoef(X[:, :, :, NF - 2].mean(2).ravel(), win['X']['eeg'][:, :, 10].ravel())[0, 1]; print('correlation of mean electrode contact with aggregated contact feature: %.3f' % c)
    np.save(f'{WORK}/eeg_electrode.npy', X); print('saved', X.shape)

def models():
    import torch, torch.nn as nn
    sys.path.insert(0, os.path.join(HERE, '..')); import models as MM
    class H(MM.CAFT):
        def __init__(s, dims, **kw):
            super().__init__(dims, **kw); d = s.head.in_features
            s.eenc = nn.Sequential(nn.Linear(NF, d), nn.GELU(), nn.LayerNorm(d)); s.eemb = nn.Parameter(torch.zeros(NE, d)); s.escore = nn.Linear(d + 2, 1); del s.enc['eeg']
        def forward(s, x, q):
            he = s.eenc(x['eegE']) + s.eemb; a = torch.softmax(s.escore(torch.cat([he, x['eegE'][..., NF - 2:]], -1)).squeeze(-1), -1); s.last_alpha = a.detach(); heeg = (a.unsqueeze(-1) * he).sum(2)
            h = [heeg if m == 'eeg' else s.enc[m](x[m]) for m in s.names]
            g = torch.softmax(s.gate(torch.cat(h + [q], dim=-1)), dim=-1); s.last_gate = g.detach(); z = sum(g[..., i:i + 1] * h[i] for i in range(len(h))); z = z + s.pe[:, :z.shape[1]]
            for layer in s.layers: z = layer(z)
            return s.head(z[:, -1])
    return MM.CAFT, H

def pools2(win, XE, tr):
    P = S.pools(win, tr); e = win['X']['eeg'][tr].reshape(-1, 36).astype(float); m = e[:, 10] >= np.quantile(e[:, 10], 0.9); P['eegE_pool'] = XE[tr].reshape(-1, NE, NF)[m].astype(float)
    P['eegE_ind'] = np.quantile(XE[tr].reshape(-1, NE, NF)[:, :, NF - 2:], 0.95, axis=0); return P

def degrade2(x, q, mod, r, typ, P, rng):
    """Same events as benchmark.degrade; an EEG round is replaced in both representations by the same pool round."""
    x = {m: a.copy() for m, a in x.items()}; q = q.copy(); B, Tn, d = x[mod].shape; n = int(round(r * Tn))
    for b in range(B):
        rounds = rng.choice(Tn, n, replace=False)
        if typ == 'D1':
            pool = P[mod + '_pool']; j = rng.randint(0, len(pool), n); new = pool[j]
            if mod == 'eeg': x['eegE'][b, rounds] = P['eegE_pool'][j]
        else:
            new = rng.normal(0, 3.0, (n, d)); new[:, S.IND[mod]] = P[mod + '_ind']
            if mod == 'eeg':
                ne = np.random.RandomState(rng.randint(1 << 30)).normal(0, 3.0, (n, NE, NF)); ne[:, :, NF - 2:] = P['eegE_ind']; x['eegE'][b, rounds] = ne
        x[mod][b, rounds] = new; q[b][np.ix_(rounds, S.QCOL[mod])] = new[:, S.IND[mod]]
    return x, q

def sub2(win, XE, idx):
    x, q, y = N.sub(win, idx); x['eegE'] = XE[idx].astype(np.float64); return x, q, y

def train(name):
    import torch, torch.nn as nn
    torch.set_num_threads(1); C, H = models(); win = N.load_windows(); XE = np.load(f'{WORK}/eeg_electrode.npy'); pids = sorted(set(win['pid'])); conds = list(S.conditions())
    T = lambda x: {m: torch.tensor(a, dtype=torch.float32) for m, a in x.items()}
    for seed in range(42, 52):
        t0 = time.time()
        for k, pid in enumerate(pids):
            path = f'{OUT}/electrode/{name}/seed{seed}/{pid}.npz'
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True); torch.manual_seed(seed)
            te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]; val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
            va = np.where(np.isin(win['pid'], list(val_p)))[0]; tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]; P = pools2(win, XE, tr)
            dims = {'eeg': 36, 'perf': 9, 'facial': 3}; net = (C if name == 'tcaft' else H)(dims, q_dim=3, d_model=HP['d_model'], n_heads=HP['n_heads'], n_layers=HP['n_layers'], dropout=HP['dropout'], fusion='gated')
            opt = torch.optim.AdamW(net.parameters(), lr=HP['lr'], weight_decay=HP['weight_decay']); p = win['y'][tr].mean(); lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, (1 - p) / max(p, 1e-4)], dtype=torch.float32))
            xv, qv, yv = sub2(win, XE, va); Xv, Qv, Yv = T(xv), torch.tensor(qv, dtype=torch.float32), torch.tensor(yv)
            best, state, left = float('inf'), None, HP['patience']; rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
            for _ in range(HP['max_epochs']):
                perm = rng.permutation(tr); net.train()
                for i in range(0, len(perm), HP['batch']):
                    xb, qb, yb = sub2(win, XE, perm[i:i + HP['batch']])
                    for b in range(len(yb)):
                        if arng.rand() < 0.5:
                            mod = S.MODS[arng.randint(2)]; r = S.RATES[1 + arng.randint(4)]; typ = S.TYPES[arng.randint(2)]
                            xs, qs = degrade2({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                            for m in xb: xb[m][b] = xs[m][0]
                            qb[b] = qs[0]
                    opt.zero_grad(); lossf(net(T(xb), torch.tensor(qb, dtype=torch.float32)), torch.tensor(yb)).backward(); opt.step()
                net.eval()
                with torch.no_grad(): vl = float(lossf(net(Xv, Qv), Yv))
                if vl < best - 1e-5: best, left, state = vl, HP['patience'], {a: b_.clone() for a, b_ in net.state_dict().items()}
                else:
                    left -= 1
                    if left <= 0: break
            net.load_state_dict(state); net.eval()
            def pred(x, q):
                with torch.no_grad(): return torch.softmax(net(T(x), torch.tensor(q, dtype=torch.float32)), 1)[:, 1].numpy()
            pv = pred(xv, qv); xt, qt, yt = sub2(win, XE, te); probs = np.zeros((len(conds), len(te)))
            for c, (typ, mod, r, dr) in enumerate(conds):
                if typ == 'clean': xd, qd = xt, qt
                else: xd, qd = degrade2(xt, qt, mod, r, typ, P, np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr))
                probs[c] = pred(xd, qd)
                if c == 0: alpha = net.last_alpha.numpy() if name == 'hcaft' else np.zeros((len(te), 10, NE))
            np.savez(path, idx=te, probs=probs, y=yt, val_idx=va, val_probs=pv, val_y=yv, alpha=alpha)
        print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)

def evaluate(dst):
    from scipy.stats import rankdata, spearmanr, binomtest
    win = N.load_windows(); XE = np.load(f'{WORK}/eeg_electrode.npy'); y = win['y'].astype(int); pid = win['pid']; pids = sorted(set(pid)); conds = list(S.conditions()); D1 = np.array([i for i, c in enumerate(conds) if c[0] == 'D1'])
    auc1 = lambda p, yy: (rankdata(p)[yy == 1].sum() - yy.sum() * (yy.sum() + 1) / 2) / (yy.sum() * (len(yy) - yy.sum()))
    res = {}; P = {}; A = None
    for name in ('tcaft', 'hcaft'):
        acc = np.zeros((len(conds), len(y))); va = []; al = np.zeros((len(y), 10, NE))
        for seed in range(42, 52):
            for p in pids:
                z = np.load(f'{OUT}/electrode/{name}/seed{seed}/{p}.npz'); acc[:, z['idx']] += z['probs'] / 10; va.append(auc1(z['val_probs'], z['val_y'].astype(int))); al[z['idx']] += z['alpha'] / 10
        P[name] = acc; res[name] = {'validation_auc_mean': float(np.mean(va)), 'validation_auc_sd_over_fits': float(np.std(va))}
        if name == 'hcaft': A = al
    def aucs(Pm, yy):
        r = rankdata(Pm, axis=1); n1 = yy.sum(); return (r[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
    f = {'clean': lambda m, ix: float(aucs(P[m][:1, ix], y[ix])[0]), 'primary': lambda m, ix: float(aucs(P[m][np.ix_(D1, ix)], y[ix]).mean())}
    rng = np.random.RandomState(0); by = {p: np.where(pid == p)[0] for p in pids}; BOOT = [np.concatenate([by[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]; allix = np.arange(len(y))
    for s, fn in f.items():
        b = {m: np.array([fn(m, ix) for ix in BOOT if 0 < y[ix].sum() < len(ix)]) for m in P}
        for m in P: res[m][s] = {'auc': fn(m, allix), 'ci': [float(np.percentile(b[m], 2.5)), float(np.percentile(b[m], 97.5))]}
        d = b['hcaft'] - b['tcaft']; res[f'hcaft - tcaft | {s}'] = {'delta': fn('hcaft', allix) - fn('tcaft', allix), 'ci': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    rs = []
    for p in pids:
        a = A[by[p]].ravel(); c = XE[by[p]][:, :, :, NF - 2].ravel(); r = spearmanr(a, c).correlation
        if np.isfinite(r): rs.append(float(r))
    neg = int(sum(r < 0 for r in rs)); res['H-E'] = {'participants': len(rs), 'negative': neg, 'median_rho': float(np.median(rs)), 'sign_p': float(binomtest(neg, len(rs), 0.5).pvalue), 'per_participant': [round(r, 3) for r in rs], 'mean_alpha_by_electrode': A.mean((0, 1)).round(4).tolist()}
    res['selection'] = 'hCAFT' if res['hcaft']['validation_auc_mean'] > res['tcaft']['validation_auc_mean'] else 'CAFT retained'
    json.dump(res, open(dst, 'w'), indent=1); print(json.dumps(res, indent=1))

if __name__ == '__main__':
    {'build': build, 'train': train, 'eval': evaluate}[sys.argv[1]](*sys.argv[2:])
