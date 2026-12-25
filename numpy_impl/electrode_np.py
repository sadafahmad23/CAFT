"""Electrode-level gate in the reference NumPy implementation (ELECTRODE_RULE.md, addendum).
Usage: electrode_np.py train hcaft_np|hcaft_np_std [seeds...] | electrode_np.py eval <out.json>"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S, electrode as E
from npt import T, add, mul, linear, concat, gelu, softmax, layernorm, reshape, weighted_ce, AdamW
from caft_np import CAFTnp, _lin
N, RB, OUT, HP, NE, NF = S.N, S.RB, S.OUT, S.HP, E.NE, E.NF

class HCAFTnp(CAFTnp):
    """CAFT with the EEG encoder replaced by a shared electrode encoder and a contact-conditioned reliability gate.
    All shared layers are created first with the same seed, so their initial values equal those of CAFT."""
    def __init__(self, dims, seed=0, **kw):
        super().__init__(dims, seed=seed, **kw); r = np.random.RandomState(seed + 13); d = self.d
        W, b = _lin(r, NF, d); self.ee = dict(W=W, b=b, g=T(np.ones(d)), beta=T(np.zeros(d)), emb=T(np.zeros((NE, d)))); self.sW, self.sb = _lin(r, d + 2, 1); del self.enc['eeg']; self.last_alpha = None
    def params(self): return list(self.ee.values()) + [self.sW, self.sb] + super().params()
    def forward(self, x, q, train=False):
        xe = x['eegE']; B, Tn = xe.shape[:2]; e = self.ee
        he = add(layernorm(gelu(linear(T(xe), e['W'], e['b'])), e['g'], e['beta']), e['emb'])
        a = softmax(reshape(linear(concat([he, T(xe[..., NF - 2:])], -1), self.sW, self.sb), (B, Tn, NE)), -1); self.last_alpha = a.data
        heeg = None
        for c in range(NE):
            term = mul(a[..., c:c + 1], he[:, :, c]); heeg = term if heeg is None else add(heeg, term)
        h = [heeg if m == 'eeg' else layernorm(gelu(linear(T(x[m]), self.enc[m]['W'], self.enc[m]['b'])), self.enc[m]['g'], self.enc[m]['beta']) for m in self.names]
        g = softmax(linear(concat(h + [T(q)], -1), self.gW, self.gb), -1); self.last_gate = g.data; z = None
        for i in range(len(h)):
            term = mul(g[..., i:i + 1], h[i]); z = term if z is None else add(z, term)
        z = add(z, T(self.pe[:, :z.shape[1]]))
        for L in self.layers: z = self._layer(z, L, train)
        return linear(z[:, -1], self.hW, self.hb)

def degrade_same(x, q, mod, r, typ, P, rng):
    """benchmark.degrade with identical use of rng; the electrode-level copy of a degraded EEG round is the same pool round
    (real replacement) or independent noise from a derived stream (noise)."""
    x = {m: a.copy() for m, a in x.items()}; q = q.copy(); B, Tn, d = x[mod].shape; n = int(round(r * Tn))
    for b in range(B):
        rounds = rng.choice(Tn, n, replace=False)
        if typ == 'D1':
            j = rng.randint(0, len(P[mod + '_pool']), n); new = P[mod + '_pool'][j]
            if mod == 'eeg': x['eegE'][b, rounds] = P['eegE_pool'][j]
        else:
            new = rng.normal(0, 3.0, (n, d)); new[:, S.IND[mod]] = P[mod + '_ind']
            if mod == 'eeg':
                ne = np.random.RandomState(int(abs(new[0, 0]) * 1e6) % (2 ** 31)).normal(0, 3.0, (n, NE, NF)); ne[:, :, NF - 2:] = P['eegE_ind']; x['eegE'][b, rounds] = ne
        x[mod][b, rounds] = new; q[b][np.ix_(rounds, S.QCOL[mod])] = new[:, S.IND[mod]]
    return x, q

def train(name, *seeds):
    augment = name == 'hcaft_np'; win = N.load_windows(); XE = np.load(f'{E.WORK}/eeg_electrode.npy'); pids = sorted(set(win['pid'])); conds = list(S.conditions()); dims = {m: a.shape[2] for m, a in win['X'].items()}
    for seed in [int(s) for s in seeds] or range(42, 52):
        t0 = time.time()
        for k, pid in enumerate(pids):
            path = f'{OUT}/electrode/{name}/seed{seed}/{pid}.npz'
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]; val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
            va = np.where(np.isin(win['pid'], list(val_p)))[0]; tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
            P = E.pools2(win, XE, tr); assert len(P['eegE_pool']) == len(P['eeg_pool'])
            model = HCAFTnp(dims, seed=seed, q_dim=3, d_model=HP['d_model'], n_heads=HP['n_heads'], n_layers=HP['n_layers'], dropout=HP['dropout'], fusion='gated')
            opt = AdamW(model.params(), lr=HP['lr'], wd=HP['weight_decay']); p = win['y'][tr].mean(); w = np.array([1.0, (1 - p) / max(p, 1e-4)])
            xv, qv, yv = E.sub2(win, XE, va); best, state, left = float('inf'), None, HP['patience']; rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
            for _ in range(HP['max_epochs']):
                perm = rng.permutation(tr)
                for i in range(0, len(perm), HP['batch']):
                    xb, qb, yb = E.sub2(win, XE, perm[i:i + HP['batch']])
                    if augment:
                        for b in range(len(yb)):
                            if arng.rand() < 0.5:
                                mod = S.MODS[arng.randint(2)]; r = S.RATES[1 + arng.randint(4)]; typ = S.TYPES[arng.randint(2)]
                                xs, qs = degrade_same({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                                for m in xb: xb[m][b] = xs[m][0]
                                qb[b] = qs[0]
                    opt.zero_grad(); weighted_ce(model.forward(xb, qb, train=True), yb, w).backward(); opt.step()
                vl = float(weighted_ce(model.forward(xv, qv, train=False), yv, w).data)
                if vl < best - 1e-5: best, left, state = vl, HP['patience'], model.state()
                else:
                    left -= 1
                    if left <= 0: break
            model.load(state); pv = N.predict(model, xv, qv); xt, qt, yt = E.sub2(win, XE, te); probs = np.zeros((len(conds), len(te))); alpha = None; alpha_deg = np.zeros((len(conds), NE))
            for c, (typ, mod, r, dr) in enumerate(conds):
                if typ == 'clean': xd, qd = xt, qt
                else: xd, qd = degrade_same(xt, qt, mod, r, typ, P, np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr))
                probs[c] = N.predict(model, xd, qd)
                if c == 0: alpha = model.last_alpha.copy()
            np.savez(path, idx=te, probs=probs, y=yt, val_probs=pv, val_y=yv, alpha=alpha)
        print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)

def evaluate(dst):
    from scipy.stats import rankdata, spearmanr, binomtest
    win = N.load_windows(); XE = np.load(f'{E.WORK}/eeg_electrode.npy'); y = win['y'].astype(int); pid = win['pid']; pids = sorted(set(pid)); conds = list(S.conditions()); D1 = np.array([i for i, c in enumerate(conds) if c[0] == 'D1']); D2 = np.array([i for i, c in enumerate(conds) if c[0] == 'D2'])
    def load(root, name, alpha=False):
        a = np.zeros((len(conds), len(y))); al = np.zeros((len(y), 10, NE))
        seeds = [s for s in range(42, 52) if os.path.exists(f'{root}/{name}/seed{s}')]   # tabular references have five seeds
        for s in seeds:
            for p in pids:
                z = np.load(f'{root}/{name}/seed{s}/{p}.npz'); a[:, z['idx']] += z['probs'][:len(conds)] / len(seeds)
                if alpha: al[z['idx']] += z['alpha'] / len(seeds)
        return a, al
    P = {'caft_qa': load(f'{OUT}/benchmark', 'caft_qa')[0], 'caft': load(f'{OUT}/benchmark', 'caft')[0], 'rf_perf': load(f'{OUT}/stage3', 'rf_perf')[0]}
    P['hcaft_np'], A = load(f'{OUT}/electrode', 'hcaft_np', True); P['hcaft_np_std'] = load(f'{OUT}/electrode', 'hcaft_np_std')[0]
    def aucs(Pm, yy):
        r = rankdata(Pm, axis=1); n1 = yy.sum(); return (r[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
    f = {'clean': lambda m, ix: float(aucs(P[m][:1, ix], y[ix])[0]), 'real': lambda m, ix: float(aucs(P[m][np.ix_(D1, ix)], y[ix]).mean()), 'noise': lambda m, ix: float(aucs(P[m][np.ix_(D2, ix)], y[ix]).mean())}
    rng = np.random.RandomState(0); by = {p: np.where(pid == p)[0] for p in pids}; BOOT = [np.concatenate([by[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]; BOOT = [ix for ix in BOOT if 0 < y[ix].sum() < len(ix)]; allix = np.arange(len(y)); res = {}
    for s, fn in f.items():
        b = {m: np.array([fn(m, ix) for ix in BOOT]) for m in P}
        for m in P: res[f'{m} | {s}'] = [round(fn(m, allix), 4)] + np.percentile(b[m], [2.5, 97.5]).round(4).tolist()
        for a_, b_ in (('hcaft_np', 'caft_qa'), ('hcaft_np', 'hcaft_np_std'), ('hcaft_np', 'rf_perf'), ('hcaft_np_std', 'caft')):
            d = b[a_] - b[b_]; res[f'{a_} - {b_} | {s}'] = [round(fn(a_, allix) - fn(b_, allix), 4)] + np.percentile(d, [2.5, 97.5]).round(4).tolist() + [round(float(2 * min((d <= 0).mean(), (d >= 0).mean())), 4)]
    rs = []
    for p in pids:
        r = spearmanr(A[by[p]].ravel(), XE[by[p]][:, :, :, NF - 2].ravel()).correlation
        if np.isfinite(r): rs.append(float(r))
    neg = int(sum(r < 0 for r in rs)); c = XE[:, :, :, NF - 2]; worst = c.argmax(-1); spread = c.max(-1) - np.median(c, -1); hi = spread >= np.quantile(spread, 0.9)
    res['H-E'] = {'participants': len(rs), 'negative': neg, 'median_rho': round(float(np.median(rs)), 3), 'sign_p': float(binomtest(neg, len(rs), 0.5).pvalue), 'per_participant': [round(r, 3) for r in rs],
                  'descriptive: weight of the worst-contact electrode in the 10% of rounds with the largest contact spread': round(float(np.take_along_axis(A, worst[..., None], -1)[..., 0][hi].mean()), 4), 'uniform weight': 0.25, 'alpha range (1st-99th percentile)': np.percentile(A, [1, 99]).round(3).tolist()}
    a, b_ = res['hcaft_np - caft_qa | clean'], res['hcaft_np - caft_qa | real']
    res['decision'] = 'hCAFT replaces CAFT' if ((a[1] > 0 and b_[2] >= 0) or (b_[1] > 0 and a[2] >= 0)) else 'CAFT stays the proposed model; electrode-level gate reported as a tested extension'
    json.dump(res, open(dst, 'w'), indent=1); print(json.dumps(res, indent=1))

if __name__ == '__main__':
    {'train': train, 'eval': evaluate}[sys.argv[1]](*sys.argv[2:])
