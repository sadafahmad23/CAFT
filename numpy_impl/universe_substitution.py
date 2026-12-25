"""UNIVERSE substitution benchmark, implemented as fixed in UNIVERSE_SUBSTITUTION_RULE.md (written before the data existed).
Usage: python universe_substitution.py <bands_dir> <task_windows_dir> <out.json> [stage]   stage: stops | all
"""
import sys, os, glob, json, time, numpy as np, pandas as pd

EL = ['TP9', 'AF7', 'AF8', 'TP10']; BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']
TASKS = ['arithmetix', 'n_back', 'stroop', 'sudoku']
POOR, GOOD, MINVALID, MINREF = 3.5, 2.5, 1024, 30
NFOLD, NVAL, NDRAW, NBOOT = 11, 3, 5, 2000
ONLINE = os.environ.get('UNORM', 'retrospective') == 'online'   # FIXED_BANK_RULE.md D5: reference = first 30 windows below poor contact
REF_END = {}


def load(bdir, tdir):
    B = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(bdir, '**', '*_bands.csv'), recursive=True))
                   if os.path.getsize(f) > 5], ignore_index=True)
    B['participant'] = B.participant.astype(str); B['session'] = B.session.astype(str); B['rec'] = B.participant + '_' + B.session
    Z = np.full((len(B), 4, 5), np.nan); ok_ref = {}
    for r, ix in B.groupby('rec').indices.items():
        for j, e in enumerate(EL):
            F = B.loc[ix, [f'{b}_{e}' for b in BANDS]].to_numpy(float); h = B.loc[ix, f'hsi_{e}'].to_numpy(float)
            ref = (h < GOOD) & np.isfinite(F).all(1); ok_ref[(r, e)] = int(ref.sum())
            if ref.sum() < MINREF: continue
            if ONLINE:
                rs = B.loc[ix, 'row_start'].to_numpy(); first = np.where(ref)[0][np.argsort(rs[ref], kind='stable')[:MINREF]]
                ref = np.zeros(len(ix), bool); ref[first] = True; REF_END[r] = max(REF_END.get(r, 0), int(rs[first].max()) + 2560)
            med = np.median(F[ref], 0); mad = 1.4826 * np.median(np.abs(F[ref] - med), 0)
            Z[ix, j] = (F - med) / np.where(mad > 0, mad, np.nan)
    H = B[[f'hsi_{e}' for e in EL]].to_numpy(float); NV = B[[f'nvalid_{e}' for e in EL]].to_numpy(float)
    ref = {}
    for r, ix in B.groupby('rec').indices.items():
        for j, e in enumerate(EL):
            F = B.loc[ix, [f'{b}_{e}' for b in BANDS]].to_numpy(float); h = B.loc[ix, f'hsi_{e}'].to_numpy(float); m = (h < GOOD) & np.isfinite(F).all(1)
            if ONLINE and m.sum() >= MINREF:
                rs = B.loc[ix, 'row_start'].to_numpy(); first = np.where(m)[0][np.argsort(rs[m], kind='stable')[:MINREF]]; m = np.zeros(len(ix), bool); m[first] = True
            if m.sum() >= MINREF:
                med = np.median(F[m], 0); mad = 1.4826 * np.median(np.abs(F[m] - med), 0); ref[(r, e)] = (med, np.where(mad > 0, mad, np.nan))
    # test/training windows: lab main-task windows (their own 10 s grid, same band code), standardised against their recording's reference windows
    T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(tdir, '*.csv'))) if os.path.getsize(f) > 5], ignore_index=True)
    T['participant'] = T.participant.astype(str); T['session'] = T.session.astype(str); T['rec'] = T.participant + '_' + T.session
    T['base'] = T.task.astype(str).str.replace(r'_(easy|hard).*$', '', regex=True); T = T[T.base.isin(TASKS)].reset_index(drop=True)
    ZT = np.full((len(T), 4, 5), np.nan)
    for r, ix in T.groupby('rec').indices.items():
        for j, e in enumerate(EL):
            if (r, e) in ref: med, mad = ref[(r, e)]; ZT[ix, j] = (T.loc[ix, [f'{b}_{e}' for b in BANDS]].to_numpy(float) - med) / mad
    HT = T[[f'hsi_{e}' for e in EL]].to_numpy(float)
    return B, Z, H, NV, ok_ref, T, ZT, HT


def macro_auc(P, y):
    from scipy.stats import rankdata
    a = []
    for c in range(P.shape[1]):
        yy = y == c; n1 = yy.sum(); n0 = len(y) - n1
        if n1 and n0: a.append((rankdata(P[:, c])[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(a))


class Boot:
    """Participant-cluster bootstrap of macro one-vs-rest AUC via cluster weights (same resamples for every quantity)."""
    def __init__(self, pid, n=NBOOT, seed=0):
        ps = sorted(set(pid)); idx = np.array([ps.index(p) for p in pid]); rng = np.random.RandomState(seed)
        C = np.stack([np.bincount(rng.choice(len(ps), len(ps)), minlength=len(ps)) for _ in range(n)]).astype(np.float32)
        self.W = C[:, idx]                                     # n x N window weights
    def auc(self, P, y, bs=250):
        out = np.zeros(len(self.W))
        for c in range(P.shape[1]):
            o = np.argsort(P[:, c], kind='mergesort'); pos = (y[o] == c).astype(np.float32); neg = 1 - pos
            for s in range(0, len(self.W), bs):
                Wb = self.W[s:s + bs][:, o]; wn = Wb * neg; cum = np.cumsum(wn, 1) - wn
                out[s:s + bs] += (Wb * pos * cum).sum(1) / ((Wb * pos).sum(1) * wn.sum(1))
        return out / P.shape[1]


def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def folds(lab_pids):
    ps = sorted(set(lab_pids)); out = []
    for k in range(NFOLD):
        te = [p for i, p in enumerate(ps) if i % NFOLD == k]; rest = [p for p in ps if p not in te]
        va = [rest[(k * NVAL + i) % len(rest)] for i in range(NVAL)]; out.append((te, va))
    return out


def degrade(X, C, donors, nrep, rng):
    """Replace nrep random electrodes of every window by a random donor window of the same electrode."""
    X = X.copy(); C = C.copy(); R = np.zeros(C.shape, bool)
    for i in range(len(X)):
        for j in rng.choice(4, nrep, replace=False):
            dz, dh = donors[j]; d = rng.randint(len(dz)); X[i, j] = dz[d]; C[i, j] = dh[d]; R[i, j] = True
    return X, C, R


def run(bdir, tdir, dst, stage):
    t0 = time.time(); B, Z, H, NV, ok_ref, T, ZT, HT = load(bdir, tdir); ntask = len(T); res = {'rule': 'UNIVERSE_SUBSTITUTION_RULE.md', 'n_bands_windows': int(len(B)),
        'n_recordings': int(B.rec.nunique()), 'n_participants_all': int(B.participant.nunique()), 'n_task_windows_listed': int(ntask)}
    # test/training windows: lab main-task windows, recording usable for every electrode, finite features and contact
    recok = np.array([all(ok_ref.get((r, e), 0) >= MINREF for e in EL) for r in T.rec])
    fin = np.isfinite(ZT).all((1, 2)) & np.isfinite(HT).all(1); S = recok & fin
    if ONLINE:
        early = T.row_first.to_numpy() < T.rec.map(REF_END).fillna(np.inf).to_numpy(); res['normalisation'] = 'online (first 30 windows below poor contact)'
        res['task_windows_in_reference_interval_dropped'] = int((S & early).sum()); S = S & ~early
    res['lab_recordings_excluded'] = sorted(set(T.rec[~recok])); res['lab_windows_dropped_nonfinite'] = int((recok & ~fin).sum())
    res['lab_windows_used'] = int(S.sum())
    X = ZT[S]; C = HT[S]; y = T.base[S].map({k: i for i, k in enumerate(TASKS)}).to_numpy(); pid = T.participant[S].to_numpy()
    res['lab_participants'] = int(len(set(pid))); res['class_counts'] = np.bincount(y, minlength=4).tolist()
    # donor pools
    dmask = {}; res['S0_donors'] = {}
    for j, e in enumerate(EL):
        m = (H[:, j] >= POOR) & (NV[:, j] >= MINVALID) & np.isfinite(Z[:, j]).all(1); dmask[j] = m
        res['S0_donors'][e] = {'windows': int(m.sum()), 'participants': int(B.participant[m].nunique()),
                               'from_everyday_life': int((m & B.session.str.startswith('Wild').to_numpy()).sum())}
    dpart = set().union(*[set(B.participant[dmask[j]]) for j in range(4)]); res['S0_donor_participants_total'] = len(dpart)
    s0 = all(v['windows'] >= 200 for v in res['S0_donors'].values()) and len(dpart) >= 8
    res['S0_pass'] = bool(s0); print(json.dumps(res, indent=1), flush=True)
    if not s0: res['outcome'] = 'NO-GO (S0)'; json.dump(res, open(dst, 'w'), indent=1); return
    FD = folds(pid); bt = Boot(pid)
    Bpid = B.participant.to_numpy()

    def fold_donors(te, va):
        out = {}
        for j in range(4):
            m = dmask[j] & ~np.isin(Bpid, te + va); out[j] = (Z[m, j], H[m, j])
        return out
    # fixed degraded benchmark (same draws for every model)
    conds = [(k, d) for k in (1, 2) for d in range(NDRAW)]
    XD = {c: np.zeros_like(X) for c in conds}; CD = {c: np.zeros_like(C) for c in conds}; RD = {c: np.zeros(C.shape, bool) for c in conds}
    for f, (te, va) in enumerate(FD):
        it = np.isin(pid, te); don = fold_donors(te, va)
        for (k, d) in conds:
            rng = np.random.RandomState(1000 * f + 10 * k + d); a, b, r = degrade(X[it], C[it], don, k, rng)
            XD[(k, d)][it] = a; CD[(k, d)][it] = b; RD[(k, d)][it] = r
    # S1 logistic regression (clean)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    def lr_pred(Xa):
        P = np.zeros((len(y), 4))
        for te, va in FD:
            it = np.isin(pid, te); m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X[~it].reshape((~it).sum(), -1), y[~it])
            P[it] = m.predict_proba(Xa[it].reshape(it.sum(), -1))
        return P
    PL = lr_pred(X); a = macro_auc(PL, y); b = bt.auc(PL, y); res['S1_lr_clean'] = {'auc': a, 'ci': ci(b)}
    res['S1_pass'] = bool(a >= 0.65 and ci(b)[0] > 0.60); print('S1', res['S1_lr_clean'], flush=True)
    if not res['S1_pass']: res['outcome'] = 'NO-GO (S1)'; json.dump(res, open(dst, 'w'), indent=1); return

    import torch, torch.nn as nn
    torch.set_num_threads(2)

    class Base(nn.Module):
        def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 4))
        def forward(s, x, c): return s.f(x.reshape(len(x), -1)), None

    class Pool(nn.Module):
        def __init__(s, gate): super().__init__(); s.gate = gate; s.emb = nn.Parameter(torch.zeros(4, 8))
        def _init(s): pass
        def build(s):
            s.enc = nn.Sequential(nn.Linear(5 + 8, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 32), nn.ReLU())
            s.score = nn.Linear(32 + (1 if s.gate else 0), 1); s.out = nn.Linear(32, 4); return s
        def forward(s, x, c):
            h = s.enc(torch.cat([x, s.emb.expand(len(x), 4, 8)], -1))
            sc = s.score(torch.cat([h, ((c - 1) / 3).unsqueeze(-1)], -1) if s.gate else h).squeeze(-1)
            w = torch.softmax(sc, 1); return s.out((w.unsqueeze(-1) * h).sum(1)), w

    def make(kind): return Base() if kind == 'base' else Pool(kind == 'gate').build()

    def train(kind, deg, te, va, seed):
        torch.manual_seed(seed); rng = np.random.RandomState(seed)
        itr = ~np.isin(pid, te + va); iva = np.isin(pid, va); don = fold_donors(te, va)
        Xt, Ct, yt = X[itr], C[itr], y[itr]; m = make(kind); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
        xv, cv, yv = torch.tensor(X[iva], dtype=torch.float32), torch.tensor(C[iva], dtype=torch.float32), torch.tensor(y[iva])
        best, bst, wait = 1e9, None, 0; lf = nn.CrossEntropyLoss()
        for ep in range(30):
            Xe, Ce = Xt.copy(), Ct.copy()
            if deg:
                sel = np.where(rng.rand(len(Xe)) < 0.5)[0]; el = rng.randint(4, size=len(sel))
                for j in range(4):
                    ii = sel[el == j]; dz, dh = don[j]; d = rng.randint(len(dz), size=len(ii)); Xe[ii, j] = dz[d]; Ce[ii, j] = dh[d]
            m.train(); perm = rng.permutation(len(Xe))
            for s in range(0, len(perm), 64):
                b = perm[s:s + 64]; o, _ = m(torch.tensor(Xe[b], dtype=torch.float32), torch.tensor(Ce[b], dtype=torch.float32))
                loss = lf(o, torch.tensor(yt[b])); opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad(): vl = float(lf(m(xv, cv)[0], yv))
            if vl < best - 1e-4: best, bst, wait = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 5: break
        m.load_state_dict(bst); m.eval(); return m

    def pred(m, Xa, Ca):
        with torch.no_grad():
            o, w = m(torch.tensor(Xa, dtype=torch.float32), torch.tensor(Ca, dtype=torch.float32))
        return torch.softmax(o, 1).numpy(), (None if w is None else w.numpy())

    MODELS = [('base', 'base', False), ('base+deg', 'base', True), ('pool', 'pool', False), ('pool+deg', 'pool', True), ('gate', 'gate', False), ('gate+deg', 'gate', True)]
    P = {n: {c: np.zeros((len(y), 4)) for c in ['clean'] + conds} for n, _, _ in MODELS}
    Wg = {c: np.zeros(C.shape) for c in ['clean'] + conds}
    for f, (te, va) in enumerate(FD):
        it = np.isin(pid, te)
        for n, kind, deg in MODELS:
            for seed in (0, 1):
                m = train(kind, deg, te, va, 100 * f + seed)
                p, w = pred(m, X[it], C[it]); P[n]['clean'][it] += p / 2
                if n == 'gate+deg': Wg['clean'][it] += w / 2
                for c in conds:
                    p, w = pred(m, XD[c][it], CD[c][it]); P[n][c][it] += p / 2
                    if n == 'gate+deg': Wg[c][it] += w / 2
        print('fold', f, 'done', round(time.time() - t0), 's', flush=True)
    np.savez_compressed(dst.replace('.json', '_pred.npz'), y=y, pid=pid, **{f'{n}|{c}': P[n][c] for n in P for c in P[n]})
    # endpoints
    pt, bs = {}, {}
    for n in P:
        cl = macro_auc(P[n]['clean'], y); dg = [macro_auc(P[n][c], y) for c in conds]
        bcl = bt.auc(P[n]['clean'], y); bdg = np.stack([bt.auc(P[n][c], y) for c in conds])
        pt[n] = {'clean': cl, 'degraded': float(np.mean(dg)), 'one_electrode': float(np.mean(dg[:NDRAW])), 'two_electrodes': float(np.mean(dg[NDRAW:]))}
        bs[n] = {'clean': bcl, 'degraded': bdg.mean(0), 'one_electrode': bdg[:NDRAW].mean(0), 'two_electrodes': bdg[NDRAW:].mean(0)}
        res.setdefault('models', {})[n] = {k: {'auc': pt[n][k], 'ci': ci(bs[n][k])} for k in pt[n]}
        print(n, res['models'][n], flush=True)
    d = bs['base']['clean'] - bs['base']['degraded']; res['S2_base_clean_minus_degraded'] = {'diff': pt['base']['clean'] - pt['base']['degraded'], 'ci': ci(d)}
    res['S2_pass'] = bool(ci(d)[0] > 0)
    def diff(a, b, k='degraded'): v = bs[a][k] - bs[b][k]; return {'diff': pt[a][k] - pt[b][k], 'ci': ci(v), 'p_two_sided': float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))}
    res['U_H1_gate+deg_minus_pool+deg'] = diff('gate+deg', 'pool+deg'); res['U_H2_gate+deg_minus_base'] = diff('gate+deg', 'base')
    res['U_H3_base+deg_minus_base'] = diff('base+deg', 'base')
    res['extra'] = {f'{a}_minus_{b}_{k}': diff(a, b, k) for a, b in [('gate', 'pool'), ('gate+deg', 'base+deg'), ('pool+deg', 'pool'), ('gate+deg', 'gate')]
                    for k in ('degraded', 'clean')}
    res['extra'].update({f'gate+deg_minus_base_{k}': diff('gate+deg', 'base', k) for k in ('clean', 'one_electrode', 'two_electrodes')})
    # gate weight of a replaced electrode against the same electrode in the clean window, by participant
    dw = []
    for c in conds:
        r = RD[c]; dw.append(np.where(r, Wg[c] - Wg['clean'], np.nan))
    dw = np.nanmean(np.stack(dw), 0); dw = np.nanmean(dw, 1)
    byp = pd.Series(dw).groupby(pid).mean(); from scipy.stats import binomtest
    nneg = int((byp < 0).sum()); res['gate_weight_replaced_minus_clean'] = {'mean': float(byp.mean()), 'n_participants': int(len(byp)), 'n_negative': nneg,
        'sign_test_p': float(binomtest(nneg, len(byp), 0.5).pvalue),
        'mean_weight_replaced': float(np.nanmean(np.stack([np.where(RD[c], Wg[c], np.nan) for c in conds]))), 'mean_weight_clean': float(Wg['clean'].mean())}
    s2 = res['S2_pass']
    res['outcome'] = ('GO' if s2 else 'NO-GO (S2)') + '; U-H1 ' + ('supported' if res['U_H1_gate+deg_minus_pool+deg']['ci'][0] > 0 else 'not supported') + \
        '; U-H2 ' + ('supported' if res['U_H2_gate+deg_minus_base']['ci'][0] > 0 else 'not supported') + '; U-H3 ' + ('supported' if res['U_H3_base+deg_minus_base']['ci'][0] > 0 else 'not supported')
    res['seconds'] = round(time.time() - t0); json.dump(res, open(dst, 'w'), indent=1); print(json.dumps({k: res[k] for k in res if k.startswith(('S2', 'U_', 'gate_w', 'outcome'))}, indent=1))


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 'all')
