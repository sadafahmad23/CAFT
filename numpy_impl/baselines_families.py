"""Further baselines and harder degradation (BASELINES_FAMILIES_RULE.md). Resumable.
Usage: CAFT_WORK=... BENCH=.../final python baselines_families.py train <model> [...] | python baselines_families.py eval"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import design as D
import benchmark as S
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP
RATES = [0.25, 0.5, 0.75, 1.0]; MODS = ['eeg', 'facial']
EX = [('J', 'both', r, d) for r in RATES for d in range(10)] + [('C', m, r, d) for m in MODS for r in RATES for d in range(10)] + [('A', m, 1.0, 0) for m in ('eeg', 'facial', 'both')] \
   + [('H', m, r, d) for m in MODS for r in RATES for d in range(10)] + [('V', m, r, d) for m in MODS for r in RATES for d in range(10)] + [('T', 'perf', r, d) for r in RATES for d in range(10)]
BASE = list(S.conditions()); FAM = 'JCAHVT'
CORRECTED = os.environ.get('CONFIG') == 'corrected'; DIR = 'stage3_f2' if CORRECTED else 'stage3'

def extra(x, q, c, P, Pv, k):
    fam, mod, r, d = c; rng = np.random.RandomState(900001 * k + 7919 * FAM.index(fam) + 1009 * (['eeg', 'facial', 'both', 'perf'].index(mod)) + 101 * int(r * 100) + d)
    if fam == 'J':
        x, q = S.degrade(x, q, 'eeg', r, 'D1', P, rng); return S.degrade(x, q, 'facial', r, 'D1', P, rng)
    if fam == 'V': return S.degrade(x, q, mod, r, 'D1', Pv, rng)
    x = {m: a.copy() for m, a in x.items()}; q = q.copy(); B, Tn = q.shape[:2]; n = int(round(r * Tn))
    if fam == 'A':
        for m in (MODS if mod == 'both' else [mod]): x[m][:] = 0.0; q[:, :, S.QCOL[m]] = 0.0
        return x, q
    for b in range(B):
        if fam == 'C':
            s = rng.randint(0, Tn - n + 1); rounds = np.arange(s, s + n); pool = P[mod + '_pool']; new = pool[rng.randint(0, len(pool), n)]
        elif fam == 'H':
            rounds = rng.choice(Tn, n, replace=False); new = 3.0 * rng.standard_t(2, (n, x[mod].shape[2])); new[:, S.IND[mod]] = P[mod + '_ind']
        else:
            rounds = rng.choice(Tn, n, replace=False); x['perf'][b, rounds] = rng.normal(0, 3.0, (n, x['perf'].shape[2])); continue
        x[mod][b, rounds] = new; q[b][np.ix_(rounds, S.QCOL[mod])] = new[:, S.IND[mod]]
    return x, q

def all_conditions(xt, qt, P, Pv, k):
    for c, (typ, mod, r, dr) in enumerate(BASE):
        if typ == 'clean': yield xt, qt
        else: yield S.degrade(xt, qt, mod, r, typ, P, np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr))
    for c in EX: yield extra(xt, qt, c, P, Pv, k)

CAFTS = {'caft_qa': ('gated', True, True, False), 'blind_qa': ('gated', False, True, True), 'concat_qa': ('concat', True, True, False), 'caft': ('gated', True, False, False)}
TAB = {'rf_perf': ('rf', 'perf'), 'rf_all': ('rf', 'all'), 'xgb_all': ('xgb', 'all'), 'xgb_perf': ('xgb', 'perf')}
SEQ = {f'{a}{s}': (a, s == '_qa') for a in ('gru', 'lstm', 'tcn') for s in ('', '_qa')}
feats = lambda x, fs: np.concatenate([D.summary_features(x[m]) for m in RB.FEATURE_SETS[fs]], 1)
cat = lambda x: np.concatenate([x['eeg'], x['perf'], x['facial']], 2).astype(np.float32)

def tab_model(kind, seed, y):
    if kind == 'rf': return RB.classical('rf', seed)
    import xgboost as xgb
    p = y.mean(); return xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(1 - p) / max(p, 1e-4), random_state=seed, n_jobs=1, verbosity=0)

def fit_seq(win, tr, va, kind, augment, seed, P):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(48, 64); s.drop = nn.Dropout(0.1); s.out = nn.Linear(64, 2)
            if kind == 'gru': s.rnn = nn.GRU(64, 64, batch_first=True)
            elif kind == 'lstm': s.rnn = nn.LSTM(64, 64, batch_first=True)
            else: s.convs = nn.ModuleList([nn.Conv1d(64, 64, 3, dilation=d, padding=2 * d) for d in (1, 2, 4)])
        def forward(s, x):
            h = torch.relu(s.inp(x))
            if kind == 'tcn':
                h = h.transpose(1, 2)
                for cv in s.convs: h = torch.relu(cv(h)[:, :, :x.shape[1]]) + h
                h = h[:, :, -1]
            else: h = s.rnn(h)[0][:, -1]
            return s.out(s.drop(h))
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=HP['lr'], weight_decay=HP['weight_decay'])
    p = win['y'][tr].mean(); lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, (1 - p) / max(p, 1e-4)], dtype=torch.float32))
    xv, qv, yv = N.sub(win, va); Xv = torch.tensor(cat(xv)); Yv = torch.tensor(yv)
    best, state, left = float('inf'), None, HP['patience']; rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
    for _ in range(HP['max_epochs']):
        perm = rng.permutation(tr); net.train()
        for i in range(0, len(perm), HP['batch']):
            xb, qb, yb = N.sub(win, perm[i:i + HP['batch']])
            if augment:
                for b in range(len(yb)):
                    if arng.rand() < 0.5:
                        mod = S.MODS[arng.randint(2)]; r = S.RATES[1 + arng.randint(4)]; typ = S.TYPES[arng.randint(2)]
                        xs, qs = S.degrade({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                        for m in xb: xb[m][b] = xs[m][0]
            opt.zero_grad(); lossf(net(torch.tensor(cat(xb))), torch.tensor(yb)).backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = float(lossf(net(Xv), Yv))
        if vl < best - 1e-5: best, left, state = vl, HP['patience'], {k_: v.clone() for k_, v in net.state_dict().items()}
        else:
            left -= 1
            if left <= 0: break
    net.load_state_dict(state); net.eval()
    def pred(x):
        with torch.no_grad(): return torch.softmax(net(torch.tensor(cat(x))), 1)[:, 1].numpy()
    return pred, RB.best_f1_cutoff(yv, pred(xv))

def train(names):
    win = N.load_windows()
    if CORRECTED:                                             # CORRECTED_FAMILIES_RULE.md
        import fixed_bank; win = fixed_bank.windows('f2')
    pids = sorted(set(win['pid']))
    for name in names:
        seeds = [42, 43, 44, 45, 46] if name in TAB else list(range(42, 52))
        for seed in seeds:
            t0 = time.time()
            for k, pid in enumerate(pids):
                path = f'{OUT}/{DIR}/{name}/seed{seed}/{pid}.npz'
                if os.path.exists(path): continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]; val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
                va = np.where(np.isin(win['pid'], list(val_p)))[0]; tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
                P = S.pools(win, tr); Pv = S.pools(win, va); xt, qt, yt = N.sub(win, te)
                if name in CAFTS:
                    fusion, gate_q, augment, blind = CAFTS[name]; model, cut = S.fit(win, tr, va, fusion, gate_q, augment, blind, seed, P)
                    def pred(x, q):
                        if blind: x, q = S.blind_inputs(x, q)
                        return N.predict(model, x, q)
                elif name in TAB:
                    kind, fs = TAB[name]; xtr, _, ytr = N.sub(win, tr); xv, _, yv = N.sub(win, va)
                    cut = RB.best_f1_cutoff(yv, tab_model(kind, seed, ytr).fit(feats(xtr, fs), ytr).predict_proba(feats(xv, fs))[:, 1])
                    xf, _, yf = N.sub(win, np.concatenate([tr, va])); mdl = tab_model(kind, seed, yf).fit(feats(xf, fs), yf); pred = lambda x, q: mdl.predict_proba(feats(x, fs))[:, 1]
                else:
                    kind, augment = SEQ[name]; pf, cut = fit_seq(win, tr, va, kind, augment, seed, P); pred = lambda x, q: pf(x)
                if name in TAB:                                  # trees: score all conditions in one call
                    L = list(all_conditions(xt, qt, P, Pv, k)); probs = mdl.predict_proba(np.concatenate([feats(x, fs) for x, _ in L]))[:, 1].reshape(len(L), len(te))
                else: probs = np.array([pred(x, q) for x, q in all_conditions(xt, qt, P, Pv, k)])
                np.savez(path, idx=te, probs=probs, y=yt, cutoff=cut)
            print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'train': train(sys.argv[2:])
