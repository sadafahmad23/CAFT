"""C7: agreement of the NumPy and PyTorch implementations (INDICATOR_ABLATIONS_RULE.md). Usage: indicator_ablations_impl.py forward | train | eval <out.json>"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S, torch, torch.nn as nn, models as MM
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP; torch.set_num_threads(1); torch.set_default_dtype(torch.float64)

def to_torch(m):
    """PyTorch model carrying the weights of a NumPy model."""
    dims = {k: m.enc[k]['W'].data.shape[1] for k in m.names}; t = MM.CAFT(dims, q_dim=3, d_model=m.d, n_heads=m.h, n_layers=len(m.layers), dropout=m.p, fusion='gated'); A = lambda a: torch.tensor(np.array(a.data, dtype=np.float64))
    with torch.no_grad():
        for k in m.names:
            e = m.enc[k]; t.enc[k][0].weight.copy_(A(e['W'])); t.enc[k][0].bias.copy_(A(e['b'])); t.enc[k][2].weight.copy_(A(e['g'])); t.enc[k][2].bias.copy_(A(e['beta']))
        t.gate.weight.copy_(A(m.gW)); t.gate.bias.copy_(A(m.gb)); t.head.weight.copy_(A(m.hW)); t.head.bias.copy_(A(m.hb))
        for L, l in zip(m.layers, t.layers):
            l.self_attn.in_proj_weight.copy_(A(L['inW'])); l.self_attn.in_proj_bias.copy_(A(L['inb'])); l.self_attn.out_proj.weight.copy_(A(L['outW'])); l.self_attn.out_proj.bias.copy_(A(L['outb']))
            l.linear1.weight.copy_(A(L['l1W'])); l.linear1.bias.copy_(A(L['l1b'])); l.linear2.weight.copy_(A(L['l2W'])); l.linear2.bias.copy_(A(L['l2b']))
            l.norm1.weight.copy_(A(L['n1g'])); l.norm1.bias.copy_(A(L['n1b'])); l.norm2.weight.copy_(A(L['n2g'])); l.norm2.bias.copy_(A(L['n2b']))
    return t

TT = lambda x: {k: torch.tensor(a, dtype=torch.float64) for k, a in x.items()}

def forward():
    win = N.load_windows(); pids = sorted(set(win['pid'])); out = []
    for trained in (False, True):
        m = S.make(win, 'gated', True, 42)
        if trained:
            te = np.where(win['pid'] == pids[0])[0]; pool = pids[1:]; val_p = RB.split_val(pool, 42 * 1000, HP['n_val']); va = np.where(np.isin(win['pid'], list(val_p)))[0]; tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
            m, _ = S.fit(win, tr, va, 'gated', True, True, False, 42, S.pools(win, tr))
        x, q, y = N.sub(win, np.arange(len(win['y']))); a = m.forward(x, q, train=False).data; t = to_torch(m).eval()
        with torch.no_grad(): b = t(TT(x), torch.tensor(q)).numpy()
        out.append(float(np.abs(a - b).max())); print('trained' if trained else 'initial', 'max |logit difference| over', len(y), 'windows:', out[-1], flush=True)
    return out

def train():
    win = N.load_windows(); pids = sorted(set(win['pid']))
    for seed in range(42, 52):
        t0 = time.time()
        for k, pid in enumerate(pids):
            path = f'{OUT}/ablations/torch_npinit/seed{seed}/{pid}.npz'
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True); te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]; val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
            va = np.where(np.isin(win['pid'], list(val_p)))[0]; tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]; P = S.pools(win, tr)
            torch.manual_seed(seed); net = to_torch(S.make(win, 'gated', True, seed)); opt = torch.optim.AdamW(net.parameters(), lr=HP['lr'], weight_decay=HP['weight_decay'])
            p = win['y'][tr].mean(); lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, (1 - p) / max(p, 1e-4)])); xv, qv, yv = N.sub(win, va); Xv, Qv, Yv = TT(xv), torch.tensor(qv), torch.tensor(yv)
            best, state, left = float('inf'), None, HP['patience']; rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 100000)
            for _ in range(HP['max_epochs']):
                perm = rng.permutation(tr); net.train()
                for i in range(0, len(perm), HP['batch']):
                    xb, qb, yb = N.sub(win, perm[i:i + HP['batch']])
                    for b in range(len(yb)):
                        if arng.rand() < 0.5:
                            mod = S.MODS[arng.randint(2)]; r = S.RATES[1 + arng.randint(4)]; typ = S.TYPES[arng.randint(2)]
                            xs, qs = S.degrade({m: a[b:b + 1] for m, a in xb.items()}, qb[b:b + 1], mod, r, typ, P, arng)
                            for m in xb: xb[m][b] = xs[m][0]
                            qb[b] = qs[0]
                    opt.zero_grad(); lossf(net(TT(xb), torch.tensor(qb)), torch.tensor(yb)).backward(); opt.step()
                net.eval()
                with torch.no_grad(): vl = float(lossf(net(Xv, Qv), Yv))
                if vl < best - 1e-5: best, left, state = vl, HP['patience'], {a: b_.clone() for a, b_ in net.state_dict().items()}
                else:
                    left -= 1
                    if left <= 0: break
            net.load_state_dict(state); net.eval(); xt, qt, yt = N.sub(win, te)
            with torch.no_grad(): pr = torch.softmax(net(TT(xt), torch.tensor(qt)), 1)[:, 1].numpy()
            np.savez(path, idx=te, probs=pr[None], y=yt)
        print(f'done torch_npinit seed {seed} ({time.time() - t0:.0f}s)', flush=True)

if __name__ == '__main__':
    {'forward': forward, 'train': train}[sys.argv[1]]()
