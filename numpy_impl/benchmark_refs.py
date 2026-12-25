"""Reference models under the degradation benchmark (see BENCHMARK_RULE.md, addendum). Resumable.
Usage: BENCH=./work/final CAFT_WORK=./work python numpy_impl/benchmark_refs.py"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import design as D
import benchmark as S
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP
REFS = {'rf_all': ('rf', 'all', False), 'lr_all': ('lr', 'all', False), 'rf_facial': ('rf', 'facial', False),
        'lr_facial': ('lr', 'facial', False), 'rf_eeg+facial': ('rf', 'eeg+facial', False), 'rf_perf': ('rf', 'perf', False),
        'rf_all_qa': ('rf', 'all', True), 'lr_all_qa': ('lr', 'all', True),
        'rf_eeg': ('rf', 'eeg', False), 'lr_eeg': ('lr', 'eeg', False), 'lr_perf': ('lr', 'perf', False), 'lr_eeg+facial': ('lr', 'eeg+facial', False)}


def feats(x, fs):
    return np.concatenate([D.summary_features(x[m]) for m in RB.FEATURE_SETS[fs]], 1)


def main():
    win = N.load_windows(); pids = sorted(set(win['pid'])); conds = list(S.conditions())
    for name, (kind, fs, aug) in REFS.items():
        for seed in ([42, 43, 44, 45, 46] if kind == 'rf' else [42]):
            t0 = time.time()
            for k, pid in enumerate(pids):
                path = f'{OUT}/benchmark/{name}/seed{seed}/{pid}.npz'
                if os.path.exists(path): continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]
                val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
                va = np.where(np.isin(win['pid'], list(val_p)))[0]
                tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
                P = S.pools(win, tr)

                def design(idx, rng):
                    x, q, y = N.sub(win, idx); X = feats(x, fs)
                    if not aug: return X, y
                    xa = {m: a.copy() for m, a in x.items()}; qa = q.copy()
                    for b in range(len(y)):
                        mod = S.MODS[rng.randint(2)]; r = S.RATES[1 + rng.randint(4)]; typ = S.TYPES[rng.randint(2)]
                        xs, qs = S.degrade({m: a[b:b + 1] for m, a in xa.items()}, qa[b:b + 1], mod, r, typ, P, rng)
                        for m in xa: xa[m][b] = xs[m][0]
                    return np.concatenate([X, feats(xa, fs)]), np.concatenate([y, y])
                arng = np.random.RandomState(seed + 100000 + k)
                Xtr, ytr = design(tr, arng); xv, _, yv = N.sub(win, va)
                cut = RB.best_f1_cutoff(yv, RB.classical(kind, seed).fit(Xtr, ytr).predict_proba(feats(xv, fs))[:, 1])
                Xfit, yfit = design(np.concatenate([tr, va]), np.random.RandomState(seed + 200000 + k))
                model = RB.classical(kind, seed).fit(Xfit, yfit)
                xt, qt, yt = N.sub(win, te); rows = []
                for typ, mod, r, dr in conds:
                    if typ == 'clean': xd = xt
                    else:
                        crng = np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr)
                        xd, _ = S.degrade(xt, qt, mod, r, typ, P, crng)
                    rows.append(feats(xd, fs))
                probs = model.predict_proba(np.concatenate(rows))[:, 1].reshape(len(conds), len(te))
                np.savez(path, idx=te, probs=probs, y=yt, cutoff=cut, gates=np.zeros((len(conds), 3)))
            print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
