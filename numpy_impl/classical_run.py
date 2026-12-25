"""Runs the design + classical reference models of run_benchmark.py without torch (identical logic)."""
import sys, os, json, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, pandas as pd
import design as D
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'run_benchmark.py')).read()
src = src.replace('import torch\n', '').replace('import torch.nn as nn\n', '').replace('from models import CAFT\n', '')
RB = types.ModuleType('RB'); RB.__dict__['__name__'] = 'RB'; exec(compile(src, 'run_benchmark.py', 'exec'), RB.__dict__)
out = os.environ.get('BENCH', os.path.join(os.environ.get('CAFT_WORK', './work'), 'bench')); os.makedirs(out, exist_ok=True)
df = pd.read_pickle(os.path.join(os.environ.get('CAFT_WORK', './work'), 'rounds.pkl'))
groups = D.feature_groups(df); print({k: len(v) for k, v in groups.items()})
cols = sum(groups.values(), []); dfn = D.causal_normalize(df, cols)
des = D.build_matched_design(df, L=1)
des.to_csv(f'{out}/design.csv', index=False)
win = D.extract_windows(dfn, des, groups)
np.savez(f'{out}/windows_meta.npz', y=win['y'], pid=win['pid'], set_id=win['set_id'], end_round=win['end_round'])
json.dump(dict(HP=RB.HP, seeds=[42,43,44,45,46], L=1, groups=groups, modalities=list(groups)), open(f'{out}/config.json','w'), indent=1)
S = {n: np.concatenate([D.summary_features(win['X'][m]) for m in mods], 1) for n, mods in RB.FEATURE_SETS.items()}
pids = sorted(set(win['pid'])); seeds = [42,43,44,45,46]
jobs = [(f'rf_{fs}', s) for fs in RB.FEATURE_SETS for s in seeds] + [(f'lr_{fs}', 42) for fs in RB.FEATURE_SETS]
for name, seed in jobs:
    for k, pid in enumerate(pids):
        path = f'{out}/preds/{name}/seed{seed}/{pid}.npz'
        if os.path.exists(path): continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        te = np.where(win['pid'] == pid)[0]; pool = [p for p in pids if p != pid]
        val_p = RB.split_val(pool, seed * 1000 + k, RB.HP['n_val'])
        va = np.where(np.isin(win['pid'], list(val_p)))[0]
        tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
        kind, fs = name.split('_', 1); X, y = S[fs], win['y']
        cut = RB.best_f1_cutoff(y[va], RB.classical(kind, seed).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
        fit = np.concatenate([tr, va])
        probs = RB.classical(kind, seed).fit(X[fit], y[fit]).predict_proba(X[te])[:, 1]
        np.savez(path, idx=te, probs=probs, y=win['y'][te], cutoff=cut)
    print('done', name, seed, flush=True)
