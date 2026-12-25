"""Second seed set of UNIVERSE_SCHEMES_RULE.md. Usage: python universe_schemes_seeds.py <out.json> <n_seeds>=<pred.npz> [...]"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from universe_schemes import macro_auc, Boot, ci, NDRAW
Z = [(int(a.split('=')[0]), np.load(a.split('=')[1], allow_pickle=True)) for a in sys.argv[2:]]; N = sum(n for n, _ in Z); y = Z[0][1]['y']; bt = Boot(Z[0][1]['pid'].astype(str))
conds = [(k, d) for k in (1, 2) for d in range(NDRAW)]; res = {'rule': 'UNIVERSE_SCHEMES_RULE.md, second seed set', 'n_seeds': N, 'models': {}, 'contrasts': {}}; bs = {}
for k in ('base', 'gate'):
    for s in ('none', 'real', 'drop', 'gauss', 'random'):
        P = {c: sum(n * z[f'{k}|{s}|{c}'].astype(float) for n, z in Z) / N for c in conds}
        a = float(np.mean([macro_auc(P[c], y) for c in conds])); b = np.mean([bt.auc(P[c], y) for c in conds], 0); bs[f'{k}|{s}'] = (a, b); res['models'][f'{k}|{s}'] = {'degraded': a, 'ci': ci(b)}
    for s in ('none', 'drop', 'gauss', 'random'):
        d = bs[f'{k}|real'][1] - bs[f'{k}|{s}'][1]; res['contrasts'][f'{k}|real - {k}|{s}'] = {'diff': bs[f'{k}|real'][0] - bs[f'{k}|{s}'][0], 'ci': ci(d), 'p_one_sided': float((d <= 0).mean())}
json.dump(res, open(sys.argv[1], 'w'), indent=1)
for k, v in res['contrasts'].items(): print(k, round(v['diff'], 4), np.round(v['ci'], 4), v['p_one_sided'])
