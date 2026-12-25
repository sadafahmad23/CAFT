"""Contrasts of RAW_DONOR_RULE.md on the fixed test bank. Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/raw_donor_eval.py <oof_predictions_corrected.npz> <out.json>"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import fixed_bank_eval as E
z = np.load(sys.argv[1]); y = z['y'].astype(int); boot = E.Boot(z['pid'])
assert len(E.files('f2_don_raw')) == 150
P = {m: z[m].astype(float) for m in ('f2_caft_qa', 'f2_caft', 'f2_caft_drop', 'f2_don_random', 'f2_don_good', 'f2_concat_qa')}; P['f2_don_raw'] = E.ens('f2_don_raw', len(y))
S = {m: E.summ(p, y, boot) for m, p in P.items()}
res = {'rule': 'RAW_DONOR_RULE.md', 'models': {m: {k: {'auc': S[m][0][k], 'ci': E.ci(S[m][1][k])} for k in E.SEL} for m in S}, 'contrasts': {}}
for b in ('f2_caft', 'f2_caft_qa', 'f2_caft_drop', 'f2_don_random', 'f2_don_good', 'f2_concat_qa'):
    res['contrasts'][f'f2_don_raw - {b}'] = {k: {'delta': S['f2_don_raw'][0][k] - S[b][0][k], 'ci': E.ci(S['f2_don_raw'][1][k] - S[b][1][k])} for k in E.SEL}
json.dump(res, open(sys.argv[2], 'w'), indent=1)
for m in S: print(m, {k: round(v, 3) for k, v in S[m][0].items()})
for k, v in res['contrasts'].items(): print(k, {s: (round(c['delta'], 3), np.round(c['ci'], 3).tolist()) for s, c in v.items()})
