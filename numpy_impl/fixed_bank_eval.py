"""Evaluation of the fixed-bank analyses (rules/FIXED_BANK_RULE.md): D4 bank contrasts, D1 donor ablation, D2 corrected facial quality, D3 full
stream and calibration, D0a overlap. Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/fixed_bank_eval.py <out.json> <fig_dir>"""
import sys, os, json, glob, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark as S, fixed_bank as R
N, OUT = S.N, S.OUT; DST = R.DST; B = 2000
CONDS = list(S.conditions()); SEL = {'clean': np.array([0]), 'D1': np.array([i for i, c in enumerate(CONDS) if c[0] == 'D1']), 'D2': np.array([i for i, c in enumerate(CONDS) if c[0] == 'D2'])}
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def auc(p, y):
    n1 = y.sum(); n0 = len(y) - n1
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_rows(P, y):
    r = rankdata(P, axis=1); n1 = y.sum(); n0 = len(y) - n1; return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(p, y):
    o = np.argsort(-p); yy = y[o]; tp = np.cumsum(yy); prec = tp / np.arange(1, len(y) + 1); return float((prec * yy).sum() / max(yy.sum(), 1))


def files(name):
    return sorted(glob.glob(f'{DST}/{name}/seed*/*.npz'))


def ens(name, n):
    acc = np.zeros((len(CONDS), n)); cnt = np.zeros(n)
    for f in files(name):
        z = np.load(f); acc[:, z['idx']] += z['probs']; cnt[z['idx']] += 1
    return acc / cnt


class Boot:
    def __init__(self, pid, seed=0):
        ps = sorted(set(pid)); by = {p: np.where(pid == p)[0] for p in ps}; rng = np.random.RandomState(seed)
        self.ix = [np.concatenate([by[p] for p in rng.choice(ps, len(ps))]) for _ in range(B)]


def summ(P, y, boot):
    A = auc_rows(P, y); pt = {s: float(A[ix].mean()) for s, ix in SEL.items()}
    bs = {s: np.zeros(B) for s in SEL}
    for b, ix in enumerate(boot.ix):
        a = auc_rows(P[:, ix], y[ix])
        for s, cx in SEL.items(): bs[s][b] = a[cx].mean()
    return pt, bs


def contrast(pa, ba, pb, bb): return {s: {'delta': pa[s] - pb[s], 'ci': ci(ba[s] - bb[s]), 'p_two_sided': float(min(1, 2 * min((ba[s] - bb[s] <= 0).mean(), (ba[s] - bb[s] >= 0).mean())))} for s in pa}


def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def platt(pv, yv):
    x = logit(pv)
    f = lambda w: np.sum(np.logaddexp(0, -(2 * yv - 1) * (w[0] * x + w[1])))
    w = minimize(f, [1.0, 0.0], method='BFGS').x; return lambda p: 1 / (1 + np.exp(-(w[0] * logit(p) + w[1])))


def cal_stats(p, y):
    x = logit(p); prev = y.mean(); brier = float(np.mean((p - y) ** 2)); ref = prev * (1 - prev)
    f = lambda w: np.sum(np.logaddexp(0, -(2 * y - 1) * (w[0] * x + w[1]))); slope, _ = minimize(f, [1.0, 0.0], method='BFGS').x
    g = lambda a: np.sum(np.logaddexp(0, -(2 * y - 1) * (x + a[0]))); intercept = minimize(g, [0.0], method='BFGS').x[0]
    bins = np.minimum((p * 10).astype(int), 9); ece = float(sum(abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any()))
    return dict(brier=brier, brier_reference=float(ref), brier_skill=float(1 - brier / ref), ece=ece, cal_intercept=float(intercept), cal_slope=float(slope), prevalence=float(prev))


def reliability(p, y):
    bins = np.minimum((p * 10).astype(int), 9); return [[float(p[bins == k].mean()), float(y[bins == k].mean()), int((bins == k).sum())] for k in range(10) if (bins == k).any()]


def f1(a, y):
    tp = (a & (y == 1)).sum(); fp = (a & (y == 0)).sum(); fn = (~a & (y == 1)).sum(); return 2 * tp / max(2 * tp + fp + fn, 1)


def stream_eval(name, win, st, res, figdat):
    meta = st['meta']; spid = meta.participant_id.values; dpids = sorted(set(win['pid'])); n = len(meta)
    raw = np.zeros(n); cal = np.zeros(n); cnt = np.zeros(n); thr_by_fold = {}; mraw = np.zeros(len(win['y'])); mcal = np.zeros(len(win['y'])); mc = np.zeros(len(win['y']))
    for f in files(name):
        z = np.load(f); pid = os.path.basename(f)[:-4]; vp = list(z['val_pids']); s_test = z['stream']; s_val = z['stream_valmodel'] if 'stream_valmodel' in z else z['stream']
        vm = np.isin(spid, vp); cfun = platt(s_val[vm], meta.label.values[vm]); tm = (spid == pid) | ~np.isin(spid, dpids)
        raw[tm] += s_test[tm]; cal[tm] += cfun(s_test[tm]); cnt[tm] += 1
        cv = cfun(s_val[vm]); yv = meta.label.values[vm]; ths = np.unique(np.round(cv, 4)); best = max(ths, key=lambda t: f1(cv >= t, yv)); thr_by_fold.setdefault(pid, []).append(best)
        mfun = platt(z['val_probs'], win['y'][z['val_idx']]); mraw[z['idx']] += z['probs'][0]; mcal[z['idx']] += mfun(z['probs'][0]); mc[z['idx']] += 1
    raw /= cnt; cal /= cnt; mraw /= mc; mcal /= mc; ym = win['y'].astype(int)
    out = {'matched': {'raw': cal_stats(mraw, ym), 'calibrated': cal_stats(mcal, ym), 'auc_raw': auc(mraw, ym), 'auc_cal': auc(mcal, ym)}}
    figdat[name] = {'matched_raw': reliability(mraw, ym), 'matched_cal': reliability(mcal, ym)}
    for L, col in ((1, 'label'), (2, 'y2'), (3, 'y3')):
        y = meta[col].values.astype(int); out[f'lead{L}'] = dict(n_windows=int(n), n_positive=int(y.sum()), roc_auc=auc(raw, y), pr_auc=ap(raw, y), pr_auc_cal=ap(cal, y),
                                                                 raw=cal_stats(raw, y), calibrated=cal_stats(cal, y))
    figdat[name]['stream_raw'] = reliability(raw, meta.label.values.astype(int)); figdat[name]['stream_cal'] = reliability(cal, meta.label.values.astype(int))
    thr = np.full(n, np.nan)
    for pid, ts in thr_by_fold.items(): thr[spid == pid] = np.median(ts)
    nd = ~np.isin(spid, dpids); thr[nd] = np.median([np.median(t) for t in thr_by_fold.values()])
    alert = cal >= thr; y = meta.label.values.astype(int)
    ev = 0; hit = 0; key = {(s, e): i for i, (s, e) in enumerate(zip(meta.session_id, meta.end_round))}
    for sid, g in meta.groupby('session_id'):
        for r in g.end_round[g.label == 1] + 1:          # report rounds
            idx = [key.get((sid, r - L)) for L in (1, 2, 3)]; idx = [i for i in idx if i is not None]
            if idx: ev += 1; hit += int(alert[idx].any())
    out['alerts'] = dict(alerts_per_100_rounds=float(100 * alert.mean()), false_alerts_per_100_rounds=float(100 * (alert & (y == 0)).mean()),
                         window_sensitivity=float(alert[y == 1].mean()), window_specificity=float(1 - alert[y == 0].mean()), events=ev, event_sensitivity=float(hit / ev) if ev else None,
                         threshold_median=float(np.nanmedian(thr)))
    res['D3'][name] = out


def main(dst, figdir):
    win = R.windows('ref'); y = win['y'].astype(int); pid = win['pid']; n = len(y); boot = Boot(pid); res = {'D4': {}, 'D1': {}, 'D2': {}, 'D3': {}, 'D0a': {}}
    names = [m for m in ['caft_qa', 'caft', 'blind_qa', 'concat_qa', 'concat', 'caft_drop', 'caft_gauss', 'caft_real', 'don_random', 'don_good', 'rf_perf', 'rf_all', 'rf_all_qa', 'lr_all'] if len(files(m)) and len(files(m)) % 15 == 0]
    P = {m: ens(m, n) for m in names}; PT, BS = {}, {}
    for m in names: PT[m], BS[m] = summ(P[m], y, boot); res['D4'][m] = {'n_seeds': len(files(m)) // 15, **{s: {'auc': PT[m][s], 'ci': ci(BS[m][s])} for s in SEL}}
    res['D4']['bank'] = {str(k): v for k, v in pd.read_pickle(f'{DST}/caft_qa/bank_info.pkl').items()}
    res['D4']['contrasts'] = {f'caft_qa - {b}': contrast(PT['caft_qa'], BS['caft_qa'], PT[b], BS[b]) for b in names if b != 'caft_qa'}
    for b in ('don_random', 'don_good'):
        if b in PT: res['D1'][f'poor - {b[4:]}'] = contrast(PT['caft_qa'], BS['caft_qa'], PT[b], BS[b])
    w2 = R.windows('f2'); assert (w2['y'] == win['y']).all()
    if len(files('f2_caft_qa')) == 150 and len(files('f2_caft')) == 150:
        a, b = ens('f2_caft_qa', n), ens('f2_caft', n); pa, ba = summ(a, y, boot); pb, bb = summ(b, y, boot)
        res['D2'] = {'f2_caft_qa': {s: {'auc': pa[s], 'ci': ci(ba[s])} for s in SEL}, 'f2_caft': {s: {'auc': pb[s], 'ci': ci(bb[s])} for s in SEL},
                     'F_H1_gain': contrast(pa, ba, pb, bb), 'f2_minus_ref_caft_qa': contrast(pa, ba, PT['caft_qa'], BS['caft_qa'])}
        res['D2']['bank'] = {str(k): v for k, v in pd.read_pickle(f'{DST}/f2_caft_qa/bank_info.pkl').items()}
    d2 = pd.read_pickle(f"{os.environ['CAFT_WORK']}/rounds_d2.pkl"); g = d2[d2.f2_n > 0]
    res['D2']['descriptive'] = dict(invalid_frame_share=float(1 - d2.f2_valid.sum() / d2.f2_n.sum()), frames_per_time_unit_median=float((g.f2_n / g.perf_Time).median()),
        perf_time_median=float(d2.perf_Time.median()), perf_time_values=sorted(d2.perf_Time.unique().tolist())[:10],
        rho_share_time=float(np.nanmedian([spearmanr(s.f2_share, s.perf_Time)[0] for _, s in d2.groupby('session_id') if s.f2_share.std() > 0])),
        rho_frames_time=float(np.nanmedian([spearmanr(s.f2_n, s.perf_Time)[0] for _, s in d2.groupby('session_id')])))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    def lopo(X):
        p = np.zeros(n)
        for q in sorted(set(pid)):
            t = pid == q; p[t] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[~t], y[~t]).predict_proba(X[t])[:, 1]
        return auc(p, y)
    fx = w2['X']['facial']; fr = win['X']['facial']; sf = lambda a: np.concatenate([a.mean(1), a.std(1), a[:, -1], a[:, -1] - a[:, 0]], 1)
    res['D2']['facial_lr'] = dict(valid_share_only=lopo(sf(fx[:, :, 2:3])), displacement_valid_frames=lopo(sf(fx[:, :, :2])), all_corrected=lopo(sf(fx)), frame_count_only=lopo(sf(fr[:, :, 2:3])))
    figdat = {}
    for m in ('caft_qa', 'caft', 'rf_perf'):
        if m in names: stream_eval(m, win, win['stream'], res, figdat)
    if 'caft_qa' in res['D3'] and 'rf_perf' in res['D3']:
        meta = win['stream']['meta']; spid = meta.participant_id.values; yl = meta.label.values.astype(int)
        def sraw(m):
            s = np.zeros(len(meta)); c = np.zeros(len(meta)); dp = sorted(set(pid))
            for f in files(m):
                z = np.load(f); p_ = os.path.basename(f)[:-4]; tm = (spid == p_) | ~np.isin(spid, dp); s[tm] += z['stream'][tm]; c[tm] += 1
            return s / c
        a, b = sraw('caft_qa'), sraw('rf_perf'); ps = sorted(set(spid)); by = {p: np.where(spid == p)[0] for p in ps}; rng = np.random.RandomState(0); da, dp_ = [], []
        for _ in range(B):
            ix = np.concatenate([by[p] for p in rng.choice(ps, len(ps))])
            if yl[ix].sum() == 0: continue
            da.append(auc(a[ix], yl[ix]) - auc(b[ix], yl[ix])); dp_.append(ap(a[ix], yl[ix]) - ap(b[ix], yl[ix]))
        res['D3']['caft_qa - rf_perf'] = {'roc_auc': {'delta': auc(a, yl) - auc(b, yl), 'ci': ci(da)}, 'pr_auc': {'delta': ap(a, yl) - ap(b, yl), 'ci': ci(dp_)}}
        res['D3']['participants'] = dict(stream=len(ps), design=len(set(pid)), with_reports=int(sum(yl[by[p]].sum() > 0 for p in ps)))
        pd.DataFrame({'session_id': meta.session_id, 'participant_id': spid, 'end_round': meta.end_round, 'y_lead1': yl, 'y_lead2': meta.y2, 'y_lead3': meta.y3,
                      'caft_qa': a, 'rf_perf': b}).to_csv(os.path.join(figdir, 'stream_predictions.csv'), index=False)
    des = pd.read_csv(f'{OUT}/design.csv'); case = des[des.label == 1].set_index('set_id'); ov = np.zeros(n, bool); far = np.ones(n, bool)
    for i, r in des.iterrows():
        if r.label == 1: continue
        c = case.loc[r.set_id]; same = c.session_id == r.session_id; dist = abs(int(c.end_round) - int(r.end_round))
        ov[i] = same and dist < 10; far[i] = (not same) or dist >= 20
    res['D0a'] = dict(controls=int((y == 0).sum()), overlapping_controls=int(ov.sum()), sets_with_overlap=int(des[ov].set_id.nunique()))
    for tag, keep in (('no_overlap', ~ov), ('gap_20', far | (y == 1))):
        kb = Boot(pid[keep]); out = {}
        for m in ('caft_qa', 'caft', 'rf_perf'):
            pt, bs = summ(P[m][:, keep], y[keep], kb); out[m] = (pt, bs)
        res['D0a'][tag] = dict(n_windows=int(keep.sum()), n_controls=int((y[keep] == 0).sum()),
                               auc={m: {s: out[m][0][s] for s in SEL} for m in out},
                               gain=contrast(out['caft_qa'][0], out['caft_qa'][1], out['caft'][0], out['caft'][1]),
                               caft_minus_rf=contrast(out['caft_qa'][0], out['caft_qa'][1], out['rf_perf'][0], out['rf_perf'][1]))
    # out-of-fold predictions of every model (seed ensembles): matched windows x conditions
    np.savez_compressed(os.path.join(figdir, 'oof_predictions.npz'), y=y, pid=pid, conditions=np.array([str(c) for c in CONDS]), **{m: P[m].astype(np.float32) for m in names})
    json.dump(res, open(dst, 'w'), indent=1); json.dump(figdat, open(os.path.join(figdir, 'reliability_data.json'), 'w'), indent=1); print('written', dst)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
