"""Evaluation of the corrected configuration (rules/CORRECTED_CONFIG_RULE.md): corrected-configuration comparisons with Holm-adjusted confirmatory tests,
practical effect size, horizon-specific full-stream evaluation with released calibrated probabilities and alerts, donor counts and
overlap sensitivity. Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/corrected_config_eval.py <out.json> <out_dir>"""
import sys, os, json, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import fixed_bank as R, fixed_bank_eval as E
B = E.B; CONDS = E.CONDS; ci = E.ci
SEL = dict(E.SEL)
SEL['D1_eeg'] = np.array([i for i, c in enumerate(CONDS) if c[0] == 'D1' and c[1] == 'eeg'])
SEL['D1_facial'] = np.array([i for i, c in enumerate(CONDS) if c[0] == 'D1' and c[1] == 'facial'])
MAIN = ['f2_caft_qa', 'f2_blind_qa', 'f2_concat_qa', 'f2_caft', 'f2_concat', 'f2_caft_drop', 'f2_caft_gauss', 'f2_caft_real', 'f2_don_random',
        'f2_don_good', 'f2_rf_perf', 'f2_rf_all_qa', 'f2_rf_all', 'f2_lr_all', 'f2_rf_facial', 'f2_lr_facial', 'f2_rf_eeg+facial']


def summ(P, y, boot):
    A = E.auc_rows(P, y); pt = {s: float(A[ix].mean()) for s, ix in SEL.items()}; bs = {s: np.zeros(B) for s in SEL}
    for b, ix in enumerate(boot.ix):
        a = E.auc_rows(P[:, ix], y[ix])
        for s, cx in SEL.items(): bs[s][b] = a[cx].mean()
    return pt, bs


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for r, i in enumerate(order): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def sens_at_spec(P, y, idx, spec=0.8):
    out = []
    for c in idx:
        p = P[c]; thr = np.quantile(p[y == 0], spec); out.append((p[y == 1] > thr).mean())
    return float(np.mean(out))


def stream_eval(name, win, res, figdat, outdir):
    st = win['stream']; meta = st['meta']; spid = meta.participant_id.values; dpids = sorted(set(win['pid'])); n = len(meta)
    y1 = meta.label.values.astype(int); o1 = meta.obs1.values.astype(bool)
    raw = np.zeros(n); cal = np.zeros(n); cnt = np.zeros(n); thr_by_fold = {}; ym = win['y'].astype(int); mraw = np.zeros(len(ym)); mcal = np.zeros(len(ym)); mc = np.zeros(len(ym))
    for f in E.files(name):
        z = np.load(f); pid = os.path.basename(f)[:-4]; vp = list(z['val_pids']); s_test = z['stream']; s_val = z['stream_valmodel'] if 'stream_valmodel' in z else z['stream']
        vm = np.isin(spid, vp) & o1; cfun = E.platt(s_val[vm], y1[vm]); tm = (spid == pid) | ~np.isin(spid, dpids)
        raw[tm] += s_test[tm]; cal[tm] += cfun(s_test[tm]); cnt[tm] += 1
        cv = cfun(s_val[vm]); yv = y1[vm]; ths = np.unique(np.round(cv, 4)); thr_by_fold.setdefault(pid, []).append(max(ths, key=lambda t: E.f1(cv >= t, yv)))
        mfun = E.platt(z['val_probs'], ym[z['val_idx']]); mraw[z['idx']] += z['probs'][0]; mcal[z['idx']] += mfun(z['probs'][0]); mc[z['idx']] += 1
    raw /= cnt; cal /= cnt; mraw /= mc; mcal /= mc
    out = {'matched': {'raw': E.cal_stats(mraw, ym), 'calibrated': E.cal_stats(mcal, ym), 'auc_raw': E.auc(mraw, ym), 'auc_cal': E.auc(mcal, ym)}}
    figdat[name] = {'matched_raw': E.reliability(mraw, ym), 'matched_cal': E.reliability(mcal, ym), 'stream_raw': E.reliability(raw[o1], y1[o1]), 'stream_cal': E.reliability(cal[o1], y1[o1])}
    for L in (1, 2, 3):
        o = meta[f'obs{L}'].values.astype(bool); y = (meta['label'] if L == 1 else meta[f'y{L}']).values.astype(int)[o]
        out[f'lead{L}'] = dict(n_windows=int(o.sum()), n_positive=int(y.sum()), roc_auc=E.auc(raw[o], y), pr_auc=E.ap(raw[o], y), raw=E.cal_stats(raw[o], y), calibrated=E.cal_stats(cal[o], y))
    thr = np.full(n, np.nan)
    for pid, ts in thr_by_fold.items(): thr[spid == pid] = np.median(ts)
    nd = ~np.isin(spid, dpids); thr[nd] = np.median([np.median(t) for t in thr_by_fold.values()]); alert = cal >= thr
    ev = hit = 0; key = {(s, e): i for i, (s, e) in enumerate(zip(meta.session_id, meta.end_round))}
    for sid, g in meta.groupby('session_id'):
        for r in g.end_round[g.label == 1] + 1:
            idx = [key.get((sid, r - L)) for L in (1, 2, 3)]; idx = [i for i in idx if i is not None]
            if idx: ev += 1; hit += int(alert[idx].any())
    a1 = alert[o1]; yy = y1[o1]
    out['alerts'] = dict(windows=int(o1.sum()), alerts_per_100_rounds=float(100 * a1.mean()), false_alerts_per_100_rounds=float(100 * (a1 & (yy == 0)).mean()),
                         window_sensitivity=float(a1[yy == 1].mean()), window_specificity=float(1 - a1[yy == 0].mean()), events=ev, event_sensitivity=float(hit / ev), threshold_median=float(np.nanmedian(thr)))
    pd.DataFrame({'session_id': meta.session_id, 'participant_id': spid, 'end_round': meta.end_round, 'observed_lead1': o1.astype(int), 'y_lead1': y1,
                  'observed_lead2': meta.obs2, 'y_lead2': meta.y2, 'observed_lead3': meta.obs3, 'y_lead3': meta.y3, 'probability': raw.round(6),
                  'calibrated_probability': cal.round(6), 'threshold': thr.round(6), 'alert': alert.astype(int)}).to_csv(os.path.join(outdir, f'stream_{name}.csv'), index=False)
    res['stream'][name] = out; return raw


def main(dst, outdir):
    os.makedirs(outdir, exist_ok=True)
    win = R.windows('f2'); y = win['y'].astype(int); pid = win['pid']; n = len(y); boot = E.Boot(pid); res = {'models': {}, 'stream': {}}
    names = [m for m in MAIN if len(E.files(m)) and len(E.files(m)) % 15 == 0]; res['missing'] = [m for m in MAIN if m not in names]
    P = {m: E.ens(m, n) for m in names}; PT, BS = {}, {}
    for m in names:
        PT[m], BS[m] = summ(P[m], y, boot); res['models'][m] = {'n_seeds': len(E.files(m)) // 15, **{s: {'auc': PT[m][s], 'ci': ci(BS[m][s])} for s in SEL}}
    con = lambda a, b, s='D1': {'delta': PT[a][s] - PT[b][s], 'ci': ci(BS[a][s] - BS[b][s]), 'p_one_sided': float((BS[a][s] - BS[b][s] <= 0).mean())}
    res['contrasts'] = {f'caft - {b}': {s: con('f2_caft_qa', b, s) for s in ('clean', 'D1', 'D2')} for b in names if b != 'f2_caft_qa'}
    fam1 = [('E-H1 vs standard training', 'f2_caft'), ('E-H2 vs concatenation with degradation training', 'f2_concat_qa'), ('E-H3 vs no quality inputs', 'f2_blind_qa')]
    fam2 = [('E-H4 poor vs random donors', 'f2_don_random'), ('E-H5 poor vs good donors', 'f2_don_good')]
    for tag, fam in (('confirmatory_main', fam1), ('confirmatory_donor', fam2)):
        rows = [dict(hypothesis=h, **con('f2_caft_qa', b)) for h, b in fam]; adj = holm([r['p_one_sided'] for r in rows])
        for r, a in zip(rows, adj): r['p_holm'] = a; r['supported'] = bool(a < 0.05)
        res[tag] = rows
    # practical effect size: sensitivity at 80% specificity under real degradation
    pe = {m: sens_at_spec(P[m], y, SEL['D1']) for m in ('f2_caft_qa', 'f2_caft', 'f2_rf_perf') if m in P}; d = []
    for ix in boot.ix[:B]: d.append(sens_at_spec(P['f2_caft_qa'][:, ix], y[ix], SEL['D1']) - sens_at_spec(P['f2_caft'][:, ix], y[ix], SEL['D1']))
    res['sensitivity_at_80_specificity'] = dict(point=pe, caft_minus_standard={'delta': pe['f2_caft_qa'] - pe['f2_caft'], 'ci': ci(np.array(d))})
    res['bank'] = {str(k): v for k, v in pd.read_pickle(f'{R.DST}/f2_caft_qa/bank_info.pkl').items()}
    # unique donor counts (E4), recomputed with the current bank code
    res['donor_counts'] = {}
    for kind in ('f2', 'ref'):
        w = win if kind == 'f2' else R.windows('ref'); pids = sorted(set(w['pid']))
        res['donor_counts'][kind] = {p: R.test_pool(w, [q for q in pids if q != p])[1] for p in pids}
    # stream
    figdat = {}
    for m in ('f2_caft_qa', 'f2_caft', 'f2_rf_perf'):
        if m in names: stream_eval(m, win, res, figdat, outdir)
    meta = win['stream']['meta']; o1 = meta.obs1.values.astype(bool); sp = meta.participant_id.values[o1]; yl = meta.label.values.astype(int)[o1]
    a = pd.read_csv(os.path.join(outdir, 'stream_f2_caft_qa.csv')).probability.values[o1]; b = pd.read_csv(os.path.join(outdir, 'stream_f2_rf_perf.csv')).probability.values[o1]
    ps = sorted(set(sp)); by = {p: np.where(sp == p)[0] for p in ps}; rng = np.random.RandomState(0); da, dp = [], []
    for _ in range(B):
        ix = np.concatenate([by[p] for p in rng.choice(ps, len(ps))])
        if yl[ix].sum() == 0: continue
        da.append(E.auc(a[ix], yl[ix]) - E.auc(b[ix], yl[ix])); dp.append(E.ap(a[ix], yl[ix]) - E.ap(b[ix], yl[ix]))
    res['stream']['caft - rf_perf'] = {'roc_auc': {'delta': E.auc(a, yl) - E.auc(b, yl), 'ci': ci(da)}, 'pr_auc': {'delta': E.ap(a, yl) - E.ap(b, yl), 'ci': ci(dp)}}
    res['stream']['participants'] = dict(stream=len(set(meta.participant_id)), with_reports=int(sum(yl[by[p]].sum() > 0 for p in ps)))
    # frame-count configuration, same horizon rule (sensitivity analysis)
    wref = R.windows('ref'); sub = {'stream': {}}
    for m in ('caft_qa', 'rf_perf'):
        if len(E.files(m)) % 15 == 0 and len(E.files(m)): stream_eval(m, wref, sub, {}, outdir)
    res['stream_frame_count_configuration'] = sub['stream']
    # overlap sensitivity
    des = pd.read_csv(f'{E.OUT}/design.csv'); case = des[des.label == 1].set_index('set_id'); ov = np.zeros(n, bool)
    for i, r in des.iterrows():
        if r.label == 1: continue
        c = case.loc[r.set_id]; ov[i] = (c.session_id == r.session_id) and abs(int(c.end_round) - int(r.end_round)) < 10
    keep = ~ov; kb = E.Boot(pid[keep]); o = {m: summ(P[m][:, keep], y[keep], kb) for m in ('f2_caft_qa', 'f2_caft', 'f2_rf_perf')}
    res['no_overlap'] = dict(n_windows=int(keep.sum()), auc={m: {s: o[m][0][s] for s in ('clean', 'D1')} for m in o},
                             gain={'delta': o['f2_caft_qa'][0]['D1'] - o['f2_caft'][0]['D1'], 'ci': ci(o['f2_caft_qa'][1]['D1'] - o['f2_caft'][1]['D1'])},
                             caft_minus_rf={s: {'delta': o['f2_caft_qa'][0][s] - o['f2_rf_perf'][0][s], 'ci': ci(o['f2_caft_qa'][1][s] - o['f2_rf_perf'][1][s])} for s in ('clean', 'D1')})
    np.savez_compressed(os.path.join(outdir, 'oof_predictions_corrected.npz'), y=y, pid=pid, conditions=np.array([str(c) for c in CONDS]), **{m: P[m].astype(np.float32) for m in names})
    json.dump(res, open(dst, 'w'), indent=1); json.dump(figdat, open(os.path.join(outdir, 'reliability_corrected.json'), 'w'), indent=1); print('written', dst, 'missing', res['missing'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
