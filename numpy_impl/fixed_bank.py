"""Fixed-bank analyses (rules/FIXED_BANK_RULE.md): fixed test-degradation bank (D4), donor ablation (D1), corrected facial quality (D2),
full-stream predictions (D3). Resumable: one file per model, seed and fold.
Usage: CAFT_WORK=./work BENCH=./work/final python numpy_impl/fixed_bank.py facial <keypoint_root>   # builds rounds_d2.pkl
       CAFT_WORK=./work BENCH=./work/final python numpy_impl/fixed_bank.py train <name> [<name> ...]
names: caft_qa caft blind_qa concat_qa concat caft_drop caft_gauss caft_real don_random don_good f2_caft_qa f2_caft rf_perf rf_all rf_all_qa lr_all"""
import sys, os, glob, time, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import design as D, benchmark as S, scheme as SC
N, RB, OUT, HP = S.N, S.RB, S.OUT, S.HP; W = os.environ.get('CAFT_WORK', './work'); DST = f'{OUT}/fixedbank'
REFS = {'rf_perf': ('rf', 'perf', False), 'rf_all': ('rf', 'all', False), 'rf_all_qa': ('rf', 'all', True), 'lr_all': ('lr', 'all', False),
        'rf_facial': ('rf', 'facial', False), 'lr_facial': ('lr', 'facial', False), 'rf_eeg+facial': ('rf', 'eeg+facial', False)}
SAVE_W = {'caft_qa', 'caft'}; STREAM = {'caft_qa', 'caft', 'rf_perf'}


# ---------------- D2: facial features from the raw keypoint files ----------------
def facial_rounds(kp_root):
    rows = []
    for sdir in sorted(glob.glob(os.path.join(kp_root, '*'))):
        by = {}
        for f in glob.glob(os.path.join(sdir, '*.npz')):
            p = os.path.basename(f)[:-4].split('_')
            if len(p) >= 3: by.setdefault(int(p[1]), []).append((int(p[2]), f))
        for r, fl in by.items():
            fr = [np.load(f)['arr_0'].astype(np.float64) for _, f in sorted(fl)]
            ok = [bool(np.isfinite(a).all() and np.any(a != 0)) for a in fr]; n = len(fr); v = int(sum(ok))
            d = [np.linalg.norm(fr[i + 1] - fr[i]) for i in range(n - 1) if ok[i] and ok[i + 1]]
            rows.append(dict(session_id=os.path.basename(sdir), round=r, f2_n=n, f2_valid=v, f2_share=v / n if n else 0.0,
                             f2_disp_mean=float(np.mean(d)) if d else 0.0, f2_disp_std=float(np.std(d)) if d else 0.0))
    return pd.DataFrame(rows)


def build_f2(kp_root):
    df = pd.read_pickle(f'{W}/rounds.pkl'); fr = facial_rounds(kp_root)
    m = df.merge(fr, on=['session_id', 'round'], how='left')
    for c in ['f2_n', 'f2_valid', 'f2_share', 'f2_disp_mean', 'f2_disp_std']: m[c] = m[c].fillna(0.0)
    assert len(m) == len(df) and (m['f2_n'].values == df['facial_n_frames'].values).all(), 'frame counts differ from the pipeline'
    m.to_pickle(f'{W}/rounds_d2.pkl'); print('rounds_d2.pkl', m.shape, 'invalid frame share', 1 - m.f2_valid.sum() / m.f2_n.sum(), flush=True)


def frames(kind):
    """Round table used for windows: 'ref' (published features) or 'f2' (corrected facial features)."""
    df = pd.read_pickle(f'{W}/rounds.pkl') if kind == 'ref' else pd.read_pickle(f'{W}/rounds_d2.pkl')
    raw = df[['session_id', 'round', 'eeg_h_mean', 'facial_n_frames']].copy()
    if kind == 'f2':
        raw['facial_q'] = df['f2_share'].values; df = df.copy()
        df['facial_disp_mean'] = df['f2_disp_mean']; df['facial_disp_std'] = df['f2_disp_std']; df['facial_n_frames'] = df['f2_share']
        df = df.drop(columns=[c for c in df.columns if c.startswith('f2_')])
    else: raw['facial_q'] = df['facial_n_frames'].values
    return df, raw


def windows(kind):
    df, raw = frames(kind); groups = D.feature_groups(df); dfn = D.causal_normalize(df, sum(groups.values(), []))
    des = pd.read_csv(f'{OUT}/design.csv', dtype={'participant_id': str}); win = D.extract_windows(dfn, des, groups)
    ref = N.load_windows(); assert (win['y'] == ref['y']).all() and (win['pid'] == ref['pid']).all()
    if kind == 'ref': assert all(np.allclose(win['X'][m], ref['X'][m], equal_nan=True) for m in win['X'])
    rawi = raw.set_index(['session_id', 'round'])
    keys = [(s, r) for s, e in zip(des.session_id, des.end_round) for r in range(int(e) - 9, int(e) + 1)]
    win['rkey'] = np.array([f'{a}|{b}' for a, b in keys]).reshape(len(des), 10)
    win['rawc'] = rawi.loc[keys, 'eeg_h_mean'].values.reshape(len(des), 10); win['rawf'] = rawi.loc[keys, 'facial_q'].values.reshape(len(des), 10)
    # full stream: every 10-round window in every session; labels at lead 1, 2, 3
    rows = []
    for sid, g in df.groupby('session_id'):
        g = g.sort_values('round'); rs = g['round'].astype(int).tolist(); have = set(rs); pr = set(D.press_rounds(g))
        for t in rs:
            if all(k in have for k in range(t - 9, t + 1)):
                rows.append(dict(session_id=sid, participant_id=str(g.participant_id.iloc[0]), end_round=t, label=int(t + 1 in pr), set_id=0,
                                 y2=int(t + 2 in pr), y3=int(t + 3 in pr), obs1=int(t + 1 in have), obs2=int(t + 2 in have), obs3=int(t + 3 in have), dur=float(g.set_index('round').loc[t, 'perf_Time'])))
    sd = pd.DataFrame(rows); st = D.extract_windows(dfn, sd, groups); st['meta'] = sd; win['stream'] = st
    return win


# ---------------- D4: fixed bank ----------------
def test_pool(win, others):
    o = np.isin(win['pid'], others); e = win['X']['eeg'][o].reshape(-1, win['X']['eeg'].shape[2]).astype(float)
    f = win['X']['facial'][o].reshape(-1, win['X']['facial'].shape[2]).astype(float); rc = win['rawc'][o].reshape(-1); rf = win['rawf'][o].reshape(-1)
    sel = np.nan_to_num(rc, nan=-1) >= 2.0; rule = 'raw contact >= 2.0'
    if sel.sum() < 100: sel = np.nan_to_num(rc, nan=-1) >= np.nanquantile(rc, 0.9); rule = 'raw contact >= fold 90th percentile'
    P = {'eeg_pool': e[sel], 'facial_pool': f[np.nan_to_num(rf, nan=np.inf) <= np.nanquantile(rf, 0.1)], 'eeg_ind': np.quantile(e[:, [10, 11]], 0.95, axis=0),
         'facial_ind': np.quantile(f[:, [2]], 0.05, axis=0)}
    keys = win['rkey'][o].reshape(-1); fsel = np.nan_to_num(rf, nan=np.inf) <= np.nanquantile(rf, 0.1)
    info = dict(rule=rule, eeg_donor_rounds=int(sel.sum()), eeg_unique_rounds=int(len(set(keys[sel]))), facial_unique_rounds=int(len(set(keys[fsel]))), eeg_donor_raw_contact=np.percentile(rc[sel], [0, 25, 50, 75, 100]).round(3).tolist(),
                facial_donor_rounds=int(len(P['facial_pool'])), facial_q10=float(np.nanquantile(rf, 0.1)))
    return P, info


def bank(win, k, pid):
    pids = sorted(set(win['pid'])); P, info = test_pool(win, [p for p in pids if p != pid]); te = np.where(win['pid'] == pid)[0]; xt, qt, yt = N.sub(win, te); out = []
    for typ, mod, r, dr in S.conditions():
        if typ == 'clean': out.append((xt, qt)); continue
        crng = np.random.RandomState(1000003 * k + 10007 * S.TYPES.index(typ) + 1009 * S.MODS.index(mod) + 101 * int(r * 100) + dr)
        out.append(S.degrade(xt, qt, mod, r, typ, P, crng))
    return te, yt, out, info


# ---------------- training-time donor pools (D1) ----------------
def train_pool(win, tr, kind):
    P = S.pools(win, tr)
    if kind == 'poor': return P
    if kind == 'raw':                                   # RAW_DONOR_RULE.md: donors chosen on the raw indicators
        e = win['X']['eeg'][tr].reshape(-1, win['X']['eeg'].shape[2]).astype(float); f = win['X']['facial'][tr].reshape(-1, win['X']['facial'].shape[2]).astype(float)
        rc = win['rawc'][tr].reshape(-1); rf = win['rawf'][tr].reshape(-1); sel = np.nan_to_num(rc, nan=-1) >= 2.0
        if sel.sum() < 50: sel = np.nan_to_num(rc, nan=-1) >= np.nanquantile(rc, 0.9)
        P['eeg_pool'] = e[sel]; P['facial_pool'] = f[np.nan_to_num(rf, nan=np.inf) <= np.nanquantile(rf, 0.1)]; return P
    e = win['X']['eeg'][tr].reshape(-1, win['X']['eeg'].shape[2]).astype(float); f = win['X']['facial'][tr].reshape(-1, win['X']['facial'].shape[2]).astype(float)
    if kind == 'random': P['eeg_pool'] = e; P['facial_pool'] = f
    else: P['eeg_pool'] = e[e[:, 10] <= np.quantile(e[:, 10], 0.1)]; P['facial_pool'] = f[f[:, 2] >= np.quantile(f[:, 2], 0.9)]
    return P


def feats(x, fs): return np.concatenate([D.summary_features(x[m]) for m in RB.FEATURE_SETS[fs]], 1)


def run(name):
    kind = 'f2' if name.startswith('f2_') else 'ref'; base = name[3:] if kind == 'f2' else name
    s2 = base.endswith('_s2'); base = base[:-3] if s2 else base      # second seed set, 52 to 61 (CORRECTED_FAMILIES_RULE.md)
    win = windows(kind); pids = sorted(set(win['pid'])); st = win['stream']; seeds = [42, 43, 44, 45, 46] if base.startswith('rf') else [42] if base.startswith('lr') else list(range(52, 62) if s2 else range(42, 52))
    if os.environ.get('SEED_ORDER') == 'rev': seeds = seeds[::-1]
    banks = {pid: bank(win, k, pid) for k, pid in enumerate(pids)}
    os.makedirs(f'{DST}/{name}', exist_ok=True)
    pickle.dump({pid: b[3] for pid, b in banks.items()}, open(f'{DST}/{name}/bank_info.pkl', 'wb'))
    for seed in seeds:
        t0 = time.time()
        for k, pid in enumerate(pids):
            path = f'{DST}/{name}/seed{seed}/{pid}.npz'
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True); pool = [p for p in pids if p != pid]; val_p = RB.split_val(pool, seed * 1000 + k, HP['n_val'])
            va = np.where(np.isin(win['pid'], list(val_p)))[0]; tr = np.where(np.isin(win['pid'], [p for p in pool if p not in val_p]))[0]
            te, yt, conds, _ = banks[pid]; extra = {}
            if base in REFS:
                mk, fs, aug = REFS[base]; P = S.pools(win, tr)
                def dsg(idx, rng):
                    x, q, y = N.sub(win, idx); X = feats(x, fs)
                    if not aug: return X, y
                    xa = {m: a.copy() for m, a in x.items()}; qa = q.copy()
                    for b in range(len(y)):
                        mod = S.MODS[rng.randint(2)]; r = S.RATES[1 + rng.randint(4)]; typ = S.TYPES[rng.randint(2)]
                        xs, qs = S.degrade({m: a[b:b + 1] for m, a in xa.items()}, qa[b:b + 1], mod, r, typ, P, rng)
                        for m in xa: xa[m][b] = xs[m][0]
                    return np.concatenate([X, feats(xa, fs)]), np.concatenate([y, y])
                Xtr, ytr = dsg(tr, np.random.RandomState(seed + 100000 + k)); xv, _, yv = N.sub(win, va)
                m1 = RB.classical(mk, seed).fit(Xtr, ytr); pv = m1.predict_proba(feats(xv, fs))[:, 1]; cut = RB.best_f1_cutoff(yv, pv)
                Xfit, yfit = dsg(np.concatenate([tr, va]), np.random.RandomState(seed + 200000 + k)); model = RB.classical(mk, seed).fit(Xfit, yfit)
                probs = model.predict_proba(np.concatenate([feats(x, fs) for x, _ in conds]))[:, 1].reshape(len(conds), len(te))
                if base in STREAM:   # validation-stream predictions come from the model fitted without the validation participants
                    xs_, _, _ = N.sub(st, np.arange(len(st['y']))); fsx = feats(xs_, fs)
                    extra['stream'] = model.predict_proba(fsx)[:, 1].astype(np.float32); extra['stream_valmodel'] = m1.predict_proba(fsx)[:, 1].astype(np.float32)
            else:
                if base in S.MODELS:
                    fusion, gate_q, augment, blind = S.MODELS[base]; model, cut = S.fit(win, tr, va, fusion, gate_q, augment, blind, seed, S.pools(win, tr))
                elif base in SC.SCHEMES:
                    blind = False; model, cut = SC.fit(win, tr, va, base, seed, S.pools(win, tr))
                else:
                    blind = False; model, cut = S.fit(win, tr, va, 'gated', True, True, False, seed, train_pool(win, tr, base[4:]))
                tf = S.blind_inputs if blind else (lambda x, q: (x, q))
                probs = np.array([N.predict(model, *tf(x, q)) for x, q in conds]); xv, qv, yv = N.sub(win, va); pv = N.predict(model, *tf(xv, qv))
                if base in STREAM and not s2:
                    extra['stream'] = np.concatenate([N.predict(model, *tf(*N.sub(st, np.arange(i, min(i + 500, len(st['y']))))[:2])) for i in range(0, len(st['y']), 500)]).astype(np.float32)
                if base in SAVE_W and not s2: pickle.dump(model.state(), open(path[:-4] + '_w.pkl', 'wb'))
            np.savez(path, idx=te, probs=probs.astype(np.float32), y=yt, cutoff=cut, val_idx=va, val_probs=pv, val_pids=np.array(list(val_p)), **extra)
        print(f'done {name} seed {seed} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'facial': build_f2(sys.argv[2])
    else:
        for n in sys.argv[2:]: run(n)
        print('FINISHED', ' '.join(sys.argv[2:]), flush=True)
