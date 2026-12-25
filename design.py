"""
Feature groups, causal normalisation and the evaluation design.

PRIMARY DESIGN = the matched, lead-L design published by Jeribi and Khubrani (2026):
case windows end L rounds BEFORE a press; controls come from the same session,
at least g and at most m rounds from any press, k per case, matched sets disjoint.
Published parameters: W=10, g=5, m=30, k=3, L=1 -> 68 cases / 204 controls /
34 sessions / 15 participants on CogBeacon.

This file re-implements that description. `build_matched_design` prints its counts:
they MUST equal the published counts before any number is compared with the published values.
If they do not, export the case/control table from that publication's release instead and pass
it with --design_csv (columns: session_id, end_round, label, set_id).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NON_FEATURE = {"round", "participant_id", "session_id", "stimuli", "game_mode", "day",
               "fatigue_label", "press_count"}
QUALITY_COLS = ["eeg_h_mean", "eeg_h_std", "facial_n_frames"]   # gate inputs


def feature_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    num = [c for c in df.select_dtypes(include=[np.number]).columns if c not in NON_FEATURE]
    groups = {
        "eeg": [c for c in num if c.startswith("eeg_")],
        "perf": [c for c in num if c.startswith("perf_")],
        "facial": [c for c in num if c.startswith("facial_")],
    }
    left = set(num) - set(sum(groups.values(), []))
    assert not left, f"unassigned feature columns: {sorted(left)}"
    return groups


def causal_normalize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Expanding z-score within session; round t uses rounds 1..t only. Missing -> 0."""
    out = df.copy()
    out[cols] = out[cols].astype("float64")
    for _, g in df.groupby("session_id"):
        g = g.sort_values("round")
        x = g[cols].astype("float64")
        m = x.expanding(min_periods=1).mean()
        s = x.expanding(min_periods=1).std().fillna(0).replace(0, 1)
        out.loc[g.index, cols] = ((x - m) / s).values
    out[cols] = out[cols].fillna(0.0)
    return out


def press_rounds(g: pd.DataFrame) -> list[int]:
    g = g.sort_values("round")
    d = g["press_count"].diff().fillna(g["press_count"].iloc[0])
    return g.loc[d > 0, "round"].astype(int).tolist()


def build_matched_design(df: pd.DataFrame, W=10, g=5, m=30, k=3, L=1) -> pd.DataFrame:
    rows, set_id = [], 0
    for sid, s in df.groupby("session_id"):
        rounds = sorted(s["round"].astype(int).tolist())
        rset, first = set(rounds), rounds[0]
        presses = press_rounds(s)
        if not presses:
            continue
        used: set[int] = set()

        def window_ok(end):
            return all(r in rset for r in range(end - W + 1, end + 1)) and end - W + 1 >= first

        def clean(end):  # no press inside the window, and >= g rounds from every press
            return (not any(end - W + 1 <= p <= end for p in presses)
                    and min(abs(end - p) for p in presses) >= g)

        for p in presses:
            end = p - L
            if not window_ok(end) or any(end - W + 1 <= q <= end for q in presses):
                continue
            cand = [c for c in rounds if c not in used and window_ok(c) and clean(c)
                    and abs(c - p) <= m]
            before = sorted([c for c in cand if c < end], key=lambda c: end - c)
            after = sorted([c for c in cand if c > end], key=lambda c: c - end)
            picked = []
            while len(picked) < k and (before or after):   # alternate sides, nearest first
                for side in (after, before):
                    if side and len(picked) < k:
                        picked.append(side.pop(0))
            if len(picked) < k:
                continue
            used.update(picked)
            pid = s["participant_id"].iloc[0]
            rows.append(dict(session_id=sid, participant_id=pid, end_round=end, label=1, set_id=set_id))
            rows += [dict(session_id=sid, participant_id=pid, end_round=c, label=0, set_id=set_id)
                     for c in picked]
            set_id += 1
    d = pd.DataFrame(rows)
    report_design(d)
    return d


def report_design(d: pd.DataFrame):
    print(f"[design] cases={int((d.label == 1).sum())} controls={int((d.label == 0).sum())} "
          f"sessions={d.session_id.nunique()} participants={d.participant_id.nunique()} "
          f"(published design, L=1: 68 / 204 / 34 / 15)")


def load_design_csv(path: str, df: pd.DataFrame) -> pd.DataFrame:
    d = pd.read_csv(path)
    pid = df.drop_duplicates("session_id").set_index("session_id")["participant_id"]
    d["participant_id"] = d["session_id"].map(pid)
    report_design(d)
    return d


def extract_windows(df_norm: pd.DataFrame, design: pd.DataFrame, groups: dict, W=10) -> dict:
    """Returns arrays: X[modality] (n, W, d_m), Q (n, W, 3), y, pid, set_id."""
    by_s = {sid: s.set_index("round").sort_index() for sid, s in df_norm.groupby("session_id")}
    X = {mname: [] for mname in groups}
    Q, y, pid, sets, pos = [], [], [], [], []
    for r in design.itertuples(index=False):
        s = by_s[r.session_id]
        idx = list(range(int(r.end_round) - W + 1, int(r.end_round) + 1))
        chunk = s.loc[idx]
        for mname, cols in groups.items():
            X[mname].append(chunk[cols].values.astype(np.float32))
        Q.append(chunk[QUALITY_COLS].values.astype(np.float32))
        y.append(int(r.label)); pid.append(str(r.participant_id)); sets.append(int(r.set_id))
        pos.append(float(r.end_round))
    return dict(X={k: np.stack(v) for k, v in X.items()}, Q=np.stack(Q), y=np.array(y),
                pid=np.array(pid), set_id=np.array(sets), end_round=np.array(pos))


def summary_features(X: np.ndarray) -> np.ndarray:
    """(n, W, d) -> (n, 4d): mean, std, last, slope. Used by the classical baselines."""
    t = np.arange(X.shape[1], dtype=np.float32); t = t - t.mean()
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()
    return np.concatenate([X.mean(1), X.std(1), X[:, -1, :], slope], axis=1)
