"""
Leave-one-participant-out benchmark on the matched lead-L design.

Models
  std_gated   gated fusion, quality-gated fusion (proposed)
  std_concat  same encoder, concatenation fusion (ablation of the gate)
  rf_* / lr_*  random forest / logistic regression on window summaries for the feature
               sets all, perf, facial, eeg, eeg+facial (in-design reference models)

Every choice that touches the held-out participant is made without it: early stopping
uses the validation loss of 3 training participants, and the decision cutoff is the
F1-optimal cutoff on those same validation participants.

RESUMABLE: each (model, seed, held-out participant) writes one file and is skipped if
the file exists, so the run can be restarted after a power cut.

Usage:
    python run_benchmark.py --rounds ./work/rounds.pkl --out ./work/bench
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import design as D
from models import CAFT

HP = dict(d_model=64, n_heads=4, n_layers=2, dropout=0.1, lr=1e-3, weight_decay=1e-5,
          batch=32, max_epochs=60, patience=15, n_val=3)
FEATURE_SETS = {"all": ["eeg", "perf", "facial"], "perf": ["perf"], "facial": ["facial"],
                "eeg": ["eeg"], "eeg+facial": ["eeg", "facial"]}


def best_f1_cutoff(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5
    best_t, best_f = 0.5, -1.0
    for t in np.unique(np.round(p, 4)):
        pred = p >= t
        tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); fn = (~pred & (y == 1)).sum()
        f = 2 * tp / max(1, 2 * tp + fp + fn)
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


def split_val(train_pids, seed, n_val):
    rng = np.random.RandomState(seed)
    p = sorted(train_pids)
    val = set(rng.choice(p, size=min(n_val, max(1, len(p) // 4)), replace=False).tolist())
    return val


def to_t(win, idx):
    x = {m: torch.from_numpy(a[idx]) for m, a in win["X"].items()}
    return x, torch.from_numpy(win["Q"][idx]), torch.from_numpy(win["y"][idx]).long()


def predict(model, x, q):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(x, q), -1)[:, 1].numpy()


def train_neural(win, tr, va, te, fusion, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dims = {m: a.shape[2] for m, a in win["X"].items()}
    model = CAFT(dims, q_dim=win["Q"].shape[2], d_model=HP["d_model"], n_heads=HP["n_heads"],
                 n_layers=HP["n_layers"], dropout=HP["dropout"], fusion=fusion)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    p = win["y"][tr].mean()
    w = torch.tensor([1.0, (1 - p) / max(p, 1e-4)], dtype=torch.float32)   # class weights
    loss_fn = nn.CrossEntropyLoss(weight=w)
    xv, qv, yv = to_t(win, va)
    best, best_state, left = float("inf"), None, HP["patience"]
    rng = np.random.RandomState(seed)
    for _ in range(HP["max_epochs"]):
        model.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), HP["batch"]):
            xb, qb, yb = to_t(win, perm[i:i + HP["batch"]])
            opt.zero_grad(); loss_fn(model(xb, qb), yb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(xv, qv), yv).item()        # validation LOSS, not F1
        if vl < best - 1e-5:
            best, left = vl, HP["patience"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            left -= 1
            if left <= 0:
                break
    model.load_state_dict(best_state)
    cut = best_f1_cutoff(win["y"][va], predict(model, xv, qv))
    xt, qt, _ = to_t(win, te)
    probs = predict(model, xt, qt)
    gate = model.last_gate.mean(1).numpy() if fusion == "gated" else None   # (n_test, M)
    return probs, cut, model, gate


def classical(kind, seed):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                      min_samples_leaf=2, random_state=seed, n_jobs=-1)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--L", type=int, default=1)
    ap.add_argument("--design_csv", default=None, help="case/control table exported from the published release (Jeribi and Khubrani 2026)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_pickle(args.rounds)
    groups = D.feature_groups(df)
    cols = sum(groups.values(), [])
    dfn = D.causal_normalize(df, cols)
    des = D.load_design_csv(args.design_csv, df) if args.design_csv else D.build_matched_design(df, L=args.L)
    des.to_csv(os.path.join(args.out, "design.csv"), index=False)
    win = D.extract_windows(dfn, des, groups)
    np.savez(os.path.join(args.out, "windows_meta.npz"), y=win["y"], pid=win["pid"],
             set_id=win["set_id"], end_round=win["end_round"])
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(HP=HP, seeds=args.seeds, L=args.L, groups=groups, modalities=list(groups)), f, indent=1)
    S = {name: np.concatenate([D.summary_features(win["X"][m]) for m in mods], axis=1)
         for name, mods in FEATURE_SETS.items()}
    pids = sorted(set(win["pid"]))
    print(f"{len(win['y'])} windows, {len(pids)} held-out participants, seeds {args.seeds}")

    jobs = [("std_gated", s) for s in args.seeds] + [("std_concat", s) for s in args.seeds]
    jobs += [(f"rf_{fs}", s) for fs in FEATURE_SETS for s in args.seeds]
    jobs += [(f"lr_{fs}", args.seeds[0]) for fs in FEATURE_SETS]
    for name, seed in jobs:
        for k, pid in enumerate(pids):
            path = os.path.join(args.out, "preds", name, f"seed{seed}", f"{pid}.npz")
            if os.path.exists(path):
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            te = np.where(win["pid"] == pid)[0]
            pool = [p for p in pids if p != pid]
            val_p = split_val(pool, seed * 1000 + k, HP["n_val"])
            va = np.where(np.isin(win["pid"], list(val_p)))[0]
            tr = np.where(np.isin(win["pid"], [p for p in pool if p not in val_p]))[0]
            extra = {}
            if name.startswith("std_"):
                probs, cut, model, gate = train_neural(win, tr, va, te, name.split("_")[1], seed)
                if seed == args.seeds[0]:
                    mp = os.path.join(args.out, "models", name); os.makedirs(mp, exist_ok=True)
                    torch.save(model.state_dict(), os.path.join(mp, f"{pid}.pt"))
                if gate is not None:
                    extra["gate"] = gate
            else:
                kind, fs = name.split("_", 1)
                X, y = S[fs], win["y"]
                cut = best_f1_cutoff(y[va], classical(kind, seed).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
                fit = np.concatenate([tr, va])
                probs = classical(kind, seed).fit(X[fit], y[fit]).predict_proba(X[te])[:, 1]
            np.savez(path, idx=te, probs=probs, y=win["y"][te], cutoff=cut, **extra)
        print(f"done {name} seed {seed}", flush=True)
    print("Benchmark complete. Next: python evaluate.py --bench", args.out)


if __name__ == "__main__":
    main()
