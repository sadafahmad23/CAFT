"""
Turns the benchmark predictions into the numbers for the manuscript tables.

For every model: five-seed ensemble pooled ROC-AUC and PR-AUC with participant-cluster
bootstrap 95% CIs, per-seed mean and SAMPLE SD, and held-out precision/recall/F1 at the
validation-selected cutoff. For the gated fusion model: paired participant-cluster bootstrap contrasts
against every other model, the comparison with the values published by Jeribi and Khubrani (2026), and
the mean gate weight per modality.

Usage:
    python evaluate.py --bench ./work/bench
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PUBLISHED = {"Published Transformer, all features, L=1": 0.610,
             "Published random forest, all features, L=1": 0.659,
             "Published random forest, task/timing only, L=1": 0.707}
N_BOOT = 2000


def load(bench, name, n):
    seeds = sorted(glob.glob(os.path.join(bench, "preds", name, "seed*")))
    P, C, G = [], [], []
    for sd in seeds:
        p = np.full(n, np.nan); c = np.full(n, np.nan); g = None
        for f in glob.glob(os.path.join(sd, "*.npz")):
            z = np.load(f)
            p[z["idx"]] = z["probs"]; c[z["idx"]] = float(z["cutoff"])
            if "gate" in z.files:
                g = np.full((n, z["gate"].shape[1]), np.nan) if g is None else g
                g[z["idx"]] = z["gate"]
        if np.isnan(p).any():
            raise RuntimeError(f"{name} {os.path.basename(sd)} is incomplete; rerun run_benchmark.py")
        P.append(p); C.append(c); G.append(g)
    return np.array(P), np.array(C), G


def boot_indices(pid, rng):
    u = np.unique(pid)
    by = {p: np.where(pid == p)[0] for p in u}
    for _ in range(N_BOOT):
        yield np.concatenate([by[p] for p in rng.choice(u, size=len(u), replace=True)])


def ci(vals):
    v = np.array([x for x in vals if not np.isnan(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def safe_auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    args = ap.parse_args()
    meta = np.load(os.path.join(args.bench, "windows_meta.npz"), allow_pickle=True)
    y, pid = meta["y"], meta["pid"].astype(str)
    n = len(y)
    names = sorted(os.path.basename(d) for d in glob.glob(os.path.join(args.bench, "preds", "*")))
    ens, res = {}, {}
    for name in names:
        P, C, G = load(args.bench, name, n)
        e = P.mean(0); ens[name] = e
        cut = C.mean(0)
        pred = e >= cut
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
        per_seed = [float(roc_auc_score(y, p)) for p in P]
        rng = np.random.RandomState(0)
        b = [(safe_auc(y[i], e[i]), average_precision_score(y[i], e[i]) if y[i].sum() else np.nan)
             for i in boot_indices(pid, rng)]
        res[name] = dict(
            roc_auc=float(roc_auc_score(y, e)), roc_auc_ci=ci([x[0] for x in b]),
            pr_auc=float(average_precision_score(y, e)), pr_auc_ci=ci([x[1] for x in b]),
            n_seeds=len(P), per_seed_roc_auc=per_seed, seed_mean=float(np.mean(per_seed)),
            seed_sd_sample=float(np.std(per_seed, ddof=1)) if len(P) > 1 else None,
            cutoff_source="F1-optimal on validation participants of each fold",
            confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn),
            precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
            f1=2 * tp / max(1, 2 * tp + fp + fn), specificity=tn / max(1, tn + fp),
            accuracy=(tp + tn) / n)
        if G[0] is not None:
            g = np.nanmean(np.array(G), axis=0)
            cfg = json.load(open(os.path.join(args.bench, "config.json")))
            res[name]["mean_gate"] = {m: dict(all=float(g[:, j].mean()), cases=float(g[y == 1, j].mean()),
                                              controls=float(g[y == 0, j].mean()))
                                      for j, m in enumerate(cfg["modalities"])}

    out = dict(n_windows=int(n), n_cases=int(y.sum()), n_participants=int(len(np.unique(pid))),
               prevalence=float(y.mean()), models=res)
    ref = "std_gated"
    if ref in ens:
        contrasts = {}
        for name in names:
            if name == ref:
                continue
            rng = np.random.RandomState(1)
            d = [safe_auc(y[i], ens[ref][i]) - safe_auc(y[i], ens[name][i]) for i in boot_indices(pid, rng)]
            contrasts[name] = dict(delta_roc_auc=res[ref]["roc_auc"] - res[name]["roc_auc"], ci=ci(d))
        out["std_gated_minus"] = contrasts
        lo = res[ref]["roc_auc_ci"][0]
        out["versus_published"] = {k: dict(published=v, std_gated=res[ref]["roc_auc"],
                                           delta=res[ref]["roc_auc"] - v, ci_lower_exceeds=bool(lo > v))
                                   for k, v in PUBLISHED.items()}
    with open(os.path.join(args.bench, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    tab = pd.DataFrame({k: {c: v[c] for c in ["roc_auc", "pr_auc", "seed_mean", "seed_sd_sample",
                                               "precision", "recall", "f1", "specificity", "accuracy"]}
                        for k, v in res.items()}).T.sort_values("roc_auc", ascending=False)
    tab.to_csv(os.path.join(args.bench, "table_models.csv"))
    print(tab.round(3).to_string())
    if "versus_published" in out:
        print("\nGated fusion (standard training) versus published values (Jeribi and Khubrani 2026):")
        for k, v in out["versus_published"].items():
            print(f"  {k}: {v['published']:.3f} -> delta {v['delta']:+.3f}; CI lower bound above it: {v['ci_lower_exceeds']}")
        print("\nGated fusion (standard training) minus in-design models (paired cluster bootstrap):")
        for k, v in out["std_gated_minus"].items():
            print(f"  {k}: {v['delta_roc_auc']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print(f"\nSaved results.json and table_models.csv in {args.bench}")


if __name__ == "__main__":
    main()
