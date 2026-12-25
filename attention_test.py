"""
Attention-faithfulness test on every held-out participant, with participant-level
inference.

For each held-out window the k=2 rounds with the highest final-position attention
are replaced by zeros (= the running session mean under the expanding
z-score) and the absolute change in the predicted probability is compared with the
mean change over 30 random k-subsets. A second pass restricts both to the first
T-1 rounds, which removes the trivial effect of the final round feeding the
classifier. Window differences are averaged within participant; the test is a
one-sided Wilcoxon signed-rank test plus an exact sign-flip permutation test across
participants.

Usage:
    python attention_test.py --rounds ./work/rounds.pkl --bench ./work/bench
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy import stats

import design as D
from models import CAFT

K, N_RANDOM = 2, 30


def signflip_p(d):
    d = np.asarray(d); obs = d.mean(); n = len(d)
    if n <= 18:
        means = [(d * np.array(s)).mean() for s in itertools.product([1, -1], repeat=n)]
    else:
        rng = np.random.RandomState(0)
        means = [(d * rng.choice([1, -1], n)).mean() for _ in range(20000)]
    return float((np.array(means) >= obs - 1e-12).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model", default="std_gated")
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(args.bench, "config.json")))
    df = pd.read_pickle(args.rounds)
    groups = cfg["groups"]
    dfn = D.causal_normalize(df, sum(groups.values(), []))
    des = pd.read_csv(os.path.join(args.bench, "design.csv"), dtype={"participant_id": str})
    win = D.extract_windows(dfn, des, groups)
    dims = {m: a.shape[2] for m, a in win["X"].items()}
    hp = cfg["HP"]
    gen = torch.Generator().manual_seed(0)
    rows = []
    for pid in sorted(set(win["pid"])):
        path = os.path.join(args.bench, "models", args.model, f"{pid}.pt")
        model = CAFT(dims, q_dim=win["Q"].shape[2], d_model=hp["d_model"], n_heads=hp["n_heads"],
                     n_layers=hp["n_layers"], dropout=hp["dropout"], fusion=args.model.split("_")[1])
        model.load_state_dict(torch.load(path)); model.eval()
        idx = np.where(win["pid"] == pid)[0]
        x = {m: torch.from_numpy(a[idx]) for m, a in win["X"].items()}
        q = torch.from_numpy(win["Q"][idx]); B, T = q.shape[:2]

        def prob(mask=None):
            xm = {m: v.clone() for m, v in x.items()}; qm = q.clone()
            if mask is not None:
                for b in range(B):
                    for v in xm.values():
                        v[b, mask[b]] = 0
                    qm[b, mask[b]] = 0
            with torch.no_grad():
                return torch.softmax(model(xm, qm), -1)[:, 1]

        base = prob(); attn = model.final_attention()                  # (B, T)
        for tag, allowed in (("all_rounds", T), ("excluding_final_round", T - 1)):
            top = torch.topk(attn[:, :allowed], K, dim=-1).indices
            d_attn = (base - prob(top)).abs()
            d_rand = torch.stack([(base - prob(torch.stack([torch.randperm(allowed, generator=gen)[:K]
                                                             for _ in range(B)]))).abs()
                                  for _ in range(N_RANDOM)]).mean(0)
            for b in range(B):
                rows.append(dict(pid=pid, variant=tag, d_attn=float(d_attn[b]), d_rand=float(d_rand[b]),
                                 top_includes_final=bool((top[b] == T - 1).any())))
    r = pd.DataFrame(rows); r["diff"] = r.d_attn - r.d_rand
    out = {}
    for tag, g in r.groupby("variant"):
        per_p = g.groupby("pid")["diff"].mean()
        w = stats.wilcoxon(per_p.values, alternative="greater") if (per_p != 0).any() else None
        out[tag] = dict(n_windows=int(len(g)), n_participants=int(len(per_p)), k=K, n_random=N_RANDOM,
                        mean_change_attention=float(g.d_attn.mean()), mean_change_random=float(g.d_rand.mean()),
                        pct_windows_attention_larger=float((g["diff"] > 0).mean()),
                        pct_participants_attention_larger=float((per_p > 0).mean()),
                        participant_wilcoxon_p=float(w.pvalue) if w else None,
                        participant_signflip_p=signflip_p(per_p.values),
                        pct_windows_top_includes_final=float(g.top_includes_final.mean()))
    os.makedirs(os.path.join(args.bench, "attention"), exist_ok=True)
    r.to_csv(os.path.join(args.bench, "attention", "per_window.csv"), index=False)
    with open(os.path.join(args.bench, "attention", "attention_test.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
