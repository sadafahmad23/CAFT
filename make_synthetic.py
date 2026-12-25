"""
Writes a small FAKE dataset in the CogBeacon file layout so the whole pipeline can be
smoke-tested without the real data. Numbers produced from it mean nothing.

Usage:
    python make_synthetic.py --out ./synthetic_raw
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--participants", type=int, default=12); a = ap.parse_args()
    rng = np.random.RandomState(0)
    tags = ["a", "b", "d", "g", "t", "h", "c", "Aa", "Ab", "Ad", "Ag", "At", "as", "bs", "ds", "gs", "ts"]
    for p in range(a.participants):
        for sess in (f"user_{p}_v_m", f"user_{p}b_v_o"):
            n = int(rng.randint(70, 110))
            presses = sorted(rng.choice(np.arange(25, n - 5), size=int(rng.randint(0, 4)), replace=False))
            lead = np.zeros(n + 1)
            for pr in presses:
                lead[max(1, pr - 4):pr] += 1.0            # signal in the rounds BEFORE a press
            for sub in ("eeg", "face_keypoints"):
                os.makedirs(os.path.join(a.out, sub, sess), exist_ok=True)
            os.makedirs(os.path.join(a.out, "fatigue_self_report"), exist_ok=True)
            os.makedirs(os.path.join(a.out, "user_performance"), exist_ok=True)
            count, perf = 0, ["Round\tQuestion\tLevel\tScore\tResponse\tPersistence\tTime\tCorrect\tNON-PER Errors\tPER Errors"]
            sr = []
            for r in range(1, n + 1):
                with open(os.path.join(a.out, "eeg", sess, f"round_{r}"), "w") as f:
                    for _ in range(8):
                        f.write("eeg " + " ".join(f"{v:.2f}" for v in rng.normal(800, 30, 4)) + "\n")
                    for t in tags:
                        f.write(f"{t} " + " ".join(f"{v:.4f}" for v in rng.normal(0.3 * lead[r] if t == 't' else 0, 1, 4)) + "\n")
                base = rng.normal(0, 1, (68, 2)) * 5 + 200
                for k in range(int(rng.randint(2, 5))):
                    np.savez(os.path.join(a.out, "face_keypoints", sess, f"f_{r}_{k}.npz"),
                             base + rng.normal(0, 1 + 1.5 * lead[r], (68, 2)))
                count += int(r in presses); sr.append(str(count))
                ok = rng.rand() > 0.2 + 0.3 * lead[r]
                perf.append(f"{r}\t{r % 6}\t{1 + r // 30}\t{r * 2}\t{ok}\t{int(rng.randint(0, 3))}\t"
                            f"{2 + 1.5 * lead[r] + rng.rand():.3f}\t{int(ok)}\t{int(not ok)}\t0")
            open(os.path.join(a.out, "fatigue_self_report", f"{sess}.csv"), "w").write("\n".join(sr) + "\n")
            open(os.path.join(a.out, "user_performance", f"{sess}.txt"), "w").write("\n".join(perf) + "\n")
    print("synthetic data written to", a.out)


if __name__ == "__main__":
    main()
