"""
Runs everything in order. Safe to restart: finished steps and finished folds are skipped.

Usage:
    python run_all.py --root /path/to/cogbeacon_raw --out ./work
"""
import argparse
import os
import subprocess
import sys


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--design_csv", default=None)
    ap.add_argument("--seeds", nargs="+", default=["42", "43", "44", "45", "46"])
    a = ap.parse_args()
    py, rounds, bench = sys.executable, os.path.join(a.out, "rounds.pkl"), os.path.join(a.out, "bench")
    if not os.path.exists(rounds):
        run([py, "data_pipeline.py", "--root", a.root, "--out", rounds])
    cmd = [py, "run_benchmark.py", "--rounds", rounds, "--out", bench, "--seeds", *a.seeds]
    if a.design_csv:
        cmd += ["--design_csv", a.design_csv]
    run(cmd)
    run([py, "evaluate.py", "--bench", bench])
    run([py, "attention_test.py", "--rounds", rounds, "--bench", bench])
    print(f"\nAll done. Read {bench}/results.json and {bench}/attention/attention_test.json")


if __name__ == "__main__":
    main()
