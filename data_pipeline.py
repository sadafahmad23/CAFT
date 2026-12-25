"""
CogBeacon loader (unchanged parsers from the earlier corrected pipeline).

One row per (session, round) with EEG, task-performance and facial summaries, the
cumulative press count and the press+3 label. The press count is never a model
input. Rounds with no facial keypoint file get zero displacement and zero frames
BEFORE normalisation, as described in the manuscript.

Usage:
    python data_pipeline.py --root /path/to/cogbeacon_raw --out ./work/rounds.pkl
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

POST_PRESS_ROUNDS = 3  # a press round + the next 3 rounds are labeled fatigued

EEG_TAGS = ["a", "b", "d", "g", "t", "h", "c", "Aa", "Ab", "Ad", "Ag", "At",
            "as", "bs", "ds", "gs", "ts"]


# ---------------------------------------------------------------------------
# EEG: custom space-delimited log, NOT a tabular CSV.
# ---------------------------------------------------------------------------
def parse_eeg_round_file(path: str) -> dict:
    """One round's EEG log file -> one aggregated feature dict for that round.

    File format (discovered by direct inspection, not documented in the README):
    every line is `<tag> <value> [<value> ...]`. `eeg` lines are raw 220 Hz samples
    (4 channels); `a/b/d/g/t` are relative band power; `h` is signal quality; `c` is
    a concentration score; `Aa/Ab/Ad/Ag/At` are absolute band power; `as/bs/ds/gs/ts`
    are per-band session scores.
    """
    raw_rows = []
    block_rows = {tag: [] for tag in EEG_TAGS}

    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            try:
                vals = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            if tag == "eeg":
                raw_rows.append(vals)
            elif tag in block_rows:
                block_rows[tag].append(vals)

    feat = {}
    for tag, rows in block_rows.items():
        if rows:
            arr = np.array(rows)
            feat[f"eeg_{tag}_mean"] = float(arr.mean())
            feat[f"eeg_{tag}_std"] = float(arr.std())
        else:
            feat[f"eeg_{tag}_mean"] = np.nan
            feat[f"eeg_{tag}_std"] = np.nan
    if raw_rows:
        arr = np.array(raw_rows)
        feat["eeg_raw_mean"] = float(arr.mean())
        feat["eeg_raw_std"] = float(arr.std())
    else:
        feat["eeg_raw_mean"] = np.nan
        feat["eeg_raw_std"] = np.nan
    return feat


def load_eeg_session(eeg_session_dir: str) -> pd.DataFrame:
    rows = []
    for fname in sorted(os.listdir(eeg_session_dir)):
        try:
            round_id = int(fname.split("_")[-1])
        except ValueError:
            continue
        feat = parse_eeg_round_file(os.path.join(eeg_session_dir, fname))
        feat["round"] = round_id
        rows.append(feat)
    if not rows:
        return pd.DataFrame(columns=["round"])
    out = pd.DataFrame(rows).sort_values("round").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Self-report: one raw cumulative press count per line, no header, no round column.
# ---------------------------------------------------------------------------
def load_self_report(path: str) -> pd.DataFrame:
    s = pd.read_csv(path, header=None, names=["press_count"])
    s["round"] = np.arange(1, len(s) + 1)
    return s


# ---------------------------------------------------------------------------
# Performance: TAB-separated (not comma), with an undocumented "Persistence" column.
# ---------------------------------------------------------------------------
def load_performance(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    # the last header sometimes has a trailing artifact (e.g. "PER Errorsn") from
    # the source file; normalize defensively.
    df.columns = [c[:-1] if c.endswith("Errorsn") else c for c in df.columns]
    df = df.rename(columns={"Round": "round"})
    if "Response" in df.columns:
        if df["Response"].dtype == object:
            df["Response"] = df["Response"].map({"True": 1, "False": 0, True: 1, False: 0})
        else:
            df["Response"] = df["Response"].astype(int)
    numeric_cols = [c for c in df.columns if c != "round"]
    df = df.rename(columns={c: f"perf_{c}" for c in numeric_cols})
    return df


# ---------------------------------------------------------------------------
# Facial keypoints: .npz per frame (2 FPS), grouped into per-round displacement stats.
# ---------------------------------------------------------------------------
def load_facial_summary(face_session_dir: str) -> pd.DataFrame:
    if not os.path.isdir(face_session_dir):
        return pd.DataFrame(columns=["round"])

    by_round: dict[int, list[str]] = {}
    for fname in sorted(glob.glob(os.path.join(face_session_dir, "*.npz"))):
        base = os.path.basename(fname)[:-4]
        parts = base.split("_")
        if len(parts) < 3:
            continue
        round_id = int(parts[1])
        by_round.setdefault(round_id, []).append(fname)

    rows = []
    for round_id, files in by_round.items():
        kp_frames = []
        # frames in frame-number order (file names end in _<frame>.npz; text order would put 10 before 2)
        for f in sorted(files, key=lambda p: int(os.path.basename(p)[:-4].split("_")[2])):
            data = np.load(f)
            key = list(data.keys())[0]  # verified as 'arr_0'
            kp_frames.append(data[key].astype(np.float64))
        if len(kp_frames) < 2:
            rows.append({"round": round_id, "facial_disp_mean": 0.0,
                         "facial_disp_std": 0.0, "facial_n_frames": len(kp_frames)})
            continue
        arr = np.stack(kp_frames)
        deltas = np.diff(arr, axis=0)
        disp = np.linalg.norm(deltas, axis=1)
        rows.append({
            "round": round_id,
            "facial_disp_mean": float(disp.mean()),
            "facial_disp_std": float(disp.std()),
            "facial_n_frames": len(kp_frames),
        })
    if not rows:
        return pd.DataFrame(columns=["round"])
    return pd.DataFrame(rows).sort_values("round").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Session naming: user_<id>[b]_<stimuli>_<gamemode>
# ---------------------------------------------------------------------------
def parse_session_name(session: str) -> dict:
    parts = session.split("_")
    raw_pid = parts[1]
    is_day2 = raw_pid.endswith("b")
    return {
        "participant_id": raw_pid.rstrip("b"),
        "day": 2 if is_day2 else 1,
        "stimuli": parts[2] if len(parts) > 2 else None,
        "game_mode": parts[3] if len(parts) > 3 else None,
    }


def build_labels(press_count: pd.Series) -> np.ndarray:
    delta = press_count.diff().fillna(press_count.iloc[0] if len(press_count) else 0)
    is_new_press = (delta > 0).astype(int).values
    labels = np.zeros_like(is_new_press)
    n = len(is_new_press)
    for i in np.where(is_new_press == 1)[0]:
        end = min(n, i + 1 + POST_PRESS_ROUNDS)
        labels[i:end] = 1
    return labels


def build_dataset(root: str) -> pd.DataFrame:
    eeg_root = os.path.join(root, "eeg")
    all_sessions = sorted(os.listdir(eeg_root))

    all_rows, mismatches, failures = [], [], []
    for session in all_sessions:
        try:
            eeg_df = load_eeg_session(os.path.join(eeg_root, session))
            sr_path = os.path.join(root, "fatigue_self_report", f"{session}.csv")
            perf_matches = sorted(glob.glob(os.path.join(root, "user_performance", f"{session}*")))
            face_dir = os.path.join(root, "face_keypoints", session)

            if not os.path.exists(sr_path) or not perf_matches:
                failures.append((session, "missing self-report or performance file"))
                continue

            sr_df = load_self_report(sr_path)
            perf_df = load_performance(perf_matches[0])
            facial_df = load_facial_summary(face_dir)

            n_eeg, n_sr, n_perf = len(eeg_df), len(sr_df), len(perf_df)
            if not (n_eeg == n_sr == n_perf):
                mismatches.append((session, n_eeg, n_sr, n_perf))

            merged = eeg_df.merge(sr_df, on="round", how="inner") \
                            .merge(perf_df, on="round", how="inner")
            if not facial_df.empty:
                merged = merged.merge(facial_df, on="round", how="left")
                merged["facial_disp_mean"] = merged["facial_disp_mean"].fillna(0.0)
                merged["facial_disp_std"] = merged["facial_disp_std"].fillna(0.0)
                merged["facial_n_frames"] = merged["facial_n_frames"].fillna(0)
            else:
                merged["facial_disp_mean"] = 0.0
                merged["facial_disp_std"] = 0.0
                merged["facial_n_frames"] = 0

            meta = parse_session_name(session)
            for k, v in meta.items():
                merged[k] = v
            merged["session_id"] = session
            merged["fatigue_label"] = build_labels(merged["press_count"])
            all_rows.append(merged)
        except Exception as e:
            failures.append((session, str(e)))

    print(f"Processed {len(all_rows)} / {len(all_sessions)} sessions")
    if mismatches:
        print(f"Round-count mismatches (dropped to overlap via inner join): {mismatches}")
    if failures:
        print(f"Failures: {failures}")

    full = pd.concat(all_rows, ignore_index=True)
    full.attrs["excluded_feature_cols"] = ["press_count"]
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Folder containing extracted eeg/, "
                                                    "face_keypoints/, fatigue_self_report/, "
                                                    "user_performance/")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = build_dataset(args.root)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_pickle(args.out)

    print(f"\n{len(df)} rows, {df['session_id'].nunique()} sessions, "
          f"{df['participant_id'].nunique()} participants")
    print(f"Fatigue-positive rate: {df['fatigue_label'].mean():.4f}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
