"""Extracts the hand-segment columns from the FullBody Xsens CSVs (35 GB) into small npz files.
  python tools/extract_fullbody.py <FullBody_MotionDataset dir> <out dir>
Uses Sensor Free Acceleration + Segment Angular Velocity (+ Segment Acceleration for cross-checks).
Rows are aligned on the `Frame` column (Participant 28 No-Walker has ~10 % NaN-frame rows and unequal lengths —
documented anomaly). Participant 1 Walker's angular velocity is truncated in the source and is skipped later."""
import glob, os, sys
import numpy as np
import pandas as pd

COLS = [f"{s} {a}" for s in ("Left Hand", "Right Hand") for a in "xyz"]
FILES = (("fa", "Sensor Free Acceleration"), ("av", "Segment Angular Velocity"), ("sa", "Segment Acceleration"))


def extract(p, out):
    R = {}
    for k, f in FILES:
        d = pd.read_csv(os.path.join(p, f + ".csv"), usecols=COLS + ["Frame"] + (["label"] if k == "fa" else []),
                        dtype={c: np.float32 for c in COLS})
        d = d[d["Frame"].notna()].drop_duplicates("Frame").set_index("Frame"); R[k] = d
    common = R["fa"].index.intersection(R["av"].index).intersection(R["sa"].index).sort_values()
    np.savez_compressed(out, fa=R["fa"].loc[common, COLS].values, av=R["av"].loc[common, COLS].values,
                        sa=R["sa"].loc[common, COLS].values, label=R["fa"].loc[common, "label"].astype(str).values,
                        lens=np.array([len(R[k]) for k, _ in FILES]), framesok=True)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(src, "Participant_*", "*", ""))):
        pid = int(p.split("Participant_")[1].split(os.sep)[0]); cond = os.path.basename(os.path.normpath(p))
        out = os.path.join(dst, f"P{pid:02d}_{cond}.npz")
        if not os.path.exists(out):
            try: extract(p, out); print("ok", out, flush=True)
            except Exception as e: print("ERR", p, e, flush=True)
