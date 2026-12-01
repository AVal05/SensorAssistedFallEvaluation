"""Heart rate around labeled falls vs. idle baseline, from OWN recordings (needs hr.csv + labels.csv).
  python tools/hr_analysis.py data/device/*
Answers, with our data, whether HR change after a (staged) fall separates falls from fall-like ADL —
the evidence is currently only a patent observation (~10 % rise, back within ~10 s). Note the DFRobot module
updates every 4 s, so a 10 s response spans only ~2-3 readings."""
import os, sys
import numpy as np
import pandas as pd


def deltas(hr, events, pre=(-60, -5), post=(0, 20)):
    """hr: DataFrame t_s,bpm,valid ; events: list of (start_s, type). Returns rows (type, baseline, post_max, delta_pct, n_post)."""
    out = []
    v = hr[hr.valid == 1]
    for t0, typ in events:
        b = v[(v.t_s >= t0 + pre[0]) & (v.t_s < t0 + pre[1])].bpm; p = v[(v.t_s >= t0 + post[0]) & (v.t_s <= t0 + post[1])].bpm
        if len(b) and len(p):
            base = float(np.median(b)); out.append((typ, base, float(p.max()), 100 * (p.max() - base) / base, len(p)))
    return out


if __name__ == "__main__":
    rows = []
    for d in sys.argv[1:]:
        hp, lp = os.path.join(d, "hr.csv"), os.path.join(d, "labels.csv")
        if not (os.path.exists(hp) and os.path.exists(lp)): continue
        hr = pd.read_csv(hp); imu0 = pd.read_csv(os.path.join(d, "imu.csv"), nrows=1).t_us[0]
        hr["t_s"] = (hr.t_us - imu0) / 1e6
        lab = pd.read_csv(lp); rows += deltas(hr, list(zip(lab.start_s, lab.type)))
    if not rows: sys.exit("no sessions with hr.csv + labels.csv")
    df = pd.DataFrame(rows, columns=["type", "baseline", "post_max", "delta_pct", "n_post"])
    df["is_fall"] = df.type.str.startswith("fall")
    print(df.groupby("is_fall").delta_pct.describe())
