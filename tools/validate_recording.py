"""Quality gate for a recorded session. Exit code 1 if any problem is found.
  python tools/validate_recording.py data/device/S01_lab1 [more dirs...]
Checks: timestamp monotonicity / uint32 wrap, measured vs configured rate, dropped samples, saturation,
repeated samples, |acc| = 1 g at rest (catches wrong scale or full-scale register), gyro bias, HR validity rate."""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from falldet.config import load
from falldet.device_io import qc, static_check


def check(d, cfg):
    imu = cfg["imu"]; df = pd.read_csv(os.path.join(d, "imu.csv"))
    a = df[["ax", "ay", "az"]].to_numpy(np.int16); g = df[["gx", "gy", "gz"]].to_numpy(np.int16)
    rep, prob, _ = qc(df["t_us"].to_numpy(), a, g, float(imu["odr_hz"]))
    srep, sprob = static_check(a, g, imu, float(imu["odr_hz"]))
    rep.update(srep); prob += sprob
    hp = os.path.join(d, "hr.csv")
    if os.path.exists(hp):
        h = pd.read_csv(hp)
        if len(h):
            rep["hr_valid_frac"] = float(h["valid"].mean())
            if rep["hr_valid_frac"] < 0.5: prob.append(f"only {100*rep['hr_valid_frac']:.0f}% valid HR readings: check skin contact/strap")
    return rep, prob


if __name__ == "__main__":
    cfg = load(); bad = 0
    for d in sys.argv[1:]:
        rep, prob = check(d, cfg)
        print(f"== {d}\n" + json.dumps(rep, indent=1, default=float))
        print("PROBLEMS:\n  - " + "\n  - ".join(prob) if prob else "OK"); bad += bool(prob)
    sys.exit(1 if bad else 0)
