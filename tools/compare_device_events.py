"""Bring-up check: does the band's on-device detector raise exactly the events the Python reference raises on
the same raw samples? (catches wrong model/threshold flashed, wrong ODR constant, dropped samples, FPU issues)
  python tools/compare_device_events.py data/device/S01_lab1"""
import os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from falldet.config import load, derived, ROOT
from falldet.sensor import from_lsb
from falldet.detector import replay

if __name__ == "__main__":
    d = sys.argv[1]; cfg = load(); D = derived(cfg)
    df = pd.read_csv(os.path.join(d, "imu.csv")); dev = pd.read_csv(os.path.join(d, "events_device.csv"))
    btn = pd.read_csv(os.path.join(d, "markers.csv")) if os.path.exists(os.path.join(d, "markers.csv")) else pd.DataFrame(columns=["t_us"])
    acc, gyr = from_lsb(df[["ax", "ay", "az"]].to_numpy(np.int16), df[["gx", "gy", "gz"]].to_numpy(np.int16), cfg["imu"])
    t = df.t_us.to_numpy(np.int64)
    last_before = lambda x: max(0, int(np.searchsorted(t, x, side='right')) - 1)   # last sample read before time x
    cancels = [last_before(x) for x in btn.t_us]
    b = lgb.Booster(model_file=str(ROOT / "models" / "model.txt")); thr = float((ROOT / "models" / "threshold.txt").read_text())
    ref = [(int(s), ev & ~1) for s, _, ev, _ in replay(acc, gyr, D, lambda X: b.predict(X, raw_score=True), thr, cancel_at=cancels) if ev & ~1]
    got = [(last_before(a), int(e)) for a, e in zip(dev.t_us, dev.event_mask)]   # compare by sample index
    print(f"reference events {len(ref)}, device events {len(got)}")
    ok = ref == got
    if not ok:
        for i, (r, g) in enumerate(zip(ref, got)):
            if r != g: print("first mismatch at", i, "ref", r, "device", g); break
    print("MATCH" if ok else "MISMATCH — see docs/BRINGUP.md step 6"); sys.exit(0 if ok else 1)
