"""Calibrates the optional post-event stillness confirmation ([confirm] in device.toml) on OWN recordings.
Public data cannot do this: FullBody falls are harness-caught (no lying afterwards) and WEDA trials end right
after impact. Needs lab sessions where the subject stays down >= confirm.window_s after each staged fall, plus
scripted/free-living sessions.
  python tools/calibrate_confirm.py data/device
Prints, for a grid of parameters, how many true candidates (falls) and false candidates (ADL) survive.
Pick the row that removes the most false candidates while keeping every true one, then set enabled = true."""
import itertools, os, sys
import numpy as np
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from falldet.config import load, derived, ROOT
from falldet.device_io import load_device_dir
from falldet.data import acc_gyr
from falldet.detector import replay


def still_fraction(acc, gyr, i0, n, gthr, adev):
    a = np.linalg.norm(acc[i0:i0 + n], axis=1); g = np.linalg.norm(gyr[i0:i0 + n], axis=1)
    return float(((g < gthr) & (np.abs(a - 1) < adev)).mean()) if len(a) == n else np.nan


def candidates(recs, cfg, D):
    b = lgb.Booster(model_file=str(ROOT / "models" / "model.txt")); thr = float((ROOT / "models" / "threshold.txt").read_text())
    out = []
    for r in recs:
        acc, gyr = acc_gyr(r, cfg["imu"])
        for s, w, ev, sc in replay(acc, gyr, D, lambda X: b.predict(X, raw_score=True), thr):
            if ev & 2:
                tp = any(st <= s <= e + int(2.5 * D.fs) for st, e, _ in r["events"])
                out.append((acc, gyr, s + 1, tp))
    return out


if __name__ == "__main__":
    cfg = load(); D = derived(cfg); n = int(round(cfg["confirm"]["window_s"] * D.fs))
    C = candidates(load_device_dir(sys.argv[1], cfg), cfg, D)
    ntp = sum(c[3] for c in C); print(f"candidates: {ntp} true, {len(C) - ntp} false")
    print("gyro_still  acc_dev  min_frac | true_kept false_kept")
    for gthr, adev, mf in itertools.product((0.1, 0.2, 0.3, 0.5), (0.05, 0.1, 0.2), (0.5, 0.7, 0.9)):
        fr = [(still_fraction(a, g, i, n, gthr, adev), tp) for a, g, i, tp in C]
        kt = sum(1 for f, tp in fr if tp and f >= mf); kf = sum(1 for f, tp in fr if not tp and f >= mf)
        print(f"{gthr:10.2f} {adev:8.2f} {mf:9.2f} | {kt:9d} {kf:10d}")
