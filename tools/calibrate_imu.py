"""Accelerometer offset/scale + gyro bias from a 6-pose static session.
Procedure (docs/BRINGUP.md): hold the band still ~10 s in each of 6 orientations (each face down), record with
serial_logger.py, then:  python tools/calibrate_imu.py data/device/calib_01
Model per axis: a_true = (a_meas - offset) / scale. Fitted by least squares on |a_true| = 1 g over still segments.
Result -> calib.json. Use it to (a) judge the board (offset vs datasheet typical +-40 mg for LSM6DS3) and
(b) if needed, apply in firmware before fd_push(). The model is invariant to rotation but NOT to scale errors."""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from falldet.config import load
from falldet.sensor import from_lsb


def still_mask(gyr, fs, thr=0.05, min_s=2.0):
    k = int(min_s * fs); s = (np.linalg.norm(gyr, axis=1) < thr).astype(int)
    ok = np.convolve(s, np.ones(k, int), "same") >= k - 1
    return ok & (s == 1)


def fit(acc_still):
    def res(p):
        off, sc = p[:3], p[3:]
        return np.linalg.norm((acc_still - off) / sc, axis=1) - 1.0
    r = least_squares(res, np.r_[0, 0, 0, 1, 1, 1])
    return r.x[:3], r.x[3:], float(np.sqrt(np.mean(r.fun ** 2)))


def coverage(acc_still):
    """each axis must see roughly +1 g and -1 g, otherwise offset and scale are not separable"""
    return {ax: (float(acc_still[:, i].max()), float(acc_still[:, i].min())) for i, ax in enumerate("xyz")}


if __name__ == "__main__":
    cfg = load(); imu = cfg["imu"]; d = sys.argv[1]
    df = pd.read_csv(os.path.join(d, "imu.csv"))
    acc, gyr = from_lsb(df[["ax", "ay", "az"]].to_numpy(np.int16), df[["gx", "gy", "gz"]].to_numpy(np.int16), imu)
    m = still_mask(gyr, float(imu["odr_hz"]))
    cov = coverage(acc[m]); print("per-axis max/min at rest (g):", cov)
    if any(hi < 0.8 or lo > -0.8 for hi, lo in cov.values()):
        sys.exit("not all 6 orientations captured (need each axis near +1 g and -1 g)")
    off, sc, rms = fit(acc[m]); bias = gyr[m].mean(0)
    out = dict(acc_offset_g=off.tolist(), acc_scale=sc.tolist(), fit_rms_g=rms, gyro_bias_rad_s=bias.tolist(), still_samples=int(m.sum()))
    json.dump(out, open(os.path.join(d, "calib.json"), "w"), indent=2); print(json.dumps(out, indent=2))
