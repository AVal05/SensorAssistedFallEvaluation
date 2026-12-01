"""Canonical recordings + dataset adapters.

Recording (dict):
  id, dataset, subject, meta{...}
  a_lsb, g_lsb : int16 (N,3) IMU counts at the device ODR (after the sensor model)
  events       : list of (start, end, type) sample indices (inclusive) of falls
  neg_mask     : bool (N,) samples that are trustworthy non-fall time (used for false-alarm counting)
"""
import glob, json, os, re
import numpy as np
import pandas as pd
from .config import G
from .sensor import device_model, from_lsb, resample

# ---------- quaternion helpers (w,x,y,z), R maps sensor -> global ----------
def qmul(p, q):
    w1, x1, y1, z1 = np.moveaxis(p, -1, 0); w2, x2, y2, z2 = np.moveaxis(q, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)


def integrate_global(omega_g, dt):
    """R_t = exp(w_t dt) R_{t-1} for GLOBAL-frame angular velocity (Xsens MVN convention).
    Prefix product by parallel scan; returns (N,4) with R_0 = I."""
    th = np.linalg.norm(omega_g, axis=1) * dt
    ax = np.divide(omega_g, np.linalg.norm(omega_g, axis=1, keepdims=True) + 1e-300)
    r = np.concatenate([np.cos(th / 2)[:, None], ax * np.sin(th / 2)[:, None]], 1)
    r = np.concatenate([[[1, 0, 0, 0]], r[:-1]])   # rotation applied between t-1 and t
    d = 1
    while d < len(r):
        r[d:] = qmul(r[d:], r[:-d].copy()); r[d:] /= np.linalg.norm(r[d:], axis=1, keepdims=True); d *= 2
    return r


def rot_T(q, v):
    """v_sensor = R^T v_global"""
    w, x, y, z = q.T
    R = np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], -1),
                  np.stack([2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], -1),
                  np.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)], -2)
    return np.einsum("nji,nj->ni", R, v)


def acc_gyr(rec, imu):
    return from_lsb(rec["a_lsb"], rec["g_lsb"], imu)


def _runs(mask):
    """inclusive (start,end) runs of True"""
    m = np.concatenate([[False], mask, [False]]).astype(int); d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


# ---------- FullBody (Sierra et al., figshare 10.6084/m9.figshare.32023536) ----------
FB_FS = 120.0  # verified: angular acceleration == d(angular velocity)/dt * 120


def load_fullbody(npz_dir, imu, exclude=("P01_Walker",)):
    """npz files produced by tools/extract_fullbody.py (hand-segment columns of the Xsens CSVs).
    Simulated wrist IMU = hand sensor free acceleration + gravity, rotated into the sensor frame by
    integrating the (global-frame) segment angular velocity. Mounting rotation is arbitrary (R_0 = I),
    which is fine because all features are rotation-invariant."""
    recs = []
    fs = float(imu["odr_hz"])
    for f in sorted(glob.glob(os.path.join(npz_dir, "P*_*.npz"))):
        name = os.path.basename(f)[:-4]
        if name in exclude:          # P01 Walker: gyro file truncated in the source zip (documented anomaly)
            continue
        pid, cond = int(name[1:3]), name[4:]
        d = np.load(f); lab = np.char.lower(d["label"].astype(str))
        for wrist, sl in (("L", slice(0, 3)), ("R", slice(3, 6))):
            fg = d["fa"][:, sl].astype(float); fg[:, 2] += G          # specific force, global frame (z up)
            wg = d["av"][:, sl].astype(float)
            q = integrate_global(wg, 1 / FB_FS)
            acc_b = rot_T(q, fg) / G; gyr_b = rot_T(q, wg)
            a_lsb, g_lsb = device_model(acc_b, gyr_b, FB_FS, imu)
            n = len(a_lsb)
            idx = np.minimum(np.round(np.arange(n) * FB_FS / fs).astype(int), len(lab) - 1)
            L = lab[idx]
            isf = np.char.startswith(L, "fall") | np.char.startswith(L, "walkfall")
            events = []
            for s, e in _runs(isf):           # split adjacent different fall labels
                cur = s
                for t in range(s + 1, e + 2):
                    if t == e + 1 or L[t] != L[cur]:
                        events.append((cur, t - 1, str(L[cur]))); cur = t
            neg = np.ones(n, bool)
            for s, e, _ in events:
                neg[max(0, s - int(2 * fs)):min(n, e + int(10 * fs))] = False
            recs.append(dict(id=f"FB_{name}_{wrist}", dataset="fullbody", subject=f"FB{pid:02d}",
                             meta=dict(cond=cond, wrist=wrist, activity=L), a_lsb=a_lsb, g_lsb=g_lsb,
                             events=events, neg_mask=neg))
    return recs


# ---------- WEDA-FALL (github.com/joaojtmarques/WEDA-FALL), Fitbit Sense, 50 Hz ----------
WEDA_FS = 50.0
WEDA_EVENT = (-1.5, 0.5)   # LABELING CHOICE: fall event = [impact peak - 1.5 s, peak + 0.5 s]; the dataset has no fall timestamps


def load_weda(root, imu):
    recs = []; fs = float(imu["odr_hz"])
    for fa in sorted(glob.glob(os.path.join(root, "dataset", "50Hz", "*", "U*_R*_accel.csv"))):
        act = os.path.basename(os.path.dirname(fa)); m = re.fullmatch(r"U(\d+)_R(\d+)_accel\.csv", os.path.basename(fa))
        if m is None:      # skips *_vertical_accel.csv (derived signal, not raw)
            continue
        uid, rep = int(m[1]), int(m[2])
        a = pd.read_csv(fa).iloc[:, 1:4].to_numpy(float) / G          # m/s^2 incl. gravity -> g
        g = pd.read_csv(fa.replace("_accel.csv", "_gyro.csv")).iloc[:, 1:4].to_numpy(float)  # rad/s
        n = min(len(a), len(g))
        if n < 10:
            continue
        a_lsb, g_lsb = device_model(a[:n], g[:n], WEDA_FS, imu)   # samples treated as uniform 50 Hz (documented rate)
        n = len(a_lsb); amag = np.linalg.norm(a_lsb * imu["accel_sens_g_per_lsb"], axis=1)
        events = []; neg = np.zeros(n, bool)
        if act.startswith("F"):
            p = int(np.argmax(amag))
            events = [(max(0, p + int(WEDA_EVENT[0] * fs)), min(n - 1, p + int(WEDA_EVENT[1] * fs)), act)]
        else:
            neg[:] = True
        recs.append(dict(id=f"WEDA_{act}_U{uid:02d}_R{rep:02d}", dataset="weda", subject=f"WE{uid:02d}",
                         meta=dict(activity=act, elder=uid >= 21), a_lsb=a_lsb, g_lsb=g_lsb, events=events, neg_mask=neg))
    return recs
