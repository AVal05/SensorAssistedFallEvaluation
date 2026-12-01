"""Reader + quality checks for logs recorded on our own band. Format: docs/DATA_SPEC.md.

Session directory:
  meta.json     {"subject_id", "wrist": "L"|"R", "session_type": "lab_falls"|"lab_adl_scripted"|"free_living", ...}
  imu.csv       t_us,ax,ay,az,gx,gy,gz          (int16 IMU counts, t_us = MCU micros at sample read)
  hr.csv        t_us,bpm,spo2,valid             (optional; PPG module output)
  labels.csv    start_s,end_s,type              (optional; seconds from first imu sample; type 'fall_*', 'ignore', or an ADL name)
"""
import json, os
import numpy as np
import pandas as pd
from .sensor import resample, to_lsb, from_lsb

DATASET_OF = {"lab_falls": "device", "lab_adl_scripted": "device_adl_scripted", "free_living": "device_free"}


def qc(t_us, a_lsb, g_lsb, odr_cfg):
    """Returns (report dict, list of problems). Pure function — also used by tools/validate_recording.py."""
    t = np.asarray(t_us, np.int64)
    dt = np.diff(t)
    wraps = int((dt < -2**31).sum())                    # uint32 micros wrap-around (~71.6 min)
    if wraps:
        dt = np.where(dt < -2**31, dt + 2**32, dt)
    t = np.concatenate([[0], np.cumsum(dt)]) + t[0]
    n = len(t); dur = (t[-1] - t[0]) / 1e6 if n > 1 else 0
    med = float(np.median(dt)) if n > 1 else np.nan
    rate = (n - 1) / dur if dur > 0 else np.nan
    gap = dt > 1.5e6 / odr_cfg
    sat_a = float((np.abs(a_lsb.astype(int)) >= 32767).any(1).mean()); sat_g = float((np.abs(g_lsb.astype(int)) >= 32767).any(1).mean())
    rep = dict(samples=n, duration_s=dur, rate_hz=rate, median_dt_us=med, rate_err_pct=100 * (rate - odr_cfg) / odr_cfg,
               non_monotonic=int((dt <= 0).sum()), gaps=int(gap.sum()), max_gap_ms=float(dt.max() / 1e3) if n > 1 else 0,
               uint32_wraps=wraps, sat_frac_acc=sat_a, sat_frac_gyr=sat_g,
               duplicate_rows=int((np.diff(np.hstack([a_lsb, g_lsb]), axis=0) == 0).all(1).sum()))
    prob = []
    if rep["non_monotonic"]: prob.append(f"{rep['non_monotonic']} non-increasing timestamps")
    if abs(rep["rate_err_pct"]) > 2: prob.append(f"measured rate {rate:.2f} Hz vs configured {odr_cfg} Hz")
    if rep["gaps"]: prob.append(f"{rep['gaps']} gaps > 1.5 sample periods (max {rep['max_gap_ms']:.1f} ms) — dropped samples?")
    if sat_a > 1e-3 or sat_g > 1e-3: prob.append("saturation > 0.1% of samples: range too small or wrong scale")
    if rep["duplicate_rows"] > 0.01 * n: prob.append(f"{rep['duplicate_rows']} repeated samples — reading the same register twice?")
    return rep, prob, t


def static_check(a_lsb, g_lsb, imu, fs):
    """On still segments (|gyro| small for >= 2 s), |acc| must be ~1 g; reports gyro bias. Detects wrong
    sensitivity/units (e.g. |a| = 2 g -> wrong full-scale setting) before any ML is run."""
    acc, gyr = from_lsb(a_lsb, g_lsb, imu)
    gm = np.linalg.norm(gyr, axis=1); still = gm < 0.05
    k = int(2 * fs); c = np.convolve(still.astype(int), np.ones(k, int), "valid") == k
    m = np.zeros(len(still), bool)
    for i in np.where(c)[0][::k]: m[i:i + k] = True
    if m.sum() < k:
        return dict(still_s=0.0), ["no still segment >= 2 s found: record 10 s motionless at start of each session"]
    an = np.linalg.norm(acc[m], axis=1)
    rep = dict(still_s=float(m.sum() / fs), acc_norm_still_g=float(np.median(an)), gyro_bias_rad_s=gyr[m].mean(0).tolist())
    prob = []
    if abs(rep["acc_norm_still_g"] - 1) > 0.05: prob.append(f"|acc| at rest = {rep['acc_norm_still_g']:.3f} g (expected 1.00): wrong scale/full-scale register?")
    if np.linalg.norm(rep["gyro_bias_rad_s"]) > 0.05: prob.append("gyro bias > 0.05 rad/s at rest: run tools/calibrate_imu.py")
    return rep, prob


def read_log(d, cfg, strict=True):
    imu = cfg["imu"]; odr = float(imu["odr_hz"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    df = pd.read_csv(os.path.join(d, "imu.csv"))
    a = df[["ax", "ay", "az"]].to_numpy(np.int16); g = df[["gx", "gy", "gz"]].to_numpy(np.int16)
    am, gs = np.array(imu["axis_map"]), np.array(imu["axis_sign"])
    a = (a[:, am] * gs).astype(np.int16); g = (g[:, am] * gs).astype(np.int16)
    rep, prob, t_us = qc(df["t_us"].to_numpy(), a, g, odr)
    srep, sprob = static_check(a, g, imu, odr)
    if strict and any("non-increasing" in p or "saturation" in p for p in prob):
        raise ValueError(f"{d}: {prob}")
    t = (t_us - t_us[0]) / 1e6
    # If the true ODR differs from config by >0.5 %, resample onto the configured grid (features assume FD_FS).
    acc, gyr = from_lsb(a, g, imu)
    if abs(rep["rate_err_pct"]) > 0.5:
        acc = resample(acc, rep["rate_hz"], odr); gyr = resample(gyr, rep["rate_hz"], odr); a, g = to_lsb(acc, gyr, imu)
        t = np.arange(len(a)) / odr
    n = len(a); events = []; neg = np.ones(n, bool)
    lp = os.path.join(d, "labels.csv")
    if os.path.exists(lp):
        for r in pd.read_csv(lp).itertuples():
            s, e = int(np.searchsorted(t, r.start_s)), int(np.searchsorted(t, r.end_s))
            if str(r.type).startswith("fall"):
                events.append((s, min(e, n - 1), str(r.type))); neg[max(0, s - int(2 * odr)):min(n, e + int(10 * odr))] = False
            elif str(r.type) == "ignore":
                neg[s:e] = False
    for i in np.where(np.diff(t) > 1.5 / odr)[0]:          # never let a window straddle a gap as a negative
        neg[max(0, i - int(4 * odr)):i + int(4 * odr)] = False
    return dict(id=f"DEV_{meta['subject_id']}_{os.path.basename(os.path.normpath(d))}", dataset=DATASET_OF[meta["session_type"]],
                subject=f"DEV{meta['subject_id']}", meta=dict(meta, qc=rep, static=srep, problems=prob + sprob),
                a_lsb=a, g_lsb=g, events=events, neg_mask=neg)


def load_device_dir(root, cfg):
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isfile(os.path.join(p, "imu.csv")):
            out.append(read_log(p, cfg))
    return out
