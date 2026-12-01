"""Window features. This file is the SPEC for firmware/src/fd_features.c — keep the two in lockstep.

Inputs are sensor-frame accel (g, gravity included, i.e. raw IMU output) and gyro (rad/s) of one window.
All features are invariant to how the IMU is rotated on the wrist (magnitudes and angles only), so the
board's mounting orientation cannot change the model output (tests/test_features.py checks this).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

STAT = ["mean", "std", "min", "max", "p10", "p90", "jmean", "jmax"]
PHASES = ["", "first", "mid", "last"]
BANDS = [(0, 1), (1, 3), (3, 8), (8, 25.1)]


def feature_names():
    n = []
    for ph in PHASES:
        for sig in ("a", "g"):
            n += [f"{sig}{ph}_{s}" for s in STAT]
    n += ["a_argmax", "g_argmax", "a_low07", "a_hi15", "g_totrot"]
    n += [f"a_band{lo}_{hi}" for lo, hi in BANDS] + ["a_logpow", "corr_ag"]
    n += ["tilt_start_end", "tilt_max", "tilt_last_std"]
    return n


NAMES = feature_names()
NFEAT = len(NAMES)


def _angle_deg(u, v):
    """angle between vectors via atan2(|u x v|, u.v): accurate at small angles in float32 (acos is not)"""
    u, v = np.broadcast_arrays(u, v)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(-1)))


def _stats(x, fs):
    d = np.abs(np.diff(x, axis=1))
    p10, p90 = np.percentile(x, [10, 90], axis=1)          # numpy 'linear' method (C mirrors it)
    return [x.mean(1), x.std(1), x.min(1), x.max(1), p10, p90, d.mean(1) * fs, d.max(1) * fs]


def window_features(acc_w, gyr_w, D):
    """acc_w, gyr_w: (N, WIN, 3). Returns (N, NFEAT) float64."""
    fs, W, s1 = D.fs, D.win, D.s1
    a = np.linalg.norm(acc_w, axis=2); g = np.linalg.norm(gyr_w, axis=2)
    F = []
    for sl in (slice(0, W), slice(0, s1), slice(s1, W - s1), slice(W - s1, W)):
        F += _stats(a[:, sl], fs) + _stats(g[:, sl], fs)
    F += [a.argmax(1) / fs, g.argmax(1) / fs, (a < 0.7).sum(1) / fs, (a > 1.5).sum(1) / fs, g.sum(1) / fs]
    ac = a - a.mean(1, keepdims=True)
    P = np.abs(np.fft.rfft(ac, axis=1)) ** 2
    fr = np.arange(P.shape[1]) * fs / W
    tot = P.sum(1) + 1e-9
    F += [P[:, (fr >= lo) & (fr < hi)].sum(1) / tot for lo, hi in BANDS]
    F.append(np.log(tot))
    gc = g - g.mean(1, keepdims=True)
    F.append((ac * gc).mean(1) / (a.std(1) * g.std(1) + 1e-9))
    g0 = acc_w[:, :D.h].mean(1); g1 = acc_w[:, W - D.h:].mean(1)
    F.append(_angle_deg(g0, g1))
    blk = acc_w[:, :D.nblk * D.k].reshape(len(acc_w), D.nblk, D.k, 3).mean(2)
    F.append(_angle_deg(g0[:, None, :], blk).max(1))
    F.append(_angle_deg(g1[:, None, :], acc_w[:, W - s1:]).std(1))
    X = np.stack(F, 1)
    assert X.shape[1] == NFEAT
    return X


def stream_windows(acc, gyr, D):
    """All windows of a recording on the device hop grid. Window i covers samples [ends[i]-WIN+1, ends[i]].
    The firmware evaluates exactly these windows (first one when the ring buffer is full)."""
    n = len(acc)
    if n < D.win:
        return np.zeros((0, D.win, 3)), np.zeros((0, D.win, 3)), np.zeros(0, int)
    ends = np.arange(D.win - 1, n, D.hop)
    st = ends - D.win + 1
    A = swv(acc, D.win, axis=0)[st].transpose(0, 2, 1)
    G = swv(gyr, D.win, axis=0)[st].transpose(0, 2, 1)
    return A, G, ends


def recording_features(acc, gyr, D, chunk=4000):
    A, G, ends = stream_windows(acc, gyr, D)
    X = np.concatenate([window_features(A[i:i + chunk], G[i:i + chunk], D) for i in range(0, len(A), chunk)]) \
        if len(A) else np.zeros((0, NFEAT))
    return X, ends
