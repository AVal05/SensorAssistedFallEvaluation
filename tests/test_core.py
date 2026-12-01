"""Unit tests that need no datasets. python -m pytest tests/ -q"""
import os, sys, json, tempfile
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
from falldet.config import load, derived
from falldet.features import window_features, recording_features, NFEAT
from falldet.sensor import to_lsb, from_lsb
from falldet.device_io import qc, static_check, read_log
from falldet.evaluate import persist, alarm_onsets
from falldet.export_c import flatten, predict_flat, f32_down

CFG = load(); D = derived(CFG); IMU = CFG["imu"]
rng = np.random.default_rng(0)


def synth(n=2000):
    t = np.arange(n) / D.fs
    acc = np.c_[0.1 * np.sin(2 * t), 0.2 * np.cos(3 * t), 1 + 0.3 * np.sin(5 * t)] + rng.normal(0, 0.05, (n, 3))
    acc[900:910] += [2.5, -1.0, 0.5]                                       # an impact
    gyr = np.c_[np.sin(t), 0.5 * np.cos(2 * t), 0.2 * np.sin(7 * t)] + rng.normal(0, 0.05, (n, 3))
    return acc, gyr


def test_feature_count_and_finite():
    acc, gyr = synth(); X, ends = recording_features(acc, gyr, D)
    assert X.shape[1] == NFEAT == 78 and np.isfinite(X).all() and ends[0] == D.win - 1 and np.all(np.diff(ends) == D.hop)


def test_features_invariant_to_mounting_rotation():
    """the band can be assembled in any orientation: a fixed rotation of the IMU must not change any feature"""
    acc, gyr = synth(); R = Rotation.random(random_state=1).as_matrix()
    X1, _ = recording_features(acc, gyr, D); X2, _ = recording_features(acc @ R.T, gyr @ R.T, D)
    assert np.allclose(X1, X2, rtol=1e-6, atol=1e-6)


def test_lsb_roundtrip_and_saturation():
    a = np.array([[0.0, 1.0, -1.0], [20.0, -20.0, 0.5]]); g = np.array([[0.1, -0.2, 3.0], [50.0, 0, 0]])
    al, gl = to_lsb(a, g, IMU); a2, g2 = from_lsb(al, gl, IMU)
    assert np.allclose(a2[0], a[0], atol=IMU["accel_sens_g_per_lsb"]) and al[1, 0] == 32767 and al[1, 1] == -32768
    assert gl[1, 0] == 32767 and abs(g2[0, 2] - 3.0) < IMU["gyro_sens_dps_per_lsb"] * np.pi / 180


def test_qc_flags_rate_gaps_wrap():
    n = 1000; t = (np.arange(n) * 1e6 / D.fs).astype(np.int64)
    a = np.tile(np.int16([0, 0, 2049]), (n, 1)); g = rng.integers(-5, 5, (n, 3)).astype(np.int16)
    rep, prob, _ = qc(t, a, g, D.fs); assert not any("rate" in p or "gap" in p for p in prob)
    rep, prob, _ = qc(np.delete(t, range(500, 510)), np.delete(a, range(500, 510), 0), np.delete(g, range(500, 510), 0), D.fs)
    assert rep["gaps"] == 1
    rep, prob, _ = qc((t * 1.05).astype(np.int64), a, g, D.fs); assert any("measured rate" in p for p in prob)
    tw = (t + 2**32 - 10_000_000) % 2**32                                   # micros() wraps mid-recording
    rep, prob, _ = qc(tw, a, g, D.fs); assert rep["uint32_wraps"] == 1 and rep["non_monotonic"] == 0


def test_static_check_catches_wrong_scale():
    n = 600; g = np.zeros((n, 3), np.int16)
    a_ok = np.tile(np.int16([0, 0, round(1 / IMU["accel_sens_g_per_lsb"])]), (n, 1))
    assert not static_check(a_ok, g, IMU, D.fs)[1]
    a_bad = (a_ok * 2).astype(np.int16)                                    # e.g. +-8 g register but +-16 g scale in config
    assert any("expected 1.00" in p for p in static_check(a_bad, g, IMU, D.fs)[1])


def test_persistence_and_refractory():
    s = np.array([0, 5, 5, 5, 0, 5, 5, 5, 5, 5, 5, 0.0])
    sk = persist(s, 3); assert np.isinf(sk[:2]).all() and sk[3] == 5 and sk[4] == 0
    assert alarm_onsets(sk, 1, refr=3) == [3, 7, 10]


def test_threshold_rounding_exact():
    for t in rng.normal(0, 10, 2000):
        f = f32_down(t); x = np.float32(f)
        assert float(f) <= t and float(np.nextafter(f, np.float32(np.inf))) > t
        assert (float(x) <= t) == (x <= f)


def test_flat_export_matches_lightgbm():
    import lightgbm as lgb
    X = rng.normal(size=(3000, NFEAT)).astype(np.float32); y = (X[:, 0] + X[:, 5] ** 2 > 1).astype(int)
    b = lgb.LGBMClassifier(n_estimators=30, num_leaves=15, verbose=-1).fit(X, y).booster_
    m = flatten(b); Xt = rng.normal(size=(500, NFEAT)).astype(np.float32)
    assert np.allclose(predict_flat(m, Xt), b.predict(Xt, raw_score=True), atol=1e-9)


def test_device_log_roundtrip():
    from serial_logger import parse_lines, write_session
    acc, gyr = synth(1200); al, gl = to_lsb(acc, gyr, IMU)
    t = (np.arange(len(al)) * 1e6 / D.fs).astype(np.int64) + 123
    lines = ["#hello"] + [f"I,{ti},{a[0]},{a[1]},{a[2]},{g[0]},{g[1]},{g[2]}" for ti, a, g in zip(t, al, gl)] + ["H,5000,72,98", "garbage", "M,9000,button"]
    p = parse_lines(lines); assert len(p["imu"]) == len(al) and p["bad"] == 1 and p["hr"] == [[5000, 72, 98]]
    with tempfile.TemporaryDirectory() as d:
        write_session(d, p, dict(subject_id="T1", wrist="L", session_type="lab_falls"))
        open(os.path.join(d, "labels.csv"), "w").write("start_s,end_s,type\n10.0,12.0,fall_forward\n")
        r = read_log(d, CFG)
        assert r["dataset"] == "device" and len(r["events"]) == 1 and np.array_equal(r["a_lsb"], al)
        s, e, _ = r["events"][0]; assert abs(s / D.fs - 10.0) < 0.05 and not r["neg_mask"][s]


def test_imu_calibration_recovers_offset_scale():
    from calibrate_imu import fit
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    off, sc = np.array([0.03, -0.02, 0.04]), np.array([1.01, 0.99, 1.02])
    meas = np.repeat(dirs, 200, 0) * sc + off + rng.normal(0, 0.002, (1200, 3))
    o, s, rms = fit(meas); assert np.allclose(o, off, atol=3e-3) and np.allclose(s, sc, atol=3e-3)
