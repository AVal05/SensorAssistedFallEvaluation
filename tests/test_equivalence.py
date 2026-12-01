"""C firmware vs Python reference on real recordings (raw int16 input, exactly as the IMU delivers).
Run: python -m pytest tests/ -q   (needs firmware/fd_host built: make -C firmware)"""
import os, subprocess, sys, pickle, tempfile
import numpy as np
import lightgbm as lgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from falldet.config import load, derived
from falldet.data import load_weda
from falldet.sensor import from_lsb
from falldet.features import recording_features, NAMES
from falldet.detector import replay
from falldet.export_c import f32_down

HOST = os.path.join(ROOT, "firmware", "fd_host")


def run_host(a_lsb, g_lsb, cancels=(), dump=True):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        np.savetxt(f, np.hstack([a_lsb, g_lsb]).astype(int), fmt="%d", delimiter=",")
    env = dict(os.environ, **({"FD_DUMP_FEATURES": "1"} if dump else {}))
    out = subprocess.run([HOST, f.name, "raw", *map(str, cancels)], capture_output=True, text=True, env=env, check=True).stdout
    os.unlink(f.name)
    W, F, E = [], [], []
    for ln in out.splitlines():
        p = ln.split(",")
        if p[0] == "W": W.append((int(p[1]), int(p[2]), float(p[3]), float(p[4]), int(p[5])))
        elif p[0] == "F": F.append([float(x) for x in p[2:]])
        elif p[0] == "E": E.append((int(p[1]), int(p[2])))
    return W, np.array(F), E


def _recs(n=None):
    cfg = load(); D = derived(cfg)
    weda = os.environ.get("WEDA_DIR", os.path.join(os.path.dirname(ROOT), "ext_data", "weda"))
    recs = load_weda(weda, cfg["imu"])
    k = (n or 40) // 4
    sel = []
    for pre in ("WEDA_F01", "WEDA_D09", "WEDA_F06", "WEDA_D10"):     # falls interleaved with impact-like ADLs
        sel += [r for r in recs if r["id"].startswith(pre) and len(r["a_lsb"]) >= D.win][:k]
    sel = [x for pair in zip(*[sel[i::4] for i in range(4)]) for x in pair] if False else sel
    return cfg, D, sel


def test_features_and_scores_match():
    cfg, D, sel = _recs()
    b = lgb.Booster(model_file=os.path.join(ROOT, "models", "model.txt"))
    worst = {}; nwin = 0; flips = 0; maxd = 0.0
    thr = float(open(os.path.join(ROOT, "models", "threshold.txt")).read())
    for r in sel:
        acc, gyr = from_lsb(r["a_lsb"], r["g_lsb"], cfg["imu"])
        Xp, ends = recording_features(acc, gyr, D)
        W, Fc, _ = run_host(r["a_lsb"], r["g_lsb"])
        assert len(W) == len(ends) and all(w[0] == e for w, e in zip(W, ends))
        rel = np.abs(Fc - Xp) / (np.abs(Xp) + 1e-3)
        for k, nm in enumerate(NAMES): worst[nm] = max(worst.get(nm, 0), float(rel[:, k].max()))
        sp = b.predict(Xp, raw_score=True); sc = np.array([w[2] for w in W])
        maxd = max(maxd, float(np.abs(sp - sc).max())); flips += int(((sp >= thr) != (sc >= thr)).sum()); nwin += len(W)
    bad = {k: v for k, v in worst.items() if v > 1e-3}
    print(f"windows {nwin}; max score diff {maxd:.2e}; threshold decision flips {flips}; features with rel.err>1e-3: {bad}")
    assert maxd < 1e-2 and flips <= max(1, nwin // 1000), (maxd, flips)


def test_detector_events_match():
    cfg, D, sel = _recs(20)
    b = lgb.Booster(model_file=os.path.join(ROOT, "models", "model.txt"))
    thr = float(open(os.path.join(ROOT, "models", "threshold.txt")).read())
    # long synthetic stream = concatenation of real trials, with one button press inside the 2nd pending window
    order = [r for q in zip(*[[r for r in sel if r["id"].startswith(p)] for p in ("WEDA_F01", "WEDA_D09", "WEDA_F06", "WEDA_D10")]) for r in q]
    a = np.concatenate([r["a_lsb"] for r in order]); g = np.concatenate([r["g_lsb"] for r in order])
    acc, gyr = from_lsb(a, g, cfg["imu"])
    ref = replay(acc, gyr, D, lambda X: b.predict(X, raw_score=True), thr)
    cand = [e[0] for e in ref if e[2] & 2]
    cancels = [cand[1] + 5 * D.hop] if len(cand) > 1 else []
    ref = replay(acc, gyr, D, lambda X: b.predict(X, raw_score=True), thr, cancel_at=cancels)
    W, _, E = run_host(a, g, cancels, dump=False)
    c_ev = sorted([(w[0], w[4] & ~1) for w in W if w[4] & ~1] + [(s, e) for s, e in E])
    p_ev = sorted([(s, ev & ~1) for s, _, ev, _ in ref if ev & ~1])
    print("events C:", c_ev[:12], "... python:", p_ev[:12])
    assert c_ev == p_ev and len(p_ev) > 0


def test_compare_device_events_tool():
    """simulate a device session with the C runner and check the bring-up tool reports MATCH"""
    cfg, D, sel = _recs(20)
    order = [r for q in zip(*[[r for r in sel if r["id"].startswith(p)] for p in ("WEDA_F01", "WEDA_D09", "WEDA_F06", "WEDA_D10")]) for r in q]
    a = np.concatenate([r["a_lsb"] for r in order]); g = np.concatenate([r["g_lsb"] for r in order])
    t = (np.arange(len(a)) * 1e6 / D.fs).astype(np.int64) + 1000
    W, _, E = run_host(a, g, (), dump=False)
    ev = sorted([(w[0], w[4] & ~1, w[2]) for w in W if w[4] & ~1] + [(s, e, 0.0) for s, e in E])
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "imu.csv"), "w") as f:
            f.write("t_us,ax,ay,az,gx,gy,gz\n"); f.writelines(f"{ti},{x[0]},{x[1]},{x[2]},{y[0]},{y[1]},{y[2]}\n" for ti, x, y in zip(t, a, g))
        with open(os.path.join(d, "events_device.csv"), "w") as f:
            f.write("t_us,event_mask,score\n"); f.writelines(f"{t[s]},{e},{sc}\n" for s, e, sc in ev)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "compare_device_events.py"), d], capture_output=True, text=True)
        print(r.stdout); assert "MATCH" in r.stdout and r.returncode == 0 and len(ev) > 0
