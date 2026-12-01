"""Loads config/device.toml and derives every sample-count constant used by Python AND C."""
import math, tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = 9.80665  # m/s^2 per g (standard gravity)


@dataclass(frozen=True)
class Derived:
    fs: float
    win: int      # samples per window
    hop: int      # samples per hop
    s1: int       # samples per 1 s   (phase boundaries)
    h: int        # samples per 0.5 s (tilt start/end means)
    k: int        # samples per 0.2 s (tilt block means)
    nblk: int     # number of full 0.2 s blocks in a window
    refr_hops: int
    persist: int
    cancel_hops: int


def load(path=None):
    path = Path(path or ROOT / "config" / "device.toml")
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    return cfg


def derived(cfg):
    fs = float(cfg["imu"]["odr_hz"]); p = cfg["pipeline"]
    win = int(round(p["window_s"] * fs)); hop = int(round(p["hop_s"] * fs))
    s1 = int(round(fs)); h = int(round(0.5 * fs)); k = int(round(0.2 * fs))
    assert win >= 3 * s1 + s1 // 2, "window must cover first/mid/last phases"
    return Derived(fs, win, hop, s1, h, k, win // k, int(math.ceil(p["refractory_s"] * fs / hop)),
                   int(p["persistence_k"]), int(math.ceil(p["cancel_window_s"] * fs / hop)))
