"""Python reference of firmware/src/fd_detector.c (same state machine, same constants).
Used to (1) replay any recording exactly as the band would and (2) test C/Python equivalence."""
import numpy as np
from .features import window_features

EV_WINDOW, EV_CANDIDATE, EV_ALERT, EV_CANCELLED, EV_REJECTED = 1, 2, 4, 8, 16


def replay(acc, gyr, D, score_fn, thr, confirm=None, cancel_at=()):
    """acc,gyr: (N,3) g / rad/s. score_fn: (1,NFEAT)->raw score. cancel_at: sample indices of button presses.
    Returns list of (sample_index, window_index, event_mask, raw_score)."""
    state, pend, last_on, widx = 0, 0, -10**6, 0
    hist = []; out = []; conf_n = conf_s = 0; cancels = set(cancel_at)
    for n in range(1, len(acc) + 1):
        ev = 0; i = n - 1
        if confirm and state == 1:
            a = np.linalg.norm(acc[i]); g = np.linalg.norm(gyr[i]); conf_n += 1
            conf_s += (g < confirm["gyro_still_rad_s"]) and (abs(a - 1) < confirm["acc_dev_still_g"])
            if conf_n >= confirm["samples"]:
                if conf_s >= confirm["min_still_fraction"] * conf_n: state, pend = 2, D.cancel_hops
                else: state = 0; ev |= EV_REJECTED
        sc = np.nan
        if n >= D.win and (n - D.win) % D.hop == 0:
            ev |= EV_WINDOW
            X = window_features(acc[None, n - D.win:n], gyr[None, n - D.win:n], D)
            sc = float(score_fn(X)[0]); hist = ([sc] + hist)[:D.persist]
            sk = min(hist) if widx >= D.persist - 1 else -np.inf
            if state == 2:
                pend -= 1
                if pend <= 0: state = 0; ev |= EV_ALERT
            elif state == 0 and sk >= thr and widx - last_on >= D.refr_hops:
                last_on = widx; ev |= EV_CANDIDATE
                if confirm: state, conf_n, conf_s = 1, 0, 0
                else: state, pend = 2, D.cancel_hops
            widx += 1
        if i in cancels and state in (1, 2):
            state = 0; ev |= EV_CANCELLED
        if ev:
            out.append((i, widx - 1 if ev & EV_WINDOW else -1, ev, sc))
    return out
