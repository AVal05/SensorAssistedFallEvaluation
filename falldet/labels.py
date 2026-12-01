"""Window labels and event-level scoring rules (identical for every dataset)."""
import numpy as np

POST_S = 2.5          # a fall counts as detected by any window ending in [start, end + 2.5 s]
POS_COVER_S = 3.0     # training positive: window covers >= min(80% of fall, 3 s) and ends <= end + 2.5 s


def window_labels(rec, ends, D):
    """y: 1 fall window, 0 trustworthy non-fall window, -1 ignored. evwin: per event [i0, i1) window range."""
    n = len(rec["neg_mask"]); st = ends - D.win + 1
    c = np.concatenate([[0], np.cumsum(~rec["neg_mask"])])
    y = np.where(c[ends + 1] - c[st] == 0, 0, -1).astype(np.int8)
    post = int(round(POST_S * D.fs)); evwin = []
    for s, e, _ in rec["events"]:
        dur = e - s + 1; ov = np.minimum(ends, e) - np.maximum(st, s) + 1
        y[(ov >= min(0.8 * dur, POS_COVER_S * D.fs)) & (ends <= e + post)] = 1
        evwin.append((int(np.searchsorted(ends, s)), int(np.searchsorted(ends, e + post, side="right"))))
    return y, evwin
