"""Builds the cached training bench: recordings -> device sensor model -> windows -> features + labels."""
import pickle
import numpy as np
from .config import load, derived
from .data import load_fullbody, load_weda, acc_gyr
from .features import recording_features, NFEAT
from .labels import window_labels


def featurize(recs, cfg, D):
    items = []
    for r in recs:
        acc, gyr = acc_gyr(r, cfg["imu"])
        X, ends = recording_features(acc, gyr, D)
        if len(ends) == 0:
            continue
        y, evwin = window_labels(r, ends, D)
        items.append(dict(id=r["id"], dataset=r["dataset"], subject=r["subject"], meta={k: v for k, v in r["meta"].items() if k != "activity"},
                          act=(r["meta"]["activity"][ends - D.win // 2] if "activity" in r["meta"] and not isinstance(r["meta"]["activity"], str) else r["meta"].get("activity")),
                          X=X.astype(np.float32), y=y, ends=ends, evwin=evwin, nev=len(r["events"]),
                          evtype=[e[2] for e in r["events"]]))
    return items


def main(fb_dir, weda_dir, out, cfg_path=None):
    cfg = load(cfg_path); D = derived(cfg); items = []
    if weda_dir:
        items += featurize(load_weda(weda_dir, cfg["imu"]), cfg, D); print("weda", len(items), flush=True)
    if fb_dir:
        recs = load_fullbody(fb_dir, cfg["imu"]); items += featurize(recs, cfg, D); print("total", len(items), flush=True)
    pickle.dump(dict(items=items, D=D, cfg=cfg), open(out, "wb"), protocol=4)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] or None, sys.argv[2] or None, sys.argv[3])
