"""falldet command line.
  python -m falldet.cli build   --weda DIR [--fullbody DIR] [--device DIR ...]   -> cache/bench.pkl
  python -m falldet.cli train                                                   -> models/, firmware/generated/, reports/train_report.json
  python -m falldet.cli replay  --log DIR                                       -> events the band would raise on a recording
"""
import argparse, json, os, pickle, sys
from pathlib import Path
import numpy as np
from .config import load, derived, ROOT
from .evaluate import Bench, grouped_cv, persist
from .model import fit, predict
from .recipe import training_items, WEIGHT_MODE


def cmd_build(a):
    from .build import featurize
    from .data import load_weda, load_fullbody
    from .device_io import load_device_dir
    cfg = load(a.config); D = derived(cfg); recs = []
    if a.weda: recs += load_weda(a.weda, cfg["imu"])
    if a.fullbody: recs += load_fullbody(a.fullbody, cfg["imu"])
    for d in a.device or []: recs += load_device_dir(d, cfg)
    items = featurize(recs, cfg, D)
    os.makedirs(ROOT / "cache", exist_ok=True)
    pickle.dump(dict(items=items, D=D, cfg=cfg), open(ROOT / "cache" / "bench.pkl", "wb"), protocol=4)
    print(f"{len(items)} recordings -> cache/bench.pkl")


def cmd_train(a):
    cfg = load(a.config); D = derived(cfg)
    B0 = pickle.load(open(ROOT / "cache" / "bench.pkl", "rb"))
    assert B0["D"] == D, "cache built with a different config: rerun `build`"
    items = B0["items"]; B = Bench(items, D); TI = training_items(items)
    idx = list(range(len(items))); budget = cfg["pipeline"]["fa_budget_per_h"]
    hard = lambda it: it["dataset"] in ("weda", "device_adl_scripted")
    # 1) out-of-fold scores (subject-grouped) -> operating threshold. Never chosen on training predictions.
    fp = lambda tr: (lambda b: (lambda i: persist(predict(b, items[i]["X"]), D.persist)))(fit(TI, tr, cfg["model"], WEIGHT_MODE))
    S, _ = grouped_cv(B, idx, fp)
    hard_idx = [i for i in idx if hard(items[i])]
    thr = B.thr_for_fa(hard_idx, S, budget)
    rep = {"threshold_raw": thr, "budget_scripted_fa_per_h": budget, "oof": {}}
    for name, sel in (("weda", lambda it: it["dataset"] == "weda"),
                      ("weda_elder_adl", lambda it: it["dataset"] == "weda" and it["meta"].get("elder")),
                      ("fullbody_adl_L", lambda it: it["dataset"] == "fullbody" and it["meta"].get("wrist") == "L"),
                      ("fullbody_adl_R", lambda it: it["dataset"] == "fullbody" and it["meta"].get("wrist") == "R"),
                      ("device", lambda it: it["dataset"].startswith("device"))):
        ii = [i for i in idx if sel(items[i])]
        if ii:
            m = B.metrics(ii, S, thr)
            if name.startswith("fullbody"): m.pop("sens"); m.pop("nfall")    # harness falls are not a detection target
            rep["oof"][name] = m
    # 2) final model on everything, exported for the MCU
    b = fit(TI, idx, cfg["model"], WEIGHT_MODE)
    os.makedirs(ROOT / "models", exist_ok=True); os.makedirs(ROOT / "reports", exist_ok=True)
    b.save_model(str(ROOT / "models" / "model.txt")); (ROOT / "models" / "threshold.txt").write_text(repr(thr))
    from .export_c import export
    m = export(b, cfg, D, thr, ROOT / "firmware" / "generated")
    rep["model"] = dict(trees=len(m["roots"]), internal_nodes=len(m["feat"]), leaves=len(m["leaf"]),
                        array_bytes=len(m["feat"]) * 10 + len(m["leaf"]) * 4 + len(m["roots"]) * 2)
    json.dump(rep, open(ROOT / "reports" / "train_report.json", "w"), indent=2, default=float)
    print(json.dumps(rep, indent=2, default=float))


def cmd_replay(a):
    import lightgbm as lgb
    from .device_io import read_log
    from .detector import replay
    cfg = load(a.config); D = derived(cfg)
    rec = read_log(a.log, cfg)
    from .data import acc_gyr
    acc, gyr = acc_gyr(rec, cfg["imu"])
    b = lgb.Booster(model_file=str(ROOT / "models" / "model.txt")); thr = float((ROOT / "models" / "threshold.txt").read_text())
    ev = replay(acc, gyr, D, lambda X: b.predict(X, raw_score=True), thr)
    names = {2: "CANDIDATE", 4: "ALERT", 8: "CANCELLED", 16: "REJECTED"}
    for s, w, e, sc in ev:
        tags = [n for k, n in names.items() if e & k]
        if tags: print(f"t={s / D.fs:8.2f}s  {'+'.join(tags)}  score={sc:.3f}")


def main():
    ap = argparse.ArgumentParser(prog="falldet"); ap.add_argument("--config", default=None)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build"); p.add_argument("--weda"); p.add_argument("--fullbody"); p.add_argument("--device", nargs="*")
    sp.add_parser("train")
    p = sp.add_parser("replay"); p.add_argument("--log", required=True)
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
