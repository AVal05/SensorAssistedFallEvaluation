"""Experiments run on the laptop/cloud before hardware exists. Usage: python experiments/bench.py <exp>"""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/experiments", 1)[0])
from falldet.evaluate import Bench, grouped_cv, persist
from falldet.model import fit_predict_factory, fit, predict

_b = pickle.load(open("cache/bench.pkl", "rb"))     # built by `python -m falldet.cli build`
D = _b["D"]; cfg = _b["cfg"]
items = _b["items"]; B = Bench(items, D)
WE = [i for i, x in enumerate(items) if x["dataset"] == "weda"]
FB = [i for i, x in enumerate(items) if x["dataset"] == "fullbody"]
FBL = [i for i in FB if items[i]["meta"]["wrist"] == "L"]
ELD = [i for i in WE if items[i]["meta"]["elder"]]
K = D.persist


def P(S): return {i: persist(s, K) for i, s in S.items()}


def table(S, tag, budgets=(1, 2, 5, 10)):
    """threshold-free view: per dataset, the sensitivity reachable at each FA/h budget (threshold set on
    that dataset's own pooled test scores = optimistic upper bound for that dataset)."""
    out = {}
    for name, idx in (("WEDA", [i for i in WE if i in S]), ("FullBody-L", [i for i in FBL if i in S])):
        if not idx: continue
        r = {}
        for b in budgets:
            t = B.thr_for_fa(idx, S, b); m = B.metrics(idx, S, t); r[b] = round(m["sens"], 3)
        out[name] = r
    print(f"{tag:40s}", json.dumps(out), flush=True); return out


def nested_report(S, thr_of, tag):
    res = {}
    for name, idx in (("WEDA", [i for i in WE if i in S]), ("WEDA-elder", [i for i in ELD if i in S]), ("FullBody-L", [i for i in FBL if i in S])):
        es, fa, h, ra, rn = [], 0, 0, 0, 0
        for i in idx:
            t = thr_of[i]; es.append(B.ev_scores(i, S[i]) >= t); f = B.fa(i, S[i], t); fa += f
            ra += (f > 0) and (items[i]["y"] == 0).any(); rn += (items[i]["y"] == 0).any()
        h = B.hours(idx); es = np.concatenate(es)
        res[name] = dict(sens=round(float(es.mean()), 3) if len(es) else None, falls=int(len(es)), fa=int(fa),
                         fa_h=round(fa / h, 2), recs_alarmed=f"{int(ra)}/{int(rn)}")
    print(f"{tag:40s}", json.dumps(res), flush=True); return res


exp = sys.argv[1]; mc = dict(cfg["model"]); R = {}
if exp == "cross":
    for wm in ("none",):
        fp = fit_predict_factory(items, mc, wm)
        p = fp(FB); S = P({i: p(i) for i in WE}); R["FB->WEDA"] = table(S, "train FullBody -> test WEDA")
        p = fp(WE); S = P({i: p(i) for i in FB}); R["WEDA->FB"] = table(S, "train WEDA -> test FullBody")
    S, _ = grouped_cv(B, WE, fit_predict_factory(items, mc, "none")); R["WEDA-cv"] = table(P(S), "WEDA only, subject CV")
    S, _ = grouped_cv(B, FB, fit_predict_factory(items, mc, "none")); R["FB-cv"] = table(P(S), "FullBody only, subject CV")
    for wm in ("none", "dataset"):
        S, _ = grouped_cv(B, WE + FB, fit_predict_factory(items, mc, wm)); R[f"both-{wm}"] = table(P(S), f"both, subject CV, weights={wm}")
elif exp == "size":
    from falldet.recipe import training_items
    TI = training_items(items)
    def fpr(m):
        def f(tr):
            b = fit(TI, tr, m, "dataset"); return lambda i: predict(b, items[i]["X"])
        return f
    for ne, nl in ([tuple(map(int, a.split('x'))) for a in sys.argv[2].split(',')] if len(sys.argv) > 2 else ((50, 7), (100, 7), (100, 15), (200, 15), (300, 31))):
        m = dict(mc, n_estimators=ne, num_leaves=nl); t = time.time()
        S, _ = grouped_cv(B, WE + FB, fpr(m))
        S = P(S); R[f"{ne}x{nl}"] = table(S, f"size {ne} trees x {nl} leaves ({time.time()-t:.0f}s)")
        t5 = B.thr_for_fa(WE, S, 5.0); print(f"   at WEDA 5/h thr: WEDA sens {B.metrics(WE,S,t5)['sens']:.3f}, FB-L ADL FA/h {B.metrics(FBL,S,t5)['fa_h']:.2f}", flush=True)
elif exp == "nested":
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else cfg["pipeline"]["fa_budget_per_h"]
    from falldet.recipe import training_items
    TI = training_items(items)
    def fpk(tr):
        b = fit(TI, tr, mc, "dataset"); return lambda i: persist(predict(b, items[i]["X"]), K)
    S, thr = grouped_cv(B, WE + FB, fpk, inner_budget=budget, budget_on=lambda it: it['dataset'] == 'weda')
    R = nested_report(S, thr, f"nested, WEDA-ADL budget {budget}/h on train OOF")
pickle.dump(R, open(f"cache/exp_{exp}{'_'+sys.argv[2] if len(sys.argv)>2 else ''}.pkl", "wb"))
if exp == "fbneg":
    # WEDA falls+ADL, plus FullBody NON-FALL windows only (FullBody fall windows dropped from training)
    neg_items = [dict(x, y=np.where(x["y"] == 1, -1, x["y"]).astype(np.int8)) if x["dataset"] == "fullbody" else x for x in items]
    from falldet.model import fit as _fit, predict as _pred
    def fp(tr, wm):
        b = _fit(neg_items, tr, mc, wm); return lambda i: _pred(b, items[i]["X"])
    for wm in ("none", "dataset"):
        S, _ = grouped_cv(B, WE + FB, lambda tr: fp(tr, wm)); S = P(S)
        R[wm] = table(S, f"WEDA + FB-negatives, weights={wm}")
        # FA/h on FullBody ADL at the threshold that gives WEDA its 5 FA/h point
        t = B.thr_for_fa([i for i in WE], S, 5.0); m = B.metrics(FBL, S, t); mw = B.metrics(WE, S, t)
        print(f"   at WEDA 5/h threshold: WEDA sens {mw['sens']:.3f}, FullBody-L ADL FA/h {m['fa_h']:.2f} ({m['fa']} in {m['hours']:.1f} h)", flush=True)
    S, _ = grouped_cv(B, WE + FB, lambda tr: fp([i for i in tr if items[i]['dataset']=='weda'], 'none')); S = P(S)
    t = B.thr_for_fa(WE, S, 5.0); m = B.metrics(FBL, S, t); mw = B.metrics(WE, S, t)
    print(f"   WEDA-only model at its 5/h threshold: WEDA sens {mw['sens']:.3f}, FullBody-L ADL FA/h {m['fa_h']:.2f} ({m['fa']} in {m['hours']:.1f} h)", flush=True)
    pickle.dump(R, open("cache/exp_fbneg.pkl", "wb"))
