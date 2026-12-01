"""Event-level metrics + subject-grouped CV. Same alarm logic as the firmware (persistence, refractory)."""
import numpy as np
from sklearn.model_selection import GroupKFold


def persist(s, k):
    """score_k[t] = min(score[t-k+1..t]); first k-1 windows can never alarm (firmware: same)."""
    if k <= 1:
        return s
    return np.lib.stride_tricks.sliding_window_view(np.concatenate([np.full(k - 1, -np.inf), s]), k).min(1)


def alarm_onsets(s, thr, refr):
    """indices where an alarm fires; after a firing, windows < refr hops later cannot fire again."""
    out, last = [], -10**9
    for j in np.where(s >= thr)[0]:
        if j - last >= refr:
            out.append(j); last = j
    return out


class Bench:
    """Holds per-recording window features/labels; scores are lists aligned with recs."""
    def __init__(self, items, D):
        self.it = items; self.D = D

    def ev_scores(self, i, s):
        return np.array([s[a:b].max() if b > a else -np.inf for a, b in self.it[i]["evwin"]])

    def fa(self, i, s, thr):
        """False alarms = onsets among trustworthy-negative windows (onsets computed on the full stream)."""
        y = self.it[i]["y"]; on = alarm_onsets(s, thr, self.D.refr_hops)
        return sum(1 for j in on if y[j] == 0)

    def hours(self, idx):
        return sum((self.it[i]["y"] == 0).sum() for i in idx) * self.D.hop / self.D.fs / 3600

    def metrics(self, idx, S, thr):
        es = np.concatenate([self.ev_scores(i, S[i]) for i in idx]) if idx else np.zeros(0)
        fa = sum(self.fa(i, S[i], thr) for i in idx); h = self.hours(idx)
        return dict(sens=float((es >= thr).mean()) if len(es) else np.nan, nfall=int(len(es)), fa=int(fa),
                    hours=h, fa_h=fa / h if h > 0 else np.nan,
                    recs_alarmed=int(sum(self.fa(i, S[i], thr) > 0 for i in idx if (self.it[i]["y"] == 0).any())),
                    recs_neg=int(sum((self.it[i]["y"] == 0).any() for i in idx)))

    def thr_for_fa(self, idx, S, budget_h):
        """lowest threshold whose FA/h <= budget (binary search; FA count is non-increasing in thr)."""
        neg = np.concatenate([S[i][self.it[i]["y"] == 0] for i in idx])
        neg = neg[np.isfinite(neg)]
        cand = np.unique(np.concatenate([np.quantile(neg, np.linspace(0.5, 1, 600)), [neg.max() + 1e-6]]))
        lim = budget_h * self.hours(idx)
        lo, hi = 0, len(cand) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if sum(self.fa(i, S[i], cand[mid]) for i in idx) <= lim: hi = mid
            else: lo = mid + 1
        return float(cand[lo])

    def thr_for_sens(self, idx, S, target):
        es = np.concatenate([self.ev_scores(i, S[i]) for i in idx]); return float(np.quantile(es, 1 - target, method="lower"))


def grouped_cv(bench, idx, fit_predict, nfold=5, inner_budget=None, seed=0, budget_on=lambda it: True):
    """Outer GroupKFold by subject over `idx`. Returns test scores (dict i->scores) and, if inner_budget
    is given, the per-fold threshold chosen on inner-CV OOF scores of the TRAIN subjects only."""
    idx = np.array(idx); grp = np.array([bench.it[i]["subject"] for i in idx])
    S, thr_of = {}, {}
    for tr, te in GroupKFold(nfold).split(idx, groups=grp):
        tr_i, te_i = idx[tr], idx[te]
        if inner_budget is not None:
            oof = {}
            for a, b in GroupKFold(3).split(tr_i, groups=grp[tr]):
                p = fit_predict(tr_i[a])
                for i in tr_i[b]: oof[i] = p(i)
            thr = bench.thr_for_fa([i for i in oof if budget_on(bench.it[i])], oof, inner_budget)
        p = fit_predict(tr_i)
        for i in te_i:
            S[i] = p(i); thr_of[i] = thr if inner_budget is not None else None
    return S, thr_of
