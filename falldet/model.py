"""LightGBM training. Scores are RAW margins (log-odds) — the firmware compares the raw margin to the
threshold, so no exp() is needed on the MCU."""
import numpy as np
import lightgbm as lgb


def stack(items, idx):
    X, y, ds = [], [], []
    for i in idx:
        m = items[i]["y"] >= 0
        X.append(items[i]["X"][m]); y.append(items[i]["y"][m]); ds += [items[i]["dataset"]] * int(m.sum())
    return np.concatenate(X), np.concatenate(y), np.array(ds)


def weights(y, ds, mode):
    """'none': raw; 'dataset': each (dataset, class) cell gets equal total weight, so a small real-impact
    dataset is not drowned by a large one."""
    w = np.ones(len(y))
    if mode == "dataset":
        cells = {(d, c) for d, c in zip(ds, y)}
        for d, c in cells:
            m = (ds == d) & (y == c); w[m] = len(y) / (len(cells) * m.sum())
    return w


def fit(items, idx, mcfg, weight_mode="dataset"):
    X, y, ds = stack(items, idx)
    clf = lgb.LGBMClassifier(n_estimators=mcfg["n_estimators"], num_leaves=mcfg["num_leaves"],
                             learning_rate=mcfg["learning_rate"], subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, min_child_samples=20,
                             random_state=mcfg.get("seed", 0), n_jobs=2, verbose=-1)
    clf.fit(X, y, sample_weight=weights(y, ds, weight_mode))
    return clf.booster_


def predict(booster, X):
    return booster.predict(X, raw_score=True)


def fit_predict_factory(items, mcfg, weight_mode="dataset"):
    def fp(train_idx):
        b = fit(items, train_idx, mcfg, weight_mode)
        return lambda i: predict(b, items[i]["X"])
    return fp
