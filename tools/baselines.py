#!/usr/bin/env python3
"""Reproduce the corridor baseline rows of the README Results table.

    python3 tools/baselines.py --ib /path/to/ibtracs.since1980.list.v04r01.csv

Uses the same fixed rows, 2000-2020 train / 2021-2025 test split and 13
features (12 + SST) as ri_domain_model.py. Needs pandas, numpy and scikit-learn;
reads model_weights.json for the shipped corridor fit rows. SST is read from
--sst and fetched from OISST if missing.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ri_domain_model as rdm  # noqa: E402

FEATURES = ["WIND", "PRES", "DWIND_24", "DWIND_12", "DWIND_6", "DPRES_6",
            "DPRES_24", "LAT", "LON", "DIST2LAND", "MONTH", "SPEED", "SST"]
BOX = {"basins": ["WP"], "lat": (5, 40), "lon": (110, 145)}


def metrics(pred, y):
    return (100.0 * float((pred == y).mean()),
            100.0 * float((pred[y == "RI"] == "RI").mean()),
            100.0 * float((pred[y == "WEAKEN"] == "WEAKEN").mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ib", default="ibtracs_since1980.list.v04r01.csv")
    ap.add_argument("--sst", default="/tmp/sst_wp.nc")
    args = ap.parse_args()

    corridor = rdm.add_labels(rdm.load_corridor(args.ib, BOX))
    labelled = corridor.dropna(subset=FEATURES[:-1] + ["FUTURE_CHANGE"]).copy()
    if not os.path.exists(args.sst):
        os.makedirs(os.path.dirname(os.path.abspath(args.sst)), exist_ok=True)
        rdm.fetch_sst(BOX, args.sst)
    labelled = rdm.attach_sst(labelled, args.sst)
    train = labelled[labelled["SEASON"] <= 2020].copy()
    test = labelled[(labelled["SEASON"] >= 2021) & (labelled["SEASON"] <= 2025)].copy()
    sst_fill = float(train["SST"].median())
    train["SST"] = train["SST"].fillna(sst_fill)
    test["SST"] = test["SST"].fillna(sst_fill)
    y = test["LABEL"].values

    rows = []
    rows.append(("Always STEADY (naive baseline)",
                 *metrics(np.array(["STEADY"] * len(test)), y)))
    trend = np.where(test["DWIND_24"] >= 15, "RI",
                     np.where(test["DWIND_24"] <= -15, "WEAKEN", "STEADY"))
    rows.append(("Trend rule (past 24 h change, ±15 kt)", *metrics(trend, y)))

    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    rf.fit(train[FEATURES], train["LABEL"])
    rows.append(("Random forest", *metrics(rf.predict(test[FEATURES]), y)))

    with open(os.path.join(ROOT, "model_weights.json")) as fh:
        w = json.load(fh)
    fs = w["features"]
    x = (test[fs].values - np.array(w["scaler_mean"])) / np.array(w["scaler_scale"])
    z = x @ np.array(w["coef"]).T + np.array(w["intercept"])
    classes = np.array(w["classes"])
    argmax = classes[z.argmax(axis=1)]
    rows.append(("Logistic regression (argmax)", *metrics(argmax, y)))
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    pri, pwe = p[:, list(classes).index("RI")], p[:, list(classes).index("WEAKEN")]
    shipped = np.where(pri >= 0.25, "RI", np.where(pwe >= 0.25, "WEAKEN", "STEADY"))
    rows.append(("Original corridor fit (LR + threshold 0.25, 110–145 °E)",
                 *metrics(shipped, y)))

    # From-scratch softmax logistic regression: balanced weights, L2 0.001,
    # 1500 full-batch gradient steps (lr 0.5) on standardised features.
    mu, sd = train[FEATURES].mean().values, train[FEATURES].std().values
    xtr = (train[FEATURES].values - mu) / sd
    xte = (test[FEATURES].values - mu) / sd
    cls = ["RI", "STEADY", "WEAKEN"]
    ytr = train["LABEL"].values
    onehot = np.zeros((len(train), 3))
    for i, c in enumerate(cls):
        onehot[:, i] = (ytr == c)
    counts = {c: (ytr == c).sum() for c in cls}
    cw = {c: len(train) / (3 * counts[c]) for c in cls}
    wts = np.array([cw[c] for c in ytr])
    xb = np.c_[np.ones(len(train)), xtr]
    wts_mat = np.zeros((xb.shape[1], 3))
    for _ in range(1500):
        zz = xb @ wts_mat
        zz -= zz.max(axis=1, keepdims=True)
        pp = np.exp(zz)
        pp /= pp.sum(axis=1, keepdims=True)
        grad = xb.T @ ((pp - onehot) * wts[:, None]) / len(train) + 0.001 * wts_mat
        wts_mat -= 0.5 * grad
    zz = np.c_[np.ones(len(test)), xte] @ wts_mat
    numpy_pred = np.array(cls)[zz.argmax(axis=1)]
    rows.append(("From-scratch NumPy logistic regression", *metrics(numpy_pred, y)))

    print(f"test rows {len(test)} ({int((y == 'RI').sum())} RI, {int((y == 'WEAKEN').sum())} WEAKEN)")
    print(f"{'forecast':62s} {'accuracy':>9s} {'RI caught':>10s} {'weakening':>10s}")
    for name, acc, ri, wk in rows:
        print(f"{name:62s} {acc:8.1f}% {ri:9.1f}% {wk:9.1f}%")


if __name__ == "__main__":
    main()
