#!/usr/bin/env python3
"""Fit and attach the chance calibration of the shipped RI fits.

    python tools/calibrate.py --ib /path/to/ibtracs.since1980.list.v04r01.csv
    python tools/calibrate.py --ib ... --dry-run        # report only, write nothing

Why: the logistic regression is trained with balanced class weights, so its
softmax output is a ranking score, not an observed frequency. The mean raw RI
score is about 30% where RI actually happens 3-6% of the time. This script maps
each class score to the frequency with which that score turned into the class.

How the map is fitted, without touching the test years:
  1. The 2000-2020 training rows are split into 5 folds by storm (SID), so no
     storm's score comes from a model that saw it. Each fold is refitted with the
     same pipeline as ri_domain_model.py and scores its held-out storms.
  2. For each class, the out-of-fold scores are binned into 15 equal-count bins;
     isotonic regression (monotone, non-decreasing) is fitted to the bin mean
     score against the observed class frequency in that bin.
  3. The three calibrated values are rescaled to add to 100%.
The 2021-2025 test years (used only to compare this map with a 25-bin version
and a two-parameter sigmoid fit, never to fit the knots) then measure the
result: ECE (mean gap between bar and outcome, in points), Brier score,
precision-recall area (average precision) and Brier skill against the
always-STEADY baseline, printed reliability bands, and what the 0.25 watch
score meant in practice. The shipped weights themselves are NOT changed: the warning
threshold stays a raw-score operating point, so recall and false alarms at 0.25
are identical before and after calibration.

The mapping is written into model_weights_<domain>.json as a `calibration`
block (knots per class + test summary); index.html and update_live.py apply the
same linear interpolation. Rerun this after any retrain of the weights.

Needs pandas, scikit-learn, xarray and netCDF4. The SST subset is cached in /tmp.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ri_domain_model as rdm  # noqa: E402

CLASSES = ["RI", "STEADY", "WEAKEN"]
N_BINS = 15
N_FOLDS = 5


def build_labelled(ib, name, sst_path, lat=None, sst_fill=None):
    """Same rows, labels and SST fill as ri_domain_model.py, split by season.

    lat overrides the domain's latitude box for outside-box checks (e.g.
    (-90, 40) to reach below 5 N). sst_fill reuses the shipped training median
    when given; otherwise it is taken from the current training rows. Returns
    train, test and the labelled corridor before feature dropna.
    """
    dom = rdm.DOMAINS[name]
    if lat is not None:
        dom = {**dom, "lat": lat}
    labelled = rdm.add_labels(rdm.load_corridor(ib, dom))
    complete = labelled.dropna(subset=rdm.FEATURES + ["FUTURE_CHANGE"]).copy()
    complete = rdm.attach_sst(complete, sst_path)
    train = complete[complete.SEASON <= 2020].copy()
    test = complete[(complete.SEASON >= 2021) & (complete.SEASON <= 2025)].copy()
    fill = float(sst_fill) if sst_fill is not None else float(train.SST.median())
    for frame in (train, test):
        frame["SST"] = frame["SST"].fillna(fill)
    return train, test, labelled


def build_domain(ib, name, sst_path):
    """Same rows, labels and SST fill as ri_domain_model.py, split by season."""
    train, test, _ = build_labelled(ib, name, sst_path)
    return train, test


def raw_probs(w, frame):
    x = (frame[w["features"]].to_numpy(float) - np.array(w["scaler_mean"])) / np.array(w["scaler_scale"])
    # np.errstate hides a spurious NumPy 2.0/Accelerate warning on zero products;
    # the finite check below still catches any real numerical failure.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        z = x @ np.array(w["coef"]).T + np.array(w["intercept"])
    if not np.isfinite(z).all():
        raise ValueError("non-finite model logits")
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    return {c: p[:, i] for i, c in enumerate(w["classes"])}


def oof_probs(train, features, classes):
    """Raw scores for every training row from a model that did not see its storm."""
    out = {c: np.zeros(len(train)) for c in classes}
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, va in gkf.split(train, groups=train["SID"].values):
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, class_weight="balanced"))
        model.fit(train.iloc[tr][features], train.iloc[tr]["LABEL"])
        p = model.predict_proba(train.iloc[va][features])
        for i, c in enumerate(model.classes_):
            out[c][va] = p[:, i]
    return out


def fit_knots(score, hit, bins=N_BINS):
    """Isotonic map from score to observed frequency, on equal-count bins."""
    order = np.argsort(score, kind="mergesort")
    xs, ys, ws = [], [], []
    for idx in np.array_split(order, bins):
        xs.append(float(np.mean(score[idx])))
        ys.append(float(np.mean(hit[idx])))
        ws.append(len(idx))
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(xs, ys, sample_weight=ws)
    kx = np.round(iso.X_thresholds_, 4)
    ky = np.round(iso.y_thresholds_, 4)
    # a flat plateau needs only its two ends: linear interpolation is the same line
    keep = [0] + [i for i in range(1, len(kx) - 1) if not (ky[i - 1] == ky[i] == ky[i + 1])] + [len(kx) - 1]
    kx, ky = kx[keep], ky[keep]
    ux, uy = [float(kx[0])], [float(ky[0])]   # rounding can collapse two x's; keep the later y
    for a, b in zip(kx[1:], ky[1:]):
        if a <= ux[-1]:
            uy[-1] = float(b)
        else:
            ux.append(float(a))
            uy.append(float(b))
    return ux, uy


def apply_calibration(classes, raw):
    """Interpolate the exported knots per class, then rescale the three to sum 1."""
    out = {}
    for c in classes:
        k = classes[c]
        out[c] = np.interp(np.clip(raw[c], 0.0, 1.0), k["x"], k["p"])
    total = sum(out[c] for c in classes)
    total = np.where(total > 0, total, 1.0)
    return {c: out[c] / total for c in classes}


def ece(y, p, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        k = idx == b
        if k.any():
            total += k.sum() * abs(float(y[k].mean()) - float(p[k].mean()))
    return float(total / len(y))


def reliability_bins(y, p, edges=(0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 1.01)):
    """Fixed-band reliability table for the RI chance (bands match the README)."""
    hit = (y == "RI").astype(float)
    out = []
    for a, b in zip(edges, edges[1:]):
        k = (p >= a) & (p < b)
        if k.any():
            out.append({"lo_pct": round(a * 100, 1), "hi_pct": round(min(b, 1.0) * 100, 1),
                        "n": int(k.sum()),
                        "mean_predicted_pct": round(float(p[k].mean() * 100), 2),
                        "observed_pct": round(float(hit[k].mean() * 100), 2)})
    return out


def skill_summary(y, raw_te, cal_te):
    """2021-25 test skill fields written into calibration.test.

    PR AUC is average precision for RI; the always-STEADY baseline predicts RI
    probability 0, so its PR AUC and Brier RI both equal the observed RI base
    rate. Kept here so calibrate.py and skill_report.py --write-weights write
    identical fields.
    """
    hit = (y == "RI")
    obs = float(hit.mean())
    brier_raw = float(((raw_te["RI"] - hit) ** 2).mean())
    brier_cal = float(((cal_te["RI"] - hit) ** 2).mean())
    ap_raw = float(average_precision_score(hit.astype(int), raw_te["RI"]))
    ap_cal = float(average_precision_score(hit.astype(int), cal_te["RI"]))
    return {
        "brier_ri": {"raw": round(brier_raw, 4), "calibrated": round(brier_cal, 4),
                     "always_steady": round(obs, 4)},
        "pr_auc_ri": {"raw": round(ap_raw, 4), "calibrated": round(ap_cal, 4),
                      "always_steady": round(obs, 4)},
        "brier_skill_ri": {"raw": round(1.0 - brier_raw / obs, 4),
                           "calibrated": round(1.0 - brier_cal / obs, 4)},
    }


def brier_multi(y, P):
    return float(sum(float(((P[c] - (y == c)) ** 2).mean()) for c in CLASSES))


def fit_domain(ib, name, dry_run):
    wpath = os.path.join(ROOT, f"model_weights_{name}.json")
    w = json.load(open(wpath))
    sst_path = rdm.fetch_sst(rdm.DOMAINS[name], f"/tmp/sst_{name}.nc")
    train, test = build_domain(ib, name, sst_path)
    ytr, yte = train["LABEL"].values, test["LABEL"].values
    print(f"\n== {name}: train {len(train)} ({int((ytr == 'RI').sum())} RI = "
          f"{(ytr == 'RI').mean() * 100:.2f}%) | test {len(test)} "
          f"({int((yte == 'RI').sum())} RI = {(yte == 'RI').mean() * 100:.2f}%)")
    if w.get("n_train") and w["n_train"] != len(train):
        print(f"   note: the shipped file records n_train {w['n_train']}; the current archive gives "
              f"{len(train)}. The mapping is fitted on the current rows, not on the old count.")

    raw_te = raw_probs(w, test)
    oof = oof_probs(train, w["features"], CLASSES)
    classes = {}
    for c in CLASSES:
        x, p = fit_knots(oof[c], (ytr == c).astype(float))
        classes[c] = {"x": x, "p": p}
    cal_te = apply_calibration(classes, raw_te)

    T = float(w.get("warning_threshold", 0.25))
    fired = raw_te["RI"] >= T
    raw_pred = np.where(raw_te["RI"] >= T, "RI",
                        np.where(raw_te["WEAKEN"] >= T, "WEAKEN", "STEADY"))
    caught = float((raw_pred[yte == "RI"] == "RI").mean() * 100.0)
    weaken_caught = float((raw_pred[yte == "WEAKEN"] == "WEAKEN").mean() * 100.0)
    precision = float(np.mean(yte[fired] == "RI") * 100.0) if fired.any() else 0.0

    obs = float((yte == "RI").mean())
    summary = {
        "n": int(len(test)),
        "ri_observed_pct": round(obs * 100, 2),
        "mean_ri_pct": {"raw": round(float(raw_te["RI"].mean() * 100), 2),
                        "calibrated": round(float(cal_te["RI"].mean() * 100), 2)},
        "ece_pp": {c: round(ece((yte == c), cal_te[c]) * 100, 1) for c in CLASSES},
        "ece_pp_raw": {c: round(ece((yte == c), raw_te[c]) * 100, 1) for c in CLASSES},
        **skill_summary(yte, raw_te, cal_te),
        "brier_multi": {"raw": round(brier_multi(yte, raw_te), 4),
                        "calibrated": round(brier_multi(yte, cal_te), 4)},
        "watch": {"threshold": T, "fired": int(fired.sum()), "caught_pct": round(caught, 1),
                  "weaken_caught_pct": round(weaken_caught, 1), "precision_pct": round(precision, 1),
                  "mean_calibrated_ri_pct": round(float(cal_te["RI"][fired].mean() * 100), 1) if fired.any() else None},
    }

    print("   raw scores : mean RI %.2f%% vs observed %.2f%% | ECE RI %.1f pp | Brier RI %.4f | multi %.4f"
          % (summary["mean_ri_pct"]["raw"], summary["ri_observed_pct"], summary["ece_pp_raw"]["RI"],
             summary["brier_ri"]["raw"], summary["brier_multi"]["raw"]))
    print("   calibrated : mean RI %.2f%% vs observed %.2f%% | ECE RI %.1f pp, WEAKEN %.1f, STEADY %.1f | Brier RI %.4f | multi %.4f"
          % (summary["mean_ri_pct"]["calibrated"], summary["ri_observed_pct"], summary["ece_pp"]["RI"],
             summary["ece_pp"]["WEAKEN"], summary["ece_pp"]["STEADY"], summary["brier_ri"]["calibrated"],
             summary["brier_multi"]["calibrated"]))
    print("   watch at raw score >= %.2f: %d fired, caught %.1f%% of RI (WEAKEN %.1f%%), "
          "precision %.1f%% (that share of fired test points became RI), mean calibrated RI among them %.1f%%"
          % (T, summary["watch"]["fired"], caught, weaken_caught, precision,
             summary["watch"]["mean_calibrated_ri_pct"] or 0.0))
    pa = summary["pr_auc_ri"]
    print(f"   PR AUC (RI, average precision): raw {pa['raw']:.4f}, calibrated {pa['calibrated']:.4f}, "
          f"always-STEADY {pa['always_steady']:.4f}")

    print("   reliability of the calibrated RI bar on the test years:")
    for b in reliability_bins(yte, cal_te["RI"]):
        print(f"     bar {b['lo_pct']:4.0f}-{b['hi_pct']:4.0f}%  n={b['n']:4d}  observed RI {b['observed_pct']:5.1f}%"
              f"  mean bar {b['mean_predicted_pct']:5.1f}%")
    print("   knots per class: " + ", ".join(f"{c} {len(classes[c]['x'])}" for c in CLASSES))

    calibration = {
        "method": "isotonic_one_vs_rest_normalised",
        "fitted_on": f"2000-2020 out-of-fold scores, {N_FOLDS}-fold grouped by SID, {N_BINS} quantile bins per class",
        "checked_on": "2021-2025",
        "classes": classes,
        "test": summary,
    }
    w["calibration"] = calibration
    if not dry_run:
        with open(wpath, "w") as fh:
            json.dump(w, fh, indent=1, allow_nan=False)
        print(f"   wrote {os.path.relpath(wpath, ROOT)}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Fit the isotonic chance calibration for the shipped RI fits.")
    ap.add_argument("--ib", default="ibtracs_since1980.list.v04r01.csv",
                    help="IBTrACS CSV (the since1980 export is enough)")
    ap.add_argument("--domains", default="wp,east", help="comma-separated domains in ri_domain_model.DOMAINS")
    ap.add_argument("--dry-run", action="store_true", help="report only; do not rewrite the weights files")
    args = ap.parse_args()
    if not os.path.exists(args.ib):
        ap.error(f"IBTrACS CSV not found: {args.ib} - pass --ib /path/to/ibtracs.since1980.list.v04r01.csv")
    for name in [d.strip() for d in args.domains.split(",") if d.strip()]:
        if name not in rdm.DOMAINS:
            ap.error(f"unknown domain {name}; choose from {sorted(rdm.DOMAINS)}")
        fit_domain(args.ib, name, args.dry_run)


if __name__ == "__main__":
    main()
