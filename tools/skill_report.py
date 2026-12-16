#!/usr/bin/env python3
"""Score probabilistic skill on the fixed 2021-25 test years.

    python3 tools/skill_report.py --ib /path/to/ibtracs_since1980.list.v04r01.csv --sst-dir /tmp
    python3 tools/skill_report.py --ib ... --sst-dir /tmp --write-weights

Reports, for RI and (where useful) WEAKEN, precision-recall area (average
precision), Brier score, Brier skill against the always-STEADY baseline, and a
fixed-band reliability curve for RI. Everything uses the same 2000-2020 /
2021-25 split as ri_domain_model.py, calibrate.py and baselines.py.

Models:
  * always-STEADY baseline: predicts STEADY for every point, so RI probability
    is 0; its PR AUC and Brier for RI both equal the observed RI base rate.
  * corridor random forest and from-scratch NumPy logistic regression, fitted
    exactly as in baselines.py;
  * the shipped corridor logistic fit (raw score);
  * the widened west and east fits, raw score and calibrated chance.

Writes skill_scores.json and skill_scoreboard.svg at the repo root by default.
--write-weights also adds the test-year skill summary to calibration.test in
model_weights_wp.json and model_weights_east.json so the page can show it.
Needs pandas, numpy, scikit-learn, xarray and netCDF4 (the same stack as
calibrate.py); test SST files come from /tmp/sst_wp.nc and /tmp/sst_east.nc or
--sst-dir. No test rows are used to fit anything here.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ri_domain_model as rdm  # noqa: E402
import calibrate as cal  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

CLASSES = ["RI", "STEADY", "WEAKEN"]
FEATURES_13 = ["WIND", "PRES", "DWIND_24", "DWIND_12", "DWIND_6", "DPRES_6",
               "DPRES_24", "LAT", "LON", "DIST2LAND", "MONTH", "SPEED", "SST"]
CORRIDOR_BOX = {"basins": ["WP"], "lat": (5, 40), "lon": (110, 145)}
RELIABILITY_BANDS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 1.01)


def raw_probs(w, frame):
    """Multinomial softmax from one exported weights file (same as calibrate.py)."""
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


def calibrated_probs(w, raw):
    classes = {c: w["calibration"]["classes"][c] for c in w["classes"]}
    return cal.apply_calibration(classes, raw)


def baseline_probs(y):
    return {"RI": np.zeros(len(y)), "WEAKEN": np.zeros(len(y)), "STEADY": np.ones(len(y))}


def raw_metrics(y, probs):
    yri = (y == "RI")
    ywk = (y == "WEAKEN")
    out = {
        "n": int(len(y)),
        "ri_n": int(yri.sum()),
        "weaken_n": int(ywk.sum()),
        "ri_observed_pct": float(yri.mean() * 100.0),
        "weaken_observed_pct": float(ywk.mean() * 100.0),
        "ri_base_rate": float(yri.mean()),
        "pr_auc_ri": float(average_precision_score(yri.astype(int), probs["RI"])),
        "pr_auc_weaken": float(average_precision_score(ywk.astype(int), probs["WEAKEN"])),
        "brier_ri": float(np.mean((probs["RI"] - yri.astype(float)) ** 2)),
        "brier_weaken": float(np.mean((probs["WEAKEN"] - ywk.astype(float)) ** 2)),
        "brier_multi": float(sum(np.mean((probs[c] - (y == c).astype(float)) ** 2)
                                 for c in CLASSES)),
        "mean_ri_pct": float(probs["RI"].mean() * 100.0),
        "reliability_ri": cal.reliability_bins(y, probs["RI"], RELIABILITY_BANDS),
    }
    return out


def make_entry(model_id, domain, label, kind, m, base):
    """Round metrics and express Brier scores as skill over always-STEADY."""
    def skill(value, baseline):
        return round(1.0 - value / baseline, 4) if baseline > 0 else 0.0

    return {
        "id": model_id,
        "domain": domain,
        "label": label,
        "kind": kind,
        "n": m["n"],
        "ri_n": m["ri_n"],
        "weaken_n": m["weaken_n"],
        "ri_observed_pct": round(m["ri_observed_pct"], 2),
        "weaken_observed_pct": round(m["weaken_observed_pct"], 2),
        "pr_auc_ri": round(m["pr_auc_ri"], 4),
        "pr_auc_weaken": round(m["pr_auc_weaken"], 4),
        "pr_auc_ri_baseline": round(base["pr_auc_ri"], 4),
        "pr_auc_weaken_baseline": round(base["pr_auc_weaken"], 4),
        "brier_ri": round(m["brier_ri"], 4),
        "brier_ri_baseline": round(base["brier_ri"], 4),
        "brier_skill_ri": skill(m["brier_ri"], base["brier_ri"]),
        "brier_weaken": round(m["brier_weaken"], 4),
        "brier_weaken_baseline": round(base["brier_weaken"], 4),
        "brier_skill_weaken": skill(m["brier_weaken"], base["brier_weaken"]),
        "brier_multi": round(m["brier_multi"], 4),
        "brier_multi_baseline": round(base["brier_multi"], 4),
        "brier_skill_multi": skill(m["brier_multi"], base["brier_multi"]),
        "mean_ri_pct": round(m["mean_ri_pct"], 2),
        "reliability_ri": m["reliability_ri"],
    }


def load_corridor_frames(ib, sst_path):
    corridor = rdm.add_labels(rdm.load_corridor(ib, CORRIDOR_BOX))
    labelled = corridor.dropna(subset=FEATURES_13[:-1] + ["FUTURE_CHANGE"]).copy()
    labelled = rdm.attach_sst(labelled, sst_path)
    train = labelled[labelled["SEASON"] <= 2020].copy()
    test = labelled[(labelled["SEASON"] >= 2021) & (labelled["SEASON"] <= 2025)].copy()
    fill = float(train["SST"].median())
    for frame in (train, test):
        frame["SST"] = frame["SST"].fillna(fill)
    return train, test


def corridor_baselines(train, test):
    """Random forest and from-scratch NumPy LR, matching tools/baselines.py."""
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    rf.fit(train[FEATURES_13], train["LABEL"])
    rp = rf.predict_proba(test[FEATURES_13])
    rf_probs = {c: rp[:, list(rf.classes_).index(c)] for c in rf.classes_}

    ytr = train["LABEL"].values
    mu, sd = train[FEATURES_13].mean().values, train[FEATURES_13].std().values
    xtr = (train[FEATURES_13].values - mu) / sd
    xte = (test[FEATURES_13].values - mu) / sd
    cls = ["RI", "STEADY", "WEAKEN"]
    onehot = np.zeros((len(train), 3))
    for i, c in enumerate(cls):
        onehot[:, i] = (ytr == c)
    counts = {c: (ytr == c).sum() for c in cls}
    cw = {c: len(train) / (3 * counts[c]) for c in cls}
    wts = np.array([cw[c] for c in ytr])
    xb = np.c_[np.ones(len(train)), xtr]
    wmat = np.zeros((xb.shape[1], 3))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for _ in range(1500):
            zz = xb @ wmat
            zz -= zz.max(axis=1, keepdims=True)
            pp = np.exp(zz)
            pp /= pp.sum(axis=1, keepdims=True)
            grad = xb.T @ ((pp - onehot) * wts[:, None]) / len(train) + 0.001 * wmat
            wmat -= 0.5 * grad
        if not np.isfinite(wmat).all():
            raise ValueError("from-scratch logistic regression did not converge")
        zz = np.c_[np.ones(len(test)), xte] @ wmat
    zz -= zz.max(axis=1, keepdims=True)
    pp = np.exp(zz)
    pp /= pp.sum(axis=1, keepdims=True)
    np_probs = {c: pp[:, i] for i, c in enumerate(cls)}
    return rf_probs, np_probs


def pr_points(y, score, max_points=120):
    """Precision-recall points (%) ordered by recall from 0 to 1 for the SVG."""
    precision, recall, _ = precision_recall_curve((y == "RI").astype(int), score)
    rec, prec = recall[::-1], precision[::-1]  # sklearn returns recall descending
    if len(rec) > max_points:
        keep = np.unique(np.linspace(0, len(rec) - 1, max_points).astype(int))
        rec, prec = rec[keep], prec[keep]
    return [(float(r * 100.0), float(p * 100.0)) for r, p in zip(rec, prec)]


def esc(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def svg_panel(parts, left, top, width, height, title, xlabel, ylabel, stats,
              maxval=100, ticks=(0, 25, 50, 75, 100)):
    parts.append(f'<text x="{left + width / 2:.1f}" y="{top - 10}" text-anchor="middle" '
                 f'font-size="11" font-weight="700" fill="#1f2937">{esc(title)}</text>')
    if stats:
        parts.append(f'<text x="{left + width - 4}" y="{top + 14}" text-anchor="end" '
                     f'font-size="9" fill="#4b5563">{esc(stats)}</text>')
    for t in ticks:
        x = left + width * t / maxval
        y = top + height - height * t / maxval
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + height}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + width}" y2="{y:.1f}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + height + 15}" text-anchor="middle" '
                     f'font-size="9" fill="#4b5563">{t}</text>')
        parts.append(f'<text x="{left - 7}" y="{y + 3:.1f}" text-anchor="end" '
                     f'font-size="9" fill="#4b5563">{t}</text>')
    parts.append(f'<rect x="{left}" y="{top}" width="{width}" height="{height}" '
                 f'fill="none" stroke="#9ca3af" stroke-width="1"/>')
    parts.append(f'<text x="{left + width / 2:.1f}" y="{top + height + 32}" text-anchor="middle" '
                 f'font-size="10" fill="#374151">{esc(xlabel)}</text>')
    parts.append(f'<text x="{left - 36}" y="{top + height / 2:.1f}" text-anchor="middle" '
                 f'font-size="10" fill="#374151" transform="rotate(-90 {left - 36} {top + height / 2:.1f})">'
                 f'{esc(ylabel)}</text>')


def make_svg(curves, out_path):
    """Draw three PR panels and three reliability panels (RI, 2021-25 test years)."""
    width, height = 1000, 730
    lefts = [55, 375, 695]
    pw, ph = 260, 205
    top1, top2 = 112, 408
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="skill-title skill-desc">',
        '<title id="skill-title">Skill on the 2021–25 test years: precision–recall and reliability for RI</title>',
        '<desc id="skill-desc">Three columns (corridor raw score, west calibrated chance, east calibrated chance) '
        'with precision–recall curves above and reliability curves below, compared with the always-STEADY baseline.</desc>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="30" y="25" font-size="18" font-weight="700" fill="#111827">'
        'Skill on the 2021–25 test years: precision–recall and reliability for RI</text>',
        '<text x="30" y="45" font-size="11" fill="#4b5563">'
        'Blue: corridor raw logistic score; west and east calibrated RI chance. '
        'Orange: always-STEADY baseline (predicts RI probability 0).</text>',
        '<text x="30" y="62" font-size="11" fill="#4b5563">'
        'PR area = average precision (higher is better); Brier = mean squared error of the RI probability '
        '(lower is better).</text>',
        '<text x="30" y="79" font-size="10" fill="#4b5563">'
        'Reliability points use fixed RI-chance bands 0–1, 1–2, 2–5, 5–10, 10–20, 20–30, 30–100%; '
        'full bins and counts are in skill_scores.json and the README table.</text>',
    ]
    names = [
        ("corridor", "Corridor 110–145 °E", "raw score"),
        ("wp", "West 110–180 °E", "calibrated chance"),
        ("east", "East 180 °E–70 °W", "calibrated chance"),
    ]
    for i, (key, place, kind) in enumerate(names):
        c = curves[key]
        entry = c["entry"]
        left = lefts[i]
        prev = entry["ri_observed_pct"]
        # top: precision-recall
        svg_panel(parts, left, top1, pw, ph, f"{place} · PR (RI)",
                  "Recall (%)", "Precision (%)",
                  f"AP {entry['pr_auc_ri']:.3f} · Brier {entry['brier_ri']:.3f}")
        ybase = top1 + ph - ph * prev / 100.0
        parts.append(f'<line x1="{left}" y1="{ybase:.1f}" x2="{left + pw}" y2="{ybase:.1f}" '
                     f'stroke="#d97706" stroke-width="1.5" stroke-dasharray="5 3"/>')
        pts = []
        for rec, prec in c["pr"]:
            x = left + pw * rec / 100.0
            y = top1 + ph - ph * prec / 100.0
            pts.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#1f77b4" stroke-width="2"/>')
        # bottom: reliability (axis zoomed to each model's range so the curve is readable)
        rel_max, rel_ticks = ((70, (0, 10, 20, 30, 40, 50, 60, 70)) if key == "corridor"
                              else (40, (0, 10, 20, 30, 40)))
        svg_panel(parts, left, top2, pw, ph, f"{place} · reliability (0–{rel_max}%)",
                  "Predicted RI chance (%)", "Observed RI rate (%)", "",
                  maxval=rel_max, ticks=rel_ticks)
        parts.append(f'<line x1="{left}" y1="{top2 + ph}" x2="{left + pw}" y2="{top2}" '
                     f'stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="5 3"/>')
        rel = []
        for b in entry["reliability_ri"]:
            x = left + pw * b["mean_predicted_pct"] / rel_max
            y = top2 + ph - ph * b["observed_pct"] / rel_max
            rel.append((x, y, b))
        if rel:
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in rel)
            parts.append(f'<polyline points="{pts}" fill="none" stroke="#1f77b4" stroke-width="2"/>')
            for x, y, b in rel:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#1f77b4" '
                             f'stroke="#ffffff" stroke-width="0.8"/>')
        # always-STEADY reliability point at (0, observed RI rate)
        bx = left
        by = top2 + ph - ph * prev / rel_max
        parts.append(f'<path d="M {bx:.1f} {by - 4:.1f} L {bx + 4:.1f} {by:.1f} '
                     f'L {bx:.1f} {by + 4:.1f} L {bx - 4:.1f} {by:.1f} Z" '
                     f'fill="#d97706" stroke="#ffffff" stroke-width="0.8"/>')
    parts.append('<text x="30" y="672" font-size="10" fill="#4b5563">'
                 'Dashed orange in PR = always-STEADY baseline at the RI base rate (no ranking skill).</text>')
    parts.append('<text x="30" y="689" font-size="10" fill="#4b5563">'
                 'Dashed grey in reliability = perfect calibration. Orange diamond = always-STEADY at 0% predicted RI chance.</text>')
    parts.append('<text x="30" y="706" font-size="10" fill="#4b5563">'
                 'Reliability axes are zoomed (corridor 0–70%; west/east 0–40%); corridor is the raw score, '
                 'west/east calibrated. Bands: 0–1, 1–2, 2–5, 5–10, 10–20, 20–30, 30–100%.</text>')
    parts.append("</svg>")
    with open(out_path, "w") as fh:
        fh.write("\n".join(parts) + "\n")


def main():
    ap = argparse.ArgumentParser(description="PR AUC, Brier score and reliability curves on 2021-25 test years.")
    ap.add_argument("--ib", default="ibtracs_since1980.list.v04r01.csv",
                    help="IBTrACS CSV (the since1980 export is enough)")
    ap.add_argument("--sst-dir", default="/tmp",
                    help="folder holding sst_wp.nc and sst_east.nc (default /tmp)")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "skill_scores.json"))
    ap.add_argument("--out-svg", default=os.path.join(ROOT, "skill_scoreboard.svg"))
    ap.add_argument("--write-weights", action="store_true",
                    help="also update calibration.test in model_weights_wp.json and model_weights_east.json")
    args = ap.parse_args()
    if not os.path.exists(args.ib):
        ap.error(f"IBTrACS CSV not found: {args.ib} — pass --ib /path/to/ibtracs.since1980.list.v04r01.csv")
    sst = {d: os.path.join(args.sst_dir, f"sst_{d}.nc") for d in ("wp", "east")}
    for d, path in sst.items():
        if not os.path.exists(path):
            ap.error(f"SST cache missing: {path} — pass --sst-dir or run calibrate.py once")

    entries = []
    curves = {}
    weight_sources = {}

    # ---- corridor (13 features, 110-145 E)
    ctrain, ctest = load_corridor_frames(args.ib, sst["wp"])
    cy = ctest["LABEL"].values
    cbase = raw_metrics(cy, baseline_probs(cy))
    cbase_entry = make_entry("corridor_always_steady", "corridor",
                             "Always-STEADY baseline", "baseline", cbase, cbase)
    entries.append(cbase_entry)

    rf_probs, np_probs = corridor_baselines(ctrain, ctest)
    cw = json.load(open(os.path.join(ROOT, "model_weights.json")))
    clr_probs = raw_probs(cw, ctest)
    corridor_models = [
        ("corridor_random_forest", "Random forest (corridor, raw probs)", "model", rf_probs),
        ("corridor_logistic_raw", "Corridor logistic fit (raw score)", "model", clr_probs),
        ("corridor_numpy_logistic", "From-scratch NumPy logistic regression", "model", np_probs),
    ]
    for mid, label, kind, probs in corridor_models:
        m = raw_metrics(cy, probs)
        entries.append(make_entry(mid, "corridor", label, kind, m, cbase))
    curves["corridor"] = {
        "pr": pr_points(cy, clr_probs["RI"]),
        "entry": entries[[e["id"] for e in entries].index("corridor_logistic_raw")],
    }

    # ---- widened west and east fits (14 features, cyclic longitude)
    for dom in ("wp", "east"):
        train, test = cal.build_domain(args.ib, dom, sst[dom])
        y = test["LABEL"].values
        base = raw_metrics(y, baseline_probs(y))
        base_entry = make_entry(f"{dom}_always_steady", dom,
                                "Always-STEADY baseline", "baseline", base, base)
        entries.append(base_entry)
        w = json.load(open(os.path.join(ROOT, f"model_weights_{dom}.json")))
        raw = raw_probs(w, test)
        calp = calibrated_probs(w, raw)
        raw_m = raw_metrics(y, raw)
        cal_m = raw_metrics(y, calp)
        raw_entry = make_entry(f"{dom}_raw", dom, f"{dom.upper()} fit (raw score)",
                               "raw", raw_m, base)
        cal_entry = make_entry(f"{dom}_calibrated", dom, f"{dom.upper()} fit (calibrated chance)",
                               "calibrated", cal_m, base)
        entries.extend([raw_entry, cal_entry])
        curves[dom] = {"pr": pr_points(y, calp["RI"]), "entry": cal_entry}
        weight_sources[dom] = (y, raw, calp)

    # ---- console report
    print("2021-25 test years | PR AUC = average precision (RI); Brier RI lower is better; "
          "Brier skill = 1 - Brier / always-STEADY")
    print(f"{'domain':9s} {'model':42s} {'n':>5s} {'RI':>4s} {'base%':>6s} "
          f"{'PR-AUC':>7s} {'PR-AUC':>7s} {'Brier':>7s} {'BSS':>7s} {'Brier':>7s} {'BSS':>7s}")
    print(f"{'':9s} {'':42s} {'':5s} {'':4s} {'':6s} {'RI':>7s} {'WK':>7s} {'RI':>7s} {'RI':>7s} "
          f"{'multi':>7s} {'multi':>7s}")
    for e in entries:
        print(f"{e['domain']:9s} {e['label']:42s} {e['n']:5d} {e['ri_n']:4d} "
              f"{e['ri_observed_pct']:6.2f} {e['pr_auc_ri']:7.4f} {e['pr_auc_weaken']:7.4f} "
              f"{e['brier_ri']:7.4f} {e['brier_skill_ri']:7.3f} "
              f"{e['brier_multi']:7.4f} {e['brier_skill_multi']:7.3f}")
    print("\nReliability curve for RI (band: mean predicted % -> observed RI %, n):")
    by_id = {e["id"]: e for e in entries}
    for key, e in (("corridor raw", by_id["corridor_logistic_raw"]),
                   ("west calibrated", by_id["wp_calibrated"]),
                   ("east calibrated", by_id["east_calibrated"])):
        print(f"  {key}:")
        for b in e["reliability_ri"]:
            print(f"    {b['lo_pct']:g}-{b['hi_pct']:g}%  {b['mean_predicted_pct']:5.2f}% -> "
                  f"{b['observed_pct']:5.2f}%  n={b['n']}")
        print(f"    always-STEADY: 0.00% -> {e['ri_observed_pct']:5.2f}%  n={e['n']}")

    report = {
        "evaluated_on": "2021-2025",
        "test_years": [2021, 2025],
        "positive_class": "RI",
        "baseline": ("always-STEADY: predicts STEADY for every test point, so predicted RI probability is 0; "
                     "PR AUC RI and Brier RI equal the RI base rate"),
        "metric_definitions": {
            "pr_auc": "average precision: area under the stepwise precision-recall curve; always-STEADY value equals the RI base rate",
            "brier_ri": "mean squared error of the RI probability (lower is better)",
            "brier_skill_ri": "1 - model Brier RI / always-STEADY Brier RI; 0 = baseline, positive = better",
            "brier_multi": "sum over RI/STEADY/WEAKEN of mean squared deviation (same definition as calibration block)",
            "reliability_ri": "fixed RI-chance bands [0,1,2,5,10,20,30,100]%: mean predicted % vs observed RI % and count",
        },
        "reliability_bands_pct": [0, 1, 2, 5, 10, 20, 30, 100],
        "models": entries,
    }
    with open(args.out_json, "w") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
    print(f"\nwrote {os.path.relpath(args.out_json, ROOT)} and {os.path.relpath(args.out_svg, ROOT)}")
    make_svg(curves, args.out_svg)

    if args.write_weights:
        for dom in ("wp", "east"):
            wpath = os.path.join(ROOT, f"model_weights_{dom}.json")
            w = json.load(open(wpath))
            ct = w["calibration"]["test"]
            ct.update(cal.skill_summary(*weight_sources[dom]))
            ct.pop("reliability_ri", None)  # full bins live in skill_scores.json
            with open(wpath, "w") as fh:
                json.dump(w, fh, indent=1, allow_nan=False)
            print(f"updated calibration.test in {os.path.relpath(wpath, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
