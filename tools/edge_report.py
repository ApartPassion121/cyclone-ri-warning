#!/usr/bin/env python3
"""Break down RI recall and false alarm rate by edge case on 2021-25 tests.

    python3 tools/edge_report.py --ib /path/to/ibtracs_since1980.list.v04r01.csv --sst-dir /tmp

Uses the shipped west and east fits and their fixed 2021-25 test rows. The
warning decision is the site's raw-score threshold: RI WATCH fires when the
raw RI score >= 0.25 (calibration does not move the threshold).

Definitions:
  RI recall          = TP / (TP + FN): share of true RI points where RI WATCH fires
  false alarm rate   = FP / (FP + TN): share of non-RI points where RI WATCH fires
  precision          = TP / (TP + FP): share of fired watches that were RI (JSON only)

Breakdowns:
  * latitude: below 5 N (outside the model boxes; scored rows are 0), 5-15,
    15-25, 25-35, 35-40 N. A separate forced-extrapolation count shows what the
    west weights do below 5 N; the site refuses to score there.
  * distance to land (IBTrACS DIST2LAND, km): 0 (over land/inland), 1-100,
    100-300, 300-600, 600+.
  * calendar month, January-December.

Writes edge_cases.json at the repo root and prints markdown tables.
Needs pandas, numpy, scikit-learn, xarray and netCDF4 (same stack as
skill_report.py); uses the same /tmp/sst_wp.nc and /tmp/sst_east.nc caches.
No rows are used to fit anything here.
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ri_domain_model as rdm  # noqa: E402
import calibrate as cal  # noqa: E402

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DOMAIN_LABELS = {"wp": "West 110–180°E", "east": "East 180°E–70°W"}


def stats(df):
    """Recall, false alarm rate and precision for one subset (raw watch)."""
    n = int(len(df))
    if n == 0:
        return {"n": 0, "ri_n": 0, "non_ri_n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                "ri_base_pct": None, "ri_recall_pct": None,
                "false_alarm_rate_pct": None, "precision_pct": None}
    yri = (df["LABEL"].values == "RI")
    fired = df["FIRE"].values.astype(bool)
    ri = int(yri.sum())
    non_ri = n - ri
    tp = int((yri & fired).sum())
    fp = int((~yri & fired).sum())
    return {
        "n": n,
        "ri_n": ri,
        "non_ri_n": non_ri,
        "tp": tp,
        "fp": fp,
        "fn": ri - tp,
        "tn": non_ri - fp,
        "ri_base_pct": round(100.0 * ri / n, 2),
        "ri_recall_pct": round(100.0 * tp / ri, 1) if ri else None,
        "false_alarm_rate_pct": round(100.0 * fp / non_ri, 1) if non_ri else None,
        "precision_pct": round(100.0 * tp / (tp + fp), 1) if (tp + fp) else None,
    }


def build_frame(ib, dom, sst_path, w):
    """Test rows for one domain with labels, raw RI score and watch flag."""
    _, test = cal.build_domain(ib, dom, sst_path)
    test = test.copy()
    raw = cal.raw_probs(w, test)
    test["RI_SCORE"] = raw["RI"]
    test["FIRE"] = raw["RI"] >= float(w.get("warning_threshold", 0.25))
    return test


def below_five_extrapolation(ib, dom, sst_path, w):
    """What each fit would do below 5 N if forced (outside the site's gate).

    Uses build_labelled with latitude -90..40 (same split and shipped sst_fill)
    so rows below 5 N get the normal features, then scores the below-5 N test
    rows with the shipped weights. SST comes from the nearest available grid
    cell (the cached OISST subset starts at 5 N), so this is an extrapolation
    check, not a site prediction. Counts raw rows and storms before feature
    filtering so the small sample is visible.
    """
    _, test, corridor = cal.build_labelled(ib, dom, sst_path, lat=(-90, 40),
                                            sst_fill=w.get("sst_fill"))
    raw_rows = corridor[(corridor.SEASON >= 2021) & (corridor.SEASON <= 2025)
                        & (corridor.LAT < 5)]
    below = test[test.LAT < 5].copy()
    if len(below):
        raw = cal.raw_probs(w, below)
        below["RI_SCORE"] = raw["RI"]
        below["FIRE"] = raw["RI"] >= float(w.get("warning_threshold", 0.25))
    out = stats(below)
    out.update({
        "storm_n": int(below.SID.nunique()) if len(below) else 0,
        "raw_row_n": int(len(raw_rows)),
        "raw_storm_n": int(raw_rows.SID.nunique()),
        "lat_min": round(float(below.LAT.min()), 1) if len(below) else None,
        "lat_max": round(float(below.LAT.max()), 1) if len(below) else None,
        "score_min": round(float(below.RI_SCORE.min()), 2) if len(below) else None,
        "score_max": round(float(below.RI_SCORE.max()), 2) if len(below) else None,
        "months": {MONTHS[int(m) - 1]: int(c)
                   for m, c in below.MONTH.value_counts().sort_index().items()}
        if len(below) else {},
    })
    return out


def check_watch_summary(dom, w, s):
    """Fail loudly if recomputed watch fields drift from calibration.test.watch."""
    watch = w.get("calibration", {}).get("test", {}).get("watch")
    if not watch:
        return
    got = (s["ri_recall_pct"], s["precision_pct"], s["tp"] + s["fp"])
    exp = (round(float(watch["caught_pct"]), 1),
           round(float(watch["precision_pct"]), 1), int(watch["fired"]))
    if got != exp:
        raise SystemExit(f"{dom}: recomputed watch fields {got} != calibration.test.watch {exp}; "
                         "rerun calibrate.py or skill_report.py --write-weights")
    if abs(float(watch.get("threshold", w.get("warning_threshold", 0.25)))
           - float(w.get("warning_threshold", 0.25))) > 1e-12:
        raise SystemExit(f"{dom}: watch.threshold differs from warning_threshold")


def latitude_rows(df, extrap):
    bands = [
        ("lt5", "Below 5°N", None),
        ("5_15", "5–15°N", (5, 15)),
        ("15_25", "15–25°N", (15, 25)),
        ("25_35", "25–35°N", (25, 35)),
        ("35_40", "35–40°N", (35, 40.0001)),
    ]
    out = []
    for key, label, bounds in bands:
        if bounds is None:
            sub = df[df.LAT < 5]
        else:
            sub = df[(df.LAT >= bounds[0]) & (df.LAT < bounds[1])]
        entry = {"key": key, "label": label, **stats(sub)}
        if key == "lt5":
            entry["extrapolation"] = extrap
        out.append(entry)
    return out


def distance_rows(df):
    bands = [
        ("0", "0 km (over land/inland)", df.DIST2LAND == 0),
        ("1_100", "1–100 km", (df.DIST2LAND > 0) & (df.DIST2LAND <= 100)),
        ("100_300", "100–300 km", (df.DIST2LAND > 100) & (df.DIST2LAND <= 300)),
        ("300_600", "300–600 km", (df.DIST2LAND > 300) & (df.DIST2LAND <= 600)),
        ("600_plus", "600+ km", df.DIST2LAND > 600),
    ]
    return [{"key": key, "label": label, **stats(df[mask])} for key, label, mask in bands]


def month_rows(df):
    return [{"month": m, "key": f"{m:02d}", "label": MONTHS[m - 1], **stats(df[df.MONTH == m])}
            for m in range(1, 13)]


def fmt_rate(value):
    return "—" if value is None else f"{value:.1f}%"


def md_tables(domains):
    """Markdown tables matching the README scoreboard layout."""
    lines = []
    for title, key in (("Latitude bands", "latitude"),
                       ("Distance to land (km)", "distance_to_land_km"),
                       ("Month", "month")):
        lines.append(f"\n### {title}\n")
        first = "Month" if key == "month" else "Band"
        lines.append(f"| {first} | West n (RI) | West recall | West false alarm rate | "
                     "East n (RI) | East recall | East false alarm rate |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        west = domains["wp"][key]
        east = domains["east"][key]
        for wrow, erow in zip(west, east):
            def cells(row):
                ext = row.get("extrapolation")
                if row["n"] == 0 and ext and ext.get("n"):
                    return (f"0 scored ({ext['n']} forced, {ext['ri_n']} RI)",
                            "—", "100.0% forced" if ext.get("false_alarm_rate_pct") == 100.0
                            else f"{fmt_rate(ext.get('false_alarm_rate_pct'))} forced")
                if row["n"] == 0:
                    return ("0", "—", "—")
                return (f"{row['n']:,} ({row['ri_n']})",
                        fmt_rate(row["ri_recall_pct"]),
                        fmt_rate(row["false_alarm_rate_pct"]))
            wc, ec = cells(wrow), cells(erow)
            lines.append(f"| {wrow['label']} | {wc[0]} | {wc[1]} | {wc[2]} | "
                         f"{ec[0]} | {ec[1]} | {ec[2]} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="RI recall and false alarm rate by edge-case band (2021-25 tests).")
    ap.add_argument("--ib", default="ibtracs_since1980.list.v04r01.csv",
                    help="IBTrACS CSV (the since1980 export is enough)")
    ap.add_argument("--sst-dir", default="/tmp",
                    help="folder holding sst_wp.nc and sst_east.nc (default /tmp)")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "edge_cases.json"))
    args = ap.parse_args()
    if not os.path.exists(args.ib):
        ap.error(f"IBTrACS CSV not found: {args.ib} — pass --ib /path/to/ibtracs.since1980.list.v04r01.csv")
    sst = {d: os.path.join(args.sst_dir, f"sst_{d}.nc") for d in ("wp", "east")}
    for d, path in sst.items():
        if not os.path.exists(path):
            ap.error(f"SST cache missing: {path} — pass --sst-dir or run calibrate.py once")

    domains = {}
    all_frames = []
    thresholds = {}
    for dom in ("wp", "east"):
        w = json.load(open(os.path.join(ROOT, f"model_weights_{dom}.json")))
        thresholds[dom] = float(w.get("warning_threshold", 0.25))
        df = build_frame(args.ib, dom, sst[dom], w)
        all_frames.append(df[["LAT", "DIST2LAND", "MONTH", "LABEL", "FIRE", "RI_SCORE"]])
        extrap = below_five_extrapolation(args.ib, dom, sst[dom], w)
        domain_stats = stats(df)
        check_watch_summary(dom, w, domain_stats)
        domains[dom] = {
            "label": DOMAIN_LABELS[dom],
            "threshold": thresholds[dom],
            **domain_stats,
            "latitude": latitude_rows(df, extrap),
            "distance_to_land_km": distance_rows(df),
            "month": month_rows(df),
        }

    combined_df = pd.concat(all_frames, ignore_index=True)
    combined = stats(combined_df)
    report = {
        "evaluated_on": "2021-2025",
        "test_years": [2021, 2025],
        "watch_threshold": thresholds,
        "definitions": {
            "ri_recall": "TP / (TP + FN): share of true RI test points where RI WATCH fired (raw RI score >= threshold)",
            "false_alarm_rate": "FP / (FP + TN): share of non-RI test points where RI WATCH fired",
            "precision": "TP / (TP + FP): share of fired RI watches that were true RI",
            "below_5n": "outside both model boxes; 0 scored test rows. Extrapolation forces the shipped weights on complete 2021-25 test rows below 5°N (sst_fill from the weights); SST is matched to the nearest available grid cell (5°N boundary). Not a site prediction.",
            "distance_to_land": "IBTrACS DIST2LAND in km; 0 = over land/inland",
            "blank_month": "no 2021-25 test rows in that box for that month (unvalidated)",
        },
        "domains": domains,
        "combined": combined,
    }
    with open(args.out_json, "w") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)

    for dom in ("wp", "east"):
        d = domains[dom]
        print(f"{d['label']}: n={d['n']:,} RI={d['ri_n']} recall={fmt_rate(d['ri_recall_pct'])} "
              f"false alarm rate={fmt_rate(d['false_alarm_rate_pct'])} precision={fmt_rate(d['precision_pct'])}")
    print(f"Both boxes: n={combined['n']:,} RI={combined['ri_n']} recall={fmt_rate(combined['ri_recall_pct'])} "
          f"false alarm rate={fmt_rate(combined['false_alarm_rate_pct'])} precision={fmt_rate(combined['precision_pct'])}")
    print(md_tables(domains))
    print(f"\nwrote {os.path.relpath(args.out_json, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
