#!/usr/bin/env python3
"""Export per-cell-month RI history for all three fits without retraining.

    python3 tools/export_history.py --ib /path/to/ibtracs_since1980.list.v04r01.csv --sst-dir /tmp

Uses the same 2000-2025 labelled rows and the shipped sst_fill as
tools/ri_domain_model.py / calibrate.build_labelled, and writes
region_history.json (legacy 110-145 E corridor), region_history_wp.json and
region_history_east.json next to it. Each entry is keyed "lat,lon,month" (2.5
degree cell corner and calendar month) with:

    {"points": 120, "storms": 14, "ri_pct": 8.3, "weaken_pct": 14.2}

Only cell-month combinations with at least one labelled report are written.
The per-cell all-season region_stats files are checked against the recomputed
totals. The legacy corridor region_stats.json predates the current archive
snapshot, so it is refreshed from the same rows when it differs; the widened
files must already match and are not rewritten.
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

CORRIDOR_BOX = {"basins": ["WP"], "lat": (5, 40), "lon": (110, 145)}


def corridor_labelled(ib):
    """Same 2000-2025 labelled rows as the original 110-145 E corridor."""
    corridor = rdm.add_labels(rdm.load_corridor(ib, CORRIDOR_BOX))
    labelled = corridor.dropna(subset=rdm.FEATURES + ["FUTURE_CHANGE"]).copy()
    return labelled[labelled.SEASON.between(2000, 2025)]


def export_domain(ib, dom, sst_dir, out_dir):
    tag = "" if dom == "corridor" else f"_{dom}"
    if dom == "corridor":
        labelled = corridor_labelled(ib)
        stats, history = rdm.history_stats(labelled)
        # The legacy corridor stats file predates the current archive snapshot;
        # refresh it with the same rows so month history and region_stats agree.
        with open(os.path.join(ROOT, "region_stats.json"), "w") as fh:
            json.dump(stats, fh, indent=1, allow_nan=False)
        stats_note = "refreshed region_stats.json"
    else:
        wpath = os.path.join(ROOT, f"model_weights_{dom}.json")
        if not os.path.exists(wpath):
            raise SystemExit(f"missing weights: {wpath}")
        sst_path = os.path.join(sst_dir, f"sst_{dom}.nc")
        if not os.path.exists(sst_path):
            raise SystemExit(f"missing SST cache: {sst_path} (use --sst-dir)")
        w = json.load(open(wpath))
        train, test, _ = cal.build_labelled(ib, dom, sst_path, sst_fill=w.get("sst_fill"))
        labelled = pd.concat([train, test], ignore_index=True)
        stats, history = rdm.history_stats(labelled)

        stats_path = os.path.join(ROOT, f"region_stats_{dom}.json")
        if os.path.exists(stats_path):
            old = json.load(open(stats_path))
            if old != stats:
                raise SystemExit(f"{dom}: all-season totals do not match {os.path.basename(stats_path)}; "
                                 "rerun ri_domain_model.py instead of exporting history alone")
        stats_note = f"all-season matches region_stats_{dom}.json"

    defaults_path = os.path.join(ROOT, f"region_defaults{tag}.json")
    if os.path.exists(defaults_path):
        defaults = json.load(open(defaults_path))
        if set(defaults) != set(history):
            print(f"  note: {len(set(defaults) ^ set(history))} cell-month keys differ from "
                  f"{os.path.basename(defaults_path)}")

    out_path = os.path.join(out_dir, f"region_history{tag}.json")
    with open(out_path, "w") as fh:
        json.dump(history, fh, indent=1, allow_nan=False)
    print(f"{dom}: {len(labelled):,} labelled rows · {len(stats)} cells · "
          f"{len(history):,} cell-months -> {os.path.relpath(out_path, ROOT)} "
          f"({stats_note})")


def main():
    ap = argparse.ArgumentParser(description="Export per-cell x month RI history for all three fits.")
    ap.add_argument("--ib", default="ibtracs_since1980.list.v04r01.csv",
                    help="IBTrACS CSV (the since1980 export is enough)")
    ap.add_argument("--sst-dir", default="/tmp",
                    help="folder holding sst_wp.nc and sst_east.nc (default /tmp)")
    ap.add_argument("--domains", default="corridor,wp,east",
                    help="comma-separated domains: corridor, wp, east (default all three)")
    ap.add_argument("--out-dir", default=ROOT, help="output folder (default repo root)")
    args = ap.parse_args()
    if not os.path.exists(args.ib):
        ap.error(f"IBTrACS CSV not found: {args.ib} — pass --ib /path/to/ibtracs_since1980.list.v04r01.csv")
    doms = [d.strip() for d in args.domains.split(",") if d.strip()]
    if not doms:
        ap.error("no domains given")
    for dom in doms:
        if dom not in ("corridor", "wp", "east"):
            ap.error(f"unknown domain {dom}; choose from corridor, east, wp")
    os.makedirs(args.out_dir, exist_ok=True)
    for dom in doms:
        export_domain(args.ib, dom, args.sst_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
