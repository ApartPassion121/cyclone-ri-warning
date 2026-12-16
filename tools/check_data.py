#!/usr/bin/env python3
"""Small data check for CI.

Loads every JSON file in the repository, checks required keys for the page data,
and checks that wind_frames.json frame arrays match the grid in its header (and
that the pressure header uses the same grid). Standard library only.

    python3 tools/check_data.py
    python3 tools/check_data.py --root /some/checkout

Exit status: 0 when all files load and required keys/header shapes are valid,
1 otherwise. Model sanity is covered by tools/stress_test.py.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TAGS = ("", "_wp", "_east")

WEIGHT_KEYS = ("features", "classes", "scaler_mean", "scaler_scale", "coef", "intercept",
               "warning_threshold", "sst_fill")
STATS_KEYS = ("points", "storms", "ri_pct", "weaken_pct", "land")
HISTORY_KEYS = ("points", "storms", "ri_pct", "weaken_pct")
DEFAULTS_KEYS = ("WIND", "PRES", "DWIND_24", "DWIND_12", "DWIND_6", "DPRES_6", "DPRES_24",
                 "LAT", "DIST2LAND", "MONTH", "SPEED", "SST")
TRACK_KEYS = ("dLat", "dLon", "n")
ERA5_KEYS = ("SHEAR", "RH", "CAPE")
BASELINE_KEYS = ("alarm_rate_pct", "base_rate_pct", "class_mix", "ri_percentiles", "rows",
                 "tolerance_pp", "warning_threshold", "weights_sha256")
SKILL_TOP_KEYS = ("evaluated_on", "test_years", "positive_class", "baseline",
                  "metric_definitions", "reliability_bands_pct", "models")
SKILL_MODEL_KEYS = (
    "id", "domain", "label", "kind", "n", "ri_n", "weaken_n", "ri_observed_pct",
    "weaken_observed_pct", "pr_auc_ri", "pr_auc_weaken", "pr_auc_ri_baseline",
    "pr_auc_weaken_baseline", "brier_ri", "brier_ri_baseline", "brier_skill_ri",
    "brier_weaken", "brier_weaken_baseline", "brier_skill_weaken", "brier_multi",
    "brier_multi_baseline", "brier_skill_multi", "mean_ri_pct", "reliability_ri",
)
EDGE_TOP_KEYS = ("evaluated_on", "test_years", "watch_threshold", "definitions",
                 "domains", "combined")
EDGE_DOMAIN_KEYS = ("label", "threshold", "n", "ri_n", "non_ri_n", "tp", "fp", "fn", "tn",
                    "ri_base_pct", "ri_recall_pct", "false_alarm_rate_pct", "precision_pct",
                    "latitude", "distance_to_land_km", "month")
WIND_HEADER_KEYS = ("generated_utc", "nx", "ny", "lo1", "la1", "dx", "dy", "source", "p")
WIND_P_HEADER_KEYS = ("nx", "ny", "lo1", "la1", "dx", "dy", "source")
WIND_FRAME_KEYS = ("time", "u", "v", "p")
LIVE_TOP_KEYS = ("source", "generated_utc", "storms")
LIVE_STORM_KEYS = ("name", "sid", "basin", "basin_name", "scored", "time_utc", "history",
                   "lat", "lon", "wind_kt", "pres_hpa", "features", "prediction", "track_24h")
LIVE_HISTORY_KEYS = ("time_utc", "lat", "lon", "wind_kt", "pres_hpa")
LIVE_TRACK_KEYS = ("dLat", "dLon", "lat", "lon", "method")
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__"}

# Entry-key requirements for the mapping files (each value is an object record).
MAP_FILES = {"era5_env.json": ERA5_KEYS}
for tag in TAGS:
    MAP_FILES[f"region_stats{tag}.json"] = STATS_KEYS
    MAP_FILES[f"region_history{tag}.json"] = HISTORY_KEYS
    MAP_FILES[f"region_defaults{tag}.json"] = DEFAULTS_KEYS + (("LON",) if tag == "" else ())
    MAP_FILES[f"track_climatology{tag}.json"] = TRACK_KEYS
WEIGHT_FILES = {f"model_weights{tag}.json" for tag in TAGS}
REQUIRED_FILES = ({("tools/stress_baseline.json"), "edge_cases.json", "live_storms.json",
                   "wind_frames.json", "skill_scores.json"} | set(MAP_FILES) | WEIGHT_FILES)


class Report:
    def __init__(self):
        self.errors = []

    def fail(self, where, msg):
        self.errors.append(f"{where}: {msg}")


def need(obj, keys, where, report):
    if not isinstance(obj, dict):
        report.fail(where, "expected an object")
        return False
    missing = [k for k in keys if k not in obj]
    if missing:
        report.fail(where, "missing required keys: " + ", ".join(missing))
        return False
    return True


def need_entries(data, keys, rel, report):
    if not isinstance(data, dict) or not data:
        report.fail(rel, "expected a non-empty object of records")
        return
    for key, row in data.items():
        if not isinstance(row, dict):
            report.fail(f"{rel}[{key}]", "expected an object")
            return
        missing = [k for k in keys if k not in row]
        if missing:
            report.fail(f"{rel}[{key}]", "missing required keys: " + ", ".join(missing))
            return


def check_wind_frames(rel, data, report):
    if not need(data, ("header", "frames"), rel, report):
        return
    header, frames = data["header"], data["frames"]
    if not need(header, WIND_HEADER_KEYS, rel + ".header", report):
        return
    p_header = header["p"]
    if not need(p_header, WIND_P_HEADER_KEYS, rel + ".header.p", report):
        return
    for key in ("nx", "ny", "lo1", "la1", "dx", "dy"):
        if p_header.get(key) != header.get(key):
            report.fail(rel + ".header.p",
                        f"{key}={p_header.get(key)!r} does not match header {key}={header.get(key)!r}")
    nx, ny = header["nx"], header["ny"]
    if not (isinstance(nx, int) and not isinstance(nx, bool) and nx > 0
            and isinstance(ny, int) and not isinstance(ny, bool) and ny > 0):
        report.fail(rel + ".header", "nx and ny must be positive integers")
        return
    if not isinstance(frames, list) or not frames:
        report.fail(rel, "frames must be a non-empty list")
        return
    expected = nx * ny
    for i, frame in enumerate(frames):
        where = f"{rel}.frames[{i}]"
        if not need(frame, WIND_FRAME_KEYS, where, report):
            return
        for field in ("u", "v", "p"):
            arr = frame[field]
            if not isinstance(arr, list) or len(arr) != expected:
                report.fail(where, f"{field} length must match header nx*ny={expected}")
                return


def check_live_storms(rel, data, report):
    if not need(data, LIVE_TOP_KEYS, rel, report):
        return
    storms = data["storms"]
    if not isinstance(storms, list):
        report.fail(rel, "storms must be a list")
        return
    for i, storm in enumerate(storms):
        where = f"{rel}.storms[{i}]"
        if not need(storm, LIVE_STORM_KEYS, where, report):
            return
        history = storm["history"]
        if not isinstance(history, list):
            report.fail(where + ".history", "must be a list")
            return
        for j, row in enumerate(history):
            if not need(row, LIVE_HISTORY_KEYS, f"{where}.history[{j}]", report):
                return
        if not need(storm["track_24h"], LIVE_TRACK_KEYS, where + ".track_24h", report):
            return


def check_skill_scores(rel, data, report):
    if not need(data, SKILL_TOP_KEYS, rel, report):
        return
    models = data["models"]
    if not isinstance(models, list) or not models:
        report.fail(rel, "models must be a non-empty list")
        return
    for i, model in enumerate(models):
        if not need(model, SKILL_MODEL_KEYS, f"{rel}.models[{i}]", report):
            return


def check_edge_cases(rel, data, report):
    if not need(data, EDGE_TOP_KEYS, rel, report):
        return
    domains = data["domains"]
    if not need(domains, ("wp", "east"), rel + ".domains", report):
        return
    for name in ("wp", "east"):
        where = f"{rel}.domains.{name}"
        if not need(domains[name], EDGE_DOMAIN_KEYS, where, report):
            return
        for key in ("latitude", "distance_to_land_km", "month"):
            if not isinstance(domains[name][key], list):
                report.fail(where, f"{key} must be a list")


def validate(rel, data, report):
    if rel == "tools/stress_baseline.json":
        need(data, BASELINE_KEYS, rel, report)
    elif rel in WEIGHT_FILES:
        need(data, WEIGHT_KEYS, rel, report)
    elif rel in MAP_FILES:
        need_entries(data, MAP_FILES[rel], rel, report)
    elif rel == "wind_frames.json":
        check_wind_frames(rel, data, report)
    elif rel == "live_storms.json":
        check_live_storms(rel, data, report)
    elif rel == "skill_scores.json":
        check_skill_scores(rel, data, report)
    elif rel == "edge_cases.json":
        check_edge_cases(rel, data, report)


def json_files(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(".json"):
                found.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    return found


def main():
    ap = argparse.ArgumentParser(description="Load all JSON files and check required keys.")
    ap.add_argument("--root", default=ROOT, help="checkout root (default: repo root)")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    report = Report()
    files = json_files(root)
    loaded = {}
    for rel in files:
        try:
            with open(os.path.join(root, rel), encoding="utf-8") as fh:
                loaded[rel] = json.load(fh)
        except Exception as exc:  # noqa: BLE001 - report any parse error together
            report.fail(rel, f"cannot parse JSON: {exc}")
    present = set(files)
    for rel in sorted(REQUIRED_FILES - present):
        report.fail(rel, "required data file not found")
    for rel in sorted(loaded):
        validate(rel, loaded[rel], report)
    if report.errors:
        for err in report.errors:
            print(f"FAIL: {err}")
        print(f"FAILED: {len(report.errors)} error(s)")
        return 1
    print(f"OK: loaded all {len(loaded)} JSON files; required keys and wind frame/header sizes match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
