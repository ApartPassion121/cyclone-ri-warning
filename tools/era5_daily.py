#!/usr/bin/env python3
"""Daily ERA5 environment features at each storm position, and the retrain test.

The conditions panel uses a cell x month climatology, which gives every storm in
the same cell and month the same shear, humidity and CAPE. This tool pulls real
daily values instead: for each labelled report it takes the nearest 0.25-degree
ERA5 cell to that report's own position and averages the 24 hourly values ending
at the report's hour (the trailing 24 h window [t-23h, t], so no future hours
leak into the features) for

    SHEAR_D  = sqrt((u200 - u850)^2 + (v200 - v850)^2)   m/s
    RH700_D  = relative humidity at 700 hPa               %
    CAPE_D   = convective available potential energy      J/kg

Data comes from the public Earthmover Icechunk ERA5 copy on AWS Open Data
(s3://earthmover-icechunk-era5/icechunkV2, us-east-1, anonymous, CC BY 4.0,
hourly 0.25 degree, 1940-01-01 to 2026-06-30), arrays
pressure/temporal/{u,v,r} and single/temporal/cape. Read a chunk of 12 x 12
cells (a 3 x 3 degree tile) for the whole 364-day time chunk per key.

Two domains are supported:

    corridor  5-40 N, 110-145 E (original 13-feature fit)
    wp        5-40 N, 110-180 E (widened west 14-feature fit, cyclic longitude)

Two commands:

  # Rebuild the compact feature table (needs Python 3.12 with icechunk 2.x,
  # zarr 3.x and numcodecs[pcodec]; reads the public bucket, no key):
  python3 tools/era5_daily.py --extract --domain wp --out era5_daily_wp.csv \
      --ib /path/to/ibtracs.since1980.list.v04r01.csv --parts /tmp/era5_parts

  # Retrain and compare the base fit, monthly ERA5 and daily ERA5
  # (needs the repo environment: pandas, scikit-learn, xarray, netCDF4;
  # reads the committed era5_daily_wp.csv and era5_env.json):
  python3 tools/era5_daily.py --retrain --domain wp \
      --ib /path/to/ibtracs.since1980.list.v04r01.csv
  python3 tools/era5_daily.py --retrain --domain corridor \
      --ib /path/to/ibtracs.since1980.list.v04r01.csv

The compact table holds one row per labelled report with columns
SID, TIME, SHEAR_D, RH700_D, CAPE_D. Rows keep every report with a complete
history window; coastal reports without an OISST value are filled with the
training median SST exactly as ri_domain_model.py does. The committed
era5_daily_wp.csv covers the wp domain (29,026 reports) and contains every
labelled corridor report as a subset (21,176).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ri_domain_model as rdm  # noqa: E402

CORRIDOR = {"basins": ["WP"], "lat": (5, 40), "lon": (110, 145)}
CORRIDOR_FEATURES = ["WIND", "PRES", "DWIND_24", "DWIND_12", "DWIND_6",
                     "DPRES_6", "DPRES_24", "LAT", "LON", "DIST2LAND",
                     "MONTH", "SPEED", "SST"]
DAILY = ["SHEAR_D", "RH700_D", "CAPE_D"]
MONTHLY = ["SHEAR", "RH", "CAPE"]
DOMAINS = {
    "corridor": {"box": CORRIDOR, "features": CORRIDOR_FEATURES},
    "wp": {"box": rdm.DOMAINS["wp"], "features": rdm.FEATURES + ["SST"]},
}

# Earthmover Icechunk-ERA5 layout (anonymous public read)
BUCKET, PREFIX, REGION = "earthmover-icechunk-era5", "icechunkV2", "us-east-1"
CHUNK_H = 8736          # 364 days of hourly values per time chunk
T0 = pd.Timestamp("1940-01-01")
LEV_IDX = {200: 9, 700: 3, 850: 2}  # 1000,925,850,700,600,500,400,300,250,200,150,100,50


def domain_rows(ib, domain):
    """Labelled domain rows with history features (same rows as the fit)."""
    box = DOMAINS[domain]["box"]
    feats = DOMAINS[domain]["features"]
    corridor = rdm.add_labels(rdm.load_corridor(ib, box))
    labelled = corridor.dropna(subset=feats[:-1] + ["FUTURE_CHANGE"]).copy()
    return corridor, labelled


def task_table(labelled):
    """One extraction row per labelled report: key (tile, year-chunk) and UTC day."""
    hours = ((labelled["TIME"] - T0).dt.total_seconds() // 3600).astype(np.int64)
    lat_idx = np.rint((90.0 - labelled["LAT"].values) / 0.25).astype(int).clip(0, 720)
    lon_idx = np.rint((labelled["LON"].values % 360) / 0.25).astype(int) % 1440
    return pd.DataFrame({
        "SID": labelled["SID"].values,
        "TIME": labelled["TIME"].dt.strftime("%Y-%m-%d %H:%M:%S").values,
        "LAT_IDX": lat_idx, "LON_IDX": lon_idx,
        "TC": hours // CHUNK_H,
        "TLAT": lat_idx // 12, "TLON": lon_idx // 12,
        "H": hours,   # hours since 1940-01-01 00 UTC
    })


def open_arrays():
    import icechunk
    import zarr
    storage = icechunk.s3_storage(bucket=BUCKET, prefix=PREFIX, region=REGION, anonymous=True)
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")
    g = zarr.open_group(session.store, mode="r")
    p, s = g["pressure/temporal"], g["single/temporal"]
    return {"u": p["u"], "v": p["v"], "r": p["r"], "cape": s["cape"]}


def _part_path(parts, domain, tc, tlat, tlon):
    return os.path.join(parts, domain, f"{tc:02d}_{tlat:02d}_{tlon:03d}.npz")


def _window_means(block, hs, g0, pad, llat, llon):
    """Mean of the 24 hourly values ending at each row's report hour."""
    out = np.full(len(hs), np.nan, dtype=np.float64)
    for i in range(len(hs)):
        local = int(hs[i] - g0 + pad)
        start = local - 23
        if start < 0 or local >= block.shape[0]:
            continue
        slab = block[start:local + 1, llat[i], llon[i]]
        if np.isfinite(slab).any():
            out[i] = np.nanmean(slab)
    return out


def extract(ib, out_path, parts, domain="wp", workers=32, limit=0, force=False):
    """Pull daily ERA5 features at each labelled report and write the compact table."""
    _, labelled = domain_rows(ib, domain)
    tasks = task_table(labelled)
    domain_parts = os.path.join(parts, domain)
    os.makedirs(domain_parts, exist_ok=True)
    keys = tasks[["TC", "TLAT", "TLON"]].drop_duplicates().values.tolist()
    if not force:
        keys = [k for k in keys if not os.path.exists(_part_path(parts, domain, *k))]
    if limit:
        keys = keys[:limit]
    print(f"domain {domain}  reports {len(tasks)}  keys to do {len(keys)}  workers {workers}", flush=True)
    if keys:
        arrs = open_arrays()
        groups = {tuple(k): g for k, g in tasks.groupby(["TC", "TLAT", "TLON"])}
        t0 = time.time()
        done = 0
        errors = 0

        def work(key):
            tc, tlat, tlon = key
            rows = groups[tuple(key)]
            g0 = tc * CHUNK_H
            g1 = min(g0 + CHUNK_H, 758232)
            la = slice(tlat * 12, min(tlat * 12 + 12, 721))
            lo = slice(tlon * 12, min(tlon * 12 + 12, 1440))
            llat = (rows["LAT_IDX"].values - tlat * 12).astype(int)
            llon = (rows["LON_IDX"].values - tlon * 12).astype(int)
            hs = rows["H"].values.astype(np.int64)
            # Trailing windows of reports in the first 23 hours of a chunk reach
            # into the previous chunk; load those 23 hours only when needed.
            pad = 23 if int(hs.min() - g0) < 23 and g0 >= 23 else 0
            vals = {}
            for name, lev in (("u", 200), ("v", 200), ("u", 850), ("v", 850),
                              ("r", 700), ("cape", None)):
                col = name if lev is None else f"{name}{lev}"
                if lev is None:
                    block = np.asarray(arrs[name][g0:g1, la, lo])
                    pre = (np.asarray(arrs[name][g0 - pad:g0, la, lo])
                           if pad else None)
                else:
                    li = LEV_IDX[lev]
                    block = np.asarray(arrs[name][g0:g1, li, la, lo])
                    pre = (np.asarray(arrs[name][g0 - pad:g0, li, la, lo])
                           if pad else None)
                if pre is not None:
                    block = np.concatenate([pre, block], axis=0)
                vals[col] = _window_means(block, hs, g0, pad, llat, llon)
            shear = np.hypot(vals["u200"] - vals["u850"], vals["v200"] - vals["v850"])
            feats = np.stack([shear, vals["r700"], vals["cape"]], axis=1)
            np.savez(_part_path(parts, domain, tc, tlat, tlon),
                     sid=np.array(rows["SID"].astype(str).tolist()),
                     time=np.array(rows["TIME"].astype(str).tolist()), vals=feats)
            return len(feats), int((~np.isfinite(feats)).sum())

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(work, k): k for k in keys}
            for fut in as_completed(futs):
                try:
                    n, bad = fut.result()
                    if bad:
                        print(f"warning: {bad} NaN values in {futs[fut]}", flush=True)
                except Exception as e:
                    errors += 1
                    print(f"ERROR {futs[fut]}: {type(e).__name__}: {e}", flush=True)
                done += 1
                if done % 100 == 0 or done == len(keys):
                    dt = time.time() - t0
                    rate = done / dt if dt > 0 else 0
                    print(f"{done}/{len(keys)} keys  {dt:.0f}s  {rate:.2f} keys/s  "
                          f"errors {errors}", flush=True)
    # Assemble from every part currently on disk for this domain.
    pieces = []
    if os.path.isdir(domain_parts):
        for fn in sorted(os.listdir(domain_parts)):
            if fn.endswith(".npz"):
                z = np.load(os.path.join(domain_parts, fn), allow_pickle=False)
                pieces.append(pd.DataFrame({"SID": z["sid"].astype(str), "TIME": z["time"].astype(str),
                                            "SHEAR_D": z["vals"][:, 0], "RH700_D": z["vals"][:, 1],
                                            "CAPE_D": z["vals"][:, 2]}))
    if not pieces:
        raise RuntimeError(f"no extraction parts found in {domain_parts}")
    table = pd.concat(pieces, ignore_index=True)
    table = table.merge(tasks[["SID", "TIME"]], on=["SID", "TIME"], how="inner")
    table = table.drop_duplicates(subset=["SID", "TIME"]).sort_values(["SID", "TIME"])
    if len(table) != len(tasks):
        raise RuntimeError(
            f"extraction incomplete for {domain}: {len(table)} of {len(tasks)} reports "
            f"assembled; rerun to fill the missing parts")
    table.to_csv(out_path, index=False)
    print(f"wrote {out_path}: {len(table)} reports, "
          f"{int(table[DAILY].isna().sum().sum())} missing values", flush=True)
    return table


def _metrics(pred, y, proba=None, classes=None):
    out = dict(
        acc=100.0 * float((pred == y).mean()),
        ri_caught=100.0 * float((pred[y == "RI"] == "RI").mean()) if (y == "RI").any() else float("nan"),
        ri_n=int((y == "RI").sum()),
        ri_hit=int(((pred == "RI") & (y == "RI")).sum()),
        wk_caught=100.0 * float((pred[y == "WEAKEN"] == "WEAKEN").mean()) if (y == "WEAKEN").any() else float("nan"),
        wk_n=int((y == "WEAKEN").sum()),
        wk_hit=int(((pred == "WEAKEN") & (y == "WEAKEN")).sum()),
        false_ri=int(((pred == "RI") & (y != "RI")).sum()),
        ri_alarms=int((pred == "RI").sum()),
    )
    if proba is not None and classes is not None:
        idx = np.array([list(classes).index(v) for v in y])
        pv = np.clip(proba[np.arange(len(y)), idx], 1e-9, 1.0)
        ri_i = list(classes).index("RI")
        out["logloss"] = float(-np.mean(np.log(pv)))
        out["brier_ri"] = float(np.mean((proba[:, ri_i] - (y == "RI")) ** 2))
    return out


def attach_monthly(labelled, monthly_path):
    """Attach cell x month ERA5 climatology from era5_env.json (same as notebook)."""
    with open(monthly_path) as f:
        env = json.load(f)
    clat = np.floor(labelled["LAT"].values / 2.5) * 2.5
    clon = np.floor(labelled["LON"].values / 2.5) * 2.5
    months = labelled["MONTH"].astype(int).values
    vals = {k: np.full(len(labelled), np.nan) for k in MONTHLY}
    for i in range(len(labelled)):
        rec = env.get(f"{float(clat[i])},{float(clon[i])},{int(months[i])}")
        if rec:
            for k in MONTHLY:
                if k in rec:
                    vals[k][i] = rec[k]
    for k in MONTHLY:
        labelled[k] = vals[k]
    missing = int(np.isnan(labelled[MONTHLY].values).any(axis=1).sum())
    if missing:
        print(f"monthly ERA5 values missing on {missing} labelled reports")
    return labelled


def retrain(ib, env_path, sst_path, domain="wp", threshold=0.25,
            test_start=2021, test_end=2025, monthly_path=None):
    """Fit base, monthly-era5 and daily-era5 variants on 2000-2020, score 2021-2025."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base_feats = DOMAINS[domain]["features"]
    if not os.path.exists(sst_path):
        os.makedirs(os.path.dirname(os.path.abspath(sst_path)), exist_ok=True)
        print(f"SST file missing; fetching OISST to {sst_path} ...", flush=True)
        rdm.fetch_sst(DOMAINS[domain]["box"], sst_path)
    corridor = rdm.add_labels(rdm.load_corridor(ib, DOMAINS[domain]["box"]))
    labelled = corridor.dropna(subset=base_feats[:-1] + ["FUTURE_CHANGE"]).copy()
    labelled = rdm.attach_sst(labelled, sst_path)
    env = pd.read_csv(env_path)
    env["TIME"] = pd.to_datetime(env["TIME"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    labelled["TIME_STR"] = labelled["TIME"].dt.strftime("%Y-%m-%d %H:%M:%S")
    labelled = labelled.merge(
        env[["SID", "TIME"] + DAILY].rename(columns={"TIME": "TIME_STR"}),
        on=["SID", "TIME_STR"], how="inner")
    labelled = labelled.dropna(subset=base_feats[:-1] + ["FUTURE_CHANGE"])
    monthly_path = monthly_path or os.path.join(ROOT, "era5_env.json")
    if os.path.exists(monthly_path):
        labelled = attach_monthly(labelled, monthly_path)
    sst_fill = float(labelled.loc[labelled["SEASON"] <= 2020, "SST"].median())
    labelled["SST"] = labelled["SST"].fillna(sst_fill)
    train = labelled[labelled["SEASON"] <= 2020].copy()
    test = labelled[(labelled["SEASON"] >= test_start) & (labelled["SEASON"] <= test_end)].copy()
    have = test[DAILY].notna().all(axis=1)
    print(f"{domain} labelled with daily ERA5: {len(labelled)} "
          f"(train {len(train)} 2000-2020, test {len(test)} {test_start}-{test_end}; "
          f"daily values complete on {int(have.sum())}/{len(test)} test reports)")
    print(f"train RI {100 * (train.LABEL == 'RI').mean():.2f}% | "
          f"test RI {100 * (test.LABEL == 'RI').mean():.2f}% "
          f"({int((test.LABEL == 'RI').sum())} RI, {int((test.LABEL == 'WEAKEN').sum())} WEAKEN)")
    daily = labelled.dropna(subset=DAILY).copy()
    daily_train = daily[daily["SEASON"] <= 2020].copy()
    daily_test = daily[(daily["SEASON"] >= test_start) & (daily["SEASON"] <= test_end)].copy()
    print("daily feature means (test): " + "  ".join(
        f"{c} {daily_test[c].mean():.1f} (range {daily_test[c].min():.1f}-{daily_test[c].max():.1f})"
        for c in DAILY))
    for a, b in zip(DAILY, MONTHLY):
        if b in daily.columns and daily[a].notna().any() and daily[b].notna().any():
            print(f"  corr {a}/{b}: {np.corrcoef(daily[a], daily[b])[0, 1]:.2f}")

    variants = [
        ("base", base_feats),
        ("monthly shear+RH", base_feats + ["SHEAR", "RH"]),
        ("monthly CAPE", base_feats + ["CAPE"]),
        ("monthly all three", base_feats + ["SHEAR", "RH", "CAPE"]),
        ("daily shear+RH", base_feats + ["SHEAR_D", "RH700_D"]),
        ("daily CAPE", base_feats + ["CAPE_D"]),
        ("daily all three", base_feats + DAILY),
    ]
    results = {}
    print("\n  variant               RI caught        WEAKEN caught    accuracy  RI false alarms  logloss  Brier RI")
    for name, feats in variants:
        frame = daily if name.startswith("daily") else labelled
        tr = frame[frame["SEASON"] <= 2020].dropna(subset=feats)
        te = frame[(frame["SEASON"] >= test_start) & (frame["SEASON"] <= test_end)].dropna(subset=feats)
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, class_weight="balanced"))
        model.fit(tr[feats], tr["LABEL"])
        proba = model.predict_proba(te[feats])
        classes = list(model.classes_)
        pri, pwe = proba[:, classes.index("RI")], proba[:, classes.index("WEAKEN")]
        pred = np.where(pri >= threshold, "RI", np.where(pwe >= threshold, "WEAKEN", "STEADY"))
        y = te["LABEL"].values
        m = _metrics(pred, y, proba, classes)
        results[name] = m
        print(f"  {name:20s} {m['ri_caught']:5.1f}% ({m['ri_hit']:3d}/{m['ri_n']:3d})  "
              f"{m['wk_caught']:5.1f}% ({m['wk_hit']:3d}/{m['wk_n']:3d})   "
              f"{m['acc']:5.1f}%       {m['false_ri']:4d}          "
              f"{m['logloss']:.3f}    {m['brier_ri']:.3f}")

    # Which daily variables matter in the full daily model? Standardised RI coefficients.
    feats = base_feats + DAILY
    tr = daily_train.dropna(subset=feats)
    te = daily_test.dropna(subset=feats)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(tr[feats], tr["LABEL"])
    coef = model.named_steps["logisticregression"].coef_[list(model.classes_).index("RI")]
    order = np.argsort(-np.abs(coef))
    rank = {feats[idx]: pos + 1 for pos, idx in enumerate(order)}
    print("\n  standardised RI coefficients (full daily model): " + ", ".join(
        f"{f} {coef[i]:+.3f} (rank {rank[f]}/{len(feats)})"
        for i, f in enumerate(feats) if f in DAILY))
    return results


def main():
    ap = argparse.ArgumentParser(description="Daily ERA5 storm-environment features and retrain test.")
    ap.add_argument("--extract", action="store_true", help="pull daily ERA5 into the compact CSV")
    ap.add_argument("--retrain", action="store_true", help="retrain and compare base/monthly/daily features")
    ap.add_argument("--domain", choices=sorted(DOMAINS), default="wp")
    ap.add_argument("--ib", default="ibtracs_since1980.list.v04r01.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--env-table", default=None)
    ap.add_argument("--env-monthly", default=None)
    ap.add_argument("--sst", default=None)
    ap.add_argument("--parts", default="/tmp/era5_parts")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.25)
    args = ap.parse_args()
    if not os.path.exists(args.ib):
        ap.error(f"IBTrACS CSV not found: {args.ib} - pass --ib /path/to/ibtracs.since1980.list.v04r01.csv")
    out = args.out or os.path.join(ROOT, "era5_daily_wp.csv")
    env_table = args.env_table or os.path.join(ROOT, "era5_daily_wp.csv")
    sst = args.sst or "/tmp/sst_wp.nc"
    monthly = args.env_monthly or os.path.join(ROOT, "era5_env.json")
    if args.extract:
        extract(args.ib, out, args.parts, args.domain, args.workers, args.limit, args.force)
    elif args.retrain:
        retrain(args.ib, env_table, sst, args.domain, args.threshold,
                monthly_path=monthly)
    else:
        ap.error("choose --extract or --retrain")


if __name__ == "__main__":
    main()
