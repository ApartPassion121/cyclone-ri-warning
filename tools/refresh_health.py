#!/usr/bin/env python3
"""Health check for the 6-hourly live-data refresh.

Reads live_storms.json and wind_frames.json at the repo root and checks that each
has a usable update time not older than --max-age-hours (default 8 h, i.e. one
missed 6-hourly run plus a grace window). wind_frames.json uses
header.generated_utc; older copies without it fall back to the last forecast
frame minus 48 h, the same rule the page uses. Exit code 0 means fresh; 1 means
stale, missing, malformed or undated, with a GitHub error annotation and a
markdown table for the step summary / --details-out.

Run by .github/workflows/freshness.yml every hour. It can also be run locally:

    python3 tools/refresh_health.py --max-age-hours 8
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def parse_utc(value):
    """Parse the 'YYYY-MM-DD HH:MM' (or ISO) strings written by update_live.py."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace(' ', 'T')
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def inspect(root, name, kind, now, max_age_h):
    row = {'file': name, 'status': 'fresh', 'ts': None, 'source': '',
           'age_h': None, 'detail': ''}
    path = os.path.join(root, name)
    if not os.path.isfile(path):
        row.update(status='missing', detail='file not found')
        return row
    try:
        with open(path) as fh:
            data = json.load(fh)
    except Exception as e:  # noqa: BLE001 - report any parse error in the check
        row.update(status='invalid', detail=f'cannot parse JSON: {e}')
        return row

    if kind == 'live':
        if not isinstance(data, dict) or not isinstance(data.get('storms'), list):
            row.update(status='invalid', detail='no storms list')
            return row
        ts = parse_utc(data.get('generated_utc'))
        row['source'] = 'generated_utc'
    else:
        frames = data.get('frames') if isinstance(data, dict) else None
        if not isinstance(frames, list) or not frames:
            row.update(status='invalid', detail='no wind frames')
            return row
        times = [parse_utc(f.get('time')) for f in frames if isinstance(f, dict)]
        times = [t for t in times if t is not None]
        if not times:
            row.update(status='invalid', detail='frames have no usable time')
            return row
        latest = max(times)
        header = data.get('header') if isinstance(data.get('header'), dict) else {}
        ts = parse_utc(header.get('generated_utc'))
        row['source'] = 'header.generated_utc'
        if ts is None:
            ts = latest - timedelta(hours=48)
            row['source'] = 'last frame - 48 h'
        if latest < now:
            row.update(status='stale', ts=ts, source=row['source'],
                       age_h=max(0.0, (now - ts).total_seconds() / 3600) if ts else None,
                       detail='newest wind frame is already in the past')
            return row

    if ts is None:
        row.update(status='undated', detail='no usable update time')
        return row
    age_h = (now - ts).total_seconds() / 3600
    row.update(ts=ts, age_h=age_h)
    if age_h > max_age_h:
        row.update(status='stale', detail=f'{age_h:.1f} h old > {max_age_h:g} h limit')
    return row


def age_text(age_h):
    if age_h is None:
        return 'unknown'
    return f'{age_h:.1f} h'


def markdown(rows, now, max_age_h):
    lines = [
        f'## Live data freshness check',
        '',
        f'Checked at {now.strftime("%Y-%m-%d %H:%M")} UTC. '
        f'Limit: {max_age_h:g} h since the last update.',
        '',
        '| file | last update (UTC) | age | status |',
        '| --- | --- | --- | --- |',
    ]
    for r in rows:
        stamp = r['ts'].strftime('%Y-%m-%d %H:%M') if r['ts'] else '—'
        detail = f" — {r['detail']}" if r['detail'] else ''
        lines.append(f"| `{r['file']}` | {stamp} | {age_text(r['age_h'])} | "
                     f"**{r['status'].upper()}**{detail} |")
    lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description='Check age of live_storms.json and wind_frames.json.')
    ap.add_argument('--root', default=ROOT, help='folder holding the two live JSON files')
    ap.add_argument('--max-age-hours', type=float, default=8.0,
                    help='maximum allowed age in hours (default 8)')
    ap.add_argument('--details-out', default=None, help='optional path for a markdown table')
    args = ap.parse_args()
    if args.max_age_hours <= 0:
        ap.error('--max-age-hours must be positive')

    now = datetime.now(timezone.utc)
    rows = [
        inspect(args.root, 'live_storms.json', 'live', now, args.max_age_hours),
        inspect(args.root, 'wind_frames.json', 'wind', now, args.max_age_hours),
    ]
    md = markdown(rows, now, args.max_age_hours)
    bad = [r for r in rows if r['status'] != 'fresh']
    for r in rows:
        stamp = r['ts'].strftime('%Y-%m-%d %H:%M UTC') if r['ts'] else 'no time'
        extra = f" — {r['detail']}" if r['detail'] else ''
        age = f"{r['age_h']:.1f} h old" if r['age_h'] is not None else 'age unknown'
        print(f"{r['file']}: {stamp} ({r['source'] or 'n/a'}) · "
              f"{age} · {r['status'].upper()}{extra}")

    if args.details_out:
        with open(args.details_out, 'w') as fh:
            fh.write(md + '\n')
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a') as fh:
            fh.write(md + '\n')

    if bad:
        msg = '; '.join(
            f"{r['file']} {r['status']} ({r['detail'] or age_text(r['age_h']) + ' old'})"
            for r in bad)
        print(f'::error title=Live data is stale::{msg}')
        return 1
    print(f'Healthy: both files are within the {args.max_age_hours:g} h limit.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
