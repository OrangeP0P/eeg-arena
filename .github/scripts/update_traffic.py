"""Archive public daily counts on the traffic branch. No checkout or third-party packages."""

import base64
import csv
import io
import json
import os
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

BRANCH = "traffic"
METRICS = ("clones", "views")


def api(path, method="GET", **body):
    url = f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    cmd = ["gh", "api", "--method", method, url]
    if body:
        cmd += ["--input", "-"]
    payload = json.dumps(body).encode() if body else None
    return json.loads(subprocess.check_output(cmd, input=payload))


def history():
    # An empty match means first run. Authentication or network failures must stop the job.
    refs = api(f"git/matching-refs/heads/{BRANCH}")
    parent = next(
        (r["object"]["sha"] for r in refs if r["ref"] == f"refs/heads/{BRANCH}"), None
    )
    if not parent:
        return None, None, {}

    tree = api(f"git/commits/{parent}")["tree"]["sha"]
    saved = api(f"contents/daily.csv?ref={parent}")
    rows = csv.DictReader(io.StringIO(base64.b64decode(saved["content"]).decode()))
    if rows.fieldnames != ["date", *METRICS]:
        raise ValueError("Unexpected daily.csv header")
    days = {}
    for row in rows:
        day = date.fromisoformat(row["date"])
        if day in days:
            raise ValueError(f"Duplicate date in daily.csv: {day}")
        days[day] = {key: int(row[key]) for key in METRICS}
    if not days:
        raise ValueError("Refusing to replace empty traffic history")
    return parent, tree, days


def merge(days, snapshots):
    # GitHub reports rolling windows in UTC. Replace observations by date, never add
    # overlapping window totals. Never infer that an omitted older day is zero.
    for key in METRICS:
        data = snapshots[key]
        if not isinstance(data, list):
            raise ValueError(f"Missing daily {key}")
        for item in data:
            day = date.fromisoformat(item["timestamp"][:10])
            count = item["count"]
            if type(count) is not int or count < 0:
                raise ValueError(f"Invalid {key} count on {day}")
            days.setdefault(day, dict.fromkeys(METRICS, 0))[key] = count
    if not days:
        days[datetime.now(timezone.utc).date()] = dict.fromkeys(METRICS, 0)


def daily_csv(days):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["date", *METRICS])
    for day, counts in sorted(days.items()):
        writer.writerow([day, *(counts[k] for k in METRICS)])
    return output.getvalue()


def badges(days):
    # Match the flat-square README badges and show when our observation window starts.
    start = min(days).isoformat()
    labels = []
    parts = []
    x = 0
    for key, color in zip(METRICS, ("#0969DA", "#8250DF")):
        total = format(sum(d[key] for d in days.values()), ",")
        label = key.title()
        labels.append(f"{label} {total}")
        width = 12 + len(total) * 8
        parts.append(f'''  <g transform="translate({x} 0)">
    <rect width="52" height="20" fill="#555"/>
    <rect x="52" width="{width}" height="20" fill="{color}"/>
    <text x="26" y="14">{label}</text>
    <text x="{52 + width / 2}" y="14">{total}</text>
  </g>''')
        x += 52 + width + 6
    counters = "\n".join(parts)
    title = " · ".join(labels) + f" since {start} (UTC)"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{x + 116}" height="20"
     role="img" aria-label="{title}" font-family="Verdana,DejaVu Sans,sans-serif"
     font-size="11" fill="#fff" text-anchor="middle">
  <title>{title}</title>
  <style>.since {{fill:#57606a}} @media (prefers-color-scheme:dark) {{.since {{fill:#adbac7}}}}</style>
{counters}
  <text x="{x + 58}" y="14" class="since">Since {start}</text>
</svg>
'''


def publish(parent, tree, files):
    entries = [
        {"path": name, "mode": "100644", "type": "blob", "content": text}
        for name, text in files.items()
    ]
    base = {"base_tree": tree} if tree else {}
    updated = api("git/trees", "POST", tree=entries, **base)["sha"]
    if updated == tree:
        print("Traffic unchanged")
        return
    commit = api(
        "git/commits", "POST", tree=updated, parents=[parent] if parent else [],
        message="Update EEG-Arena clone and view counts",
    )["sha"]
    if parent:
        # A concurrent edit must never be overwritten.
        api(f"git/refs/heads/{BRANCH}", "PATCH", sha=commit, force=False)
    else:
        api("git/refs", "POST", ref=f"refs/heads/{BRANCH}", sha=commit)


def main():
    source = Path(os.environ["RUNNER_TEMP"])
    snapshots = {}
    for key in METRICS:
        response = json.loads((source / f"{key}.json").read_bytes())
        snapshots[key] = response[key]
        if not snapshots[key] and response["count"] != 0:
            raise ValueError(f"Empty {key} data with a nonzero total")
    parent, tree, days = history()
    merge(days, snapshots)
    publish(parent, tree, {"daily.csv": daily_csv(days), "traffic.svg": badges(days)})


if __name__ == "__main__":
    main()
