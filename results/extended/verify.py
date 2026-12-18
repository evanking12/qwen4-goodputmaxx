"""Recompute the supplemental panels from the numeric observations without a GPU."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent
ARMS = "PDBAXV"


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def require(ok, error):
    if not ok:
        raise ValueError(error)


def collect():
    groups = defaultdict(list)
    for row in read("requests.csv"):
        key = (row["panel"], row["arm"], row["variant"])
        for field in ("passed", "timely", "input", "cached", "generated", "reasoning", "empty", "error"):
            row[field] = int(row[field])
        for field in ("ms", "start_ms", "decode_ms", "prefill_ms"):
            row[field] = float(row[field])
        first = float(row["first_ms"] or "inf")
        ruler = key[0].startswith("ruler-")
        first_goal, last_goal = (60000, 120000) if ruler else (2000, 10000)
        require(0 < row["ms"] and row["start_ms"] >= 0, (key, "clock"))
        require(0 <= row["cached"] <= row["input"], (key, "cache"))
        require(0 <= row["reasoning"] <= row["generated"] <= 8192, (key, "tokens"))
        require(row["passed"] in (0, 1), (key, "grade"))
        if row["passed"]:
            require(row["finish"] == "stop" and not row["error"] and not row["empty"], (key, "pass"))
            require(0 <= first <= row["ms"] + 1, (key, "first"))
        hit = row["passed"] and first <= first_goal and row["ms"] <= last_goal
        require(row["timely"] == int(hit), (key, "eligibility"))
        groups[key].append(row)

    by_panel = {}
    for (panel, arm, variant), rows in groups.items():
        ids = {r["case_hash"] for r in rows}
        expected = 600 if panel == "dev" else 64 if panel == "pilot" else 40 if panel.startswith("ruler-") else 48
        require(len(rows) == len(ids) == expected, (panel, arm, variant, len(ids)))
        require(by_panel.setdefault(panel, ids) == ids, (panel, "IDs"))
        require(arm in ARMS and variant in ("concise", "low", "native", "budget"), (arm, variant))
    require(by_panel["pilot"] <= by_panel["dev"], "pilot membership")
    for mode in ("serial", "concurrency", "arrival"):
        require(by_panel["load-" + mode] <= by_panel["pilot"], "load membership")
    return groups


def summarize(key, rows):
    panel, arm, variant = key
    loaded = panel.startswith("load-")
    def total(k):
        return sum(r[k] for r in rows)
    def percentile(values):
        return round(quantiles(values, n=100, method="inclusive")[94], 3) if len(values) > 1 else ""
    def middle(values):
        return round(median(values), 3) if values else ""
    first = [float(r["first_ms"]) for r in rows if r["first_ms"]]
    elapsed = [r["ms"] for r in rows]
    active = math.fsum(elapsed)
    span = max(r["start_ms"] + r["ms"] for r in rows) - min(r["start_ms"] for r in rows)
    milliseconds = span if loaded else active
    return dict(panel=panel, arm=arm, variant=variant, n=len(rows), passed=total("passed"),
                timely=total("timely"), seconds=round(milliseconds / 1000, 4),
                rate=round(60000 * total("timely") / milliseconds, 4),
                first_ms=middle(first), first_p95_ms=percentile(first), median_ms=middle(elapsed),
                p95_ms=percentile(elapsed), input=total("input"), cached=total("cached"),
                generated=total("generated"), reasoning=total("reasoning"),
                decode_tps=round(1000 * total("generated") / total("decode_ms"), 3) if total("decode_ms") else "",
                output_tps=round(1000 * total("generated") / milliseconds, 3),
                errors=total("error"), empty=total("empty"), length=sum(r["finish"] == "length" for r in rows))


def expected_groups():
    for arm in ARMS:
        for panel in ("dev", "pilot"):
            yield (panel, arm, "concise")
        if arm in "PA":
            yield ("pilot", arm, "low")
        if arm == "A":
            yield ("pilot", arm, "native")
        if arm in "PDBA":
            for mode in ("serial", "concurrency", "arrival"):
                yield ("load-" + mode, arm, "concise")
    for mode in ("serial", "concurrency", "arrival"):
        yield ("load-" + mode, "A", "budget")
    for arm in "PA":
        for band in (4, 16, 32, 64, 120):
            yield (f"ruler-{band}", arm, "concise")


def main():
    groups = collect()
    require(set(groups) == set(expected_groups()), "incomplete panels")
    for arm in ARMS:
        for mode in ("dev", "pilot"):
            rows = groups[(mode, arm, "concise")]
            require(len({r["task"] for r in rows}) == 4, mode)
    for saved, key in zip(read("summary.csv"), expected_groups(), strict=True):
        got = summarize(key, groups[key])
        require(saved == {k: str(v) for k, v in got.items()}, (key, got))
    print(f"Verified {len(groups)} supplemental groups with {sum(map(len, groups.values())):,} rows.")


if __name__ == "__main__":
    main()
