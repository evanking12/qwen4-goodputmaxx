"""Check the version study and recompute matched estimates. Standard library only."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import random
from math import fsum
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent
SIX = ("P", "B", "D", "V", "X", "A")
SERIES = {"12": ("D", "B", "A"), "34": SIX, "56": SIX, "78": ("P", "B", "A")}
ORDER = tuple(i + arm for pair, arms in SERIES.items()
              for i in pair for arm in (arms if i == pair[0] else reversed(arms)))
DIRECT = ("VA", "VX", "XA", "VD", "AD", "AP", "VP", "DP", "BP", "BD", "AB")
PAIRS = {"12": ("AD", "BD"), "34": DIRECT, "56": DIRECT, "78": ("AP", "AB", "BP")}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read_table(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def load():
    visits = {v: {} for v in ORDER}
    for r in read_table("requests.csv"):
        label, k = r["visit"], r["case_hash"]
        target = visits[label]
        require(k not in target and len(k) == 24, (label, k))
        for col in ("passed", "timely", "input", "generated", "reasoning", "cached", "error"):
            r[col] = int(r[col])
        for col in ("ms", "decode_ms", "prefill_ms"):
            r[col] = float(r[col])
        first = float(r["first_ms"] or "inf")
        require(r["passed"] in (0, 1) and r["ms"] > 0, (label, k, "invalid row"))
        require(0 <= r["reasoning"] <= r["generated"] <= 8192, (label, k, "length"))
        if r["passed"]:
            require(r["finish"] == "stop" and not r["error"] and 0 < first <= r["ms"], (label, k, "pass"))
        require(r["timely"] == int(r["passed"] and first <= 2000 and r["ms"] <= 10000), (label, k, "deadlines"))
        target[k] = r
    expected = {"gsm8k": 200, "cruxeval": 200, "ifeval": 100, "lookup": 100}
    first = visits["1D"]
    for label, rows in visits.items():
        require(Counter(r["task"] for r in rows.values()) == expected, label)
        require(list(rows) == list(first), (label, "order"))
        require(all(r["task"] == first[k]["task"] for k, r in rows.items()), (label, "task"))
        require(all(r["input"] == first[k]["input"] for k, r in rows.items()), (label, "input"))
    hardware = list(read_table("launches.csv"))
    require([r["visit"] for r in hardware] == list(ORDER), "launch order")
    for meta in hardware:
        label = meta["visit"]
        cohort = label[-1]
        expected_budget = "1024" if cohort in "BDP" or label[0] in "56" else ""
        require(meta["budget"] == expected_budget, (label, "reasoning budget"))
        require(int(meta["ctx"]) == 131072 and meta["kv"] == "int8", (label, "context or KV"))
        require(meta["draft"] == ("mtp" if cohort in "VXA" else "dflash2"), (label, "draft"))
        require(len(meta["engine"]) == 64 and float(meta["gpu_j"]) > 0, (label, "metadata"))
        active = fsum(r["ms"] for r in visits[label].values()) / 1000
        require(active <= float(meta["wall_s"]) + 0.01, (label, "wall time"))
        if cohort in "BDP":
            require((meta["slots"], meta["draft_max"], meta["prefill"], meta["workers"]) ==
                    ("10240", "6", "2048", "2"), (label, "IQ2_S profile"))
        if cohort not in "VD":
            expected_version = "0.1.84" if label[0] in "78" else "0.1.83"
            require(meta["version"] == expected_version, (label, "engine version"))
    for orders, groups in (("123456", ("ABX", "P", "D", "V")), ("78", ("AB", "P"))):
        for group in groups:
            hashes = {r["engine"] for r in hardware
                      if r["visit"][0] in orders and r["visit"][-1] in group}
            require(len(hashes) == 1, (orders, group, "executable"))
    return visits


def summary(rows):
    rows = list(rows)
    def total(col):
        return fsum(r[col] for r in rows) if col.endswith("_ms") else sum(r[col] for r in rows)
    ms = [r["ms"] for r in rows]
    visible = [float(r["first_ms"]) for r in rows if r["first_ms"]]
    p95 = lambda a: quantiles(a, n=100, method="inclusive")[94]
    return dict(n=len(rows), passed=total("passed"), timely=total("timely"),
                active_s=round(fsum(ms) / 1000, 5),
                rate=round(60000 * total("timely") / fsum(ms), 5),
                correct_min=round(60000 * total("passed") / fsum(ms), 5),
                median_ms=round(median(ms), 3), p95_ms=round(p95(ms), 3),
                first_n=len(visible), first_ms=round(median(visible), 3),
                first_p95_ms=round(p95(visible), 3), input=total("input"),
                cached=total("cached"), generated=total("generated"), reasoning=total("reasoning"),
                decode_tps=round(1000 * total("generated") / total("decode_ms"), 3),
                prefill_tps=round(1000 * (total("input") - total("cached")) / total("prefill_ms"), 3),
                output_tps=round(1000 * total("generated") / fsum(ms), 3),
                errors=total("error"), length=sum(r["finish"] == "length" for r in rows))


def summaries(visits):
    combined = [pair + arm for pair, arms in SERIES.items() for arm in arms]
    for label in (*ORDER, *combined):
        rows = [r for i in label[:-1] for r in visits[i + label[-1]].values()]
        for task in ("all", "gsm8k", "cruxeval", "ifeval", "lookup"):
            yield dict(visit=label, task=task, **summary(r for r in rows if task in ("all", r["task"])))


def evaluate(sample):
    # A single sampled ID includes both arms and every visit for that ID.
    h0, h1, t0, t1, p0, p1, n0, n1, d0, d1, n = map(sum, zip(*sample))
    return (h1 * t0 / (h0 * t1), 60000 * (h1 / t1 - h0 / t0), 100 * (p1 - p0) / n,
            n1 * d0 / (n0 * d1), t0 / t1)


def comparison(visits, base, other, orders):
    groups = defaultdict(list)
    gains = losses = faster = both = both_faster = 0
    for key, reference in sorted(visits["1D"].items()):
        pairs = [(visits[i + base][key], visits[i + other][key]) for i in orders]
        def count(col, side):
            return sum(pair[side][col] for pair in pairs)
        groups[reference["task"]].append(tuple(count(col, side)
                                               for col in ("timely", "ms", "passed", "generated", "decode_ms")
                                               for side in (0, 1)) + (len(pairs),))
        for a, b in pairs:
            gains += b["passed"] > a["passed"]
            losses += b["passed"] < a["passed"]
            faster += b["ms"] < a["ms"]
            if a["passed"] and b["passed"]:
                both += 1
                both_faster += b["ms"] < a["ms"]
    point = evaluate([p for group in groups.values() for p in group])
    rng = random.Random(20261210)
    draws = [evaluate([p for group in groups.values() for p in rng.choices(group, k=len(group))])
             for _ in range(4000)]
    result = dict(base=base, other=other, orders=orders, gains=gains, losses=losses, faster=faster,
                  both_correct=both, faster_when_both=both_faster)
    for j, key in enumerate(("ratio", "rate_delta", "accuracy_pp", "decode_ratio", "time_ratio")):
        q = quantiles([d[j] for d in draws], n=1000, method="inclusive")
        result[key] = round(point[j], 5)
        result[key + "_lo"] = round(q[24], 5)
        result[key + "_hi"] = round(q[974], 5)
    return result


def comparisons(visits):
    for group, pairs in PAIRS.items():
        for base, other in pairs:
            for orders in (*group, group):
                yield comparison(visits, base, other, orders)


def verify():
    visits = load()
    for source, calculation in [("summary.csv", summaries), ("paired.csv", comparisons)]:
        for stored, computed in zip(read_table(source), calculation(visits), strict=True):
            require(stored == {k: str(v) for k, v in computed.items()}, (source, computed))
            if stored.get("task") == "all":
                print(stored["visit"], stored["passed"], stored["timely"], stored["rate"], "per active minute")
            if stored.get("orders") in SERIES:
                print(stored["other"], "/", stored["base"], stored["ratio"], "95% interval", stored["ratio_lo"], stored["ratio_hi"])
    print(f"Verified {len(ORDER) * 600:,} observations from {len(ORDER)} launches and 600 distinct IDs.")


if __name__ == "__main__":
    verify()
