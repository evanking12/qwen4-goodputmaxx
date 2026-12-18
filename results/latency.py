"""Audit tail latency and earlier budget studies from numerical records only."""
import csv
from collections import defaultdict
from pathlib import Path
import random
from statistics import quantiles

ROOT = Path(__file__).resolve().parent


def read(name, folder=ROOT):
    with (folder / name).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def percentile(ordered, p):
    """Linear interpolation at (n - 1)p, with p in [0, 1]."""
    x = (len(ordered) - 1) * p
    i = int(x)
    return ordered[i] + (x-i) * (ordered[min(i+1,len(ordered)-1)] - ordered[i])


def tails(seconds):
    values = sorted(seconds)
    return tuple(percentile(values, p) for p in (.50,.95,.99,1.0))


def serial_groups(folder=ROOT):
    groups = defaultdict(dict)
    for row in read("measurements.csv",folder):
        groups[row["phase"],row["arm"]][row["case_hash"]] = row
    return groups


def sweep_groups(folder=ROOT):
    groups = defaultdict(dict)
    for row in read("budget_sweeps.csv",folder):
        key = row["study"],int(row["budget"])
        case = row["case_hash"]
        assert case not in groups[key]
        assert int(row["fewrows"]) == int(row["study"] != "prefill_a1")
        assert int(row["cached"]) == 0
        assert int(row["timely"]) == int(row["passed"] == "1" and
            0 < float(row["visible_ms"] or "inf") <= 2000 and float(row["ms"]) <= 10000)
        groups[key][case] = row
    return groups


def paired_tail_interval(control, speed):
    # Exploratory, fixed task mix. Keep the two durations together on every draw.
    rng = random.Random(20261210)
    by_task = defaultdict(list)
    for key, row in sorted(control.items()):
        by_task[row["task"]].append((float(row["ms"])/1000, float(speed[key]["ms"])/1000))
    changes = {95:[],99:[]}
    for _ in range(4000):
        sample = [r for g in by_task.values() for r in rng.choices(g,k=len(g))]
        c,d = (sorted(times) for times in zip(*sample))
        for p,deltas in changes.items():
            deltas.append(percentile(d,p/100)-percentile(c,p/100))
    return {p:tuple(percentile(sorted(deltas),q) for q in (.025,.975))
            for p,deltas in changes.items()}


def check(folder=ROOT):
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    serial = serial_groups(folder)
    c,d = [serial["dev",a] for a in "CD"]
    assert c.keys() == d.keys() and len(c) == 600
    for name,group in (("Uncapped",c),("Speed",d)):
        seconds = [float(r["ms"])/1000 for r in group.values()]
        _,p95,p99,worst = tails(seconds)
        independent = quantiles(seconds,n=100,method="inclusive")
        assert abs(p95-independent[94])<1e-9 and abs(p99-independent[98])<1e-9
        print(f"{name} · p95 {p95:.3f} s, p99 {p99:.3f} s, max {worst:.3f} s")
    both_wrong = [k for k,r in c.items() if r["passed"]==d[k]["passed"]=="0"]
    truncated = [k for k,r in c.items() if r["length"]=="1"]
    for ids,n,times in [(both_wrong,42,[112.08,66.03]),(truncated,4,[84.58,27.48])]:
        assert len(ids)==n
        assert [round(sum(float(arm[k]["ms"]) for k in ids)/1000,2) for arm in (c,d)] == times
    assert sum(int(d[k]["passed"]) for k in truncated)==1
    expected = {
        "lower_partial": {248:(522,522),512:(525,525),768:(524,518),1024:(526,520)},
        "upper": {0:(553,547),1024:(555,548),2048:(554,546),3072:(554,546)},
        "prefill_a1": {0:(58,57)}, "prefill_b1": {0:(59,58)}, "prefill_b2": {0:(59,58)}}
    sweeps = sweep_groups(folder)
    assert len(sweeps)==11 and sum(map(len,sweeps.values()))==4880
    for study,budgets in expected.items():
        reference = sweeps[study,next(iter(budgets))]
        for budget,pair in budgets.items():
            group = sweeps[study,budget]
            assert group.keys()==reference.keys()
            assert all(v["input"]==reference[k]["input"] for k,v in group.items())
            assert len(group)=={"lower_partial":572,"upper":600}.get(study,64)
            assert tuple(sum(int(v[field]) for v in group.values()) for field in ("passed","timely"))==pair
            assert group.keys() <= c.keys()
    for name in ("prefill_b1","prefill_b2"):
        assert sweeps[name,0].keys()==sweeps["prefill_a1",0].keys()
    tools = read("tool_latency.csv", folder)
    assert len(tools)==32
    assert [round(sum(float(r[key]) for r in tools)/len(tools),2)
            for key in ["original_ms","fast_ms"]] == [418.56,350.93]
    kernels = read("kernel_comparison.csv", folder)
    assert {r["group"] for r in kernels} == {"coding","math","tools","concise"}
    for r in kernels:
        assert abs(float(r["candidate_tps"])-float(r["baseline"])-float(r["delta"])) < .0002
    for p,(lo,hi) in paired_tail_interval(c,d).items():
        print(f"Speed minus uncapped p{p} · paired bootstrap 95% interval [{lo:+.3f}, {hi:+.3f}] s")
    print("Verified 4,880 earlier study rows and 42 shared misses.")


if __name__ == "__main__":
    check()
