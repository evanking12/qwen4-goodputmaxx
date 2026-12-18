"""Explore duration tails, paired passes and blank answers without excluding any primary rows."""
import csv
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LONG_ID = "5f04bf03a13a346ba9284917"  # older Speed reached 8,192 twice in series 34


def rate(rows, limit=None):
    times = [float(r["ms"]) for r in rows]
    if limit is not None:
        times = [min(t, limit) for t in times]
    return 60000 * sum(int(r["timely"]) for r in rows) / fsum(times)


def summarize(group):
    with (ROOT / "requests.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["visit"][0] in group]
    for arm in dict.fromkeys(r["visit"][-1] for r in rows):
        data = [r for r in rows if r["visit"][-1] == arm]
        slow = [r for r in data if float(r["ms"]) > 10000]
        filtered = [r for r in data if r["case_hash"] != LONG_ID]
        if len(data) != 1200 or len(filtered) != 1198:
            raise ValueError((group, arm, "wrong ID selection"))
        yield dict(series=group, arm=arm, over_10s=len(slow),
                   seconds_over_10s=round(fsum(float(r["ms"]) for r in slow) / 1000, 3),
                   blank=sum(not r["first_ms"] for r in data),
                   rate=round(rate(data), 4),
                   rate_with_10s_cost_ceiling=round(rate(data, 10000), 4),
                   rate_excluding_one_id=round(rate(filtered), 4))


if __name__ == "__main__":
    import sys
    observations = [r for g in ("12", "34", "56", "78") for r in summarize(g)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(observations[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(observations)
