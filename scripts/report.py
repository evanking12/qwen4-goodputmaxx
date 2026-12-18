"""Rebuild the measurement tables and embed the report in README.md."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
from latency import read, serial_groups, sweep_groups, tails

LABELS = {
    "A": "Compact", "B": "Packaged IQ2_S", "C": "Tuned uncapped", "D": "Speed", "E": "Deep",
    "A0": "Compact native", "F": "Tuned low alone", "CplainControl": "Tuned low + concise",
}


def table(head, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"
    return "\n".join([line(head), line(["---"]+["---:"]*(len(head)-1)), *map(line,rows)])


def current_tables():
    """Pool both launch orders and show how prefill and decode contributed."""
    requests = read("repeat/requests.csv")
    launches = {r["visit"]: r for r in read("repeat/launches.csv")}
    metrics, breakdown = [], []
    for arm, name in (("A", "Compact v3"), ("B", "Speed · packaged"), ("P", "Speed · custom")):
        visits = ("7" + arm, "8" + arm)
        rows = [r for r in requests if r["visit"] in visits]
        assert len(rows) == 1200
        def total(field):
            return sum(float(r[field]) for r in rows)
        passed, timely = int(total("passed")), int(total("timely"))
        energy = sum(float(launches[v]["gpu_j"]) for v in visits)
        median, p95, *_ = tails(float(r["ms"]) for r in rows)
        metrics.append([name, f"{passed:,} ({passed/len(rows):.2%})", f"{timely:,}",
                        f"**{60000*timely/total('ms'):.2f}**", f"{median:.0f} / {p95:,.0f}",
                        f"{1000*total('generated')/total('decode_ms'):.2f}", f"{energy/passed:.0f}"])
        breakdown.append([name, f"{total('input'):,.0f}", f"{total('generated'):,.0f}",
                          *[f"{total(k)/1000:,.2f}" for k in ("prefill_ms", "decode_ms", "ms")]])
    return (table(["Strata 0.2.34", "Correct / 1,200", "Correct on time", "Goodput / min",
                   "Median / p95 ms", "Decode tok/s", "GPU J/correct"], metrics),
            table(["Setup", "Input tokens", "Generated tokens", "Read s", "Decode s", "Active s"], breakdown))


def benchmarks():
    records = serial_groups()
    stats = {(r["phase"],r["group"],r["arm"]):r for r in read("metrics.csv")}
    head = ["Setup","Correct","On time¹","Read tok/s","Decode tok/s","Correct/min","Goodput","GPU J/correct","p95 s","p99 s"]
    studies = [
        ("Held-out routine · 600","holdout","all","AD"),
        ("Development · 600","dev","all","ABCD"),
        ("LiveCodeBench · 300","code","all","ABCDE"),
        ("LiveCodeBench hard subset · 125","code","hard","ABCDE"),
        ("MATH-500 · 500","math","all","ABCDE"),
        ("BFCL v4 single turn · 300","bfcl","all","ABCD"),
        ("MMLU-Pro strict · 420","mmlu","all","ABCD"),
        ("MMLU-Pro extracted choice · same 420 replies","mmlu-choice","all","ABCD"),
        ("Prompt and profile checks · same 64 development prompts","quick","all",
         ["A0","A","B","C","D","F","CplainControl"]),
    ]
    for title,phase,group,arms in studies:
        rows = []
        for arm in arms:
            m = stats[phase,group,arm]
            data = [r for r in records[phase,arm].values() if group=="all" or r["level"]==group]
            assert len(data)==int(m["n"])
            _,p95,p99,_ = tails(float(r["ms"])/1000 for r in data)
            rates = [f"{float(m[k]):,.0f}" for k in ("prefill_tps","decode_tps")]
            total = sum(float(r["ms"]) for r in data)/60000
            rows.append([LABELS[arm],m["passed"],m["on_time"],*rates,
                         f"{int(m['passed'])/total:.2f}",f"{int(m['on_time'])/total:.2f}",
                         f"{float(m['gpu_joules_per_correct']):,.0f}",f"{p95:.3f}",f"{p99:.3f}"])
        yield "### "+title+"\n\n"+table(head,rows)


def budgets():
    groups = sweep_groups()
    for key,title,choices in [
        ("upper","Earlier 600-question sweep",[0,1024,2048,3072]),
        ("lower_partial","Lower budgets · 572 matched questions",[248,512,768,1024]),
        ("prefill","Few-row prefill · 64 prompts per visit",["a1","b1","b2"]),
    ]:
        rows=[]
        for choice in choices:
            if key=="prefill":
                data = groups["prefill_"+choice,0].values()
                label = {"a1":"Off · A1","b1":"On · B1","b2":"On · B2"}[choice]
            else:
                data = groups[key,choice].values()
                label = f"{choice:,}" if choice else "Uncapped"
            def total(k):
                return sum(float(r[k]) for r in data)
            _,p95,p99,_ = tails(float(r["ms"])/1000 for r in data)
            busy = total("ms")/60000
            rows.append([label,int(total("passed")),int(total("timely")),
                         f"{1000*total('input')/total('prefill_ms'):,.0f}",
                         f"{1000*total('generated')/total('decode_ms'):,.0f}",
                         f"{total('passed')/busy:.2f}", f"{total('timely')/busy:.2f}",
                         f"{p95:.3f}", f"{p99:.3f}",int(total('length'))])
        head = ["Visit" if key=="prefill" else "Budget","Correct","On time¹","Read tok/s",
                "Decode tok/s","Correct/min","Goodput","p95 s","p99 s","Length stops"]
        yield "### "+title+"\n\n"+table(head,rows)


def load():
    events = read("load.csv")
    rows = []
    for mode,label in [("serial","Serial"),("concurrency","4 in flight"),("arrival","0.8 req/s")]:
        for r in sorted(read("load_metrics.csv"),key=lambda r:r["arm"]):
            if r["mode"]!=mode:
                continue
            data = [x for x in events if x["arm"]==r["arm"] and x["mode"]==mode]
            _,p95,p99,_ = tails((int(x["end_ns"])-int(x["submit_ns"]))/1e9 for x in data)
            rows.append([label+" · "+LABELS[r["arm"]],r["passed"],r["timely"],
                         f"{float(r['wall_s']):.2f}", f"{float(r['output_tps']):.1f}",
                         f"{60*int(r['passed'])/float(r['wall_s']):.2f}",f"{float(r['timely_min']):.2f}",
                         f"{p95:.3f}",f"{p99:.3f}"])
    return table(["Traffic and profile","Correct","On time¹","Wall s","Output tok/s",
                  "Correct/min","Goodput","p95 s","p99 s"],rows)


def embed(text, key, body):
    start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    assert text.count(start)==text.count(end)==1
    before, rest = text.split(start)
    return before+start+"\n\n"+body.strip()+"\n\n"+end+rest.split(end)[1]


def generate():
    report_file,readme = ROOT/"docs/report.md", ROOT/"README.md"
    report = report_file.read_text()
    current, breakdown = current_tables()
    for key,value in (("current",current), ("breakdown",breakdown),
                      ("tables","\n\n".join(benchmarks())),
                      ("sweeps","\n\n".join(budgets())), ("load",load())):
        report = embed(report,key,value)
    inline = report.split("\n",1)[1]
    inline = re.sub(r"^##", "###", inline, flags=re.M)
    inline = re.sub(r"^<!-- .*? -->\n", "", inline, flags=re.M)
    def relative(m):
        href=m[1]
        if href.startswith("https://"):
            return m[0]
        target = (report_file.parent/href).resolve().relative_to(ROOT)
        return "]("+target.as_posix()+")"
    inline = re.sub(r"\]\(([^)]+)\)",relative,inline)
    return {report_file: report, readme:embed(readme.read_text(),"report",inline)}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    check = cli.parse_args().check
    for path,contents in generate().items():
        if check:
            if path.read_text()!=contents:
                raise SystemExit("Stale tables or report in "+path.name)
        else:
            path.write_text(contents)
