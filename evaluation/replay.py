"""Rebuild the frozen holdout from pinned sources. Optionally replay on a local server."""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
PREP = HERE / ".data"
SEED = 20261210
BASE = "http://127.0.0.1:8080"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MODELS = {
    "compact": "qwen4-35b-a3b-compact",
    "compact-budget": "qwen4-35b-a3b-compact",
    "daily": "qwen4-35b-a3b-gsq-rco-iq2_s",
}
SUFFIX = "\nKeep your private reasoning as short as possible. Follow the original answer instructions exactly."


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_sources():
    for line in (HERE / "sources.sha256").read_text().splitlines():
        expected, filename = line.split()
        if digest((PREP / filename).read_bytes()) != expected:
            raise ValueError(f"Source checksum mismatch for {filename}")


def evaluator():
    verify_sources()
    sys.path.insert(0, str(PREP / "ifeval-src"))
    os.environ["NLTK_DATA"] = str(PREP / "nltk_data")
    from langdetect import DetectorFactory
    from instruction_following_eval import evaluation_lib
    DetectorFactory.seed = SEED
    return evaluation_lib


def lookup(split, size, i, extra):
    # Five depth bands, five independent tables in each band at each length.
    tag = f"lookup-{split}-{size}-{i:02}"
    rng = random.Random(tag)
    n = (size - 84) // 11
    k = round((n - 1) * (0.02, 0.25, 0.50, 0.75, 0.98)[i % 5])
    values = rng.sample(range(100000, 1000000), n)
    prompt = f"{rng.getrandbits(64):016x} Inventory. Each line is a bin and its access code.\n"
    prompt += "".join(f"{j:03d}:{v}\n" for j,v in enumerate(values))
    prompt += f"@@\nReturn only the six digits for bin {k:03d}."
    if extra < 0:
        raise ValueError(f"Context overflow in {tag}")
    prompt = prompt.replace("@@", "@@" + " x"*extra)
    return dict(id=tag, workload="lookup", prompt=prompt, expected=str(values[k]))


def cases():
    verify_sources()
    source = {name: rows(PREP / (name + ".jsonl")) for name in ("gsm8k","cruxeval")}
    source["ifeval"] = rows(PREP / "ifeval-src/instruction_following_eval/data/input_data.jsonl")
    data = []
    with (HERE / "selection.csv").open() as f:
        for item in csv.DictReader(f):
            key = item["id"]
            group, *fields = key.split("-")
            if group == "lookup":
                case = lookup(fields[0], int(fields[1]), int(fields[2]), int(item["padding"]))
            else:
                r = source[group][int(fields[0])]
                if group == "gsm8k":
                    p = r["question"] + "\nSolve briefly. End with a separate line containing only #### and the final integer, for example #### 42."
                    answer = str(int(r["answer"].rsplit("#### ",1)[1].replace(",","")))
                elif group == "cruxeval":
                    p = r["code"] + "\n\nPredict the return value of f(" + r["input"] + "). Reply only with one Python literal including quotes around strings. No explanation or code fences."
                    answer = r["output"]
                else:
                    p = r["prompt"]
                    answer = {k:r[k] for k in ("key","instruction_id_list","kwargs")}
                case = dict(id=key, workload=group, prompt=p, expected=answer)
            require(case["id"] == key and digest((case["prompt"]+SUFFIX).encode()) == item["prompt_sha256"], key)
            data.append(case)
    require(len(data) == len({x["id"] for x in data}) == 600, "expected 600 unique prompts")
    return data


def grade(case, record, lib):
    text = record["answer"].strip()
    key = case["expected"]
    task = case["workload"]
    if task == "ifeval":
        ex = lib.InputExample(prompt=case["prompt"], **key)
        result = lib.test_instruction_following_strict(ex, {ex.prompt:record["answer"]})
        record["constraints"] = result.follow_instruction_list
        match = result.follow_all_instructions
    elif task == "lookup":
        record["retrieved"] = re.findall(r"(?<!\d)\d{6}(?!\d)", text) == [key]
        match = text == key
    elif task == "gsm8k":
        found = re.fullmatch(r"####\s*([-+]?\d+)",text.splitlines()[-1]) if text else None
        match = bool(found and int(found[1]) == int(key))
    elif task == "cruxeval":
        try:
            got, ref = ast.literal_eval(text), ast.literal_eval(key)
            match = type(got) is type(ref) and got == ref
        except (ValueError,SyntaxError,TypeError,RecursionError):
            match = False
    else:
        raise ValueError(task)
    record["correct"] = bool(match and record["finish"] == "stop")


def make_request(c, arm):
    req = dict(model=MODELS[arm], messages=[{"role":"user","content":c["prompt"]+SUFFIX}],
               temperature=0, seed=SEED, max_tokens=8192, stream=True,
               stream_options={"include_usage":True}, reasoning_effort="low")
    if arm in ("daily", "compact-budget"):
        req["reasoning_budget_tokens"] = 1024
    return req


def request(c, arm):
    req = make_request(c, arm)
    b=json.dumps(req).encode()
    raw=urllib.request.Request(BASE+'/v1/chat/completions',data=b,headers={'Content-Type':'application/json'})
    times=[]; tt_tool=None; chunks=[]; calls={}; first_output=None; last_output=None
    r=dict(id=c.get('id','warmup'),workload=c.get('workload','warmup'),
        arm=arm,request_sha256=digest(b),prompt_sha256=digest(req['messages'][0]['content'].encode()),
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),finish=None,usage={},timings={})
    r['start_ns']=time.time_ns(); st=time.perf_counter()
    def elapsed():return round(1000*(time.perf_counter()-st),3)
    try:
        with HTTP.open(raw,timeout=480) as resp:
            for line in resp:
                if not line.startswith(b'data:'):continue
                value=line[5:].strip()
                if value==b'[DONE]':break
                event=json.loads(value)
                if 'error' in event:raise RuntimeError(str(event['error'])[:500])
                for k in ('timings','usage'):
                    if event.get(k):r[k]=event[k]
                for ch in event.get('choices',[]):
                    if ch.get('finish_reason'):r['finish']=ch['finish_reason']
                    d=ch.get('delta') or {}
                    if any(d.get(field) for field in ('reasoning_content','reasoning','content','tool_calls')):
                        last_output=elapsed()
                        if first_output is None:first_output=last_output
                    if d.get('content'):
                        times.append(elapsed());chunks.append(d['content'])
                    for call in d.get('tool_calls') or []:
                        v=calls.setdefault(call.get('index',0),dict(name='',arguments=''))
                        f=call.get('function',{})
                        if tt_tool is None and (f.get('name') or f.get('arguments')):tt_tool=elapsed()
                        for k in v:v[k]+=f.get(k) or ''
            else: raise ValueError('missing DONE')
        require('completion_tokens' in r['usage'] and 'prompt_tokens' in r['usage'],'incomplete usage')
        require(r['usage']['completion_tokens']<=8192,'exceeded output allowance')
    except urllib.error.HTTPError as e:r['error']=str(e)+' '+e.read(450).decode(errors='replace')
    except Exception as e:r['error']=repr(e)[:500]
    r.update(end_ns=time.time_ns(),elapsed_ms=elapsed(),answer=''.join(chunks),content_chunk_ms=times,
             ttft_ms=times[0] if times else None,tool_ms=tt_tool,calls=list(calls.values()))
    out=r['usage'].get('completion_tokens',0)
    if out>1 and first_output is not None and last_output>first_output:
        r.update(first_out_ms=first_output,last_out_ms=last_output,
                 stream_tpot_ms=(last_output-first_output)/(out-1))
    return r


def score(case, row, lib):
    if "error" in row or not row["answer"].strip():
        row["correct"] = False
    else:
        grade(case, row, lib)
    row["timely"] = bool(row["correct"] and row.get("ttft_ms")
                         and row["ttft_ms"] <= 2000 and row["elapsed_ms"] <= 10000)


def check_launch(arm, engine, expected_version=None):
    """Check the running component before warmup, including automatic Compact placement."""
    if expected_version is not None:
        require(engine.get("version") == expected_version,
                f"Expected engine {expected_version}, got {engine.get('version')}")
    if arm == "compact-budget":
        arm = "compact"
    slots = engine.get("expert_slots_primary", engine.get("vram_experts"))
    require(engine["max_context"] == 131072, "check context")
    require(engine["drafting"] == ("mtp" if arm == "compact" else "dflash2"), "check drafter")
    if arm == "compact" and engine.get("version") in ("0.1.83", "0.1.84"):
        require(isinstance(slots, int) and 0 < slots <= 10240, "check automatic Compact placement")
    else:
        require(slots == 10240, "check startup expert placement")
    if arm == "daily":
        require(engine.get("mtp_max") == 6 and engine.get("kv") == "int8" and
                engine.get("pool_workers") == 2 and engine.get("prefill_cap") == 2048,
                "expected the matched DFlash2 configuration")
    return slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=MODELS)
    parser.add_argument("--expect-version", help="Require this engine version before sending requests")
    parser.add_argument("--out", type=Path, help="New local JSONL file for saved answers and timings")
    opts = parser.parse_args()
    if opts.expect_version and not opts.arm:
        parser.error("--expect-version requires a live replay")
    if bool(opts.arm) != bool(opts.out):
        parser.error("Supply both --arm and --out, or neither to check prompts only")
    data = cases()
    lib = evaluator()
    print("Verified all 600 prompt hashes and loaded the strict grader.")
    if not opts.arm:
        return
    require(not opts.out.exists(), "use a fresh output path")
    with HTTP.open(BASE + "/v1/status", timeout=10) as resp:
        state = json.load(resp)
    require(state["model"] == MODELS[opts.arm] and state["loaded"], "load the matching model first")
    require(state["concurrency"]["serving"] == 1, "use a single serving slot")
    with HTTP.open(BASE + "/metrics", timeout=10) as resp:
        engine = json.load(resp)["engine"]
    slots = check_launch(opts.arm, engine, opts.expect_version)
    print("Engine", engine["version"], "with", slots, "initial GPU expert slots.")
    warm = request({"prompt":"Reply only with OK."}, opts.arm)
    require("error" not in warm, "warmup failed")
    opts.out.parent.mkdir(parents=True,exist_ok=True)
    records = []
    os.umask(0o077)
    with opts.out.open("x") as f:
        for i, case in enumerate(data, 1):
            row = request(case, opts.arm)
            records.append(row)
            print(json.dumps(row), file=f, flush=True)
            if i % 50 == 0:
                print(f"{i}/600 requests captured", flush=True)
    # Keep scoring time outside the arrival schedule.
    for c,r in zip(data,records):
        score(c,r,lib)
    passed = sum(r["correct"] for r in records)
    timely = sum(r["timely"] for r in records)
    elapsed = sum(r["elapsed_ms"] for r in records)/1000
    print(json.dumps(dict(arm=opts.arm, correct=passed, timely=timely, active_s=elapsed,
                          timely_per_minute=60*timely/elapsed, errors=sum("error" in r for r in records),
                          cached=sum(r["timings"].get("cache_n",0) for r in records)), indent=2))


if __name__ == "__main__":
    main()
