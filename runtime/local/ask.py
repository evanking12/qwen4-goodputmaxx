"""Stream Strata replies for a single prompt or an interactive terminal chat."""
import argparse
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.request

DEFAULT = ("In three short sentences, explain what the KV cache stores, "
           "why it speeds up decoding, and what happens as context grows.")


DESKTOP_MODEL = "qwen4-35b-a3b-gsq-rco-iq2_s"
LOW_CONCISE_BUDGET = 1024
BRIEF = "\nKeep your private reasoning as short as possible. Follow the original answer instructions exactly."

PRECISION = "\nThink precisely. Follow the original answer instructions exactly."
TERMS = (BRIEF + " Think precisely. In private reasoning, reuse the exact technical terms "
         "and identifiers from the task. Use one term per concept.")
PROFILES = {"speed": BRIEF, "precision": PRECISION, "terms": TERMS, "plain": "",
            "concise": BRIEF, "precise": PRECISION}


def use_brief(http, url, model, effort, override):
    if effort == "off":
        return False
    if override is not None:
        return override
    if model != DESKTOP_MODEL:
        return False
    # Follow the running server even when a different shell launched it.
    try:
        with http.open(url.removesuffix("/v1") + "/metrics", timeout=3) as result:
            engine = json.load(result)["engine"]
        return engine["drafting"] == "dflash2" and engine["mtp_max"] == 6
    except (OSError, ValueError, KeyError, TypeError):
        return False


def instruction(http, url, model, effort, profile, override):
    if effort == "off":
        return ""
    if override is not None or profile == "auto":
        return BRIEF if use_brief(http, url, model, effort, override) else ""
    return PROFILES[profile]


def user_text(prompt, brief):
    # Existing callers may still pass the original boolean switch.
    suffix = (BRIEF if brief else "") if isinstance(brief, bool) else brief
    return prompt + suffix if suffix and not prompt.rstrip().endswith(suffix.strip()) else prompt


def stream_request(http, url, model, prompt, tokens, *, live=False, seed=None, messages=None, temperature=0,
                   reasoning_effort="off", allow_empty_final=False, one_shot=False, reasoning_budget=None):
    body = dict(model=model, messages=messages if messages is not None else [dict(role="user", content=prompt)],
                temperature=temperature, max_tokens=tokens, reasoning_effort=reasoning_effort,
                stream=True, stream_options={"include_usage": True})
    if seed is not None:
        body["seed"] = seed
    if reasoning_budget is not None:
        if reasoning_effort == "off" or not 0 < reasoning_budget < tokens:
            raise ValueError("A reasoning budget needs reasoning enabled and room for the answer")
        body["reasoning_budget_tokens"] = reasoning_budget
    if one_shot:
        # Skip the turn checkpoint only for independent requests. Prefix reads still work.
        body["strata_checkpoint"] = False
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    record = dict(client=platform.machine(), request=body, utc=time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), usage={}, timings={})
    chunks, times = [], []
    start = time.perf_counter()
    with http.open(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            for key in ("usage", "timings"):
                if event.get(key):
                    record[key] = event[key]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    record["finish"] = choice["finish_reason"]
                content = choice.get("delta", {}).get("content")
                if content:
                    times.append(round(1000 * (time.perf_counter() - start), 2))
                    chunks.append(content)
                    if live:
                        print(content, end="", flush=True)
        else:
            raise RuntimeError("Strata closed the stream before [DONE].")
    complete_empty = (allow_empty_final and record.get("finish") in ("length", "stop") and
                      "completion_tokens" in record["usage"])
    if not chunks and not complete_empty:
        raise RuntimeError("No visible answer. Check the reasoning setting and output limit.")
    record.update(answer="".join(chunks), ttft_ms=times[0] if times else None, content_chunk_ms=times,
                  elapsed_ms=round(1000 * (time.perf_counter() - start), 2))
    return record


def chat(http, url, model, tokens, reasoning_effort, brief=False, reasoning_budget=None):
    history = []
    print("Qwen is ready. Enter /new to start a fresh thread or /quit to exit.")
    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt == "/quit":
            return
        if prompt == "/new":
            history.clear()
            print("Started a fresh thread.")
            continue
        if not prompt:
            continue
        messages = history + [dict(role="user", content=user_text(prompt, brief))]
        print("Qwen> ", end="", flush=True)
        try:
            record = stream_request(http, url, model, prompt, tokens, live=True, messages=messages,
                                    reasoning_effort=reasoning_effort, reasoning_budget=reasoning_budget)
        except urllib.error.HTTPError as exc:
            print(f"\nHTTP {exc.code}: {exc.read(500).decode(errors='replace')}", file=sys.stderr)
            continue
        except KeyboardInterrupt:
            print()
            return
        history = messages + [dict(role="assistant", content=record["answer"])]
        print()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt", nargs="?")
    cli.add_argument("--chat", action="store_true", help="keep the conversation in this terminal session")
    cli.add_argument("--one-shot", action="store_true", help="skip saving a turn checkpoint for an independent prompt")
    cli.add_argument("--json", action="store_true", help="print one JSON record instead of live text")
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument("--tokens", type=int, default=8192, choices=range(1, 262145), metavar="N",
                     help="Maximum generated tokens, including reasoning (default 8192).")
    cli.add_argument("--reasoning-effort", choices=("off", "low", "medium", "high", "xhigh"), default="low")
    budget = cli.add_mutually_exclusive_group()
    budget.add_argument("--reasoning-budget", type=int, metavar="N",
                        help="Ask Strata to wrap up reasoning after N tokens. Low concise on desktop Qwen4 "
                             "defaults to 1024 when --tokens exceeds 1024. Try 3072 for harder questions.")
    budget.add_argument("--no-reasoning-budget", action="store_true",
                        help="Omit the reasoning limit and keep the total --tokens allowance.")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--profile", choices=("auto", *PROFILES),
                       help="Reasoning instruction for ask/chat. Speed (concise) and precision (precise) match OpenCode, "
                            "terms adds consistent vocabulary (experimental), plain omits the instruction. "
                            "Defaults to QWEN_REASONING_PROFILE or auto. Ignored with reasoning off.")
    modes.add_argument("--concise", action=argparse.BooleanOptionalAction, default=None,
                     help="Request brief reasoning (default for DFlash2 6, ignored with reasoning off).")
    args = cli.parse_args()
    profile = args.profile or ("auto" if args.concise is not None else os.environ.get("QWEN_REASONING_PROFILE", "auto"))
    if profile != "auto" and profile not in PROFILES:
        cli.error("QWEN_REASONING_PROFILE must be auto, speed, concise, precision, precise, terms or plain")
    if args.reasoning_budget is not None and (
            args.reasoning_effort == "off" or not 0 < args.reasoning_budget < args.tokens):
        cli.error("--reasoning-budget needs reasoning enabled and must be positive and below --tokens")
    if args.chat and (args.prompt is not None or args.json or args.one_shot):
        cli.error("--chat uses interactive input, streamed text and turn checkpoints")
    url = f"http://127.0.0.1:{args.port}/v1"
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with http.open(url + "/models", timeout=10) as result:
        model = json.load(result)["data"][0]["id"]
    brief = instruction(http, url, model, args.reasoning_effort, profile, args.concise)
    # Apply the default only at the CLI boundary. Benchmarks and API clients set their own limits.
    if (args.reasoning_budget is None and not args.no_reasoning_budget
            and model == DESKTOP_MODEL and args.reasoning_effort == "low"
            and brief == BRIEF and args.tokens > LOW_CONCISE_BUDGET):
        args.reasoning_budget = LOW_CONCISE_BUDGET
    if args.chat:
        return chat(http, url, model, args.tokens, args.reasoning_effort, brief, args.reasoning_budget)
    prompt = user_text(DEFAULT if args.prompt is None else args.prompt, brief)
    record = stream_request(http, url, model, prompt, args.tokens,
                            live=not args.json, reasoning_effort=args.reasoning_effort, one_shot=args.one_shot,
                            reasoning_budget=args.reasoning_budget)
    times = record["content_chunk_ms"]
    if args.json:
        print(json.dumps(record))
    else:
        t = record["timings"]
        print(f"\n\n{record['client']} · first text {times[0]:.0f} ms · "
              f"total {record['elapsed_ms']/1000:.2f} s · "
              f"{record['usage'].get('completion_tokens', '?')} output tokens")
        if t:
            print(f"Strata · {t.get('cache_n', 0)} cached prompt tokens · "
                  f"prefill {t.get('prompt_per_second') or 'n/a'} tok/s · "
                  f"decode {t.get('predicted_per_second') or 'n/a'} tok/s")
        if record.get("finish") == "length":
            print("Reached output limit. Raise --tokens for a longer reply.", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code}: {exc.read(500).decode(errors='replace')}")
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    except (OSError, urllib.error.URLError) as exc:
        raise SystemExit(f"Could not reach Strata. Check ./qwen status or run ./qwen start. {exc}")
