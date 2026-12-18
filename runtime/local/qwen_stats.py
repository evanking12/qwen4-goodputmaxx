"""Live desktop Strata inference and hardware counters, read from its local metrics endpoint."""
import argparse
from datetime import datetime
import json
import math
import sys
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8080/metrics"


def fmt(value, digits=0):
    if value is None:
        return "—"
    return f"{value:,.{digits}f}"


def ratio(n, d):
    return n / d if n is not None and d else None


def render(data, recent):
    live, hw = data["live"], data.get("hardware", {})
    time_label = datetime.fromtimestamp(data["time"]).strftime("%H:%M:%S")
    phase = live.get("phase") or live.get("state") or "unknown"
    lines = [f'{time_label}  {data["engine"]["model"]}  |  {phase}  |  queued {live.get("queued", 0)}']
    if live.get("state") != "idle":
        lines.append(f'Current request  ·  prompt read {fmt(live.get("prompt_read"))}  ·  '
                     f'generated {fmt(live.get("generated"))} tokens  ·  '
                     f'decode {fmt(live.get("tok_s"), 1)} tok/s  ·  '
                     f'elapsed {fmt(live.get("elapsed_s"), 1)} s')
    used, total = (ratio(hw.get(k), 2**30) for k in ("gpu_mem_used", "gpu_mem_total"))
    lines.append(f'GPU {fmt(hw.get("gpu_util"))}%  ·  VRAM {fmt(used, 2)}/{fmt(total, 2)} GiB  ·  '
                 f'{fmt(hw.get("gpu_temp"))} °C  ·  {fmt(hw.get("gpu_power"))} W')
    lines += ["", "Recent completed requests, newest first",
              "Started    Prompt  Reused   Out   First* ms  Prefill ms  Decode ms  Decode tok/s"]
    for r in sorted(data.get("requests", []), key=lambda x: x["time"], reverse=True)[:recent]:
        first = r.get("first_engine_token_s")
        started = datetime.fromtimestamp(r["time"]).strftime("%H:%M:%S")
        lines.append(f'{started} {fmt(r.get("prompt_tokens")):>7} {fmt(r.get("reused")):>7} '
                     f'{fmt(r.get("output_tokens")):>5} {fmt(None if first is None else first*1000):>11} '
                     f'{fmt(r.get("prompt_ms")):>11} {fmt(r.get("decode_ms")):>10} '
                     f'{fmt(r.get("decode_tok_s"),1):>13}')
    if not data.get("requests"):
        lines.append("No completed requests in this server session yet.")
    lines.append("* Engine time to first token. Times in the table exclude client and tool waits.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="refresh until Ctrl-C")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between refreshes")
    parser.add_argument("--recent", type=int, default=6, help="number of completed requests to show")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < .2 or not 1 <= args.recent <= 100:
        parser.error("use --interval of at least 0.2 seconds and --recent between 1 and 100")
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        while True:
            try:
                with http.open(URL, timeout=3) as response:
                    screen = render(json.load(response), args.recent)
            except (OSError, ValueError, KeyError) as exc:
                screen = f"Desktop Strata metrics unavailable ({exc})."
                if not args.watch:
                    print(screen, file=sys.stderr)
                    return 1
            if args.watch and sys.stdout.isatty():
                print("\033[H\033[2J", end="")
            print(screen, flush=True)
            if not args.watch:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
