"""Inspect the live Strata service and GPU 0 through NVML."""
import argparse
import ctypes as C
import datetime
import json
import os
import re
import urllib.request
from pathlib import Path
from ple import table_pages
from mmap import PAGESIZE

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
BASE = "http://127.0.0.1:8080"
MIB = 1 << 20


class Memory(C.Structure):
    # nvmlMemory_v2_t in cuda/include/nvml.h. Check reserved accounting at runtime.
    _fields_ = [("version", C.c_uint)] + [(k,C.c_ulonglong) for k in ("total","reserved","free","used")]


class Process(C.Structure):
    _fields_ = [("pid", C.c_uint), ("memory", C.c_ulonglong),
                ("gpu_instance", C.c_uint), ("compute_instance", C.c_uint)]


class Monitor:
    def __init__(self, model):
        self.lib = C.CDLL("libnvidia-ml.so.1")
        self.device = C.c_void_p()
        self.call("nvmlInit_v2")
        self.call("nvmlDeviceGetHandleByIndex_v2", 0, C.byref(self.device))
        matches = []
        for pid in self.processes():
            try:
                argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if argv[0].endswith(b"/strata") and b"--serve" in argv and any(model.encode() in a for a in argv):
                    matches.append(pid)
            except (FileNotFoundError,PermissionError):
                continue
        if len(matches)!=1:
            raise RuntimeError("Expected a single live Qwen4 Strata process on GPU 0.")
        self.pid = matches[0]

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned NVML error {status}")

    def processes(self):
        info = (Process*128)()
        n = C.c_uint(len(info))
        self.call("nvmlDeviceGetComputeRunningProcesses_v3",self.device,C.byref(n),info)
        return {x.pid:x.memory for x in info[:n.value]}

    def read(self):
        mem = Memory(C.sizeof(Memory) | (2 << 24))
        self.call("nvmlDeviceGetMemoryInfo_v2",self.device,C.byref(mem))
        engine = self.processes()[self.pid]
        allocated = mem.total - mem.free - mem.reserved
        if mem.used not in (allocated, allocated+mem.reserved) or engine > allocated:
            raise ValueError("Unexpected NVML memory accounting")
        return dict(total=mem.total,free=mem.free,reserved=mem.reserved,strata=engine,
                    other=allocated-engine)


def get(path):
    with HTTP.open(BASE+path,timeout=5) as resp:
        return json.load(resp)


def prepare(parallel):
    """Only an explicit start may load a previously unloaded service."""
    from full_gpu import MODEL

    state = get("/v1/status")
    if state["model"] != MODEL:
        raise ValueError("Unexpected model on port 8080")
    if not state["loaded"]:
        print("Reloading the local Qwen4 engine...", flush=True)
        req = urllib.request.Request(BASE + "/load", data=b"{}", headers={"Content-Type": "application/json"})
        with HTTP.open(req, timeout=190) as response:
            response.read()
        state = get("/v1/status")
    if not state["loaded"] or state["model"] != MODEL or state["concurrency"]["serving"] != parallel:
        raise ValueError(f"Expected the loaded desktop model with {parallel} serving slot(s)")
    return not state["activity"]["in_flight"]


def live_snapshot():
    """Split one NVML measurement using the engine's primary-device cache size."""
    metrics = get("/metrics")
    if metrics["live"]["state"] == "unloaded":
        raise RuntimeError("Model unloaded. Run ./qwen start to preload it")
    engine = metrics["engine"]
    monitor = Monitor(engine["model"])
    try:
        sample = monitor.read()
        pid = monitor.pid
    finally:
        monitor.call("nvmlShutdown")
    cache = engine["expert_cache_primary_mib"]
    mib = {k: v/MIB for k, v in sample.items()}
    if not 0 <= cache <= mib["strata"]:
        raise ValueError("Expert cache size exceeds process memory")
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=pid,
                engine=engine, snapshot_mib=mib, expert_pool_mib=cache,
                other_strata_mib=mib["strata"] - cache)


def ple_mapping(lines, filename):
    """Sum the engine's mapped, resident and locked KiB for just the PLE file."""
    fields = {b"Size:": 0, b"Rss:": 0, b"Locked:": 0}
    active = False
    for line in lines:
        if re.match(rb"^[0-9a-f]+-[0-9a-f]+ ", line):
            active = line.rstrip().endswith(b" " + filename)
        elif active:
            key, *values = line.split()
            if key in fields:
                fields[key] += int(values[0])
    return tuple(fields.values())


def show_ple(pid, flags, *, warm=False):
    if b"--ple-gguf" not in flags:
        return
    filename = flags[flags.index(b"--ple-gguf") + 1]
    mode = flags[flags.index(b"--ple-io") + 1].decode() if b"--ple-io" in flags else "auto"
    try:
        with Path(f"/proc/{pid}/smaps").open("rb") as lines:
            # Linux smaps shows the resolved file, even for a symlinked model directory.
            size, rss, locked = ple_mapping(lines, os.path.realpath(filename))
    except OSError:
        print(f"PLE · {mode} · residency unavailable")
        return
    if not size:
        print(f"PLE · {mode} · no table mapping")
        return
    # The engine's RSS alone misses pages cached after expert transfer.
    try:
        resident, total = table_pages(filename, warm=warm and mode == "ram")
    except OSError:
        print(f"PLE · {mode} · {rss / MIB:.2f} GiB engine RSS · file residency unavailable")
        return
    gib = PAGESIZE / (1 << 30)
    print(f"PLE · {mode} · {resident * gib:.2f}/{total * gib:.2f} GiB resident in system RAM"
          f" · {locked / MIB:.2f} GiB locked")


def tool_policy(pid, *, require_default=False):
    """A tools-capable executable alone cannot confirm the active policy or price."""
    from full_gpu import TOOL_ENV
    try:
        entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError as exc:
        if require_default:
            raise SystemExit("Cannot verify the tool scheduler environment") from exc
        return "tool policy unverified"
    controls = {k.decode(): value.decode(errors="replace") for item in entries
                for k, _, value in [item.partition(b"=")]
                if k.startswith(b"CTX6_") or k in (b"QWEN_CONTEXT_D6", b"QWEN_CONTEXT_CTL")}
    if controls != TOOL_ENV:
        if require_default:
            raise SystemExit("Expected the scaled desktop tool policy and price with no experimental overrides")
        return "tool policy differs from the desktop settings"
    return f"schema + {controls['QWEN_CONTEXT_D6']} CPU · price {controls['CTX6_PRICE']}"


def show_live(prepare_parallel=None):
    try:
        warm = prepare_parallel is not None and prepare(prepare_parallel)
        data = live_snapshot()
    except (OSError, RuntimeError, KeyError, ValueError) as error:
        raise SystemExit(f"Cannot verify Strata GPU usage ({error}).") from error
    e, m = data["engine"], data["snapshot_mib"]
    flags = Path(f"/proc/{data['pid']}/cmdline").read_bytes().split(b"\0")
    elastic = b"--kv-grow" in flags
    if prepare_parallel is not None and elastic and (e["expert_slots_primary"], e["experts"]) != (10240, 10240):
        raise SystemExit("Elastic launch requires 10,240 expert slots on GPU 0. Check free VRAM.")
    placement = "expert slots at launch" if elastic else "experts"
    print(f'{e["model"]} · {BASE}/ · GPU 0 · {e["expert_slots_primary"]:,}/{e["experts"]:,} {placement}')
    print(f'{e["pool_workers"]} CPU workers · {e["kv"]} KV · {e["max_context"]:,} context · '
          f'{e["prefill_cap"]} prefill · {e["drafting"]} {e["mtp_max"] if e["drafting"] in ("mtp", "dflash2") else ""}')
    if e["drafting"] == "dflash2":
        exe = Path(f"/proc/{data['pid']}/exe").readlink()
        base = Path(__file__).resolve().parents[1] / "bin"
        policy = {
            base / "adaptive-1909-tools/strata": "adaptive · grouped experts 1909",
            base / "adaptive-1909/strata": "adaptive · grouped experts 1909",
            base / "adaptive-609/strata": "adaptive · grouped experts 609",
            base / "adaptive/strata": "adaptive · stock expert kernels",
            base / "strata": "stock",
        }.get(exe, "packaged" if "components/shapes/q4_lite/engine/" in str(exe) else "custom engine")
        if exe == base / "adaptive-1909-tools/strata":
            policy += " · " + tool_policy(data["pid"], require_default=prepare_parallel is not None)
        print(f"DFlash2 verification window · {policy}")
    show_ple(data["pid"], flags, warm=warm)
    if elastic:
        print("Elastic KV · long prompts borrow expert slots and return them as context shrinks")
    pool = "Experts + KV loans" if elastic else "Routed experts"
    for title, value in ((pool, data["expert_pool_mib"]),
                         ("Other Strata allocations", data["other_strata_mib"]),
                         ("Desktop and other GPU use", m["other"]), ("Driver reserved", m["reserved"]),
                         ("Free", m["free"]), ("Total", m["total"])):
        print(f"{title:<28} {value:>9,.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=int, metavar="PARALLEL", help="load and warm the desktop for qwen start")
    show_live(parser.parse_args().prepare)
