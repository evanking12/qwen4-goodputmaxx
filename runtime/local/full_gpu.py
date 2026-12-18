"""Launch the local mixed-precision pack and verify the requested GPU placement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request

from expert_order import by_layer
from ple import table_pages


MODEL = "qwen4-35b-a3b-gsq-rco-iq2_s"
BASE = Path.home() / ".local/share/strata/Strata-data"
LOGS = Path.home() / ".local/state/strata/qwen"
DEFAULT_PREFILL = 2048
DEFAULT_CONTEXT = 8192
CHAT_CONTEXT = 131072
CHAT_GPU_SLOTS = 7680
DEFAULT_MTP_WINDOW = 4
TOOL_ENV = {"QWEN_CONTEXT_D6": "scaled", "CTX6_PRICE": "0.75"}
DEFAULT_PROMPT_ENV = {
    "STRATA_PREFILL_RING": "32",
    "STRATA_PREFILL_STREAM_MIN": "512",
    "STRATA_PF_HC_REGION": "1",
}


def terminal_version(terminal):
    path = terminal / "VERSION"
    version = path.read_text().strip() if path.is_file() else None
    if version not in ("0.1.83", "0.1.84"):
        raise ValueError("Expected Strata 0.2.33 or 0.2.34 (Control 0.1.83 or 0.1.84).")
    return version


def make_profile(dest, *, prefill=DEFAULT_PREFILL, mtp_window=DEFAULT_MTP_WINDOW, prompt_env=None,
                 mmap_experts=False, context=DEFAULT_CONTEXT, expert_budget=10240, chat_defaults=False, elastic=False,
                 ple_io="auto", packaged=False):
    # A benchmark can pass {} to retain the engine's own prompt defaults.
    if prompt_env is None:
        prompt_env = DEFAULT_PROMPT_ENV
    model = BASE / "models/qwen4-35b-a3b"
    pack = BASE / "packs" / MODEL
    trunk = model / "trunk40-GSQ-RCO-IQ2_S.gguf"
    ple = model / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    rank = model / "expert-profile-40x256.bin"
    mtp = model / "mtp-rt-blk40"
    for file in (trunk, ple, rank, pack/"native_experts.txt", pack/"tokenizer/tokenizer.json",
                 mtp/"dense.bin", mtp/"experts.bin"):
        if not file.is_file():
            raise SystemExit(f"Missing local Qwen4 file: {file}")
    if elastic:
        if context != CHAT_CONTEXT or expert_budget != 10240:
            raise ValueError("The elastic preset requires 128K and all 10,240 slots at startup")
        # The original ranking interleaves layers. Its one-pass refill skips
        # larger experts permanently when their slot has not been returned yet.
        ordered = dest / "by-layer.bin"
        ordered.write_bytes(by_layer(rank.read_bytes()))
        rank = ordered
    args = [
        "--pack", str(pack), "--native", str(trunk), "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(ple), "--expert-profile", str(rank),
        "--expert-cache", str(expert_budget), "--expert-cache-per-layer",
        "--prefill", str(prefill), "--no-prefill-borrow", "--vram-reserve-mib", "512",
        "--kv", "int8", "--spec", str(mtp_window), "--max-context", str(context), "--pool-workers", "2",
    ]
    # Omitting the option preserves Strata's automatic placement for benchmark profiles.
    if ple_io not in ("auto", "ram", "direct"):
        raise ValueError("Unknown PLE I/O mode")
    if ple_io != "auto":
        args.extend(["--ple-io", ple_io])
    if mmap_experts:
        args.append("--mmap-experts")
    if elastic:
        args.extend(["--conversation-cache-mib", "0", "--kv-grow"])
    mode = os.environ.get("STRATA_NATIVE_DENSE_ARENA", "1")
    if mode not in {"0", "1"}:
        raise SystemExit("STRATA_NATIVE_DENSE_ARENA accepts 0 or 1.")
    exe = Path(__file__).resolve().parents[1] / "bin/strata"
    if packaged:
        exe = "component:strata-q4-lite"
    elif not os.access(exe, os.X_OK):
        raise SystemExit("Use ./runtime/qwen stock, or run runtime/build.sh for the custom engine.")
    cfg = dict(exe=str(exe), cwd=str((BASE.parent/"terminal/current").resolve()),
               arch="qwen4exp_q4_lite", lib_dirs=[], shape_title="Qwen Qwen4-35B-A3B")
    cfg.update(model_name=MODEL, tokenizer=str(pack/"tokenizer"), log=str(dest/"engine.log"),
               host="127.0.0.1", port=8080, gpu=0, gpus_asked=True, open_browser=False,
               args=args, args_written=args, args_derived=args, drafting="mtp",
               qwen4_mtp=str(mtp), qwen4_mtp_mode="on", qwen4_mtp_spec=mtp_window,
               env={"STRATA_PREFILL_CPU_SHARE": "0", "STRATA_SPEC_COST": "1", **prompt_env,
                    "STRATA_NATIVE_DENSE_ARENA": mode, "STRATA_ROUTE_TAIL_SKIP": "0"})
    if chat_defaults:
        cfg.update(reasoning_effort="low", reasoning_budget_tokens=0, answer_room=False, fit_max_tokens=False)
    profile = dest/"profile.json"
    profile.write_text(json.dumps(cfg, indent=2) + "\n")
    return profile


def desktop_settings(context, parallel):
    # The KV allocator lends slots only with one request in flight.
    supported = context == CHAT_CONTEXT and parallel == 1
    mode = os.environ.get("QWEN_ELASTIC", "1" if supported else "0")
    if mode not in {"0", "1"}:
        raise SystemExit("QWEN_ELASTIC accepts 0 or 1.")
    if mode == "1":
        if not supported:
            raise SystemExit("QWEN_ELASTIC=1 requires 131072 context tokens and QWEN_PARALLEL=1.")
        return True, 10240, 10240, 9612, 2048
    # Fixed 128K and 256K both round to 192 experts per layer.
    budgets = {CHAT_CONTEXT: 5608, 262144: 5606}
    if context in budgets:
        return False, budgets[context], CHAT_GPU_SLOTS, 7209, 1024
    return False, 10240, 10240, 9612, 1024 if context == 65536 else DEFAULT_PREFILL


def desktop_drafter(elastic):
    mode = os.environ.get("QWEN_DRAFTING", "dflash2" if elastic else "mtp")
    if mode == "mtp":
        return mode, DEFAULT_MTP_WINDOW, 12
    if mode == "dflash2" and elastic:
        return mode, 6, 8
    raise SystemExit("Use QWEN_DRAFTING=mtp or select dflash2 on elastic 128K.")


def desktop_ple_io(drafter):
    mode = os.environ.get("QWEN_PLE_IO", "ram" if drafter == "dflash2" else "auto")
    if mode not in ("auto", "ram", "direct"):
        raise SystemExit("QWEN_PLE_IO accepts ram, auto or direct.")
    return mode


def verify_ple(log, mode):
    if mode == "ram" and not any(f"PLE table {state} (--ple-io ram)" in log
                                 for state in ("loaded (not locked)", "locked in RAM")):
        raise SystemExit("The engine did not confirm preloading the PLE table. Check engine.log.")


def desktop_policy(drafter):
    policy = os.environ.get("QWEN_DFLASH_POLICY", "adaptive" if drafter == "dflash2" else "stock")
    if policy == "stock" or (policy == "adaptive" and drafter == "dflash2"):
        return policy
    raise SystemExit("QWEN_DFLASH_POLICY accepts stock or adaptive. Adaptive requires DFlash2.")


GROUPED_KERNEL = "1909"
GROUPED_KERNELS = (GROUPED_KERNEL, "609")


def desktop_kernel(policy):
    kernel = os.environ.get("QWEN_EXPERT_KERNEL", GROUPED_KERNEL if policy == "adaptive" else "stock")
    if kernel == "stock" or (kernel in GROUPED_KERNELS and policy == "adaptive"):
        return kernel
    raise SystemExit(f"QWEN_EXPERT_KERNEL accepts stock, 609 or {GROUPED_KERNEL} with adaptive DFlash2.")


def verify_kernel(log, kernel):
    seen = {line for line in log.splitlines() if line.startswith("qmoe active ")}
    expected = set()
    if kernel in GROUPED_KERNELS:
        gu, down = divmod(int(kernel), 100)
        expected = {f"qmoe active T={width} GU={gu} DN={down}" for width in range(1, 9)}
    elif kernel != "stock":
        raise SystemExit("Unknown expert kernel.")
    if seen != expected:
        raise SystemExit("Expert kernel warm-up differs from the requested dispatch. Check engine.log.")


def select_engine(original, policy, kernel="stock"):
    if kernel != "stock":
        if policy != "adaptive" or kernel not in GROUPED_KERNELS:
            raise SystemExit("Grouped experts require the tested adaptive engine.")
        path = Path(original).parent / f"adaptive-{kernel}" / "strata"
        if not path.is_file() or not os.access(path, os.X_OK):
            raise SystemExit(f"Missing {path}. Use QWEN_EXPERT_KERNEL=609 to restore the prior engine.")
        return str(path)
    if policy == "stock":
        return original
    path = Path(original).parent / "adaptive" / "strata"
    if policy != "adaptive" or not path.is_file() or not os.access(path, os.X_OK):
        raise SystemExit("Adaptive engine unavailable. Run runtime/build.sh "
                         "or start with QWEN_DFLASH_POLICY=stock.")
    return str(path)


def tool_scheduler(kernel):
    mode = os.environ.get("QWEN_TOOL_SCHEDULER", "fast" if kernel=="1909" else "off")
    if mode=="off" or (mode=="fast" and kernel=="1909"):
        return mode
    raise SystemExit("QWEN_TOOL_SCHEDULER accepts fast or off. Fast requires adaptive 1909.")


def configure_tools(cfg):
    exe = Path(cfg["exe"]).parent.parent / "adaptive-1909-tools/strata"
    if not os.access(exe, os.X_OK):
        raise SystemExit(f"Missing {exe}. Set QWEN_TOOL_SCHEDULER=off for previous 1909.")
    vocab = Path(cfg["tokenizer"]) / "vocab.json"
    if hashlib.sha256(vocab.read_bytes()).hexdigest() != "4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4":
        raise SystemExit("The calibrated scheduler requires its matching Qwen4 vocabulary.")
    cfg["exe"] = str(exe)
    cfg["env"].update(TOOL_ENV)


def verify_drafter(engine, log, mode, policy="stock"):
    active = "strata serve: qwen-d6 feedback v1 enabled" in log.splitlines()
    if active != (policy == "adaptive") or (active and mode != "dflash2"):
        raise SystemExit("The verified DFlash2 window policy differs from the requested policy.")
    if mode == "dflash2":
        line = log.splitlines()[0] if log else ""
        flags = ("--draft dflash2 ", "--spec 6 ", "--draft-conf 0.35 ", "--draft-fallback none ")
        if not all(flag in line for flag in flags) or "DFlash2 drafter on (" not in log:
            raise SystemExit("The engine did not confirm DFlash2 6 at confidence 0.35 without fallback.")
    elif float(engine.get("spec_min_p", -1)) != 0.50 or "--lookup-max-t 12:" not in log:
        raise SystemExit("The engine did not confirm the tested MTP confidence and lookup window.")


def desktop_prompt_env(context):
    """Pass the desktop switches to Strata without changing the historical profile builder."""
    prompt_env = DEFAULT_PROMPT_ENV.copy()
    for knob in ("STRATA_DEQUANT_WIDE", "STRATA_QSA_SPLIT_ATTN"):
        value = os.environ.get(knob, "1" if context in (CHAT_CONTEXT, 262144) else None)
        if value is not None:
            if value not in {"0", "1"}:
                raise SystemExit(f"{knob} accepts 0 or 1.")
            prompt_env[knob] = value
    fewrows = os.environ.get("STRATA_PF_FEWROWS", "0")
    if fewrows not in {"0", "1"}:
        raise SystemExit("STRATA_PF_FEWROWS accepts 0 or 1.")
    prompt_env["STRATA_PF_FEWROWS"] = fewrows
    return prompt_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmap-experts", action="store_true", help="Map expert weights from disk for the host copy.")
    options = parser.parse_args()
    try:
        context = int(os.environ.get("QWEN_CONTEXT_TOKENS", CHAT_CONTEXT))
        if context < 1:
            raise ValueError
    except ValueError:
        parser.error("QWEN_CONTEXT_TOKENS must be a positive integer")
    try:
        parallel = int(os.environ.get("QWEN_PARALLEL", "1"))
        if parallel < 1:
            raise ValueError
    except ValueError:
        parser.error("QWEN_PARALLEL must be a positive integer")
    notify = os.environ.pop("NOTIFY_SOCKET", None)
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 8080)) == 0:
            raise SystemExit("Port 8080 is already in use. Stop the current server before switching.")
    LOGS.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="serve-", dir=LOGS))
    ready = dest/"ready.json"
    elastic, expert_budget, gpu_slots, cache_mib, prefill = desktop_settings(context, parallel)
    long_chat = context in (65536, CHAT_CONTEXT, 262144)
    mmap_experts = options.mmap_experts or long_chat
    if long_chat:
        os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    prompt_env = desktop_prompt_env(context)
    drafter, width, window = desktop_drafter(elastic)
    ple_io = desktop_ple_io(drafter)
    policy = desktop_policy(drafter)
    kernel = desktop_kernel(policy)
    scheduler = tool_scheduler(kernel)
    packaged = os.environ.get("QWEN_PACKAGED", "0") == "1"
    if packaged and (policy != "stock" or kernel != "stock" or scheduler != "off"):
        raise SystemExit("Use ./runtime/qwen stock for the packaged engine.")
    terminal = BASE.parent / "terminal/current"
    try:
        version = terminal_version(terminal)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    command = [str(terminal / "bin/strata")]
    profile = make_profile(dest, mtp_window=width, mmap_experts=mmap_experts, context=context, prefill=prefill, prompt_env=prompt_env,
                           expert_budget=expert_budget, chat_defaults=long_chat, elastic=elastic, ple_io=ple_io,
                           packaged=packaged)
    if drafter == "dflash2":
        # Use the same profile override as the paired test. Explicit benchmark builders still default to MTP.
        cfg = json.loads(profile.read_text())
        cfg["drafting"] = drafter
        cfg["exe"] = select_engine(cfg["exe"], policy, kernel)
        if scheduler=="fast":
            configure_tools(cfg)
            command = [str(terminal/"python/bin/python3"), "-I", "-B",
                       str(Path(__file__).with_name("tool_server.py"))]
        profile.write_text(json.dumps(cfg, indent=2) + "\n")
    proc = subprocess.Popen([*command, "serve", "--profile", str(profile),
                             "--host", "127.0.0.1", "--port", "8080", "--parallel", str(parallel),
                             "--ready-file", str(ready), "--shutdown-timeout", "30"],
                            start_new_session=True)
    print(f"Checking GPU residency. Logs in {dest}", flush=True)
    try:
        deadline = time.monotonic() + 180
        while not ready.exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise SystemExit(f"Server did not start. Check {dest}/engine.log")
            time.sleep(0.25)
        info = json.loads(ready.read_text())
        if info["model_id"] != MODEL or info["bound_host"] != "127.0.0.1":
            raise SystemExit("Unexpected Strata server")
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with http.open("http://127.0.0.1:8080/metrics", timeout=5) as response:
            engine = json.load(response)["engine"]
        (dest/"engine.json").write_text(json.dumps(engine, indent=2) + "\n")
        expected = dict(expert_slots=gpu_slots, experts=10240, expert_slots_primary=gpu_slots,
                        expert_cache_primary_mib=cache_mib, pool_workers=2, drafting=drafter,
                        mtp_max=width, kv="int8", max_context=context,
                        prefill_cap=prefill, stream_all_min=int(DEFAULT_PROMPT_ENV["STRATA_PREFILL_STREAM_MIN"]),
                        spec=window, lookup=3)
        if elastic:
            expected["conversation_cache_mib"] = 0
        for key, value in expected.items():
            if engine.get(key) != value:
                raise SystemExit(f"Stopping. Expected {key}={value}, got {engine.get(key)}. "
                                 "Check free GPU memory and the engine log.")
        log = (dest/"engine.log").read_text()
        if engine.get("version") != version:
            raise SystemExit(f"Expected engine {version} to match Control, got {engine.get('version')}. "
                             "Use matching components or rebuild in a fresh checkout.")
        verify_ple(log, ple_io)
        if elastic:
            markers = ("elastic K/V: 16384 of 131072 cells", "below slot 10240",
                       f"profile {dest / 'by-layer.bin'}: 10240 ranked pairs")
            if any(marker not in log for marker in markers):
                raise SystemExit(f"Elastic KV or layer-ordered placement not confirmed. Check {dest}/engine.log")
            print("128flex active · elastic INT8 KV · current conversation only", flush=True)
        if mmap_experts and ("experts via mmap" not in log or engine.get("arena_mib") != 0):
            raise SystemExit("The engine did not confirm file-backed experts with a zero-sized host expert arena.")
        pooled = os.environ.get("STRATA_NATIVE_DENSE_ARENA", "1") == "1"
        if ("STRATA_NATIVE_DENSE_ARENA=1:" in log) != pooled:
            raise SystemExit("The dense-weight allocator in the engine log differs from the requested mode.")
        verify_drafter(engine, log, drafter, policy)
        verify_kernel(log, kernel)
        if scheduler=="fast":
            if cfg["exe"] + " --serve " not in log.splitlines()[0]:
                raise SystemExit("Expected the tool-enabled 1909 engine. Check engine.log.")
            print(f"Configured schema drafting · {TOOL_ENV['QWEN_CONTEXT_D6']} CPU scheduler "
                  f"· price {TOOL_ENV['CTX6_PRICE']} · linear", flush=True)
        if drafter == "dflash2":
            print(f"Verified DFlash2 6 · {policy} verification window · expert kernels {kernel}", flush=True)
        if f"pre-filled {gpu_slots} of {gpu_slots} slots" not in log or "prompt path borrows" in log:
            raise SystemExit("Could not verify the requested GPU expert placement at startup.")
        if ple_io == "ram":
            args = json.loads(profile.read_text())["args"]
            started = time.monotonic()
            resident, total = table_pages(args[args.index("--ple-gguf") + 1], warm=True)
            print(f"PLE after expert loading · {resident:,}/{total:,} pages resident "
                  f"· checked in {time.monotonic() - started:.2f} s", flush=True)
            if resident < total:
                print("Some PLE pages may need storage reads under memory pressure.", flush=True)
        print(f"Verified {gpu_slots:,}/10,240 experts on GPU 0 and a {context:,}-token window.", flush=True)
        if notify:
            # Tell systemd to return from ./qwen start only after the residency check.
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                sock.connect("\0" + notify[1:] if notify.startswith("@") else notify)
                sock.sendall(b"READY=1")
        else:
            print("Use ./qwen ask in another terminal. Press Ctrl+C here to stop.", flush=True)
        raise SystemExit(proc.wait())
    except KeyboardInterrupt:
        pass
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=60)


if __name__ == "__main__":
    main()
