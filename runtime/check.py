"""Check local prerequisites. Only --fetch-ple can download a missing model file."""
import argparse
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import tempfile
import json
import os

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT / "local"))
import full_gpu as profile

PLE_NAME = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
PLE_SIZE = 11_520_258_240
PLE_URL = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
           "85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/" + PLE_NAME)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_ple(path, expected):
    """Publish the table only after verification, without replacing an existing file."""
    if path.exists() or path.is_symlink():
        raise SystemExit(f"Refusing to overwrite {path}")
    if shutil.disk_usage(path.parent).free < PLE_SIZE:
        raise SystemExit(f"Need {PLE_SIZE:,} free bytes for the IQ4_NL table in {path.parent}")
    print(f"Downloading the 11.5 GB IQ4_NL table from Unsloth to {path}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        download = Path(tmp) / PLE_NAME
        try:
            subprocess.run(["curl", "-q", "--fail", "--location", "--proto", "=https",
                            "--retry", "3", "--output", str(download), PLE_URL], check=True)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"IQ4_NL download failed (curl exit {exc.returncode}).") from exc
        if download.stat().st_size != PLE_SIZE or sha256(download) != expected:
            raise SystemExit("IQ4_NL verification failed. The file was discarded.")
        # Linking is atomic and fails if another setup finished while we downloaded.
        try:
            os.link(download, path)
        except FileExistsError as exc:
            raise SystemExit(f"File appeared during download. Check {path} again.") from exc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--stock", action="store_true", help="check the packaged control without a compiler")
    choice.add_argument("--built", action="store_true", help="also assemble a temporary serving profile")
    cli.add_argument("--hash", action="store_true", help="read the large model files and check SHA-256")
    cli.add_argument("--fetch-ple", action="store_true",
                     help="download and verify the 11.5 GB IQ4_NL table only if missing")
    args = cli.parse_args()
    required = ["cmake","ninja","git","c++","patch","nm","systemd-run","strata","nvidia-smi","curl"]
    if args.stock:
        required = ["systemd-run","nvidia-smi","curl"]
    errors = [x for x in required if not shutil.which(x)]
    home = profile.BASE.parent
    paths = [home/"terminal/current/python/bin/python3", home/"terminal/current/strata.py",
             home/"terminal/current/bin/strata"]
    if not args.stock:
        paths.append(Path("/usr/local/cuda/bin/nvcc"))
    try:
        version = profile.terminal_version(home / "terminal/current")
        print("Strata Control", version)
    except ValueError as exc:
        errors.append(str(exc))
    model = profile.BASE / "models/qwen4-35b-a3b"
    pack = profile.BASE / "packs" / profile.MODEL
    vocab = pack/"tokenizer/vocab.json"
    paths.extend([model/x for x in ("trunk40-GSQ-RCO-IQ2_S.gguf","expert-profile-40x256.bin",
                                    "mtp-rt-blk40/dense.bin","mtp-rt-blk40/experts.bin")])
    paths.extend([pack/x for x in ("dense.bin","native_experts.txt","tokenizer/tokenizer.json")])
    pins = {
        vocab:"4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4",
        model/"Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf":
            "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
        model/PLE_NAME:
            "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    }
    paths += [*pins,profile.BASE/"dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"]
    ple = model / PLE_NAME
    pending = args.fetch_ple and not ple.is_file()
    errors.extend(str(p) for p in paths if not p.is_file() and not (pending and p == ple))
    for path,sha in pins.items():
        if path.is_file() and (args.hash or path == vocab or (path == ple and args.fetch_ple)):
            if sha256(path) != sha:
                errors.append("mismatched SHA-256 for " + str(path))
    if errors:
        raise SystemExit("Missing or incompatible prerequisites:\n" + "\n".join(errors)
                         + "\nSee docs/run.md for Strata, the IQ2_S pack and the IQ4_NL table.")
    print(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=name,driver_version,compute_cap",
                                   "--format=csv,noheader"],text=True).strip())
    if pending:
        fetch_ple(ple, pins[ple])
    if args.built or args.stock:
        with tempfile.TemporaryDirectory() as tmp:
            p = profile.make_profile(Path(tmp),packaged=args.stock,mtp_window=6,mmap_experts=True,context=131072,
                chat_defaults=True,elastic=True,ple_io="ram",prompt_env=profile.desktop_prompt_env(131072))
            cfg = json.loads(p.read_text())
            if args.stock:
                print("Prepared the packaged-engine profile.")
            else:
                cfg["exe"] = profile.select_engine(cfg["exe"],"adaptive","1909")
                profile.configure_tools(cfg)
                print("Found tuned engine and matching vocabulary.")
    print("Local prerequisites found. Serving and GPU placement still require a live start.")

if __name__ == "__main__":
    main()
