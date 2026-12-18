"""Check local prerequisites without downloading weights, starting a server or changing caches."""
import argparse
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import tempfile
import json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT / "local"))
import full_gpu as profile

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--built", action="store_true", help="also assemble a temporary serving profile")
    cli.add_argument("--hash", action="store_true", help="read the large model files and check SHA-256")
    args = cli.parse_args()
    required = ["cmake","ninja","git","c++","patch","nm","systemd-run","strata","nvidia-smi","curl"]
    errors = [x for x in required if not shutil.which(x)]
    home = profile.BASE.parent
    paths = [home/"terminal/current/python/bin/python3", home/"terminal/current/strata.py",
             Path("/usr/local/cuda/bin/nvcc")]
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
        model/"Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf":
            "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    }
    paths += [*pins,profile.BASE/"dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"]
    errors.extend(str(p) for p in paths if not p.is_file())
    for path,sha in pins.items():
        if path.is_file() and (args.hash or path == vocab):
            with path.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest() != sha:
                    errors.append("mismatched SHA-256 for " + str(path))
    if errors:
        raise SystemExit("Missing or incompatible prerequisites:\n" + "\n".join(errors))
    print(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=name,driver_version,compute_cap",
                                   "--format=csv,noheader"],text=True).strip())
    if args.built:
        with tempfile.TemporaryDirectory() as tmp:
            p = profile.make_profile(Path(tmp),mtp_window=6,mmap_experts=True,context=131072,
                chat_defaults=True,elastic=True,ple_io="ram",prompt_env=profile.desktop_prompt_env(131072))
            cfg = json.loads(p.read_text())
            cfg["exe"] = profile.select_engine(cfg["exe"],"adaptive","1909")
            profile.configure_tools(cfg)
            print("Found tuned engine and matching vocabulary.")
    print("Local prerequisites found. Serving and GPU placement still require a live start.")

if __name__ == "__main__":
    main()
