"""Compile isolated kernel objects for the pinned local SM89 Strata build."""

import concurrent.futures as cf
import hashlib
import json
import os
import shlex
import subprocess as sp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STRATA = ROOT / ".build/base"
OBJ = STRATA / "legacy-build/obj"
SRC = STRATA / "source/engine/src/kernels/cuda"
DIR = Path(os.getenv("Q_MOE_BUILD", ROOT / "scratch/moe")).resolve()
TYPES = ["g16", "g17", "g19", "g21", "g22", "g29", "d16", "d17", "d18", "d21", "d22"]
SYMBOL = "_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l"


def command():
    ninja = sp.check_output(
        ["ninja", "-C", OBJ, "-t", "commands", "strata"], text=True
    ).splitlines()
    cmd = shlex.split(
        next(
            line
            for line in ninja
            if " -c " in line and line.endswith("/iq_kernels.cu.o")
        )
    )
    return cmd[: cmd.index("-MD")] + [
        "-I" + str(SRC),
        "-I" + str(HERE),
        "-I" + str(DIR),
        "-Xptxas=-v",
        "-diag-suppress=177",
    ]


def compile_kernels(types, *, dual=False):
    source = (SRC / "iq_kernels.cu").read_bytes()
    if hashlib.sha256(source).hexdigest() not in {
        "288aa34c782f23c89a8340a9bae2ed5f325ef1523e6e7ee8aa38c3fdf9b2643d",  # 0.2.33
        "f357c9a518abedf574bfc87cf22fbfa39708ce129dae59dda034df2064723550",  # 0.2.34
    }:
        raise ValueError("Unexpected IQ kernel source")
    code = source.decode()
    # The conditional includes and dispatch code moved in 0.2.34. Keep the
    # exact IQ2_S definitions and the independent codebook staging helpers.
    definitions = code[:code.index("template<> inline constexpr bool kSplit<20>")]
    start = code.index("__device__ __forceinline__ void stage_iq3xxs_masks(")
    stop = code.index("// mmvq_kernel with the columns taken", start)
    staging = code[start:stop].rstrip() + "\n"
    # stage_iq_grid and the activation copy are independent. One barrier after both is sufficient.
    (DIR / "iq.cuh").write_text(
        (definitions + staging).replace("iq_sync_lds();", "")
        + "\n} }\n"
    )
    base = command()

    def compile_one(t):
        defs = [
            "-DQ_FORMAT=" + t[1:],
            "-DQ_GU=" + str(int(t[0] == "g")),
            "-DQ_IMPL=impl" + t,
            "-DQ_FN=run" + t,
        ]
        name = ("dual-" if dual else "") + t
        if dual:
            defs.append("-DQ_GU1909")
        with (DIR / (name + ".log")).open("w") as log:
            sp.run(
                [*base, *defs, "-c", HERE / "group.cu", "-o", DIR / (name + ".o")],
                cwd=OBJ,
                check=True,
                stderr=log,
            )
        print(t, flush=True)

    with cf.ThreadPoolExecutor(int(os.environ.get("BUILD_JOBS","2"))) as pool:
        list(pool.map(compile_one, types))


def link(name):
    link = json.loads((DIR / "build.json").read_text())["link"]
    link[link.index("-o") + 1] = str(DIR / name)
    opts = [
        "-I" + str(STRATA / "source/engine/include"),
        "-I/usr/local/cuda/include",
        "-I" + str(OBJ / "strata_geometry"),
        "-I" + str(HERE),
        "-I" + str(DIR),
        "-std=c++20",
        "-DSTRATA_VERIFY_MAX_T=8",
    ]
    # Keep the original down objects and leave the 609 build untouched.
    dual = [t for t in TYPES if t.startswith("g")] if name == "desktop1909" else []
    if dual:
        compile_kernels(dual, dual=True)
    objs = [str(DIR / (("dual-" if t in dual else "") + t + ".o")) for t in TYPES]
    opts += ["-DQ_DESKTOP=" + name.removeprefix("desktop"), "-Wl,--wrap=" + SYMBOL]
    sp.run([*link[:3], *opts, HERE / "wrap.cpp", *objs, *link[3:]], cwd=OBJ, check=True)


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    for action in sys.argv[1:]:
        if action == "base":
            sys.path.insert(0, str(ROOT / "adaptive/engine"))
            import build

            with (DIR / "build.json").open("w") as f:
                import contextlib

                with contextlib.redirect_stdout(f):
                    build.build(STRATA, DIR)
        elif action == "objects":
            compile_kernels(TYPES)
        elif action in ("desktop609", "desktop1909"):
            link(action)
        else:
            raise SystemExit("Unknown build step: " + action)
