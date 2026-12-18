"""Verify the 1909 controller inputs and their linked tables on the Linux x86-64 desktop."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "adaptive/engine"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def series(values, count, low, high):
    return (len(values) == count and all(math.isfinite(x) and low <= x <= high for x in values)
            and all(x <= y for x, y in zip(values, values[1:])))


def verify_sources(moe, root=HERE, base=BASE):
    fit = json.loads((base/"fit.json").read_text())
    costs, table = fit["cost"], fit["table"]
    require(series(costs, 6, 0, math.inf) and costs[0] > 0, "Invalid verifier costs")
    require(len(table) == 5 and all(series(r, 10, 0, 1) for r in table), "Invalid survival curve")
    require(sha(moe/"feedback.hpp") == sha(base/"feedback.hpp"), "Rebuild the stale feedback header")
    header = (moe/"calibration.hpp").read_text()
    for name, values in [("cost[6]", costs), ("calibration[5][10]", table)]:
        block = header.split(name + " = ", 1)
        require(len(block) == 2 and json.loads(block[1].split(";", 1)[0].replace("{","[").replace("}","]")) == values,
                f"Stale {name} in the expert build. Regenerate the base objects.")
    model = json.loads((root/"results/model.json").read_text())
    scale = json.loads((root/"results/scale.json").read_text())
    require(model["times"]["original"] == costs, "Recheck context pricing after a D6 cost change")
    require(sha(root/"model/tuned.hpp") == model["sha"], "Tuned model differs from the selected fit")
    require(len(model["coef"]) == 116 and len(model["trees"]) == 48, "Unexpected feature or tree count")
    require(0 < scale["slope"] and all(math.isfinite(scale[k]) for k in ("slope", "bias")), "Invalid scaling")
    line = f'scale_a={scale["slope"]!r},scale_b={scale["bias"]!r};'
    require(line in (root/"model/scale.hpp").read_text(), "Logistic scaling differs from the fitted correction")
    return fit, model, scale


def doubles(values):
    return struct.pack(f"<{len(values)}d", *values)


def verify_binary(exe, classes, fit, model, scale):
    # Compare the linked read-only data, independent of the location of the build directory.
    elf = exe.read_bytes()
    sections = subprocess.check_output(["readelf", "-WS", exe], text=True)
    section = re.search(r"\.rodata\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+)", sections)
    require(section, "Missing read-only data")
    start, offset, length = [int(x, 16) for x in section.groups()]
    data = elf[offset:offset+length]
    symbols = {}
    for line in subprocess.check_output(["nm", "-SC", "--defined-only", exe], text=True).splitlines():
        fields = line.split(maxsplit=3)
        if len(fields) == 4 and fields[-1].startswith(("ctx6::", "qwen_d6::")):
            addr, size = int(fields[0], 16)-start, int(fields[1], 16)
            symbols[fields[-1]] = data[addr:addr+size]
    settings = []
    for opt in model["options"]:
        settings.extend([opt["blend"], opt["multiplier"], opt["shrink"], opt["grow"], opt["limit"],
                         int(opt["scope"] == "tool"), *model["times"][opt["curve"]]])
    flags = json.loads("[" + classes.read_text().split("[]={", 1)[1].split("}", 1)[0] + "]")
    expected = {
        "qwen_d6::cost": doubles(fit["cost"]),
        "qwen_d6::calibration": b"".join(map(doubles, fit["table"])),
        "ctx6::tuned_coef": doubles(model["coef"]),
        "ctx6::trees": b"".join(struct.pack("<i4xd", f, v) for t in model["trees"] for f, v in t),
        "ctx6::choices": doubles(settings),
        "ctx6::token_flags": struct.pack("<248320H", *flags),
    }
    for key, value in expected.items():
        require(symbols.get(key) == value, f"Linked table mismatch or stripped symbol {key}")
    for key in ("slope", "bias"):
        require(doubles([scale[key]]) in data, f"Linked {key} missing")
    return dict(sha256=sha(exe), matched=list(expected), scale=[scale["slope"], scale["bias"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("expert_build", type=Path)
    cli.add_argument("engine", type=Path)
    cli.add_argument("--classes", type=Path, default=HERE/"build/classes.hpp")
    args = cli.parse_args()
    print(json.dumps(verify_binary(args.engine, args.classes, *verify_sources(args.expert_build)), indent=2))
