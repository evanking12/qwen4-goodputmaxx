"""Build a separate, version-specific DFlash2 service executable on this Ada host."""
from pathlib import Path
import hashlib
import json
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
PINS = {
    "d4a44ba59d52ecbce919aad387afc563ad262979b55d084f72beff9650d96d68",  # 0.2.33
    "8857011b755cca3739d096fc1a7ca300b3fea035e4dce8b3326ec0250178e8b8",  # 0.2.34
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def instrument(src):
    def before(needle, insert):
        nonlocal src
        if src.count(needle) != 1:
            raise ValueError(needle)
        src = src.replace(needle, insert + "\n" + needle)

    before('#include "strata/core/logit_bias.hpp"', '#include "feedback.hpp"')
    before('                std::fprintf(stderr, "strata serve: DFlash2 drafter on (',
           r'                std::fprintf(stderr, "strata serve: qwen-d6 feedback v1 enabled\n");')
    before('            static const bool trace_nopick =',
           '            qwen_d6::Feedback feedback;')
    before('                int sfx_match = 0;\n                bool dfr_lookup',
           '                int stock_d6 = 0;')
    before('                    if (first_window) T = merge_T > 0 ? merge_T : 1;', """
                    if (req_df2 && draft_on && !first_window && !srv_ubtree_req && !sam_fast_skip_round && S_mtp == 6 && T >= 1 && T <= 6) {
                        stock_d6 = T;
                        T = feedback.width(dprob.data(), dprob.size());
                    }""")
    before('                if (df2_trace != nullptr && timed_round) {', """
                if (stock_d6 && timed_round && !from_sfx && chain_n == 0 && T <= 6 && !win_forced) {
                    feedback.observe(stock_d6, T, a,
                        std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
                }""")
    before('            char chain_txt[128] = "";', r"""
            if (feedback.rounds)
                std::fprintf(stderr, "qwen-d6 feedback rounds=%u wider=%u shorter=%u\n",
                             feedback.rounds, feedback.wider, feedback.shorter);""")
    return src


def build(root, d):
    obj = root / "legacy-build/obj"
    src = root / "source/engine/src/program/generate.cpp"
    if sha(src) not in PINS or not (obj / "strata").is_file():
        raise SystemExit("Unexpected engine source or objects. Revalidate before porting.")
    data = json.loads((HERE / "fit.json").read_text())
    table = data["table"]
    if len(data["cost"]) != 6 or len(table) != 5 or any(len(r) != 10 for r in table):
        raise ValueError("Invalid calibration")
    def literal(values):
        return json.dumps(values).replace("[", "{").replace("]", "}")
    (d / "calibration.hpp").write_text(
        "#pragma once\nnamespace qwen_d6 {\n"
        f"inline constexpr double cost[6] = {literal(data['cost'])};\n"
        f"inline constexpr double calibration[5][10] = {literal(table)};\n" + "}\n")
    shutil.copyfile(HERE / "feedback.hpp", d / "feedback.hpp")
    (d / "generate.cpp").write_text(instrument(src.read_text()))
    subprocess.run(["c++", "-I", str(d), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    str(HERE / "test.cpp"), "-o", str(d/"test")], check=True)
    subprocess.run([str(d / "test")], check=True)
    commands = subprocess.check_output(["ninja", "-C", str(obj), "-t", "commands", "strata"], text=True).splitlines()
    compile_cmd = shlex.split(next(s for s in commands if " -c " in s and s.endswith("/src/program/generate.cpp")))
    if Path(compile_cmd[compile_cmd.index("-c")+1]).resolve() != src.resolve():
        raise ValueError("Unexpected Ninja source")
    for flag, name in [("-c", "generate.cpp"), ("-o", "generate.o"), ("-MF", "generate.d")]:
        compile_cmd[compile_cmd.index(flag) + 1] = str(d / name)
    compile_cmd[1:1] = ["-iquote", str(src.parent)]
    link = shlex.split(next(s for s in commands if " -o strata " in s).split("&&")[1])
    link = [v for v in link if "--dependency-file=" not in v]
    link[link.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")] = str(d / "generate.o")
    link[link.index("-o") + 1] = str(d / "strata")
    for cmd in [compile_cmd, link]:
        subprocess.run(cmd, cwd=obj, check=True)
    print(json.dumps(dict(base=sha(obj / "strata"), source=sha(src), fit=sha(HERE/"fit.json"),
                          executable=sha(d/"strata"), compile=compile_cmd, link=link)), flush=True)
