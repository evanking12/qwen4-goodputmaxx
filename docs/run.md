# Run qwen4-goodputmaxx

To check the published arithmetic on any machine, run `python3 results/verify.py`. The instructions below are for people building the runtime.

## Tested environment

This community profile targets **Linux x86-64 with an RTX 4080 SUPER, 16 GB VRAM and 32 GB host RAM**. It builds CUDA code for SM 8.9 only and relies on Strata's local terminal layout. The build was checked on Ubuntu 26.04.1 with driver 595.112.07, CUDA 13.5 under `/usr/local/cuda`, GNU C++ 15.2, Python 3.14, CMake, Ninja, Git, GNU patch and binutils. Startup uses a systemd user session, curl and the Strata CLI on PATH. OpenCode is optional.

The benchmark used a locally deployed executable. Two source builds passed the scheduler and calibration checks. Build hashes differ across directories and from the measured executable. The rebuilt artifacts have not been timed or validated with a new inference sweep. The [recorded digests](../results/sources.json) identify the original binaries.

## Prepare the files

Install [Strata](https://github.com/Niko1221/Strata) separately. The tested CLI reports 0.2.29, build 0.1.78. Newer releases may change the private Python hooks used for tool scheduling. Run from the repository root. Keep the existing server and any in-flight work in mind before switching profiles.

1. Check the download plan. This command changes nothing.

```sh
strata --version
strata launch --plan --family qwen4-35b-a3b --model GSQ-RCO-IQ2_S \
  --vision off --tune skip --drafting dflash2 --effort low \
  --context 131072 --parallel 1 --access local
```

2. On a new machine with port 8080 free, use that command without `--plan` to let Strata prepare the model, experts, tokenizer, MTP files and DFlash2 drafter. Wait for setup to finish and stop that launcher with `strata launch --stop` before starting this profile. Skip this if the files already exist.
3. **Check the PLE side file.** The standard GSQ download can select a different table. The measured profile reads the **IQ4_NL** side table below by exact filename. On the tested launcher, `--ple q4` alone does not select it for GSQ. Keep the existing files. If missing, place the linked second shard alongside the first under `~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/`.

| Required original file | Pinned upstream source |
|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf) |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | [Unsloth UD-Q4_K_XL second shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) |

Those two files alone total about 24.9 GB. Allow extra space for Strata's pack, the drafter, any additional table, source checkout and build products. The [preflight](../runtime/check.py) reports missing files and checks vocabulary identity. The optional `--hash` reads both large shards and verifies their SHA-256 values.

## Match the measured answer parser

All benchmark arms ran through the same Strata Terminal 0.1.78 frontend with a [small output-parser fix](../runtime/quoted-answers.patch). It handles a case where one quoted string ends the reasoning and the next quoted string starts the answer. Without it, an otherwise valid quoted reply can disappear from visible output. This affects strict output scoring and time to first visible text. The CUDA build does not edit the installed frontend.

Run this synthetic stream test before comparing scores. It uses no model.

```sh
term="$HOME/.local/share/strata/terminal/current"
"$term/python/bin/python3" -B tests/check_quoted_answers.py
sha256sum "$term/serve/frontend.py"
```

The measured frontend SHA-256 is `59957782fcaaa1b49dcb9695017313638b5e468201e872f574a33b9a00ea6ac5`. If the tests already pass, skip the patch. For a dedicated reproduction installation with the unmodified pinned frontend, first stop its service. The following commands only patch the exact original file, keep a backup and verify the resulting digest. Newer releases can implement their own fix. Do not force a mismatch.

```sh
(
  set -eu
  term="$HOME/.local/share/strata/terminal/current"
  before=004cca90237f1837d005e3810a42959a597392c11e4e4bc710d7d1f0b3fc7955
  after=59957782fcaaa1b49dcb9695017313638b5e468201e872f574a33b9a00ea6ac5
  file="$term/serve/frontend.py"
  printf '%s  %s\n' "$before" "$file" | sha256sum --check
  test ! -e "$file.before-goodputmaxx"
  patch -d "$term" --dry-run --batch --fuzz=0 -p1 < runtime/quoted-answers.patch
  patch -d "$term" --backup --suffix=.before-goodputmaxx --batch --fuzz=0 -p1 < runtime/quoted-answers.patch
  printf '%s  %s\n' "$after" "$file" | sha256sum --check
  "$term/python/bin/python3" -B tests/check_quoted_answers.py
)
```

Restore the saved `frontend.py.before-goodputmaxx` in that installation to undo the change. A terminal update can replace the frontend. Record the actual hash for any new measurement.

## Build and start

```sh
python3 runtime/check.py --hash
python3 -B -m unittest discover -s runtime/local -p 'test_*.py'
BUILD_JOBS=4 ./runtime/build.sh
python3 runtime/check.py --built
./runtime/qwen start
./runtime/qwen vram
```

The build fetches [one pinned source revision](https://github.com/Niko1221/Strata/commit/3f72fa282604d2405e00a73c928c5076bc0c0df0) into `runtime/.build`, checks the patch, compiles the engine, tests both schedulers and verifies tables in the linked binary. It writes executables under `runtime/bin`. It leaves the packaged Strata engine untouched. If the checkout came from a ZIP that stripped permissions, run `chmod +x runtime/build.sh runtime/qwen evaluation/setup.sh` first.

The service binds to `127.0.0.1:8080` under `qwen4-goodputmaxx.service`. Verify **10,240 / 10,240 experts on GPU 0 at startup**, INT8 KV, context 131,072 and adaptive DFlash2. Memory pressure can prevent this placement. The startup check refuses an occupied port. Service logs and launch profiles live under `~/.local/state/strata/qwen/`. Keep them private.

```sh
./runtime/qwen ask --reasoning-effort low --concise --tokens 8192 "Explain a Python generator."
./runtime/qwen ask --reasoning-effort low --concise --tokens 8192 --reasoning-budget 3072 "Implement a stable topological sort."
./runtime/qwen stop
```

Speed is the default for this CLI with low concise settings. A direct API client must set its own `reasoning_budget_tokens` and prompt suffix. The [replayer](../evaluation/replay.py) shows the exact bodies. `--no-reasoning-budget` removes the separate limit while preserving 8,192 generated tokens.

## Optional OpenCode controls

The OpenCode 2.5.1 integration adds **Speed 1,024** and **Deep 3,072** as clickable choices in the prompt footer when the local Strata model is selected. Speed becomes the default for new chats, Build and Plan. Both send temperature 0, low effort and the brief instruction once. Switching the option affects subsequent requests without restarting the model.

For a clean installation, create the JSON config only if it is absent. For an existing config, compare [example.json](../opencode/example.json) and merge the local `providers.strata` entry first. The configurator expects JSON, the matching provider, a loopback URL and an 8,192-token output allowance. It preserves unrelated providers but **changes the default model and the Build and Plan model selections**. It saves the first original file as `opencode.json.before-qwen` and refuses to overwrite a different plugin directory.

```sh
cfg="$HOME/.config/opencode/opencode.json"
mkdir -p "$(dirname "$cfg")"
if [ ! -e "$cfg" ]; then cp opencode/example.json "$cfg"; fi
python3 opencode/configure_opencode.py "$cfg"
python3 opencode/check_opencode.py "$cfg"
./runtime/qwen opencode
```

The check uses a disposable home and a local stub to inspect seven CLI request variants. It does not test mouse input or need the GPU. Restart the OpenCode TUI after installing. For rollback, restore the backed-up JSON after reviewing any later edits and restart OpenCode. The unreferenced plugin then stays inactive. Use `./runtime/qwen stop` when done.

[Reproduce the holdout](../evaluation/README.md) · [Benchmark report](report.md)
