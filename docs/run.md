# Run qwen4-goodputmaxx

**Use the packaged Strata engine for everyday use.** It delivered 84.16 correct, on-time answers per active minute on 0.2.34. The [optional custom build](#optional-custom-build) reached 85.31. Both use the same Speed and Deep controls. No CUDA toolkit, compiler or Python packages are needed for the packaged profile.

[Already have the files?](#start-with-the-packaged-engine) · [First install](#prepare-the-files) · [OpenCode](#optional-opencode-controls) · [Troubleshooting](#troubleshooting) · [Offline checks](../results/README.md)

## Tested environment

Linux x86-64, **one 16 GB RTX 4080 SUPER** as GPU 0, 32 GB system RAM, NVIDIA driver with CUDA 13 support, a systemd user session, Python 3.11+, Git, Bash and curl. We tested Ubuntu 26.04.1 with driver 595.112.07. This is a text-only profile for one local client. Other cards and memory sizes are unverified.

Use the default terminal layout under `~/.local/share/strata`. Install one matching release. The launcher checks that Control and the loaded engine agree.

| Strata release | Control and Qwen4 engine | Optional build source |
|---|---|---|
| [0.2.34](https://github.com/Niko1221/Strata/releases/tag/v0.2.34) · recommended | 0.1.84 | [eb6613f](https://github.com/Niko1221/Strata/commit/eb6613fa60b2cf8ce565bd240950988ff67baf22) |
| [0.2.33](https://github.com/Niko1221/Strata/releases/tag/v0.2.33) | 0.1.83 | [4f07a6b](https://github.com/Niko1221/Strata/commit/4f07a6b1821ddb9f367ed113d68341d7761b1ceb) |

**Upgrading from 0.2.29?** Stop the old service first. Keep the [previous checkout](https://github.com/evanking12/qwen4-goodputmaxx/tree/4ea50459b000866320dd42a48e670a5ae9a09160) and its terminal separate if you want the historical setup. Use a clean directory for the new custom build.

## Prepare the files

Skip the downloads if you already have the verified files. From a terminal, clone the repository once and work from its root.

```sh
git clone https://github.com/evanking12/qwen4-goodputmaxx.git
cd qwen4-goodputmaxx
```

### 1. Install Strata

If you already have a supported version, run `strata --version` and continue to step 2. For a first install, use [Strata's Linux installer](https://github.com/Niko1221/Strata/releases/tag/v0.2.34). These commands download the upstream installer into a temporary file, install it under your account and put the CLI on the current shell's path.

```sh
(
  set -eu
  feed=https://github.com/Niko1221/Strata/releases/download/v0.2.34
  installer=$(mktemp)
  trap 'rm -f "$installer"' EXIT
  curl -fsSL "$feed/install.sh" -o "$installer"
  STRATA_FEED="$feed" sh "$installer"
)
export PATH="$HOME/.local/bin:$PATH"
strata --version
```

### 2. Prepare the IQ2_S model and DFlash2

Use the same release in the feed URL as your terminal. Strata can otherwise fetch a newer component when it launches. The first command below defines a Bash function. The second previews downloads and free space. On a fresh setup the plan estimated about 36 GB of downloads before our extra table. Allow additional space for prepared model files and the engine.

```bash
prepare_qwen4_model() {
  strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ2_S \
    --data-dir "$HOME/.local/share/strata/Strata-data" \
    --feed https://github.com/Niko1221/Strata/releases/download/v0.2.34 \
    --vision off --tune skip --drafting dflash2 --effort low \
    --context 131072 --parallel 1 --access local --port 8080 --no-tui "$@"
}
prepare_qwen4_model --plan
```

With port 8080 free, run the function in the same shell to fetch the engine and model. Let Strata finish preparing the pack, tokenizer, experts and drafter. It starts a temporary local server. Stop that server after a successful start to free the GPU and port for the profile.

```bash
prepare_qwen4_model && strata launch --stop
```

### 3. Check the model and add the IQ4_NL table

Strata normally pairs GSQ-RCO-IQ2_S with a Q8 table. This profile uses a smaller **IQ4_NL** table in host RAM. The following command checks the local pack and downloads **only the missing 11.5 GB table** from the pinned Unsloth revision. It checks the file size and SHA-256 before installing it alongside the originals. Existing files stay in place. Omit `--fetch-ple` for an offline check.

```sh
./runtime/qwen setup --fetch-ple
```

For a manual installation, keep both of these files under `~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/`. The table is the **second** shard only. You still need the prepared Strata pack from step 2.

| Required original file | Pinned upstream source |
|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf) |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | [Unsloth UD-Q4_K_XL second shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) |

We checked the download plan, verified local files and ran the packaged profile with an existing IQ2_S installation. The complete first-time download sequence has not been tested on an empty machine.

## Start with the packaged engine

Run `./runtime/qwen chat` for an interactive session. It starts the packaged profile if the service is idle. For a quick check or API use, start it explicitly and send a single prompt.

```sh
./runtime/qwen stock
./runtime/qwen vram
./runtime/qwen ask "Explain a Python generator."
./runtime/qwen ask --reasoning-budget 3072 "Implement a stable topological sort."
./runtime/qwen stop
```

`stock` runs **our IQ2_S profile** on Strata's own executable. [Compact v3 uses a separate launcher](../evaluation/README.md#compact-v2-and-v3). Look for 10,240 GPU expert slots, INT8 KV, 131,072 context, 2,048-token prefill and DFlash2 with six verification positions. Placement is checked at startup. A direct API client needs to set the [effort, brief instruction and budget](../evaluation/replay.py) itself.

The service binds to `127.0.0.1:8080`. Leaving the chat keeps it available for another client. Run `./runtime/qwen stop` to release the GPU before switching engines.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Missing pack, side table or tokenizer | Run `./runtime/qwen setup`. If the pack is missing, complete step 2. If only IQ4_NL is missing, use step 3. |
| Control and engine mismatch | Check `strata --version` and `strata doctor`. Use the matching release feed in step 2. A feed alone cannot downgrade an existing newer engine. |
| Fewer slots or prefill reduced | Close other GPU workloads and retry. Desktop memory pressure can prevent the measured layout. |
| Port in use | Stop the service you started. `strata launch --stop` is for Strata's temporary launcher. `./runtime/qwen stop` is for this project. |
| Service failed | Check `journalctl --user -u qwen4-goodputmaxx.service -n 30`. Local profiles and logs under `~/.local/state/strata/qwen/` may contain private information. |
| ZIP removed executable permissions | Run `chmod +x runtime/qwen runtime/build.sh evaluation/setup.sh`. |

## Optional custom build

This path uses the [ported kernels and scheduler](port.md). It needs CUDA 13.5 under `/usr/local/cuda`, GNU C++ (tested with 15.2), CMake, Ninja, GNU patch and binutils. It targets SM 8.9 only. Stop the packaged profile before launching the custom one. Use a fresh build directory when changing Strata versions.


```sh
python3 runtime/check.py --hash
python3 -B -m unittest discover -s runtime/local -p 'test_*.py'
BUILD_JOBS=3 ./runtime/build.sh
python3 runtime/check.py --built
./runtime/qwen start
./runtime/qwen vram
```

The build fetches the matching pinned source revision into `runtime/.build`, checks the patch, compiles the engine, tests both schedulers and verifies tables in the linked binary. It writes executables under `runtime/bin`. It leaves the packaged Strata engine untouched. If the checkout came from a ZIP that stripped permissions, run `chmod +x runtime/build.sh runtime/qwen evaluation/setup.sh` first.

## Optional OpenCode controls

OpenCode uses the active service. With no service running, `./runtime/qwen opencode` starts the packaged profile automatically. Start the custom engine explicitly first if you want to use it.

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

## Match the measured answer parser

**Historical reproduction only.** This section applies to the [original 0.2.29 study](report.md#original-holdout-on-strata-0229-and-compact-v2). Skip it on 0.2.33 and 0.2.34.

The original benchmark arms ran through the same Strata Terminal 0.1.78 frontend with a [small output-parser fix](../runtime/quoted-answers.patch). It handles a case where one quoted string ends the reasoning and the next quoted string starts the answer. Without it, an otherwise valid quoted reply can disappear from visible output. This affects strict output scoring and time to first visible text. The CUDA build does not edit the installed frontend.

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

[Reproduce the holdout](../evaluation/README.md) · [Benchmark report](report.md)
