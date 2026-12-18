# Running the profile on Strata 0.2.33 and 0.2.34

The port keeps the **GSQ-RCO-IQ2_S** weights and **IQ4_NL** PLE side file. Compact v2 and v3 are separate stock model files. Replacing those files tests the Compact product. Rebuilding Speed against the newer Strata source tests whether our serving changes transfer. See the [version study](versions.md).

## Two ways to run

With the [data files and Strata terminal](run.md) installed, choose one service on a free port. Both use the same client prompts and Speed or Deep reasoning budgets. Chat and OpenCode start the packaged profile automatically when the service is idle. Stop the current profile with `./runtime/qwen stop` before switching.

| Command | Engine | What it includes |
|---|---|---|
| `./runtime/qwen stock` | Packaged engine | Our matched file layout, layer order, memory placement and DFlash2 settings. No local CUDA build. |
| `./runtime/qwen start` | Custom build | Same files and settings plus adaptive verification, grouped expert kernels and the schema-aware tool scheduler. Run the build first. |

The stock command uses Strata's packaged Qwen4 component. The existing `QWEN_DFLASH_POLICY=stock` switch on a compiled build only controls its verification policy. Neither command uses the Compact weights.

## Source selection

The [builder](../runtime/build.sh) matches the terminal version in the [setup table](run.md) to one pinned commit and its patch. Each release has its own source hashes for the IQ kernels, DFlash2 kernels, draft routine and generation loop. The extracted 0.2.33 CUDA helpers and both instrumented selector sources were compared byte for byte with the measured 0.2.33 build after adding the second target. The same calibration and grouped-kernel choices apply to both targets.

## Engineering changes

- **Memory allocation.** The previous [engine revision](https://github.com/Niko1221/Strata/commit/3f72fa282604d2405e00a73c928c5076bc0c0df0) needed a custom dense arena. [Strata 0.2.33 provides its own](https://github.com/Niko1221/Strata/blob/4f07a6b1821ddb9f367ed113d68341d7761b1ceb/engine/src/core/native_dense.cpp#L397). Both current launch paths set `STRATA_NATIVE_DENSE_ARENA=1`. The base patch now just documents that option in the CLI. The launch check looks for the allocator in the log. The `arena_mib` metric concerns host experts.
- **CUDA.** The [kernel builder](../runtime/kernels/build.py) checks the updated source digest and extracts the quantization and IQ grid helpers from the pinned revision. The [wrapper](../runtime/kernels/wrap.cpp) retains the 1909 dispatch for supported 2,048 × 512 native expert shapes and falls through to the standard implementation otherwise. Startup checked each width from one to eight.
- **DFlash2.** The [scheduler builder](../runtime/scheduler/build.py) instruments the linear selector and reads its runner-up IDs and probabilities at both synchronized completion paths. These occupy slots 8–14 and 24–30, below the tree outputs at 32. The adaptive and schema-aware [generation changes](../runtime/scheduler/generation.patch) leave upstream tree verification and commit logic in place. The older experimental fork path was disabled in Speed and is outside the port.
- **Validation.** The build checks the source and generated hashes, the fit tables and the linked binary. We reused the frozen cost calibration without fitting on the replay prompts. The live tool smoke test selected the intended function, with schema proposals visible in the engine log. It executed no external action. The port also ran a separate 64-question development pilot before the timed series.

The original binary, its rebuild and the port have distinct [hashes](../results/repeat/README.md). Source builds can also differ across paths. The matched comparison measures the whole custom build against the packaged executable. Compiler flags, runtime libraries and multiple code changes can contribute. [The separate 609 vs 1909 test](report.md#how-much-did-the-cuda-kernel-change-help) isolates only the incremental kernel change on the older base.
