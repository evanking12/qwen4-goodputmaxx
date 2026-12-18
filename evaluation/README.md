# Replay the 600 held-out prompts

From the repository root, prepare the local evaluator with Python 3.11+, pip with `--python` support, venv, curl and sha256sum. Setup downloads fixed public inputs, an IFEval scorer and NLTK sentence tables. The [setup script](setup.sh) checks [SHA-256 digests](sources.sha256) before importing the scorer. Its packages live in `evaluation/.data/env`.

```sh
bash evaluation/setup.sh
evaluation/.data/env/bin/python evaluation/replay.py
```

The second command is offline. It checks all 600 prompt hashes, including the single concise line, and loads the strict grader. It sends no requests. The [selection](selection.csv) fixes the order and zero-based source row indices. Inventory tables use the ID as a random seed with frozen padding. Each row represents one question. These holdout prompts were reserved for this comparison. Once used for tuning they should no longer serve as fresh validation.

## Replay the version study

Use [one service at a time](../docs/run.md), with no other clients. The [study manifest](../results/repeat/README.md) gives the hashes, order and exact arm definitions. Each measured visit starts a fresh service, runs a single excluded low-concise warmup and sends the same 600 requests. The order within a visit is always the frozen selection order. Stop the service after each visit and use a new output name. A normal one-pass reproduction needs only the configurations of interest.

The example commands use `--expect-version 0.1.83` for the 0.2.33 runs. For 0.2.34, change that value to `0.1.84`. For older Speed use `0.1.77`. The older standalone v2 service reports `strata-q4-lite-serve-0` as its version. Use the current replayer even if the historical engine runs from a different checkout. We added this optional guard because the launcher can fetch a new component mid-study.

### IQ2_S with the 1,024 budget

The arms use identical request bodies. Select **P** with `./runtime/qwen start` after building or **B** with `./runtime/qwen stock` without a build. For **D**, use the [original public checkout](https://github.com/evanking12/qwen4-goodputmaxx/tree/4ea50459b000866320dd42a48e670a5ae9a09160) with Strata 0.2.29 and build in a separate directory. Do not reuse the current build directory. In each case, run the following against the loaded service, using its own start and stop script.

```sh
./runtime/qwen vram
evaluation/.data/env/bin/python evaluation/replay.py --arm daily --expect-version 0.1.83 --out replays/3P.jsonl
./runtime/qwen stop
```

### Compact v2 and v3

Use a separate data directory for each weight version. Strata calls **both files** `Qwen4-35B-A3B-Compact.strata` locally. Verify the [upstream file and SHA-256](../results/repeat/README.md#versions-and-hashes) before loading. The current command can fetch v3 on a fresh install. For v2, keep the verified older installation in a separate directory and decline any model upgrade. Use Strata 0.2.29 for V and 0.2.33 for X or A in the main study. For the 0.2.34 follow-up, match both the terminal and engine to 0.1.84 on all three setups (P, B, A). Give each installation its own configuration and state directories. Only operate on a free port and stop your own launch.

```sh
strata launch --family qwen4-35b-a3b --model Compact --data-dir "$PWD/evaluation/.data/compact-v3" \
  --context 131072 --parallel 1 --access local --port 8080 --no-tui
evaluation/.data/env/bin/python evaluation/replay.py --arm compact --expect-version 0.1.83 --out replays/3A.jsonl
strata launch --stop
```

For the additional matched-budget control, change `--arm compact` to `--arm compact-budget` and provide a fresh output path. This adds `reasoning_budget_tokens=1024` to every Compact request including warmup. IQ2_S uses the same `--arm daily` command in both studies. The two request bodies in the control differ only in the model name.

The launcher chooses initial placement on current Compact. Record the actual GPU slot count and driver. The replay checks model ID, context, drafter and initial placement. The model ID cannot distinguish Compact v2 from v3. Check file size, hash, the engine's mapped file and the executable hash separately. Match power state, other desktop load and storage conditions as closely as possible.

The JSONL output contains local completions and timing records. Keep it private. Grading runs in memory after capture and prints accuracy counts, deadlines met, active seconds, rate, errors and prefix reuse. The routine test uses Python literal parsing for output prediction and never executes model-generated code.

## Other benchmarks

[external.csv](external.csv) lists 1,520 distinct public benchmark IDs. `case_hash` joins them to the corresponding phase in [measurements.csv](../results/measurements.csv). For MATH-500 strip `math-` to recover the unique ID. For LiveCodeBench use the `lcb-platform-questionID` identifier and v5 or v6 subset. BFCL uses the original function-calling ID. For MMLU-Pro strip `mmlu-` to obtain the question ID. No answer keys or private tests are in this index. See [methods](../docs/methods.md) for rubric details.
