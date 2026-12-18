# Replay the 600 held-out prompts

From the repository root, prepare the local evaluator with Python 3.11+, pip with `--python` support, venv, curl and sha256sum. Setup downloads fixed public inputs, an IFEval scorer and NLTK sentence tables. The [setup script](setup.sh) checks [SHA-256 digests](sources.sha256) before importing the scorer. Its packages live in `evaluation/.data/env`.

```sh
bash evaluation/setup.sh
evaluation/.data/env/bin/python evaluation/replay.py
```

The second command is offline. It checks all 600 prompt hashes, including the single concise line, and loads the strict grader. It sends no requests. The [selection](selection.csv) fixes the order and zero-based source row indices. Inventory tables use the ID as a random seed with frozen padding. Each row represents one question. These holdout prompts were reserved for this comparison. Once used for tuning they should no longer serve as fresh validation.

## Optional GPU replay

With the [tuned service](../docs/run.md) loaded and no other clients, record Speed first.

```sh
./runtime/qwen vram
evaluation/.data/env/bin/python evaluation/replay.py --arm daily --out replays/daily-1.jsonl
./runtime/qwen stop
```

For Compact, start the stock launcher on a free port. Use a separate model directory, let downloads finish and wait until the service is loaded. The original stock runs also had separate configuration and state directories. If you normally use Strata, use a fresh user environment for the control.

```sh
strata launch --family qwen4-35b-a3b --model Compact --data-dir "$PWD/evaluation/.data/compact" \
  --context 131072 --parallel 1 --access local --port 8080 --no-tui
evaluation/.data/env/bin/python evaluation/replay.py --arm compact --out replays/compact-1.jsonl
strata launch --stop
```

Each arm verifies the model ID, context, drafter, one serving slot and initial GPU expert count, runs one excluded low-concise warmup, then sends 600 serial requests. Verify the executable hash and settings separately before comparing runs. Preserve launch order, driver, device, power state and cache observations. For additional evidence run another pass in reverse order with new filenames. Keep the two visits paired by question ID.

The output JSONL contains local completions and timing records. Keep it private. Grading happens in memory after capture and prints overall accuracy counts, deadlines met, total active seconds, goodput, errors and cache reuse. In this test no generated programs are executed. The coding component is output prediction using Python literal parsing. The separate LiveCodeBench results involved sandboxed execution.

## Other benchmarks

[external.csv](external.csv) lists 1,520 distinct public benchmark IDs. `case_hash` joins them to the corresponding phase in [measurements.csv](../results/measurements.csv). For MATH-500 strip `math-` to recover the unique ID. For LiveCodeBench use the `lcb-platform-questionID` identifier and v5 or v6 subset. BFCL uses the original function-calling ID. For MMLU-Pro strip `mmlu-` to obtain the question ID. No answer keys or private tests are in this index. See [methods](../docs/methods.md) for rubric details.
