# Experiment design

The primary question was how many correct responses a single busy local client could get within two latency targets. The secondary question was what changed when we held the model files fixed. The [full results](report.md) give both answers. All measurements are local adaptations. No scores were submitted to a leaderboard.

## Study boundaries

The [version study](versions.md) uses a separate [measurement table](../results/repeat/README.md) with 36 launches on the same frozen questions. It includes Compact v2 on two software versions, Compact v3, both custom builds and a closer matched stock IQ2_S control. The original study below used different launch settings. Its A–E labels, development choices, external benchmark results and uncertainty estimates apply to that study alone.

## Original configuration

The desktop ran Ubuntu 26.04.1 with one NVIDIA GeForce RTX 4080 SUPER (16 GB), driver 595.112.07, Ryzen 7 9800X3D and 32 GB nominal host memory. The local CUDA build targeted SM 8.9. The Strata CLI was 0.2.29 with terminal build 0.1.78. The packaged engine component was 0.1.77. [Engine hashes and upstream revisions](../results/sources.json) identify the tested builds.

All main arms used one local streaming client, one serving slot, a requested 131,072-token context, temperature 0, seed 20261210, low reasoning effort and up to 8,192 generated tokens for reasoning plus final response. We appended the following line once to the user text.

> Keep your private reasoning as short as possible. Follow the original answer instructions exactly.

| Arm | Model files and serving settings | Reasoning wrap-up |
|---|---|---|
| A | [Strata Compact v2](https://github.com/Niko1221/Strata/blob/main/docs/SETTINGS.md) launcher defaults, vision enabled, MTP 2, INT8 KV, 512-token prefill, 10,240 GPU expert slots initially | None |
| B | Packaged native engine, GSQ-RCO-IQ2_S trunk, IQ4_NL PLE side file and tokenizer shared with C–E, MTP 3, INT8 KV, 4,096-token prefill, automatic expert sizing | None |
| C | Same files as B, custom engine, settings below | None |
| D | Same serving setup as C, called Speed | 1,024 |
| E | Same serving setup as C, called Deep, math and code only | 3,072 |

B used a custom native profile to keep its files identical to C–E. B had 8,971 GPU slots at the first launch. Automatic sizing varied by launch. A is the comparison for someone deciding whether to change their setup. B is useful for comparing serving stacks. B vs C changes multiple serving decisions together. Only C vs D and C vs E isolate the extra budget on the tuned setup.

The tuned engine starts with all 10,240 expert slots on GPU 0. On long inputs an elastic INT8 key/value cache can borrow expert memory. The profile uses layer-ordered refill, prefix reuse, grouped expert kernels 1909, two CPU workers, a RAM-preloaded PLE table, file-backed host experts, 2,048-token prefill chunks and vision off. It uses adaptive DFlash2 with a maximum window of six, confidence threshold 0.35, lookup window eight and schema-assisted scheduling at 0.75. The experimental few-row prefill switch was **off**. The launch script and [runtime instructions](run.md) specify the remaining environment.

## Workload accounting

| Included pass | Requests | Role |
|---|---:|---|
| Main A–D | 8,480 | 2,120 cases × 4 |
| E | 800 | Same math and code cases |
| Holdout D then A | 1,200 | 600 distinct routine cases × 2 |
| Quick checks and prompt controls | 448 | Seven visits to the same 64 development questions |
| AIPerf | 576 | Four configurations × three traffic patterns × the same 48 prompts |
| **Total in the original study** | **11,504** | **Request observations, with repeats** |

The 210 preliminary pilot attempts and warmups are excluded. The pilot included ten long-context probes per configuration. Full RULER and SWE-bench Live did not run. The 1,680 MMLU-Pro extraction rows are alternative grades of existing generations. The hard coding subset, development checks, no-reuse views and other slices also overlap. Never sum benchmark percentages into a single model score.

The candidate was fixed before holdout. Its question IDs and prompt texts were disjoint from development. The local tasks share the same four families. This tests new examples within that mix. Public benchmarks can overlap training data. The speedup should not be generalized to arbitrary chat histories or other GPUs.

### Graders

- **Routine.** 200 [GSM8K](https://github.com/openai/grade-school-math) final-integer lines, 200 [CRUXEval](https://github.com/facebookresearch/cruxeval) exact Python values with matching types, 100 [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) strict all-constraint checks and 100 synthetic bin lookups. Lookup requires exactly six digits. The 100 tables cover four prompt lengths and five answer depths. The [replay](../evaluation/replay.py) preserves the original rules.
- **[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).** All 500 problems with a boxed final answer requested. Math-Verify parses and compares the answer and reference.
- **[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench).** Seeded sample of 300 from v5 and v6 additions to code_generation_lite, with 76 easy, 99 medium and 125 hard. One Python 3 submission. The last fenced Python block, or the whole reply if unfenced, ran against public and private tests in a network-isolated Bubblewrap sandbox with resource limits. Empty, truncated and unsuccessful submissions failed. The release excludes generated code, private tests and the execution sandbox.
- **[BFCL v4](https://gorilla.cs.berkeley.edu/leaderboard.html).** 60 each of simple Python, multiple, parallel, parallel multiple and irrelevance. BFCL's AST checker graded function calls with OpenAI-compatible names. Irrelevance requires no call and a nonempty reply. This is a single-turn subset.
- **[MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro).** 30 questions per subject across 14 subjects. The primary zero-shot grade compares the trimmed, uppercased reply with the exact letter. The secondary analysis uses upstream choice extraction without guessing, retaining the original strict grade alongside it.

The [external case index](../evaluation/external.csv) records IDs and user-text hashes. In tool tests the hash covers the user text separately from the schema. [Source revisions](../results/sources.json) include the input and prepared-workload hashes. The external subsets support score analysis here. Only the held-out workload ships with an end-to-end replayer.

## Timing and controls

A low-effort concise warmup precedes measurement. Timings exclude startup, preload, warmup and scoring. C/D development requests were interleaved, as were the tuned variants on applicable external tests. Packaged configurations ran separately. Holdout ran once each in D → A order. The later study repeats the questions in both launch orders on separately recorded configurations. The 64-prompt diagnostic A0 omits the explicit effort and suffix, leaving sampling and total allowance fixed. F removes the suffix from C. CplainControl restores it in the same visit. These diagnostics are separate from the main comparison.

- **Interactive goodput** = 60 × correct completed requests meeting both targets / sum of client seconds across all requests. Routine and MMLU-Pro use 2 s to first visible text and 10 s to completion. Math, code and tools use 10 s and 60 s. A tool-only reply uses its first function payload. Empty role updates and private reasoning do not start the visible clock. The first-visible percentile excludes replies without visible content. Those attempts stay in the goodput denominator.
- **[AIPerf](https://github.com/ai-dynamo/aiperf) load checks** use elapsed time from first submission to last completion, including queueing. Each profile has one excluded warmup. The same prompts ran at concurrency one, concurrency four, then fixed arrivals of 0.8 requests/s with up to 48 outstanding. The client regraded streams and timed the first visible text. The engine served one request at a time. The traces do not separately measure network and scheduler overhead.
- **Engine speeds** divide uncached prompt tokens or all generated tokens by the corresponding engine seconds. Aggregate output divides generated tokens by active client seconds. Stream time per output token uses (last − first nonempty output event) / (output tokens − 1) for eligible streams. Chunks may contain several tokens. Stream figures are absent where early captures did not record reasoning event times.
- **Cache and power.** Prefix reuse stayed enabled. The cold development slice removes any ID with reuse in any arm. Power is estimated by integrating 500 ms board samples over request windows, without subtracting idle draw. The initial C/D development pass used approximate UTC anchors. Peak memory is board-level. Energy excludes CPU, host RAM and wall losses.

## Statistical contract

A gain is a matched question changing from fail to pass. A loss is the reverse. Accuracy change in percentage points is 100 × (gains − losses) / matched questions. The 95% interval inverts a paired score test, fitting the discordance probability under each proposed difference. It preserves uncertainty when there are no discordances. The planned ±2 percentage point equivalence test requires the whole interval inside that band.

Original rate-difference intervals resample paired IDs with replacement 4,000 times with NumPy's default generator seeded 20261210. For each resample, each arm's rate uses the sum of its own times. The post hoc holdout ratio interval in [verify.py](../results/verify.py) uses Python's seeded generator and paired resampling **within tasks** to preserve task counts. Both report percentile endpoints. The intervals condition on the measured runs. They cannot capture run-order effects or seed variation. Secondary comparisons are exploratory with no multiplicity adjustment.

The stricter everyday deployment check required ≥3% goodput improvement, a positive lower interval for the rate difference, no net accuracy loss overall or within any routine task, no new transport failures and no task p95 increase over 5%. The budget-only comparison fails the CRUXEval requirement. That is why the recommendation includes a separate harder-task setting and reports the lost answers.

## Tail latency and supplemental evidence

All main arms shared the same terminal frontend, including a [quoted-answer parsing fix](run.md). The correction can affect visibility, so the runtime guide includes synthetic tests and the exact file digests. The packaged Compact engine and launcher settings form the stock comparison. Matching requests and sharing this frontend means the primary A arm is a controlled comparison with Compact.

Completion p50, p95 and p99 use linear interpolation at (n − 1) × p across all client durations. For load tests this is the interval from submission to the end event, including waiting. The post hoc C vs D interval resamples 600 prompt IDs in pairs within the four task families with replacement, 4,000 times with seed 20261210. Each resample computes two quantiles separately and then their difference. Results describe variation within the observed question mix. The shared-miss slice intersects the two failure sets. The length-stop slice selects the four C failures at the total limit and inspects those same IDs in D. Neither slice is a prospective classifier for hard questions.

The [supplementary studies](../results/budget_sweeps.csv) precede the 11,504 observations above. Each budget visit used low effort, one concise instruction, temperature zero and 8,192 total generated tokens. The four budgets rotated across blocks of four prompts with a balanced order. The lower sweep used 143 complete blocks of 16 requests, excluding the last ten unmatched requests. Its 572 cases comprise 184 GSM8K, 188 CRUXEval, 100 IFEval and 100 inventory cases. The upper and lower trials both enabled small-group prefill with `STRATA_PF_FEWROWS=1`. The A1/B1/B2 prompt-processing check used one off and two on visits, separately from the main stock vs tuned study. These A1/B labels refer only to switch state, not to the Compact or matched-weight arms.

The earlier kernel and synthetic tool results are independent engineering checks. The grouped kernel comparison used one warm service, two visits per dispatch, and repeated prompt and effort combinations. The 32-request schema experiment changed tool drafting and the calibrated lookahead together. It measures time to the first complete tool call. The small tool set cannot establish accuracy on the wider BFCL distribution.
