# Repeat study on the 600 routine prompts

Run `python3 results/repeat/verify.py` from the repository root with Python 3.11+. It rebuilds the summaries and paired comparisons from the published numeric rows. The local capture separately checked request hashes and reran the graders from the original responses. Those private completions and the raw board trace are excluded. The verifier can check recorded scores and timing arithmetic only.

## Which experiment does a row describe?

The [original CSVs](../README.md) and the repeat study cover different visits. The original held-out comparison was one Speed launch and one Compact v2 launch. All series replay the same fixed [selection](../../evaluation/selection.csv). Across 36 launches the four series have 21,600 scored requests and **600 distinct question IDs**. The repeated questions give evidence about consistency on that set. They cannot expand its coverage.

Each visit started a fresh service on the same desktop, ran one excluded warmup and then processed all 600 prompts serially. We reversed the launch order within each series. Adjacent visits to the same model used separate launches. We left OS caches intact. No evaluation scores were used to tune settings. The port carries forward the frozen calibration.

| Series | Forward | Reverse | Purpose |
|---|---|---|---|
| 12 | 1D → 1B → 1A | 2A → 2B → 2D | Recheck the older build against current stock |
| 34 | 3P → 3B → 3D → 3V → 3X → 3A | 4A → 4X → 4V → 4D → 4B → 4P | Compare stock versions, the old build, the port and current matched IQ2_S |
| 56 | 5P → 5B → 5D → 5V → 5X → 5A | 6A → 6X → 6V → 6D → 6B → 6P | Repeat with a 1,024-token reasoning budget on every arm |
| 78 | 7P → 7B → 7A | 8A → 8B → 8P | Check the 0.2.34 release with the main study’s client settings |

For instance, 3X identifies the first new-engine run on Compact v2 and 34X pools 3X and 4X. Report the series separately. Series 34 supplies the main comparisons involving the port. Series 56 is a follow-up planned after seeing the first results. Selecting the better of multiple visits would break the pairing.

The arm definitions below apply to series 12, 34 and 56. **Series 78 switches A, B and P to Strata 0.2.34 with Control and engine version 0.1.84.** We rebuilt P on that source revision and used the corresponding packaged executable for A and B.

| Arm | Engine | Model and serving choices |
|---|---|---|
| V | Strata 0.2.29, packaged Qwen4 component 0.1.77 | Compact v2 with the original standalone launcher route |
| X | Strata 0.2.33, packaged 0.1.83 | Same Compact v2 file with the new main route |
| A | Same stock release as X | Compact v3 with the new main route |
| D | Rebuilt custom profile on the 0.2.29 base | GSQ-RCO IQ2_S, adaptive DFlash2, grouped 1909 kernels, schema-aware scheduler |
| B | Same stock engine as X and A | Matched IQ2_S and upstream DFlash2 with our placement settings. The earlier development B used MTP 3 and no separate budget. |
| P | Custom port on the 0.2.33 base | Same IQ2_S profile as D with the current native allocator and the ported linear scheduler |

V, X and A used the Compact launcher with no separate reasoning budget except in series 56. There, only the model ID varied between request bodies. D, B and P received identical API payloads with the 1,024-token budget. For the initial B visits we generated a profile separately. The stock command generates the same settings and ran the B visits in series 34, 56 and 78.

Two partial setup trials were excluded in full before scoring (109 Speed requests during model staging, 242 stock requests with per-matrix allocations). Two attempts reduced prefill to 1,536 because of desktop memory usage and stopped at preflight without evaluation requests. A later Compact launch during the supplemental study fetched an engine update. Preflight rejected it before the benchmark sent any requests. We retained separate component directories and pinned the update feed for subsequent visits. The port also received a live tool check and a 64-question development pilot on each new software version. Those used separate launches from the primary data.

All used temperature 0, seed 20261210, an 8,192-token total generation limit, 131,072 context, one serving slot and a single streaming client. B, D and P shared the tokenizer, IQ4_NL PLE table, DFlash2 pack, vocabulary and layer ordering. All three requested a draft window of six with 0.35 confidence, no fallback, the block-input tap, two CPU workers, vision off, elastic INT8 KV, 10,240 initial expert slots, file-backed host experts, RAM preloading for PLE, dense arena on and no prompt borrowing. We checked live settings, argument values, companion file identities and engine logs. See the [replay instructions](../../evaluation/README.md) and [porting notes](../../docs/port.md).

## Files and definitions

- [requests.csv](requests.csv) contains derived values in capture order. Its key is `visit,case_hash`. The hash is the first 24 lowercase hex characters of SHA-256 of the UTF-8 evaluation ID. Empty first-visible time means no visible answer was observed. Times are milliseconds. Reasoning tokens are included in generated tokens.
- [summary.csv](summary.csv) gives each visit and pooled arm, by task and overall. Pool by summing the numerators and denominators over both visits. A timely success must pass, show visible text by 2 s and finish by 10 s. **Rate** is 60 × timely successes / active seconds including time spent on failures. Startup, grading, idle gaps and warmups are excluded. `correct_min` removes both deadlines. Latency p95 uses inclusive quantiles. Engine decode rate divides all completion tokens by summed engine decode time.
- [paired.csv](paired.csv) compares the named `other` with `base` in each order separately and both orders together (12, 34, 56 or 78). Gains and losses count changes in correctness. `ratio` divides the other rate by the base rate. `decode_ratio` divides the decode rates in the same direction. `time_ratio` divides total active time of base by other, so above one also favors other. `rate_delta` subtracts the reference rate. `accuracy_pp` is the accuracy difference in percentage points. The 95% percentile intervals use 4,000 seeded resamples of IDs **within task**, carrying both configurations and, for the combined estimate, both visits together. Each task keeps its original size. Intervals describe question sampling conditional on these runs. Two orders cannot establish launch-to-launch variance or eliminate changes in desktop workload.
- [launches.csv](launches.csv) records engine SHA-256, the request budget (empty for no separate budget) and live configuration. The older standalone engine reports a protocol name in its version field and omits the worker count. V read its prefill chunk from `chunk` and draft width and KV type from its command line. The old service reported vision disabled while its launch included a vision file. Both fields are preserved. All inputs were text only. Wall time covers all 600 requests and the small gaps between them. Read bytes and major faults are Linux engine process counter differences. They cannot assign storage time to a specific component. GPU energy integrates nominal 500 ms board power samples over the wall interval using midpoint boundaries and constant endpoints. Peak MiB is whole-board usage. CPU and RAM energy are excluded. Board estimates include other applications and idle consumption.
- Run `python3 results/repeat/sensitivity.py` to inspect the effects of long requests. The time in `seconds_over_10s` is the entire duration of requests lasting more than ten seconds. The cost ceiling caps each charge at ten seconds with the original grades. The last column excludes the one CRUXEval ID that exhausted the generation limit on both older Speed visits in series 34. These retrospective calculations leave the primary estimator unchanged.
- [kernel.csv](kernel.csv) is an independent December 16 experiment. It reports paired summary estimates for 609 and 1909, with output-matched subsets. Deltas are candidate minus baseline, throughput in decoded tokens/s. The [kernel section](../../docs/report.md#how-much-did-the-cuda-kernel-change-help) explains what varied. The repeat verifier does not re-bootstrap that separate study.

## Versions and hashes

The 0.2.34 check used the [release packages](https://github.com/Niko1221/Strata/releases/tag/v0.2.34) and [pinned source](../../runtime/engine-0.2.34.revision). The earlier comparisons used the [0.2.33 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.33), control and Qwen4 component 0.1.83 for Linux x86-64 CUDA 13, the current custom build on that revision and the older rebuilt profile. The [original public checkout](https://github.com/evanking12/qwen4-goodputmaxx/tree/4ea50459b000866320dd42a48e670a5ae9a09160) has the same engine sources as the measured 0.2.29 rebuild. Only the launcher service name and status message differ in the executable scripts. The local Compact name lacks a version suffix. Check its contents before launching. Both files are in the [pinned model repository](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48).

| Input | SHA-256 |
|---|---|
| Historical Compact v2, 11,489,329,152 bytes | `57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829` |
| Compact v3, 15,262,613,504 bytes | `8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7` |
| IQ2_S DFlash2 pack | `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b` |
| Draft vocabulary | `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91` |
| Layer order | `b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36` |

The [model preflight](../../runtime/check.py) pins the two IQ2_S setup shards and vocabulary. See [original sources](../sources.json) for the earlier engine hashes. Compare measured executables by hash within each study. A fresh build in a different path can produce a different binary hash.
