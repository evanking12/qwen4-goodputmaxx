# What changed from Compact v2 to v3?

**Qwen4-35B-A3B · one 16 GB RTX 4080 SUPER · December 17–18, 2026**

**Stock improved substantially from Strata 0.2.29 to 0.2.33.** Updating both the launcher and Compact weights raised correct, on-time answers from **24.14 to 37.43 per active minute** (+55%) and accuracy from **84.00% to 88.50%**. Individual requests usually took longer on v3. The increase in useful work came largely from avoiding very long generations.

**The profile still more than doubled that rate on 0.2.33.** The custom port reached **85.46** at **87.58%** accuracy. Applying our IQ2_S configuration to the unmodified current engine reached **84.59** at **87.83%**. The small difference between those two rates is uncertain. For routine use, [start with the packaged engine](run.md#start-with-the-packaged-engine). The [custom build](port.md) is available for experiments.

**With identical client settings, the weight update mainly improved accuracy.** We repeated all six configurations with the same reasoning budget. On Strata 0.2.33, Compact v2 and v3 delivered 39.25 and 39.55 correct, on-time answers/min. V3 gained six accuracy points. The port delivered 85.37, or **2.16×** the rate of v3.

![Two passes of each configuration using the main settings and an equal reasoning budget](figures/versions.svg)

## Release-day check on Strata 0.2.34

[Strata 0.2.34](https://github.com/Niko1221/Strata/releases/tag/v0.2.34) arrived during the study. We built against its pinned source, verified startup and tool selection, and then ran **six new launches** on Control and engine component 0.1.84. We used the main study’s settings and grades. The order was port, packaged IQ2_S, Compact v3, then the reverse. We keep this series separate because it ran later and included only these three configurations.

| Strata 0.2.34 | First / min | Reverse / min | Pooled / min | Correct / 1,200 | On time | Median / p95 finish | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Compact v3 | 33.91 | 35.42 | **34.65** | 1,074 (89.50%) | 1,010 | 644 / 5,516 ms | 159.65 |
| B · Packaged IQ2_S | 84.64 | 83.69 | **84.16** | 1,053 (87.75%) | 1,039 | 283 / 2,277 ms | 374.54 |
| P · Speed port | 85.46 | 85.15 | **85.31** | 1,052 (87.67%) | 1,036 | 276 / 2,413 ms | 376.73 |

- **The packaged profile delivered 2.43× the rate of Compact v3** (paired 95% interval 2.22–2.67). It answered 21 fewer questions correctly across both visits, a difference of −1.75 points [−4.08, +0.58].
- **The custom port delivered 2.46× the rate of Compact v3** [2.25, 2.72]. It finished first on 992 of 1,000 pairs where both were correct. Across all responses, it gained 52 correct answers and lost 74, a difference of −1.83 points [−4.25, +0.58].
- **The port’s advantage over the matched packaged profile remains uncertain** at 1.014× [0.975, 1.054]. It delivered three fewer timely answers and spent 12 fewer active seconds. The packaged profile had a lower p95 finish time.
- The port’s rate was similar on both releases, 85.46 on 0.2.33 and 85.31 on 0.2.34. Compact v3 generated 224,900 tokens on 0.2.34 versus 207,601 on 0.2.33. Different generations and launch conditions prevent attributing this difference to a software regression.

Compact used low effort and the concise instruction, without an extra reasoning budget. IQ2_S used the same prompt and the 1,024-token budget. The equal-budget test below used **0.2.33**. For more on development questions, queue behavior and long prompts, see the [supplement](extended.md).

## What we compared on 0.2.29 and 0.2.33

Compact v2 and v3 are different **model files**. Strata 0.2.29 and 0.2.33 are different **software releases**. Our older Speed build used 0.2.29 as its base. Both generations of Speed use the same GSQ-RCO IQ2_S weights, IQ4_NL side table and DFlash2 drafter. The port moves those settings and custom code to Strata 0.2.33. This distinction lets us measure three different changes.

| Change | Correct and on time/min | Ratio, 95% interval | Accuracy change, points |
|---|---:|---:|---:|
| Upgrade stock v2 and its software to v3 (V → A) | 24.14 → 37.43 | **1.55×** [1.21, 1.98] | +4.50 [+1.67, +7.33] |
| Update the stock software, keep v2 (V → X) | 24.14 → 34.39 | **1.42×** [1.14, 1.80] | −1.75 [−3.75, +0.33] |
| Switch v2 to v3 on the new software (X → A) | 34.39 → 37.43 | 1.09× [0.95, 1.24] | **+6.25** [+3.67, +8.92] |
| Older Speed vs old v2 (V → D) | 24.14 → 81.23 | **3.36×** [2.61, 4.32] | +5.17 [+2.17, +8.17] |
| Older Speed vs current v3 (A → D) | 37.43 → 81.23 | **2.17×** [1.88, 2.46] | +0.67 [−1.50, +2.92] |
| Port vs current v3 (A → P) | 37.43 → 85.46 | **2.28×** [2.11, 2.52] | −0.92 [−3.17, +1.33] |
| Port vs older Speed (D → P) | 81.23 → 85.46 | 1.05× [0.97, 1.19] | −1.58 [−3.67, +0.50] |
| Packaged IQ2_S profile vs current v3 (A → B) | 37.43 → 84.59 | **2.26×** [2.08, 2.48] | −0.67 [−2.92, +1.67] |
| Port vs packaged IQ2_S profile (B → P) | 84.59 → 85.46 | 1.01× [0.97, 1.05] | −0.25 [−1.92, +1.50] |

Arrows run from the reference to the candidate. Values above one favor the candidate. Intervals crossing one leave the rate advantage unresolved. An uncertain accuracy difference does not establish equal accuracy.

## The six configurations

The main 0.2.29 and 0.2.33 comparison ran all six in forward and reverse order, with a **fresh launch for each pass**. Per configuration, 1,200 responses cover **600 distinct questions** twice. The set includes 200 GSM8K math problems, 200 CRUXEval Python output predictions, 100 IFEval instruction checks and 100 inventory lookups. These are the original held-out prompts being replayed. No port settings were fitted to the answers.

| Setup | Strata | Forward | Reverse | Pooled/min | Correct / 1,200 | On time¹ | Active seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| V · Compact v2 | 0.2.29 | 24.29 | 24.00 | **24.14** | 1,008 (84.00%) | 970 | 2,410.59 |
| X · Compact v2 | 0.2.33 | 32.81 | 36.12 | **34.39** | 987 (82.25%) | 951 | 1,659.05 |
| A · Compact v3 | 0.2.33 | 37.23 | 37.64 | **37.43** | 1,062 (88.50%) | 1,014 | 1,625.26 |
| D · Older Speed | 0.2.29 | 81.73 | 80.74 | **81.23** | 1,070 (89.17%) | 1,053 | 777.79 |
| B · Packaged IQ2_S | 0.2.33 | 84.80 | 84.37 | **84.59** | 1,054 (87.83%) | 1,041 | 738.41 |
| P · Speed port | 0.2.33 | 85.37 | 85.54 | **85.46** | 1,051 (87.58%) | 1,036 | 727.39 |

¹ An answer must pass its grader, show visible answer text within two seconds and finish within ten. **Goodput = 60 × correct and on-time responses / total active seconds.** We include all waiting time on late, empty and wrong responses. A single client submits requests serially. Loading, warmup, grading and idle gaps are excluded. We pool counts and times across both visits before dividing.

| Setup | Decode tok/s | First visible² | Median finish | p95 finish | Tokens/reply³ | GPU J/correct⁴ |
|---|---:|---:|---:|---:|---:|---:|
| V · Compact v2, older | 176.95 | 353 ms | 605 ms | 4,894 ms | 313 | 680 |
| X · Compact v2, current | 224.56 | 386 ms | 576 ms | 4,753 ms | 262 | 435 |
| A · Compact v3, current | 160.76 | 422 ms | 627 ms | 5,247 ms | 173 | 329 |
| D · Older Speed | 379.57 | 189 ms | 283 ms | 2,493 ms | 184 | 198 |
| B · Packaged IQ2_S | 374.51 | 189 ms | 285 ms | 2,274 ms | 169 | 188 |
| P · Speed port | 377.30 | 183 ms | 276 ms | 2,404 ms | 167 | 188 |

² Median among replies with visible content. Finish times include every request. ³ Mean generated tokens including reasoning. Decode throughput uses total completion tokens and summed engine decode time. ⁴ Estimated GPU board energy across both runs divided by all correct answers. This includes desktop background use and excludes CPU and host memory.

## Did the upgrade help?

**Moving stock v2 to the new software improved decoding by 27%.** The route changed from the older standalone service to the main engine, and default prefill and MTP settings changed too. This is the effect of changing the software stack with the same weight file. A pure engine implementation gain cannot be isolated here.

**Switching the weight file on the new software mainly helped correctness.** V3 recovered 116 correct answers and lost 41 across the two visits. It reduced average generation length but decoded 28% more slowly. The larger Compact file had 7,518 and 7,510 initial GPU expert slots versus 10,240 for v2. Automatic placement is part of this comparison. The additional 9% goodput estimate for v3 over v2 on 0.2.33 has substantial uncertainty.

**The overall 55% gain for stock depends on how long clients wait.** Compared with the old v2 setup, v3 finished first in only 396 of 1,200 paired requests. Yet 36 v2 requests over ten seconds consumed 1,210 seconds. V3 had 14 such requests consuming 244 seconds. If we charge at most ten seconds per request and leave the grades unchanged, the estimated rates become 37.29 and 39.98, a **1.07×** ratio. That is a sensitivity calculation. We did not cancel requests in the benchmark.

**The port works, but the measured gain over older Speed is fragile.** Decode throughput slipped 0.6%. One [CRUXEval case](../results/repeat/requests.csv) with hash `5f04bf03a13a346ba9284917` hit 8,192 tokens on both older Speed visits, using 41.64 seconds. The port spent 0.84 seconds on those two attempts. Both builds failed both times. Removing that single question from both visits gives **85.83 vs 85.55** correct, on-time answers/min for older Speed and the port. The primary result keeps it. A different mix of tasks can easily change that ranking.

**The closest stock control almost matched the port.** Both used the same weights, DFlash2 files, reasoning budget, expert order, dense arena and placement. The port finished first on 843/1,200 pairs but recorded five fewer timely successes. Its median latency was 9 ms lower and its p95 was 130 ms higher. The custom code alone cannot take credit for a 2.28× speedup. See [what was ported](port.md) and [the separate CUDA kernel comparison](report.md#how-much-did-the-cuda-kernel-change-help).

## Does the reasoning budget explain the result?

After observing the main comparison, we made one change to the protocol. **Every configuration** received the same 1,024-token reasoning budget. Only the requested model ID differed in the client payloads. We repeated all six launches in both orders, including the three IQ2_S controls whose settings stayed the same. We used the same 600 questions. This additional comparison was planned after the primary one, so keep the two estimates separate.

| Setup | Forward / min | Reverse / min | Pooled / min | Correct / 1,200 | On time | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| V · Compact v2 on 0.2.29 | 34.63 | 34.66 | 34.64 | 1,006 (83.83%) | 968 | 159.69 |
| X · Compact v2 on 0.2.33 | 40.31 | 38.26 | 39.25 | 991 (82.58%) | 954 | 207.08 |
| A · Compact v3 on 0.2.33 | 38.72 | 40.40 | 39.55 | 1,063 (88.58%) | 1,021 | 160.52 |
| D · Older Speed | 82.02 | 82.01 | 82.01 | 1,074 (89.50%) | 1,058 | 381.96 |
| B · Packaged IQ2_S | 84.60 | 84.42 | 84.51 | 1,054 (87.83%) | 1,040 | 374.23 |
| P · Speed port | 85.21 | 85.53 | 85.37 | 1,053 (87.75%) | 1,036 | 377.59 |

| Same-budget comparison | Rate ratio, 95% interval | Accuracy change, points |
|---|---:|---:|
| Full stock upgrade (V → A) | 1.14× [0.95, 1.48] | +4.75 [+1.83, +7.67] |
| Software with v2 (V → X) | 1.13× [0.92, 1.48] | −1.25 [−3.33, +0.83] |
| Weights on 0.2.33 (X → A) | 1.01× [0.90, 1.13] | **+6.00** [+3.25, +8.75] |
| Older Speed vs v2 (V → D) | 2.37× [1.90, 3.14] | +5.67 [+2.67, +8.67] |
| Older Speed vs v3 (A → D) | 2.07× [1.85, 2.26] | +0.92 [−1.42, +3.33] |
| Packaged IQ2_S vs v3 (A → B) | **2.14×** [2.03, 2.24] | −0.75 [−3.17, +1.58] |
| Port vs v3 (A → P) | **2.16×** [2.06, 2.27] | −0.83 [−3.25, +1.58] |
| Port vs older Speed (D → P) | 1.04× [0.96, 1.16] | −1.75 [−3.83, +0.25] |
| Port vs packaged IQ2_S (B → P) | 1.01× [0.97, 1.05] | −0.08 [−1.75, +1.67] |

**The budget reduced the gap between the two stock versions.** The old v2 setup generated 227,102 tokens across the two capped runs compared with 375,632 in the main study. V3 went from 207,601 to 194,987. The smaller total on v2 brought its rate much closer to v3. On the same 0.2.33 software, the two weight files traded places across orders. The evidence supports better accuracy on v3 without a clear advantage in correct answers per minute.

Even when Compact received the same reasoning limit, both IQ2_S options more than doubled its rate. Model representation, draft method, placement, vision configuration and the host execution path still differ. The result applies to the whole serving profile. The closest test of the custom code remains B vs P.

## Where accuracy changed

| Correct responses | Math / 400 | Python / 400 | Instructions / 200 | Lookup / 200 | No visible answer |
|---|---:|---:|---:|---:|---:|
| V · Compact v2, older | 360 | 306 | 146 | 196 | 2 |
| X · Compact v2, current | 357 | 281 | 153 | 196 | 35 |
| A · Compact v3, current | **383** | 310 | 169 | **200** | 48 |
| D · Older Speed | 378 | **326** | 166 | **200** | 6 |
| B · Packaged IQ2_S | 380 | 302 | **172** | **200** | 40 |
| P · Speed port | 378 | 302 | 171 | **200** | 32 |

The port lost 24 net Python predictions versus older Speed and recovered five instruction checks. Every blank response in this table came from CRUXEval and ended with a normal stop. These counted as failures. This task tests literal Python return values. It cannot tell us how often a model can fix a repository issue. The [original programming and tool tests](report.md) used older software.

## How stable are the numbers?

The initial three-way check ran older Speed, the packaged IQ2_S control and Compact v3 twice each in opposite orders. Keep those six launches separate from the main twelve.

| Setup | First | Reverse | Pooled/min |
|---|---:|---:|---:|
| D · Older Speed | 80.28 | 82.47 | 81.36 |
| B · Packaged IQ2_S | 68.96 | 82.43 | 75.13 |
| A · Compact v3 | 30.47 | 33.71 | 32.02 |

**68.96 vs 80.28 was a comparison between current packaged IQ2_S and our older build.** The reverse order essentially tied. Desktop memory use and placement varied. In the first two v3 launches, Strata allocated 6,310 and 7,388 GPU expert slots. The later six-way study had more consistent placement. Across both series older Speed clearly outperformed v3 on this workload, while its ranking against matched IQ2_S varied.

The [original 3.58× result](report.md) was 78.45 vs 21.92 in one pass against the old Compact v2. The corresponding repeated comparison here is 3.36×. For a release on 0.2.34 use the [release-day comparison](versions.md#release-day-check-on-strata-0234).

## Reproduce and audit

Across all four series there were **36 fresh launches and 21,600 scored responses on the same 600 IDs**. Every arm requested 131,072 context, one slot, a maximum of 8,192 generated tokens, temperature zero, seed 20261210, low effort and the same concise prompt. In the main study, IQ2_S used an extra 1,024-token reasoning budget. Compact used its normal low-effort behavior with no separate budget. There were no reported prompt-cache hits or transport errors in the main study.

The paired 95% intervals use 4,000 resamples of question IDs within task. Each resampled question retains both visits and both configurations. Intervals reflect variation across prompts conditional on these launches. They do not measure variation across machines or accurately estimate launch-to-launch variance from only two orders. Sensitivity checks were added after inspecting the results.

[Replay guide](../evaluation/README.md) · [Measurement definitions](../results/repeat/README.md) · [Requests](../results/repeat/requests.csv) · [Summaries](../results/repeat/summary.csv) · [Paired comparisons](../results/repeat/paired.csv) · [Hardware and hashes](../results/repeat/launches.csv)
