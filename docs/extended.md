# Do the results hold on different prompts and under load?

**One RTX 4080 SUPER · Strata 0.2.29 and 0.2.33 · December 18, 2026**

The [main study](versions.md) used 600 reserved questions. Here we repeat the **600 development questions**, examine the wording of the prompt on 64 of them and replay a 48-question subset through NVIDIA AIPerf. These are three views of the same development set. None of those 600 IDs occurs in the reserved set.

## A second workload

**The profile was still more than twice as productive as Compact v3.** The port achieved 81.76 correct, on-time answers per minute against 34.75 for Compact v3, or 2.35×. Compact scored 13 more correct answers. The older Speed build led the port on both goodput and accuracy in this pass. That reversal makes it hard to recommend migrating solely for performance.

| Setup | Math / 200 | Python / 200 | Instructions / 100 | Lookup / 100 | Total / 600 | On time | Per minute |
|---|---:|---:|---:|---:|---:|---:|---:|
| V · Compact v2 on 0.2.29 | 179 | 152 | 81 | 97 | 509 | 486 | 26.45 |
| X · Compact v2 on 0.2.33 | 182 | 142 | 80 | 98 | 502 | 481 | 35.49 |
| A · Compact v3 on 0.2.33 | 192 | 171 | 87 | 100 | 550 | 521 | 34.75 |
| D · Older Speed | **195** | **173** | 87 | 100 | **555** | **545** | **83.63** |
| B · Packaged IQ2_S | 190 | 155 | **88** | 100 | 533 | 524 | 80.17 |
| P · Speed port | 192 | 160 | 85 | 100 | 537 | 526 | 81.76 |

Switching v2 to v3 on the same newer software helped accuracy by 48 answers. The change in rate was small and reversed direction relative to the reserved set. Upgrading both the software and weights still raised rate by 31% here. The practical benefit depends on the starting point.

On CRUXEval the port returned no visible answer 21 times, versus four for older Speed, 21 for packaged IQ2_S and 18 for Compact v3. We counted all of these as failures. The newer runtime and the weight files are both worth investigating before using the profile for unattended Python output prediction.

## Does one line of prompting matter?

The port used the same 1,024-token budget in both variants. Compact had no extra budget in any of these tests. **Native** leaves the effort field unset and sends the original user prompt. **Low** sets low effort without appending text. **Low + concise** adds the [same brief instruction](methods.md) as the main study. We rotated request order within each prompt. Counts in this table cover just 64 prompts per row.

| Setup and request | Correct | On time | Generated tokens | Active seconds | Per minute |
|---|---:|---:|---:|---:|---:|
| Compact v3 · native | 57 | 48 | 42,868 | 289.02 | 9.96 |
| Compact v3 · low | 58 | 53 | 26,471 | 184.08 | 17.28 |
| Compact v3 · low + concise | 59 | 56 | 18,926 | 138.28 | 24.30 |
| Port · low | 60 | 58 | 17,992 | 65.06 | 53.49 |
| Port · low + concise | 60 | 59 | 13,302 | 50.01 | 70.79 |

The concise instruction cut active time by 23% on the port and 25% on Compact relative to low alone. Matching the prompt across configurations gave Compact a much stronger showing than its native prompting in this small sample. One or two more correct answers here do not establish an accuracy gain.

## What happens when requests queue up?

We replayed 48 questions from the pilot excluding IFEval. Each trace used one server slot. NVIDIA AIPerf 0.15.0 submitted requests one at a time, four at a time, or at constant 1.25-second intervals with up to 48 in flight. For these tests only, goodput uses **wall time** from first submission through last completion, including idle gaps and waiting behind earlier requests. Every latency starts at submission. Each trace had one excluded warmup.

| Four in flight | Correct / 48 | Correct on time | Wall seconds | On time/min | Median finish | p95 finish |
|---|---:|---:|---:|---:|---:|---:|
| A · Compact v3 | 46 | 10 | 67.47 | 8.89 | 3.09 s | 33.63 s |
| A · Compact v3 + 1,024 | 46 | 13 | 40.14 | 19.43 | 2.95 s | 6.46 s |
| D · Older Speed | 45 | 34 | 19.66 | 103.76 | 1.36 s | 2.91 s |
| B · Packaged IQ2_S | 46 | 36 | 20.25 | 106.69 | 1.67 s | 2.88 s |
| P · Speed port | 46 | 36 | 20.03 | 107.83 | 1.68 s | 2.88 s |

| Setup | Serial on time | Four in flight | At 0.8 requests/s | p95 first visible at 0.8/s |
|---|---:|---:|---:|---:|
| A · Compact v3 | 46 | 10 | 6 | 43.53 s |
| A · Compact v3 + 1,024 | 45 | 13 | 37 | 4.19 s |
| D · Older Speed | 45 | 34 | 45 | 1.12 s |
| B · Packaged IQ2_S | 46 | 36 | 46 | 1.11 s |
| P · Speed port | 46 | 36 | 46 | 1.14 s |

The eighth Compact v3 request consumed 8,192 tokens with four in flight. It was wrong and took 33.52 seconds. Under constant arrivals the same prompt used 6,177 tokens. The slowest completed request in that trace was number 14, which took 54.03 seconds. These traces show how the order of a few difficult requests can dominate a single-slot queue. They cannot establish sustained server capacity.

**A separate reasoning budget helped Compact too.** After observing those delays we repeated the same three traces on a fresh Compact v3 launch with the 1,024-token budget. At constant arrivals, the eighth prompt was still wrong but finished in 5.05 seconds using 1,060 generated tokens. The trace rose from 6 to 37 on-time successes. With four in flight, p95 finish time fell from 33.63 to 6.46 seconds. Only 13 answers met both deadlines because the first visible text often took over two seconds. All other Compact traces above used no separate budget.

## Can the profile retrieve a value at 120K?

**Both setups passed 200/200** across two synthetic [RULER](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) retrieval tasks. Each length band had 20 single-key and 20 multikey requests per setup. To fit the overnight window we used the first half of the prepared inputs at every length, selected before seeing their scores. We ran the port first and Compact v3 second on Strata 0.2.33. Each setup had a fresh launch and ran the bands in increasing order.

| Target | Actual input tokens | Compact median finish | Port median finish | Compact requests with cache reuse |
|---|---:|---:|---:|---:|
| 4K | 3,403–3,993 | 0.96 s | 0.68 s | 0/40 |
| 16K | 15,655–16,280 | 3.05 s | 2.44 s | 0/40 |
| 32K | 32,045–32,659 | 5.99 s | 5.18 s | 4/40 |
| 64K | 64,805–65,432 | 11.88 s | 10.97 s | 12/40 |
| 120K | 122,088–122,767 | 23.12 s | 22.81 s | 17/40 |

**Cache reuse changed the total.** Each configuration processed 9,615,621 input tokens including repeated prefixes. Compact reported 1,294,336 reused tokens across 33 single-key requests. The port reported zero. Compact finished all 200 in 1,582.66 active seconds versus 1,683.33 for the port, despite higher medians. On the 167 pairs with no reported reuse on either side, those totals were 1,251.43 and 1,157.48 seconds. At 120K alone, median finish on the 23 such pairs was close to identical at 23.46 and 23.45 seconds.

We checked whether each response contained the expected values. This limited retrieval exercise cannot establish performance on long codebases or complex reasoning. It used longer time targets than the routine study. The [data guide](../results/extended/README.md) describes the local scoring rule and deadlines.

## Scope

Each setup had one fresh launch for the development, pilot and initial load checks in that order. The launch sequence was P, D, B, A, X, V. We visited the 64-question subset on every setup, using the prompt controls on P and A only. Load testing covered the first four setups. We retained wrong answers, truncations and blanks. No model or serving parameters were refitted. Use the [main results](versions.md) for the balanced comparisons.

[Supplemental data](../results/extended/README.md) · [Summaries](../results/extended/summary.csv) · [Original experiments](report.md)
