# qwen4-goodputmaxx

Run **Qwen4-35B-A3B on one 16 GB RTX 4080 SUPER** with [Strata](https://github.com/Niko1221/Strata) and two clickable OpenCode profiles. **No local CUDA build required.** Use the packaged engine for both terminal chat and OpenCode.

**Speed delivered 2.43× as many correct, on-time answers per active minute as Compact v3** on Strata 0.2.34. Median completion fell from **644 to 283 ms**. Compact got more answers right overall, **89.50% vs 87.75%**. We ran the same 600 routine prompts twice in opposite launch orders.

[Run it](#run-it) · [Why it’s faster](#what-changed-in-the-engine) · [Choose a profile](#choose-a-profile) · [Full report](#full-benchmark-report) · [Version comparison](docs/versions.md) · [Benchmark tables](#benchmark-tables) · [Raw data](results/README.md)

![On the packaged Strata 0.2.34 engine, Speed reached 84.16 correct, on-time answers per active minute versus 34.65 for Compact v3. Decode rose from 160 to 375 tokens per second.](docs/figures/packaged.png)

## Run it

**New to Strata or using Compact?** Follow the [first-time setup](docs/run.md#prepare-the-files) to install Strata and prepare the IQ2_S model and DFlash2 drafter. The weights are separate downloads. We tested Linux x86-64, 16 GB VRAM, 32 GB RAM, a systemd user session and Python 3.11+.

**Already have Strata 0.2.34 or 0.2.33 and the IQ2_S pack?** Clone, check the files and start chatting. The setup command below downloads the **11.5 GB IQ4_NL side table** only if missing. Omit `--fetch-ple` for an offline check.

```sh
git clone https://github.com/evanking12/qwen4-goodputmaxx.git
cd qwen4-goodputmaxx
./runtime/qwen setup --fetch-ple
./runtime/qwen chat
```

Next time, just run `./runtime/qwen chat`. Chat and [OpenCode](docs/run.md#optional-opencode-controls) use the running service or start the packaged profile. The model stays loaded between sessions. Use `./runtime/qwen stop` to free the GPU.

| Command | What it does |
|---|---|
| `./runtime/qwen stock` | Start the IQ2_S profile on Strata’s packaged engine at `127.0.0.1:8080`. |
| `./runtime/qwen ask "Explain a Python generator."` | Send one Speed request to the running service. |
| `./runtime/qwen chat --reasoning-budget 3072` | Start a Deep chat for harder work. |
| `./runtime/qwen opencode` | Open [OpenCode with Speed and Deep](docs/run.md#optional-opencode-controls) after the one-time integration setup. |
| `./runtime/qwen vram` | Check live GPU placement and memory use. |

Want to try the custom kernels? Follow the [optional build guide](docs/run.md#optional-custom-build), then use `./runtime/qwen start`. The custom port reached **85.31** correct, on-time answers/min compared with **84.16** on the packaged profile. The small lead is uncertain.

## What changed in the engine

**The headline comparison uses the same packaged Strata executable on both sides.** The profile changes which weights are loaded, how they fit in memory, how tokens are generated and when reasoning wraps up. It uses existing Qwen weights without retraining.

| What changed | Why it matters on a 16 GB card |
|---|---|
| [IQ2_S weights and GPU placement](runtime/local/full_gpu.py) | Qwen selects groups of weights called experts for each token. Speed started with all **10,240** expert slots on the GPU. Compact v3 started with about **7,500**. Keeping more weights on the card reduces the need to move them during generation. |
| [Memory for long conversations](runtime/local/expert_order.py) | An INT8 key/value cache borrows expert slots as context grows. The launcher restores experts in layer order as space returns. The [IQ4_NL embedding table](runtime/local/ple.py) stays in host RAM. |
| [DFlash2 drafting](docs/port.md) | A small model proposes several tokens for Qwen to check together. Speed uses a six-position verification window. Compact used its own MTP drafter. |
| [Prompt processing](runtime/local/full_gpu.py) | Speed reads the input in 2,048-token chunks, uses two host workers and disables vision for text requests. Both runs processed **808,694 input tokens** with zero reported prefix reuse. |
| [Reasoning budget](runtime/local/ask.py) | Both received the same low effort and concise instruction. Speed also asked Qwen to wrap up reasoning after 1,024 tokens. This limits the time a difficult request can hold up later work. |

**Where did the 1,008 seconds go?** Generating replies took 544 seconds with Speed vs 1,409 with Compact v3. Speed decoded **2.35×** as many tokens per second and generated **9.3% fewer tokens**. Reading the prompts took 193 vs 338 seconds. The [time breakdown](#where-the-time-went) shows the measurements behind those totals.

**Does the budget explain the gain?** With the same 1,024-token budget on both sides in a separate Strata 0.2.33 comparison, packaged Speed still delivered **2.14×** Compact v3’s rate. The tests measure the combined effect of the profile. They cannot assign a separate speedup to each setting.

### What the optional build adds

| Custom change | Evidence |
|---|---|
| [Adaptive DFlash2](runtime/adaptive/engine/feedback.hpp) | The controller uses recent time per committed token and estimated acceptance to decide how many guesses to verify. |
| [Grouped expert kernels 1909](runtime/kernels/group.cu) | A [separate kernel comparison](#how-much-did-the-cuda-kernel-change-help) improved concise decoding from 467.27 to 473.24 tok/s over 609. Its small tool subset got slower. |
| [Schema drafting](runtime/local/tool_server.py) and [scheduler](runtime/scheduler/policy.cpp) | The scheduler proposes predictable tool names and field syntax. An earlier [32-call check](results/tool_latency.csv) reduced mean time to a complete call from 419 to 351 ms. Tool selection errors remained in BFCL. |

[What we ported](docs/port.md) · [Matched packaged vs custom results](docs/versions.md) · [Installation and troubleshooting](docs/run.md)

## Choose a profile

Click **Speed 1,024** or **Deep 3,072** below the OpenCode prompt. The filled circle marks the active profile. Switch before sending a message or between turns. Both use the same loaded model.

We chose the budgets in the **original Strata 0.2.29 study**. The programming and math scores below come from that earlier custom build. The newer version study checked routine performance with Speed.

| Profile | Best use | Why we chose it |
|---|---|---|
| **Speed** · default | Everyday questions, short code changes and interactive work | With only the budget changed, routine goodput rose 19%. p99 completion fell from 9.42 to 4.69 seconds. |
| **Deep** | Hard programming and math where the first answer matters | It solved 146/300 LiveCodeBench tasks vs Speed’s 125, including 23/125 hard tasks vs 14. It also gained 12 MATH-500 answers. |
| **Tuned uncapped** · CLI control | Check whether the budget is cutting off useful work | It solved 472/500 math questions, two more than Deep. On coding, 97/300 replies had no final answer. |

**Where Speed lost.** On coding, packaged Strata with the same IQ2_S files solved 141/300. Speed also trailed Compact on tool selection and strict multiple-choice formatting. These results come from one desktop and one pass per main configuration.

### What low, concise and 1,024 each do

1. **Low** sets `reasoning_effort="low"`. This asks Qwen to spend less effort on reasoning. Both Speed and Deep keep it.
2. **Concise** appends this exact line once to the outgoing user turn. It leaves the requested final format up to the user.

   > Keep your private reasoning as short as possible. Follow the original answer instructions exactly.

3. **The reasoning budget** asks Strata to wrap up the reasoning phase if it reaches 1,024 or 3,072 tokens. Short answers can finish earlier. The model has **8,192 generated tokens total** for reasoning, the transition and the visible reply. Input, tools and conversation history share the larger 131,072-token context with that reply. The budget cannot guarantee that a final answer will fit.

On the 64-prompt low-effort screen, adding just the concise line cut reasoning tokens by **47.5%** while decode stayed near 389 tokens/s. The separate 1,024 budget mattered most when the model kept working on a question it would still get wrong. On the 600 development questions, **12 requests accounted for 71.21 of 76.89 seconds saved**. The median barely moved and p95 rose by 44 ms.

![Same engine, same 600 development questions. p95 went from 2.543 to 2.587 seconds. p99 fell from 9.422 to 4.694 seconds. Time on 42 shared misses fell from 112.08 to 66.03 seconds.](docs/figures/latency.png)

### Exact model and configuration names

This key applies to the **original 0.2.29 study**. The [new version study has its own key](results/repeat/README.md). **Compact** is a Strata distribution. **Speed** and **Deep** are request settings on the tuned distribution. The profile uses existing Qwen weights without retraining them.

| Arm | Name in the results | Exact model or OpenCode selection | Serving configuration |
|---|---|---|---|
| A | Strata Compact v2 | `qwen4-35b-a3b-compact` | Packaged `Qwen4-35B-A3B-Compact.strata`, PLE Q4, vision loaded, MTP 2, 512-token prefill |
| B | Packaged IQ2_S | `qwen4-35b-a3b-gsq-rco-iq2_s` | Packaged native engine with the same model files as C–E, automatic expert placement, MTP 3, 4,096-token prefill |
| C | Tuned uncapped | `qwen4-35b-a3b-gsq-rco-iq2_s` | Custom CUDA engine, adaptive DFlash2 up to 6, 2,048-token prefill, no separate budget |
| D | Speed 1,024 | `strata/qwen4-35b-a3b-gsq-rco-iq2_s#speed` | C with `reasoning_budget_tokens=1024` |
| E | Deep 3,072 | `strata/qwen4-35b-a3b-gsq-rco-iq2_s#deep` | C with `reasoning_budget_tokens=3072` |

A–C still have the 8,192-token overall limit. A and B use packaged engine component `0.1.77`. All tuned requests use the API model ID in C. The `#speed` and `#deep` suffixes are OpenCode selections. B–E use the ISTA-DASLab GSQ-RCO-IQ2_S trunk and the Unsloth IQ4_NL side table. See the [historical setup](https://github.com/evanking12/qwen4-goodputmaxx/blob/4ea50459b000866320dd42a48e670a5ae9a09160/docs/run.md) and [engine hashes](results/sources.json).

## Check the numbers

Run these offline with Python 3.11+ from the repository root. No GPU, weights or third-party packages are needed.

```sh
python3 results/repeat/verify.py
python3 results/extended/verify.py
python3 results/verify.py
```

The [CSV guide](results/README.md) covers 21,600 version-study responses, 5,296 supplemental observations and 11,504 original observations. Many prompts repeat across settings. The [replay guide](evaluation/README.md) rebuilds the 600 routine prompts from pinned sources. [Sources and notices](THIRD_PARTY.md) credit the upstream projects.

---

## Full benchmark report

<!-- report:start -->

**One RTX 4080 SUPER · Qwen4-35B-A3B · December 17–18, 2026**

### Current results on Strata 0.2.34

**Goodput** counts answers that passed the grader, showed visible text within 2 seconds and finished within 10 seconds, divided by the active minutes spent on **all** requests. Wrong, late and empty replies all cost time. One local client kept one serving slot busy. Loading, warmup, scoring and idle gaps are excluded.

We ran the port, packaged Speed and Compact v3, then repeated them in reverse order. Each setup saw the [same 600 reserved questions](evaluation/selection.csv) twice. The set includes 200 GSM8K math problems, 200 CRUXEval Python output predictions, 100 IFEval instruction checks and 100 inventory lookups. These are the original held-out cases replayed for consistency. There are 600 distinct questions.


| Strata 0.2.34 | Correct / 1,200 | Correct on time | Goodput / min | Median / p95 ms | Decode tok/s | GPU J/correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact v3 | 1,074 (89.50%) | 1,010 | **34.65** | 644 / 5,516 | 159.65 | 342 |
| Speed · packaged | 1,053 (87.75%) | 1,039 | **84.16** | 283 / 2,277 | 374.54 | 188 |
| Speed · custom | 1,052 (87.67%) | 1,036 | **85.31** | 276 / 2,413 | 376.73 | 188 |


Packaged Speed got **21 fewer answers right overall**, yet delivered **29 more correct answers within both deadlines**. It completed all 1,200 requests in **12 minutes 21 seconds** of active time versus **29 minutes 9 seconds** for Compact v3. GPU energy is an estimate from board samples and excludes CPU and host memory.

The paired 95% interval for the packaged profile’s **2.43×** rate was **2.22–2.67×**. The observed accuracy change was −1.75 percentage points [−4.08, +0.58]. The custom port reached **2.46×** relative to Compact and **1.014×** [0.975, 1.054] relative to packaged Speed. The interval for the latter includes a tie. These intervals reflect the prompt mix on this machine.

#### Where the time went


| Setup | Input tokens | Generated tokens | Read s | Decode s | Active s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact v3 | 808,694 | 224,900 | 337.60 | 1,408.71 | 1,749.14 |
| Speed · packaged | 808,694 | 203,887 | 193.24 | 544.36 | 740.70 |
| Speed · custom | 808,694 | 201,180 | 192.34 | 534.02 | 728.66 |


The engine spent about **864 fewer seconds generating** and **144 fewer seconds reading** on packaged Speed. Timing comes from the [individual requests](results/repeat/requests.csv). Engine counters and the client clock cover slightly different intervals. Counts include reasoning tokens. Speed used low effort, the same concise prompt as Compact and a separate 1,024-token reasoning budget.

### Compact v2, Compact v3 and the port

Compact v2 and v3 are different model files. Strata 0.2.29, 0.2.33 and 0.2.34 are software releases. Both generations of Speed use IQ2_S weights. We compared the old and new setups on 0.2.29 and 0.2.33 in a separate series, then repeated the series with the same reasoning budget for everyone.

![Rates on Strata 0.2.29 and 0.2.33 in both launch orders with main and equal reasoning budgets.](docs/figures/versions.svg)

- **Stock improved.** Upgrading both Compact and Strata raised goodput from 24.14 to 37.43. On 0.2.33 with equal budgets, v2 and v3 delivered 39.25 and 39.55. V3 improved accuracy from 82.58% to 88.58%.
- **The older build held up.** It delivered 81.23 vs 85.46 for the port, and answered more Python predictions correctly. Removing one repeated long failure on both sides erased the rate gain. That question remains in the reported results.
- **The packaged profile kept its advantage.** With equal budgets on 0.2.33, it delivered 84.51 vs 39.55 for Compact v3. The custom port delivered 85.37.

The [version study](docs/versions.md) includes all 36 launches, opposite-order results, sensitivity checks and paired comparisons. The [supplement](docs/extended.md) covers the separate development prompts, queueing and retrieval up to 120K. Compact finished the full retrieval workload sooner with prefix reuse. Routine goodput cannot predict every workload.

### Original holdout on Strata 0.2.29 and Compact v2

**The remaining sections preserve the December 17 study.** Compact here means v2. Speed and Deep ran on the earlier custom build. The original **3.58×** result used one pass and a different baseline from the **2.43×** packaged comparison above.

![Original holdout on 0.2.29. Compact v2 and the earlier custom Speed build delivered 21.92 and 78.45 correct, on-time answers per active minute.](docs/figures/holdout.png)


Speed finished the 600 held-out routine questions in **6 minutes 44 seconds of active request time**. Strata Compact took **20 minutes 53 seconds**. Speed got 35 more answers right and 70 more answers right within the deadlines. The comparison includes different model files, engine settings and reasoning limits.

The practical choice depends on the task. Speed kept the queue moving. On hard programming questions, Deep solved more problems even per hour. Strict tool selection and response formatting remain weaknesses.

A is packaged Strata Compact. B uses the packaged native engine with the same IQ2_S files as the tuned configurations. C, D and E are the tuned engine with no separate budget, Speed 1,024 and Deep 3,072 respectively. The [experiment design](docs/methods.md) records model files, sampling, scoring and how the trials were paired.

### What counted as useful work?

For routine questions, a response had to pass its grader, show visible answer text within two seconds and finish within ten seconds. Divide the number that met all three requirements by the sum of **all** request times in minutes. A late or incorrect request still uses time. This measures one busy local client. It excludes loading, warmup, grading and idle time between requests.

| Held-out routine set | Strata Compact | Speed 1,024 |
|---|---:|---:|
| Correct / 600 | 504 (84.00%) | 539 (89.83%) |
| Correct and on time / 600 | 458 | 528 |
| Correct per active minute, ignoring deadlines | 24.125 | 80.084 |
| Active seconds | 1,253.49 | 403.82 |
| **Correct and on time per active minute** | **21.92** | **78.45** |
| Median / p95 finish, all 600 | 628 / 5,097 ms | 294 / 2,613 ms |
| p99 finish, all 600 | 34.086 s | 4.118 s |
| Median / p95 first visible text | 372 / 2,402 ms (599) | 195 / 1,252 ms (597) |
| Engine prefill tokens/s | 2,713 | 4,026 |
| Engine decode tokens/s | 170.24 | 366.57 |
| Generated tokens / active second | 149.83 | 274.34 |
| Reasoning / total generated tokens | 137,317 / 187,816 | 54,161 / 110,786 |
| Estimated GPU joules per correct answer | 700 | 204 |
| Peak observed GPU memory | 14,133 MiB | 15,555 MiB |
| Request errors / length stops | 0 / 1 | 0 / 1 |

Both arms received the same prompt texts and input token counts, 404,347 per arm, with zero reported prefix reuse. Speed generated **41% fewer tokens** and decoded **2.15×** as many tokens per engine second. Its **3.58×** goodput combines time saved and more answers meeting both deadlines. Higher GPU memory use is one cost.

#### Where the accuracy changed

| Task | Compact | Speed | Newly right / newly wrong | Correct on time, Compact → Speed |
|---|---:|---:|---:|---:|
| GSM8K arithmetic | 180/200 | 189/200 | 13 / 4 | 180 → 188 |
| CRUXEval output prediction | 153/200 | 163/200 | 28 / 18 | 145 → 163 |
| IFEval instruction checks | 73/100 | 87/100 | 16 / 2 | 56 → 77 |
| Inventory lookup | 98/100 | 100/100 | 2 / 0 | 77 → 100 |
| **All four** | **504/600** | **539/600** | **59 / 24** | **458 → 528** |

Of 600 matched answers, 480 passed in both arms and 37 failed in both. The accuracy difference was **+5.83 percentage points** (paired 95% score interval **+2.93 to +8.89**). Both retrieved every inventory value. Two Compact responses failed the six-digit-only format. IFEval checks specified constraints, so its result says little about open-ended writing quality.

#### How sensitive is 3.58×?

The estimated gain was 56.53 correct, on-time answers per active minute. The paired 95% bootstrap interval for that **difference** was +45.19 to +67.70. A second analysis resampled matched IDs within each task to hold the task mix fixed. Its 95% interval for the **ratio** was **2.78× to 4.58×**.

Two additional checks test how much the definition matters. Counting every correct answer regardless of latency gave **3.32×** (80.084 vs 24.125 per minute). Removing all 100 IFEval questions while keeping the deadlines gave **3.10×** (133.76 vs 43.21). These are post hoc sensitivity checks on the same pass. They do not measure variation across launches, seeds, hardware or new task mixes.

### Which change helped?

The held-out set compared only Speed with Compact. The earlier development set lets us separate three different decisions.

| Configuration on the same 600 development IDs | Correct | On time and correct | Per active minute | Decode tok/s |
|---|---:|---:|---:|---:|
| A · Compact | 509 | 474 | 24.43 | 163 |
| B · Packaged Strata, matched IQ2_S files | 560 | 547 | 54.66 | 265 |
| C · Tuned, no separate reasoning limit | 555 | 548 | 67.06 | 356 |
| D · Tuned Speed | 556 | 550 | 79.82 | 351 |

**Keep the model files fixed.** Speed delivered 46.0% more timely successes per minute than B but got four fewer questions right, with eight gains and 12 losses. The paired interval for accuracy was −2.30 to +0.87 points. That crosses zero and extends beyond the prespecified ±2 point equivalence band. Accuracy parity is unresolved. Removing all 16 IDs with reported prefix reuse in B left a 44.8% rate gain and the same four-answer deficit. Eleven of the 12 losses also occurred in C, so the budget alone cannot explain most of them.

**Change only the budget.** C and D were interleaved. Speed gained three answers and lost two, an accuracy change of +0.17 points (95% interval −0.76 to +1.16). Its decode rate actually fell slightly, yet goodput rose **19.0%**. A net loss of one CRUXEval answer failed the stricter no-task-loss rule. The recommendation is workload-specific.

| Development cases | Count | Time with no separate limit | Time with Speed | Time saved |
|---|---:|---:|---:|---:|
| Wrap-up triggered | 12 | 115.99 s | 44.78 s | 71.21 s |
| All others | 588 | 374.31 s | 368.63 s | 5.69 s |
| Total, before rounding | 600 | 490.30 s | 413.41 s | 76.89 s |

**Two percent of requests accounted for 92.6% of the time saved.** Six of those 12 were correct in each arm. None met both deadlines and passed under Speed. Ending those requests sooner helped the next ones. At the same mix, 10,000 requests would save about **21 minutes of active time**. That is a projection. A workload with few long replies could see little improvement. Nine of the held-out Speed requests triggered wrap-up, all on IFEval. There was no uncapped holdout arm to estimate their savings.

#### What happens when an answer never arrives?

A low budget is most useful when a long attempt is going nowhere. We cannot know that at submission time. We can check what happened to the **same questions** after both runs. On the 42 development questions both configurations answered incorrectly, elapsed time fell from **112.08 to 66.03 seconds**. That saved **46.04 seconds** even though none became correct. The five shared misses where Speed triggered wrap-up consumed 60.59 vs 15.30 seconds.

Four uncapped requests exhausted the entire 8,192-token allowance. Together they used 84.58 seconds. With Speed those same four took 27.48 seconds, one became correct and one still exhausted the limit. These groups overlap. Their savings should not be added, and the four selected for a bad uncapped outcome are a retrospective example.

| Same engine, 600 interleaved questions per setting | Tuned uncapped | Speed 1,024 |
|---|---:|---:|
| p50 completion | 0.295 s | 0.291 s |
| p95 completion | 2.543 s | 2.587 s |
| p99 completion | 9.422 s | 4.694 s |
| Slowest request | 28.665 s | 16.803 s |
| Time on wrong or late requests | 179.16 s | 97.81 s |
| Reasoning tokens | 87,921 | 53,287 |
| Responses with no final text | 6 | 4 |
| Length stops | 4 | 1 |

**p95** is the time by which roughly 95% of replies finished. **p99** describes the slowest edge of the distribution, with only about six requests above it in a run of 600. We use elapsed client time for every attempt, including empty and incomplete responses. The p99 fell about 50%, while p95 was 44 ms higher. This is consistent with protecting against rare stalls while leaving ordinary requests much the same.

An exploratory paired bootstrap by task gives a 95% interval of −0.508 to +0.255 seconds for the p95 change and −13.075 to −0.579 seconds for p99, Speed minus uncapped. The latter is wide. A handful of slow prompts have outsized influence. The [tail calculation](results/latency.py) uses 4,000 resamples and linear interpolation at (n − 1) × p.

#### Does the concise line itself help?

**Change only the instruction.** On a separate 64-question screen with the tuned engine and no separate budget, adding the concise sentence cut reasoning tokens from 22,218 to 11,667. Decode stayed near 389 tokens/s. Timely successes per minute rose from 37.76 to 58.13, while accuracy moved from 60 to 59 correct. Compact with native prompting scored 55 vs 54 with matched prompting and took 421 vs 207 seconds. These small screens cannot establish accuracy equivalence. Both sides of the 3.58× comparison already received the concise instruction.

On the same 64 low-effort requests, completion p95 moved from 7.029 to 3.273 seconds and p99 from 15.076 to 7.116. One fewer answer passed and the median rose from 0.371 to 0.389 seconds. With only 64 examples, p99 depends largely on the two slowest observations. These figures describe this screen, with no separate budget in either arm.

#### When requests queue up

At 0.8 arrivals per second, two tuned configurations got exactly the same 45 of 48 questions right. Request eight failed in both. With no separate budget it generated 8,192 tokens and took about 14.5 seconds. Speed returned after 1,055 tokens in about 2.2 seconds. **Fourteen subsequent correct replies met deadlines they had missed** in the uncapped trace. On-time successes rose from 31 to 45.

![Completion time per request in the 0.8 arrival replay. Request eight failed in both runs. Speed reduced its duration and fourteen later correct replies met both deadlines.](docs/figures/queue.png)

With that arrival schedule, p95 fell from **15.730 to 1.125 seconds** and p99 from **16.927 to 1.701 seconds**. These include queueing behind earlier requests. At 48 requests, p99 sits between the two longest waits. This example shows how **one** long failure can affect the rest of a short trace. It does not predict steady-state p99 for a production service.

At four requests in flight, both delivered 34 correct on time. Speed finished the trace in 19.61 s vs 32.28 s. These short [AIPerf traces](results/load_metrics.csv) reuse a 48-prompt set and count wall time from first submission through last completion. One slow request can dominate such a short test.

### Harder tasks expose tradeoffs

![Paired accuracy changes by benchmark. Speed beats Compact on routine, math and coding, loses on tools and strict formatting, and trails the matched-weight packaged engine on coding.](docs/figures/accuracy.png)

Each cell counts correct responses from a single attempt per problem. Public tasks use local scoring and fixed subsets. Deep ran only on math and code.

| Test | N | A Compact | B Packaged IQ2_S | C Tuned uncapped¹ | D Speed | E Deep |
|---|---:|---:|---:|---:|---:|---:|
| MATH-500 | 500 | 411 | 468 | 472 | 458 | 470 |
| LiveCodeBench Python | 300 | 100 | 141 | 126 | 125 | 146 |
| ↳ Hard subset | 125 | 8 | 20 | 11 | 14 | 23 |
| BFCL v4 single turn | 300 | 261 | 250 | 251 | 251 | — |
| MMLU-Pro strict | 420 | 286 | 262 | 266 | 264 | — |
| ↳ Same replies, choice extracted | 420 | 292 | 340 | 343 | 339 | — |

¹ All arms kept the 8,192 generated-token allowance. “Uncapped” removes just the separate reasoning budget. Indented rows overlap their parent.

![Coding comparison. Deep solved 146 across all 300 tasks and 23 on the 125 hard problems, where it delivered 63.3 correct solutions per active hour.](docs/figures/coding.png)

**Programming.** Deep solved 21 more than Speed, with 26 gains and five losses (+7.00 points, paired 95% interval +3.61 to +10.95). Speed still solved more per minute across the full 300, 5.99 vs 4.99. On the 125 hard problems, Deep won on both count and rate, 23 vs 14 solutions and 63.3 vs 54.4 solutions per active hour. The hard-subset rate difference is uncertain. These are single Python submissions, excluding test execution time.

The choice of baseline changes the conclusion. Speed beat Compact by 25 solutions but trailed matched-weight B by 16 (−5.33 points, interval −10.19 to −0.64). Deep led B by five, with an inconclusive interval of −3.34 to +6.72 points. Simply dropping the budget left 97 tuned responses with no final answer. Length stops were 33, 94, 100, 31 and 30 across A–E. These categories can overlap. One Compact submission hit the grading sandbox resource limit and counted as a failure.

**Math.** Deep recovered 12 Speed misses without losing any Speed passes. Its timely rate fell from 73.20 to 60.90 per minute. The tuned engine without a separate limit solved two more than Deep.

**Tools.** Speed lost 14 Compact passes and gained four (−3.33 points, interval −6.53 to −0.63). Both tuned arms scored 251/300. The budget did not trigger here. A comparison with the same weights, same prompts and only the tool scheduler toggled would help isolate this.

**Formatting.** Strict MMLU-Pro required a single letter. Speed trailed Compact by 22. Using an upstream extractor on those same replies reversed the comparison to a 47-answer lead. The strict score remains primary. This difference matters for applications that parse exact output.

### Benchmark tables

The tables below cover **Strata 0.2.29**. See the [0.2.34 table](docs/report.md#current-results-on-strata-0234) for the packaged Speed profile. The historical tables use [per-request measurements](results/measurements.csv) and [engine statistics](results/metrics.csv). Each benchmark has its own difficulty, output lengths and grader. Compare configurations **within a table**. The units below apply to every serial benchmark.

- **Correct** counts all grader passes. **On time¹** counts passes that also met both deadlines.
- **Read tok/s** divides new input tokens by engine prefill seconds. **Decode tok/s** divides all generated tokens, including reasoning, by engine generation seconds.
- **Correct/min** includes late passes. **Goodput** counts only timely passes per active minute. Both use the sum of client times for all attempts including failures.
- **GPU J/correct** divides estimated GPU energy across *all attempts* by the number correct. It includes energy spent on mistakes. We integrated board power sampled every 500 ms. CPU and system energy are excluded. Initial C/D development timings had approximate power alignment.
- **p95 and p99** are seconds from submission to completion across all attempts. First visible text is a separate measure.

¹ The routine and MMLU-Pro deadlines are 2 seconds to visible text and 10 seconds to finish. Math, code and tools use 10 and 60 seconds. For tool-only replies, first tool payload replaces first visible text.

**What was tested.** GSM8K requires an exact final integer line. CRUXEval checks a Python value and type. IFEval checks all requested constraints. Inventory requires exactly the recovered six digits. MATH-500 uses symbolic verification. LiveCodeBench runs single Python submissions against public and private tests in isolation. BFCL checks single-turn tool calls and cases where no tool is relevant. MMLU-Pro uses strict letter-only scoring first. See [source revisions](results/sources.json), [selected external cases](evaluation/external.csv) and [grader definitions](docs/methods.md).


#### Held-out routine · 600

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 504 | 458 | 2,713 | 170 | 24.12 | 21.92 | 700 | 5.097 | 34.086 |
| Speed | 539 | 528 | 4,026 | 367 | 80.08 | 78.45 | 204 | 2.613 | 4.118 |

#### Development · 600

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 509 | 474 | 2,796 | 163 | 26.23 | 24.43 | 629 | 4.966 | 33.229 |
| Packaged IQ2_S | 560 | 547 | 2,497 | 265 | 55.96 | 54.66 | 238 | 3.359 | 9.480 |
| Tuned uncapped | 555 | 548 | 3,979 | 356 | 67.92 | 67.06 | 232 | 2.543 | 9.422 |
| Speed | 556 | 550 | 3,966 | 351 | 80.69 | 79.82 | 196 | 2.587 | 4.694 |

#### LiveCodeBench · 300

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 100 | 79 | 530 | 191 | 0.93 | 0.73 | 18,629 | 44.651 | 48.222 |
| Packaged IQ2_S | 141 | 132 | 2,557 | 309 | 2.62 | 2.45 | 5,862 | 28.234 | 29.018 |
| Tuned uncapped | 126 | 120 | 4,089 | 404 | 2.94 | 2.80 | 5,757 | 22.640 | 23.825 |
| Speed | 125 | 125 | 3,778 | 423 | 5.99 | 5.99 | 2,845 | 19.940 | 21.922 |
| Deep | 146 | 146 | 3,836 | 416 | 4.99 | 4.99 | 3,406 | 20.041 | 21.121 |

#### LiveCodeBench hard subset · 125

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 8 | 1 | 370 | 192 | 0.11 | 0.01 | 159,343 | 46.821 | 48.479 |
| Packaged IQ2_S | 20 | 16 | 2,820 | 308 | 0.49 | 0.39 | 31,262 | 28.629 | 29.117 |
| Tuned uncapped | 11 | 9 | 4,410 | 399 | 0.34 | 0.28 | 50,039 | 22.944 | 24.131 |
| Speed | 14 | 14 | 3,865 | 419 | 0.91 | 0.91 | 18,788 | 21.278 | 22.002 |
| Deep | 23 | 23 | 3,942 | 412 | 1.05 | 1.05 | 16,092 | 20.881 | 21.859 |

#### MATH-500 · 500

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 411 | 373 | 426 | 198 | 7.67 | 6.96 | 2,264 | 35.762 | 39.187 |
| Packaged IQ2_S | 468 | 458 | 832 | 330 | 31.94 | 31.25 | 460 | 7.341 | 25.175 |
| Tuned uncapped | 472 | 467 | 1,469 | 468 | 53.32 | 52.76 | 318 | 3.971 | 14.420 |
| Speed | 458 | 458 | 1,437 | 484 | 73.20 | 73.20 | 231 | 2.834 | 3.599 |
| Deep | 470 | 470 | 1,461 | 477 | 60.90 | 60.90 | 279 | 4.034 | 7.897 |

#### BFCL v4 single turn · 300

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 261 | 260 | 3,009 | 196 | 56.55 | 56.34 | 299 | 1.671 | 2.774 |
| Packaged IQ2_S | 250 | 250 | 1,939 | 333 | 77.83 | 77.83 | 173 | 1.254 | 2.006 |
| Tuned uncapped | 251 | 251 | 3,185 | 423 | 103.55 | 103.55 | 150 | 1.029 | 1.703 |
| Speed | 251 | 251 | 3,193 | 426 | 109.44 | 109.44 | 146 | 0.882 | 1.500 |

#### MMLU-Pro strict · 420

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 286 | 249 | 1,046 | 192 | 10.32 | 8.98 | 1,673 | 31.669 | 34.534 |
| Packaged IQ2_S | 262 | 261 | 1,290 | 302 | 24.10 | 24.01 | 588 | 6.204 | 25.871 |
| Tuned uncapped | 266 | 265 | 2,465 | 417 | 41.48 | 41.32 | 402 | 2.911 | 15.631 |
| Speed | 264 | 263 | 2,425 | 393 | 64.49 | 64.25 | 255 | 2.520 | 3.059 |

#### MMLU-Pro extracted choice · same 420 replies

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 292 | 249 | 1,046 | 192 | 10.53 | 8.98 | 1,639 | 31.669 | 34.534 |
| Packaged IQ2_S | 340 | 317 | 1,290 | 302 | 31.28 | 29.16 | 453 | 6.204 | 25.871 |
| Tuned uncapped | 343 | 322 | 2,465 | 417 | 53.49 | 50.21 | 312 | 2.911 | 15.631 |
| Speed | 339 | 324 | 2,425 | 393 | 82.82 | 79.15 | 198 | 2.520 | 3.059 |

#### Prompt and profile checks · same 64 development prompts

| Setup | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | GPU J/correct | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact native | 55 | 40 | 2,303 | 169 | 7.84 | 5.70 | 2,192 | 33.655 | 60.385 |
| Compact | 54 | 46 | 2,306 | 165 | 15.69 | 13.36 | 951 | 12.995 | 35.469 |
| Packaged IQ2_S | 57 | 54 | 2,967 | 254 | 25.34 | 24.00 | 499 | 5.569 | 26.720 |
| Tuned uncapped | 59 | 58 | 4,557 | 387 | 54.00 | 53.08 | 295 | 3.125 | 9.098 |
| Speed | 59 | 58 | 4,564 | 340 | 69.42 | 68.25 | 226 | 2.973 | 3.655 |
| Tuned low alone | 60 | 59 | 4,832 | 389 | 38.40 | 37.76 | 437 | 7.029 | 15.076 |
| Tuned low + concise | 59 | 57 | 4,785 | 389 | 60.17 | 58.13 | 278 | 3.273 | 7.116 |


Compact native leaves out the explicit effort and suffix. Tuned low alone and tuned low + concise form a separate paired screen on the same engine without a budget. That concise control repeats C in another visit. All 64 quick prompts come from development. The hard coding and extracted-choice rows overlap the full sets above.

#### AIPerf load tests · 48 requests per profile

These rates use **wall time** from the first submission to the last completion. Output tokens/s includes waiting and idle gaps in that window. The client recorded completion latency including queueing. The 12 profiles reused the same 48 prompts, with one serving slot. Packaged IQ2_S reported substantial prompt reuse in the concurrency and arrival profiles. These are warm-serving observations. No per-request power readings are available for this load comparison.


| Traffic and profile | Correct | On time¹ | Wall s | Output tok/s | Correct/min | Goodput | p95 s | p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial · Compact | 41 | 41 | 62.12 | 150.0 | 39.60 | 39.60 | 1.970 | 15.775 |
| Serial · Packaged IQ2_S | 46 | 46 | 38.06 | 207.5 | 72.52 | 72.52 | 1.237 | 8.200 |
| Serial · Tuned uncapped | 45 | 45 | 33.38 | 334.5 | 80.88 | 80.88 | 1.121 | 8.863 |
| Serial · Speed | 45 | 45 | 19.92 | 202.5 | 135.57 | 135.57 | 1.126 | 1.656 |
| 4 in flight · Compact | 41 | 9 | 60.91 | 153.0 | 40.39 | 8.87 | 26.193 | 28.153 |
| 4 in flight · Packaged IQ2_S | 45 | 39 | 39.31 | 285.2 | 68.68 | 59.52 | 24.022 | 24.106 |
| 4 in flight · Tuned uncapped | 45 | 34 | 32.28 | 346.0 | 83.65 | 63.20 | 15.471 | 16.491 |
| 4 in flight · Speed | 45 | 34 | 19.61 | 205.6 | 137.68 | 104.02 | 2.894 | 3.868 |
| 0.8 req/s · Compact | 41 | 5 | 67.77 | 137.5 | 36.30 | 4.43 | 45.901 | 52.668 |
| 0.8 req/s · Packaged IQ2_S | 46 | 35 | 58.94 | 135.0 | 46.82 | 35.63 | 13.836 | 14.447 |
| 0.8 req/s · Tuned uncapped | 45 | 31 | 58.92 | 189.5 | 45.82 | 31.57 | 15.730 | 16.927 |
| 0.8 req/s · Speed | 45 | 45 | 58.92 | 68.4 | 45.82 | 45.82 | 1.125 | 1.701 |


### Why stop at 1,024?

Earlier tests enabled the experimental few-row quantized prefill path. They are reported separately from the main study, which used normal prefill. The [earlier rows](results/budget_sweeps.csv) use the same low effort, concise line, 8,192-token allowance and routine deadlines. They reuse development questions. We did not collect comparable board energy for these sweeps.

The best **tested goodput in the complete 600-question budget sweep** came at 1,024. An additional sweep found even shorter budgets could be faster. At 248, four fewer questions passed overall than at 1,024, with one gain and five losses. The 512 setting lost one net pass. We favored 1,024 for the complete validation and greater reasoning room. These data do not establish a universal optimum.

The lower sweep stopped after 2,298 completed requests. We retained only the complete 16-request blocks, leaving 572 matched questions per setting and excluding ten unmatched observations. Compare the lower budgets with the 1,024 row in **their own table**.


#### Earlier 600-question sweep

| Budget | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | p95 s | p99 s | Length stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncapped | 553 | 547 | 4,557 | 411 | 83.21 | 82.31 | 2.020 | 7.123 | 1 |
| 1,024 | 555 | 548 | 4,543 | 388 | 97.18 | 95.95 | 1.961 | 4.357 | 0 |
| 2,048 | 554 | 546 | 4,545 | 392 | 90.07 | 88.77 | 2.019 | 5.883 | 0 |
| 3,072 | 554 | 546 | 4,550 | 398 | 88.69 | 87.41 | 2.020 | 6.655 | 0 |

#### Lower budgets · 572 matched questions

| Budget | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | p95 s | p99 s | Length stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 248 | 522 | 522 | 4,576 | 398 | 98.67 | 98.67 | 1.794 | 3.723 | 1 |
| 512 | 525 | 525 | 4,607 | 384 | 97.91 | 97.91 | 1.974 | 3.653 | 0 |
| 768 | 524 | 518 | 4,613 | 387 | 95.64 | 94.55 | 2.035 | 3.658 | 0 |
| 1,024 | 526 | 520 | 4,616 | 387 | 94.02 | 92.95 | 2.002 | 4.369 | 0 |

#### Few-row prefill · 64 prompts per visit

| Visit | Correct | On time¹ | Read tok/s | Decode tok/s | Correct/min | Goodput | p95 s | p99 s | Length stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off · A1 | 58 | 57 | 5,029 | 405 | 65.39 | 64.26 | 3.359 | 5.533 | 0 |
| On · B1 | 59 | 58 | 5,169 | 437 | 51.63 | 50.76 | 3.361 | 10.508 | 1 |
| On · B2 | 59 | 58 | 5,181 | 445 | 48.02 | 47.21 | 3.365 | 13.711 | 1 |


The 64-prompt prefill check changed the kernel used for eligible small expert groups. Reading 60,848 tokens sped up about 2.9% across the two enabled visits relative to the single off visit. The model generated 16,622, 24,741 and 27,494 tokens in A1, B1 and B2. The resulting end-to-end times were 53.22, 68.56 and 73.72 seconds. With different output lengths and no final reversed control, that small prefill win was insufficient to enable the switch by default.

### How much did the CUDA kernel change help?

In a separate December 16 experiment, we changed the grouped expert kernel on the same RTX 4080 SUPER. Both versions reused weights across up to four tokens, with the same IQ2_S files, adaptive DFlash2, RAM-resident PLE table and 10,240 expert slots. Only the gate/up kernel changed from variant 6 to 19. Both used down projection 9, hence the names 609 and 1909.

[Variant 19](runtime/kernels/group.cu) stages aligned Q8_1 activations in 16-byte loads and falls back to the scalar path for unaligned inputs. Its CUDA launch bounds target two 512-thread blocks per streaming multiprocessor. The compiler reported 56–64 registers per thread and no spills across the six optimized formats.

| Separate kernel test | 609 decode tok/s | 1909 decode tok/s | Paired change in tok/s (95% interval) |
|---|---:|---:|---:|
| Concise, 64 turns per pass | 467.27 | 473.24 | +5.97 (+2.54 to +9.00) |
| Same output hashes, 55 of those turns | 460.00 | 465.68 | +5.69 (+2.99 to +8.32) |
| Tool use, 3 problems | 316.44 | 310.38 | −6.06 (−8.94 to −2.46) |
| Fixed lengths, 80 requests | 329.76 | 330.53 | +0.77 (−2.64 to +4.03) |

The warm service ran each concise prompt and effort combination twice per kernel in balanced blocks. The bootstrap kept repeated visits and efforts together by prompt ID. On the identical-output subset, selected after the run, client time fell **0.95%**. The tool sample was small and the fixed-length interval includes zero. These [kernel measurements](results/repeat/kernel.csv) isolate one incremental optimization. The full serving comparison also changes other parts of the system.

### Scope

The original study contains 11,504 request observations including 576 under load. The 4,880 earlier budget and prefill observations are separate. Repeated visits, subsets and secondary grades are dependent. Speed went first on the original holdout. The [later study](docs/versions.md) reversed launch order and benchmarked the rebuilt code. The [retrieval checks](docs/extended.md) cover two synthetic tasks. These are local measurements on one GPU, with no general claim about repository repair or leaderboard performance.

[Methods and settings](docs/methods.md) · [Verify the measurements](results/README.md) · [Replay the holdout](evaluation/README.md) · [Home](README.md)

<!-- report:end -->
