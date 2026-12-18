# Verify the numbers

For the **36-launch version comparison**, run `python3 repeat/verify.py` from this directory. The [repeat guide](repeat/README.md) explains the 21,600 rows and four separate sets of comparisons. Run `python3 extended/verify.py` for the [development, prompt, load and retrieval panels](extended/README.md).

## Original 11,504 observations

Run `python3 verify.py` from this directory with Python 3.11+ and assertions enabled. No network access, model or third-party package is required. Expected output includes **3.578×** on the holdout, **3.320×** without deadlines and **3.095×** excluding IFEval. The displayed two-decimal ratios use the underlying unrounded values.

The script checks timing eligibility, counts, elapsed time, throughput, energy totals where recorded, paired changes and score intervals across 299 summaries and 461 pairs. It also checks 12 load profiles and the development budget triggers. It computes a new task-stratified holdout ratio interval. This verifies arithmetic from supplied scores. It cannot independently recover the original text, power traces, changed-answer counts or test executions.

## Files

| File | Unit and key |
|---|---|
| [measurements.csv](measurements.csv) | 12,608 scoring rows keyed by phase, arm and case_hash. Exclude `mmlu-choice` to get 10,928 serial request observations. |
| [metrics.csv](metrics.csv) | One phase, group and arm. Start with `group=all`. Views and subgroups overlap. |
| [paired.csv](paired.csv) | One phase, group, base and other. Positive values favor other. `pp`, `lo` and `hi` are percentage points. `rate_delta_ci` is an absolute difference per active minute. |
| [load.csv](load.csv) | 576 load requests keyed by arm, mode and case_hash. Nanoseconds are relative to first submission per profile. |
| [load_metrics.csv](load_metrics.csv) | 12 load profiles. `timely_min` uses the entire wall window. |
| [sources.json](sources.json) | Revisions, seed, source digests and hashes of the binaries measured. |

## Reading the rows

- **A** is stock Compact with matched prompts. **B** is packaged IQ2_S with the same model files as the tuned arms. **C** is tuned with no separate budget. **D** is Speed 1,024. **E** is Deep 3,072. **A0** uses native Compact prompting. **F** is C without the concise line. **CplainControl** restores it. The latter three are quick diagnostics.
- `case_hash` is the first 24 hex digits of SHA-256 over the UTF-8 benchmark ID. Pair within a phase. `task` identifies a workload. `subject` and `level` supply subgroups where available. `dev-cold` excludes IDs with any reused input, and `outside-screen` excludes quick IDs from development.
- `passed` is a binary grade. `timely` requires that grade plus both deadlines and a completed response. `empty`, `error` and `length` can overlap. `retrieved` is meaningful for inventory. `valid_window` marks completed timing windows. Empty cells indicate unavailable or inapplicable readings.
- `ms` is request duration. `first_ms` uses visible content or a tool delta when only a tool was returned. `visible_ms` and `tool_ms` keep these separate. `prefill_ms` and `decode_ms` are engine timings. `gpu_j` estimates board joules. Pairs of latency values in summaries are p50 and p95.
- `generated` includes `reasoning`. `input` includes `cached`. `drafted` and `accepted` are engine counters. `engine_passes` above one marks a budget wrap-up where this diagnostic was available. `finish` is the API stop reason.
- `hits_min` counts correct, timely responses per active minute. `correct_min` removes deadlines. `active_s` is summed client duration. Load `first_visible_ms` is relative to submission. `end_ns` and `submit_ns` share the same profile clock.

The serial targets are 2 s first visible / 10 s finish for routine and MMLU-Pro, 10 s / 60 s for math, code and tools. The load targets are 2 s / 10 s. The original rate intervals use an unstratified paired bootstrap. The additional ratio check in the verifier keeps the four held-out task counts fixed. Neither estimates run-to-run stability.

## Tail latency and additional experiments

[latency.py](latency.py) computes p50, p95, p99 and the slowest completion using linear interpolation at (n − 1) × p. It includes late, wrong, truncated and empty replies. The exploratory p95 and p99 difference intervals resample the same matched questions within each task, 4,000 times with seed 20261210. A short trace has very few samples in the slow tail. For the 48-request load profiles, p99 is an interpolation between the two slowest requests.

| File | How to interpret it |
|---|---|
| [budget_sweeps.csv](budget_sweeps.csv) | Separate earlier studies on development IDs. The 600-question upper budget sweep and the 572-question partial lower sweep each used four configurations. There were also three 64-request prefill visits. All 4,880 records carry the budget, switch state, correctness, elapsed time and engine counters. Zero budget means no separate limit. The 1,024 rows in the two studies are different visits. |
| [kernel_comparison.csv](kernel_comparison.csv) | Earlier 609 vs 1909 grouped expert comparison. Rates are engine decode tokens/s, intervals are paired by prompt ID. The 64 concise turns per pass include multiple effort settings and were repeated in balanced order. Results are separate from the low-concise configuration comparison. |
| [tool_latency.csv](tool_latency.csv) | Earlier 32 synthetic tool requests, in milliseconds to the first complete call. The original and updated scheduler both selected the right tool and arguments on every request. The matched flag indicates an identical normalized response. This suite measures a different workload from BFCL. |

To check the README against the CSVs, run `python3 scripts/report.py --check` from the repository root. The script regenerates the latest comparison and engine time breakdown from the repeat CSVs. It then embeds [docs/report.md](../docs/report.md) below the profile guide in the README. To regenerate the tables and embedded copy, omit `--check`. Regenerate the six PNG charts with `python3 scripts/figures.py` using Python GObject, librsvg and DejaVu Sans. Verification does not require graphics libraries.
