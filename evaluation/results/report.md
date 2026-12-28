# HomeLLaMA evaluation: final

## RQ1. Device identification (paper Sec. VI-B: DRS on DevFinder)

### test (521 commands)

| System | DRS [95% CI] | Precision | Recall | F1 [95% CI] | Exact match [95% CI] | Valid set | Invalid names | Latency median (s) |
|---|---|---|---|---|---|---|---|---|
| adapter: LLaMA 3 8B 4-bit + LoRA adapter (ours) | 0.433 [0.380, 0.485] | 0.717 | 0.668 | 0.654 [0.630, 0.677] | 19.4% [16.2%, 23.0%] | 100.0% | 0.0% | 0.72 |
| base: LLaMA 3 8B 4-bit, no adapter, zero-shot | -0.198 [-0.249, -0.145] | 0.401 | 0.535 | 0.427 [0.403, 0.452] | 10.2% [7.9%, 13.1%] | 100.0% | 1.0% | 1.01 |
| fewshot: LLaMA 3 8B 4-bit, no adapter, 5 examples in the prompt | -0.104 [-0.157, -0.049] | 0.448 | 0.538 | 0.457 [0.432, 0.483] | 10.2% [7.9%, 13.1%] | 100.0% | 0.8% | 0.89 |
| cloud: Z.ai GLM-4.7-Flash, zero-shot, temperature 0.1 | -0.432 [-0.469, -0.393] | 0.284 | 0.805 | 0.384 [0.365, 0.403] | 5.0% [3.4%, 7.2%] | 100.0% | 1.9% | 1.31 |

Paired comparison with **adapter** on the same commands (Holm-corrected p):

| Other system | DRS adapter − other [95% CI] | Wilcoxon p | F1 difference | Exact: only ours vs only theirs | McNemar p |
|---|---|---|---|---|---|
| base | 0.631 [0.576, 0.685] | < 0.001 | 0.226 | 58 vs 10 | < 0.001 |
| fewshot | 0.537 [0.478, 0.596] | < 0.001 | 0.197 | 61 vs 13 | < 0.001 |
| cloud | 0.865 [0.810, 0.919] | < 0.001 | 0.270 | 81 vs 6 | < 0.001 |

DRS by command type (our adapter):

| Category | n | DRS [95% CI] | F1 | Exact |
|---|---|---|---|---|
| size=large | 233 | 0.570 [0.509, 0.629] | 0.645 | 4.3% |
| size=single | 112 | 0.279 [0.124, 0.429] | 0.685 | 53.6% |
| size=small | 176 | 0.351 [0.266, 0.433] | 0.646 | 17.6% |
| style=explicit | 93 | 0.589 [0.471, 0.700] | 0.743 | 44.1% |
| style=implicit | 428 | 0.400 [0.341, 0.456] | 0.634 | 14.0% |

*Paper (HomeLLaMA, DevFinder: 100 IFTTT commands, human-labelled, 39 devices (not published)): DRS 0.51 at temperature 0.1 and 0.55 at 0.7 (FP16); comparable to GPT-3.5 (HomeGPT), above the on-device TT-Gemma and TT-Phi-2.*

## RQ2. Sensitivity (paper Sec. VI-D)

Sampling temperature (adapter):

| Temperature | Mean DRS | SD over seeds | Runs |
|---|---|---|---|
| 0.0 | 0.440 | 0.000 | 1 |
| 0.1 | 0.445 | 0.020 | 3 |
| 0.4 | 0.377 | 0.006 | 3 |
| 0.7 | 0.349 | 0.046 | 3 |

Training checkpoints (greedy):

| Iteration | DRS [95% CI] | F1 |
|---|---|---|
| 0 | -0.196 [-0.282, -0.110] | 0.425 |
| 100 | 0.264 [0.167, 0.357] | 0.550 |
| 200 | 0.291 [0.198, 0.383] | 0.597 |
| 400 | 0.395 [0.300, 0.487] | 0.631 |
| 600 | 0.256 [0.161, 0.347] | 0.566 |
| 800 | 0.445 [0.354, 0.531] | 0.640 |
| 1000 | 0.440 [0.352, 0.527] | 0.654 |

## RQ3. The whole assistant (beyond the paper: plans, not only device sets)

| Test set | n | Pass [95% CI] | Partial | Fail | Plan DRS [95% CI] | Median s |
|---|---|---|---|---|---|---|
| commands | 44 | 97.7% [88.2%, 99.6%] | 1 | 0 | 0.966 [0.909, 1.000] | 2.33 |
| users | 18 | 100.0% [82.4%, 100.0%] | 0 | 0 | 1.000 [1.000, 1.000] | 2.27 |
| corrections | 10 | 90.0% [59.6%, 98.2%] | 0 | 1 | 0.800 [0.400, 1.000] | 2.59 |

Ablations (same test cases):

| Ablation | Pass, full | Pass, ablated | McNemar p | Plan DRS full − ablated [95% CI] |
|---|---|---|---|---|
| no_adapter/commands | 97.7% | 95.5% | 1.000 | 0.045 [0.000, 0.136] |
| no_adapter/corrections | 90.0% | 90.0% | 1.000 | 0.000 [0.000, 0.000] |
| no_profiles/users | 100.0% | 55.6% | 0.008 | 0.169 [0.000, 0.413] |

## RQ4. Efficiency (paper Sec. VI-C3)

| Test set | Stage | Median s | 95th pct s | Mean ± SD s |
|---|---|---|---|---|
| commands | step1 | 0.39 | 0.64 | 0.42 ± 0.10 |
| commands | step3 | 1.76 | 3.35 | 2.02 ± 0.91 |
| commands | total | 2.33 | 3.99 | 2.44 ± 0.93 |
| users | step1 | 0.37 | 1.01 | 0.50 ± 0.26 |
| users | step3 | 1.91 | 4.69 | 2.43 ± 1.37 |
| users | total | 2.27 | 5.70 | 2.93 ± 1.61 |
| corrections | step1 | 0.35 | 0.41 | 0.36 ± 0.02 |
| corrections | step3 | 2.21 | 3.40 | 2.38 ± 0.71 |
| corrections | total | 2.59 | 3.77 | 2.74 ± 0.72 |

Peak model memory: **6.5 GB** (paper: under 16 GB GPU memory at FP16, INT8 and INT4).

*Paper: cloud assistants averaged about 4.97 s per command; HomeLLaMA slightly slower on average with less variance.*

## RQ5. Privacy: PrivShield (paper Sec. IV-C2, VI-B)

Attacker: Z.ai GLM-4.7-Flash, told that one command is real and the rest are decoys. 100 commands × 1 repeat(s) per condition. A direct query (no PrivShield) is identified 100% of the time by construction.

| Decoys N | Decoy source | Attack success [95% CI] | Chance 1/(N+1) | Lift | p (above chance) | Query chars | Decoy time s |
|---|---|---|---|---|---|---|---|
| 2 | file | 34.0% [25.5%, 43.7%] | 33.3% | 1.02 | 0.481 | 261 | 0.00 |
| 2 | mixed | 35.0% [26.4%, 44.8%] | 33.3% | 1.05 | 0.398 | 201 | 2.88 |
| 2 | live | 32.0% [23.7%, 41.7%] | 33.3% | 0.96 | 0.647 | 203 | 2.77 |
| 4 | file | 20.0% [13.3%, 28.9%] | 20.0% | 1.00 | 0.540 | 413 | 0.00 |
| 4 | mixed | 22.0% [15.0%, 31.1%] | 20.0% | 1.10 | 0.346 | 356 | 2.71 |
| 4 | live | 27.0% [19.3%, 36.4%] | 20.0% | 1.35 | 0.056 | 340 | 5.59 |
| 9 | file | 15.0% [9.3%, 23.3%] | 10.0% | 1.50 | 0.073 | 808 | 0.00 |
| 9 | mixed | 8.0% [4.1%, 15.0%] | 10.0% | 0.80 | 0.794 | 754 | 2.91 |
| 9 | live | 16.0% [10.1%, 24.4%] | 10.0% | 1.60 | 0.040 | 685 | 10.14 |
| 19 | file | 6.0% [2.8%, 12.5%] | 5.0% | 1.20 | 0.384 | 1582 | 0.01 |
| 19 | mixed | 4.0% [1.6%, 9.8%] | 5.0% | 0.80 | 0.742 | 1519 | 2.81 |

Cloud planning time by query size (the paper's privacy/cost trade-off):

| Decoys N | Median s | Mean s |
|---|---|---|
| 0 | 1.61 | 7.34 |
| 2 | 7.72 | 10.68 |
| 4 | 7.83 | 13.98 |
| 9 | 9.34 | 16.96 |
| 19 | 11.63 | 16.05 |

*Paper: attack success far below the 100% of direct queries, falling as N grows (N = 2, 4, 9, 19).*

Personal details planted in commands, still present in what would be sent:

| Kind of detail | Leak rate [95% CI] |
|---|---|
| registered_name | 0.0% [0.0%, 7.1%] |
| email | 0.0% [0.0%, 7.1%] |
| phone | 0.0% [0.0%, 7.1%] |
| user_id | 0.0% [0.0%, 7.1%] |
| other_person | 0.0% [0.0%, 7.1%] |
| address | 0.0% [0.0%, 7.1%] |
| outside_place | 0.0% [0.0%, 7.1%] |

Meaning kept after rewriting: same devices identified for 28.0% [17.5%, 41.7%] of commands; DRS 0.508 on the original vs 0.451 on the rewrite (difference -0.056 [-0.254, 0.137]).

Does the cloud help? Commands the local plan didn't fully get right, planned again with PrivShield's advice:

| Cases | Needed help | Asked cloud | Fixed | Improved | Worse | Errors |
|---|---|---|---|---|---|---|
| 44 | 1 | 1 | 0 | 0 | 0 | 0 |

Plan DRS on those cases: 0.000 before, 0.500 after (difference 0.500 [0.500, 0.500], p < 0.001).

## Setup

Run on Apple M4, Python 3.13.3, MLX-LM 0.32.2, HomeLLaMA 0.8.3, seed 2026. Model mlx-community/Meta-Llama-3-8B-Instruct-4bit, adapter adapters/0001000_adapters.safetensors.

See EVALUATION.md for the protocol, metric definitions and threats to validity.
