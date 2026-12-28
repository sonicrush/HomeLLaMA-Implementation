# HomeLLaMA prototype: evaluation protocol (Module 8)

This evaluation follows the HomeLLaMA paper (Huang et al., arXiv:2507.08878) section by section:
same metric (DRS), a benchmark built the same way as their DevFinder, the same kinds of baselines,
the same sensitivity, cost and privacy experiments. It adds what a reviewer would ask for: 95%
confidence intervals, paired significance tests, ablations, inter-annotator agreement, and tests
of the whole assistant rather than only its device sets.

## Research questions

| RQ | Question | Paper section | Command |
|---|---|---|---|
| RQ1 | How well does the fine-tuned model identify the relevant devices, against the base model, a few-shot prompt and a cloud LLM? | VI-B (DRS, Fig. 10) | `suite devices` |
| RQ2 | How sensitive is it to sampling temperature, and how did accuracy develop during training? | VI-B, VI-D | `suite sensitivity` |
| RQ3 | Does the whole assistant produce correct plans, follow each user's profile and apply corrections? What do the adapter and the profiles each contribute? | beyond the paper | `suite system` |
| RQ4 | What does it cost in time and memory? | VI-C3 (Fig. 11) | inside `devices` and `system` |
| RQ5 | Does PrivShield hide the real command from a curious cloud, keep personal details on the Mac, keep the command's meaning, and actually help? | IV-C2, VI-B (Fig. 13) | `suite privacy`, `pii`, `utility` |
| RQ6 | Do people find it satisfying, personal and private? (optional) | VII-A (survey) | `userstudy` |

## Data

* **Held-out test split** (`data/test.jsonl`, 521 commands, never used in training). Labels come from
  our dataset pipeline (AI-assisted), so they were not checked by people.
* **DevFinder-style benchmark** (100 commands, human-labelled). The paper's DevFinder (100 IFTTT
  commands with human device labels, 39 devices) was not published, so we rebuild one the same way
  from our test split: `python -m homellama.evaluation.devfinder build` draws 100 commands, half
  that name a device ("explicit": "shut off the guest room climate control") and half goal-style
  ("implicit": "prepare for a restful night"), each half spread over label sizes. Two people
  label them independently and blind to the dataset's labels (`benchmark/INSTRUCTIONS.md`);
  `agree` reports Cohen's kappa between them and with the dataset labels; disagreements are settled
  and `merge` writes `benchmark/devfinder.jsonl`. This also measures how trustworthy the training
  labels are. *Status at submission: the 100 commands are drawn and the labelling sheets are ready;
  the labelling itself has not been done, so no result in the term paper uses this benchmark.*
* **System test sets** (written for this project): 44 commands (direct, scenes, numbers, questions,
  unsupported devices), 18 multi-user cases (preferences, guest rules, learning) and 10 corrections.

## Systems compared (RQ1)

All receive the same system prompt (the one the adapter was trained with, listing the 74 devices).

| Name | What it is | Stands in for, in the paper |
|---|---|---|
| adapter | LLaMA 3 8B Instruct, 4-bit, with our LoRA adapter (HomeLLaMA step 1) | HomeLLaMA |
| base | the same model, adapter off, zero-shot | the untuned SLM (Fig. 2b) |
| fewshot | the same model, adapter off, 5 training examples in the prompt | a no-training local baseline |
| cloud | Z.ai GLM-4.7-Flash, zero-shot, temperature 0.1 | HomeGPT (GPT-3.5), Sasha/SAGE (GPT-4) |

## Metrics

* **DRS, Device Relevance Score** (paper Eq. 7, from Sasha's relevance score):
  DRS = (|G ∩ P| − |P − G|) / |P|, where G is the labelled devices and P the predicted ones; range
  −1 to 1. An answer with no device set scores −1 (our convention; the paper leaves it undefined).
  DRS ignores missed devices, so it is always reported with recall.
* **Precision, recall, F1** per command, averaged (and micro-averaged over all devices).
* **Exact match**: the predicted set equals the labelled set.
* **Valid set / invalid names**: the answer contains a `{...}` set; predicted names outside the
  74-device list. A lenient DRS (any listed device named anywhere in the answer) is also kept, so a
  baseline that ignores the format still gets credit for its content.
* **Plan pass rate and plan DRS** (RQ3): a plan passes when it has every required device action
  (with the right values) and nothing unexpected; plan DRS treats optional devices as allowed.
* **Latency** (median, 95th percentile, mean ± SD per stage) and **peak model memory** (RQ4).
* **Attack success rate** (RQ5): the share of queries in which the attacker names the real command.
  Chance is 1 / (N + 1); a direct query without PrivShield is identified 100% of the time.
* **Leak rate**: the share of commands in which a planted personal detail survives into what would
  be sent. **Meaning kept**: devices identified on the rewritten command vs on the original.

## Statistics

* 95% confidence intervals: percentile bootstrap over commands, 10,000 resamples, fixed seed.
  Proportions: Wilson score intervals.
* Systems are compared on the same commands: paired bootstrap of the DRS difference (with CI),
  Wilcoxon signed-rank test on DRS (continuity-corrected, ties handled), exact McNemar test on exact
  match; p-values Holm-corrected for the number of comparisons. Ablations use McNemar on pass/fail.
* Attack success vs chance: exact one-sided binomial test.
* Annotator agreement: Cohen's kappa over every (command, device) yes/no decision, plus exact
  agreement and mean Jaccard.
* All functions are in `homellama/evaluation/stats.py`; they are unit-tested against SciPy.

## Procedure

Run everything from the training folder with the .venv active. Each experiment can be run on its
own and resumed; the report is rebuilt after each one. Times are rough for the M4 MacBook Pro.

```
python -m homellama.evaluation.devfinder build           # then two people label, then:
python -m homellama.evaluation.devfinder agree
python -m homellama.evaluation.devfinder merge

python -m homellama.evaluation.suite devices             # ~60 min (test split + benchmark, 4 systems)
python -m homellama.evaluation.suite sensitivity         # ~35 min (4 temperatures x 3 seeds, 6 checkpoints)
python -m homellama.evaluation.suite system              # ~6 min  (3 test sets + 3 ablations)
python -m homellama.evaluation.suite privacy             # ~60 min (N = 2, 4, 9, 19; 3 decoy sources)
python -m homellama.evaluation.suite pii                 # ~8 min
python -m homellama.evaluation.suite utility             # ~3 min
python -m homellama.evaluation.suite report              # results/eval/final/report.md
```

`suite all` runs them in that order (about 3 hours). Close other heavy apps, keep the Mac plugged
in and awake (`caffeinate -i python -m homellama.evaluation.suite all`), and keep it online for the
cloud parts. Settings for the record: greedy decoding for the main results, temperature 0.1 for the
cloud baseline, seed 2026 for all sampling and resampling.

**The disguise fix (0.9).** Our first run (0.8.4) showed that the real command could be spotted by its
form: it was the only line ending with a full stop, used "%" and "°F" where the decoys wrote "percent" and
"degrees", and was usually the longest, because the decoys came from a hand-made list of short commands.
A rule that picks the longest line found it 69-80% of the time, and a simple style detector about 90%.
Now every line is written the same way (`tidy`), and the decoys come from a **decoy pool**: 1,000 training
commands rewritten once by the local model, exactly as a user's command is rewritten, so real and decoys
share a source and a writer. Built by `python -m homellama.privshield.build_decoys` or automatically before
the privacy experiment (about 15 minutes, once), saved in `~/.homellama/decoys_rewritten.txt` and used by
the app from then on. The privacy experiment now also reports the two no-cloud attacks for every condition.
When the suite finds privacy results from the earlier disguise, it keeps them as `privacy_v1` and the
notebook shows before and after side by side.

**If the cloud stops answering.** The cloud parts (the cloud baseline, the privacy attack, the cloud
time and cloud help) use Z.ai's free tier, about 1,800 requests in all. Requests are spaced about
1.2 s apart. When Z.ai says "too many requests" (code 1302) or "overloaded" (1305), the run waits
5, 10, 20, 40, 60 s ... and tries again, for up to 15 minutes. If it still refuses, that part pauses,
the rest carries on, and the run then tries the unfinished cloud parts again every 10 minutes, for up
to 12 hours, without being restarted (`--keep-trying HOURS`, `--retry-every MIN`; Ctrl-C stops safely
at any time). When it says a daily or plan limit is
used up (1308, 1310, 1113 ...), waiting won't help: the cloud parts pause, everything local carries
on, and the end of the run lists what is left. Every answer is saved as it comes in, so **running the
same command again** skips finished experiments and continues the rest where it stopped (after the
limit resets, for a daily limit). Saved answers are reused only if the model, adapter file, prompt
and settings are the same; `--fresh` redoes everything. Latency results count the request alone,
not the spacing or the waiting.

**Reading the results: the notebook.** `HomeLLaMA_Evaluation.ipynb` (next to this file) explains each test
in plain words, shows what the original paper did and reported, and draws our results with their
confidence intervals; it saves every chart to `results/eval/final/figures/` for slides. It only reads
results, so open it at any time:

```
pip install jupyter pandas matplotlib            # once, in the training .venv
cd ~/Projects/HomeLLaMA/training
jupyter notebook ../homellama_core/HomeLLaMA_Evaluation.ipynb
# or a standalone web page to share:
jupyter nbconvert --to html --execute ../homellama_core/HomeLLaMA_Evaluation.ipynb --output-dir results/eval/final
```

Outputs: `results/eval/final/<experiment>/summary.json` and one line per command
(`items_*.jsonl`), `report.md` with every table, and `tables/*.csv` for charts.

## What the paper reports, for comparison

Stated in its text (more values are only in its figures):

* DRS 0.51 at temperature 0.1 and 0.55 at 0.7 (FP16) on DevFinder; "comparable to GPT-3.5"
  (HomeGPT) and above the on-device TT-Gemma and TT-Phi-2.
* Cloud assistants took about 4.97 s per command on average; HomeLLaMA slightly longer on average,
  with less variance. GPU memory under 16 GB at FP16, INT8 and INT4.
* PrivShield's attack success stays far below the 100% of direct queries and falls as N grows
  (N = 2, 4, 9, 19); a stronger base model makes better decoys.
* Survey (n = 100): personalization and profile scores about 4.35 out of 5.

## Threats to validity

* **Different benchmark and device set.** Our DevFinder-style set is built like theirs but from our
  own test split, with 74 device types instead of 39; DRS values are comparable in kind, not
  identical in content. More devices to choose from makes the task harder.
* **Different training setup.** 4-bit base model, LoRA rank 8 on 8 layers, 1,000 iterations (about
  0.1 epoch) on a 16 GB laptop, vs the paper's QLoRA rank 64 for 3 epochs on an RTX 4090.
* **In-distribution test data.** Test commands come from the same generation process as the
  training data, so results may overstate performance on real users' wording.
* **Label quality.** The 521 test labels are AI-assisted; the human benchmark and the annotator
  agreement figures show how much that matters.
* **Our own test sets.** The 72 system test cases were written by us, which can favour our design;
  they are reported separately from the benchmark.
* **Different baselines and attacker.** GLM-4.7-Flash stands in for GPT-3.5/GPT-4, both as the
  cloud baseline and as the attacker. The attack is a single query per mixture; an attacker who
  trains a classifier over many queries may do better (the paper notes the same).
* **Hardware.** Latency was measured on an M4 MacBook Pro, not the paper's GPU server.

## Optional: user study (RQ6)

To mirror the paper's survey, ask at least 10 to 20 people (classmates are fine) to try HomeLLaMA
and a baseline (the cloud mode with profiles off, for example) in a random order, then rate each on
1 to 5:

1. **Plan satisfaction**: "The actions it proposed were what I wanted."
2. **Profile correctness**: "It remembered my preferences correctly."
3. **Personalization fit**: "It adapted to me personally."
4. **Privacy assurance**: "I felt my information stayed private."

Put the answers in a CSV (`participant,system,plan_satisfaction,profile_correctness,
personalization_fit,privacy_assurance`) and run
`python -m homellama.evaluation.userstudy ratings.csv`. It reports means with confidence intervals
and paired Wilcoxon tests. Tell participants what is recorded and get their consent.
