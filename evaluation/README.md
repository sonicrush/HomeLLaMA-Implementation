# Evaluation outputs

Raw outputs of the evaluation suite (`homellama_core/homellama/evaluation/`), from which the
evaluation results in the term paper are taken. `results/report.md` summarises them.

The code numbers its experiments RQ1–RQ5; the term paper numbers its questions Q1–Q5 in a
different order (see `../CODE_GUIDE.md`).

| Folder | Code | Paper | Experiment |
|---|---|---|---|
| `devices_test/` | RQ1, RQ4 | Q1, Q3 | Device selection on the 521 held-out commands (DRS, precision, recall), time and memory |
| `sensitivity/` | RQ2 | Q4 | Checkpoints and sampling temperature (200 commands) |
| `system/` | RQ3, RQ4 | Q5, Q3 | Plans, time and memory in the complete assistant (72 scripted cases) |
| `privacy/`, `privacy_v1/` | RQ5 | Q2 | PrivShield attack, after and before the fix |
| `pii/` | RQ5 | Q2 | Planted personal details after the rewrite |
| `utility/` | RQ5 | Q2 | Device sets kept by the rewrite, and whether cloud advice helped |
| `tables/` | | | Tables built from the summaries (CSV) |

The notebook `../homellama_core/HomeLLaMA_Evaluation.ipynb` reads this folder and explains each
result.
