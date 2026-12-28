"""Module 8: Evaluation & Benchmarking (protocol: EVALUATION.md at the package root).

  suite        every experiment (RQ1-RQ5) and the report: python -m homellama.evaluation.suite
  devfinder    the human-labelled 100-command benchmark, built like the paper's DevFinder
  experiments  the experiments themselves
  systems      the device-identification systems compared (adapter, base, few-shot, cloud)
  stats        confidence intervals and significance tests (checked against SciPy)
  report       Markdown and CSV tables from the results
  userstudy    analysis of the optional Likert survey
  device_eval  step 1 on a dataset split (exact match, F1, DRS); used by the suite
  runner       the whole assistant on test cases (cases/test_*.json)
"""
from .runner import BUILT_IN, TEST_USER, load_cases, run_tests
from .scoring import score_case
