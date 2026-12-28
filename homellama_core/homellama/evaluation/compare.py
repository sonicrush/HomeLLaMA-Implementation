#!/usr/bin/env python3
"""
Side-by-side table of every run in results/ (from device_eval.py).

  python -m homellama.evaluation.compare                          # all runs in results/
  python -m homellama.evaluation.compare base finetuned_1000      # only these
"""

import json
import sys
from pathlib import Path

RESULTS = Path("results")


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    names = sys.argv[1:]
    files = ([RESULTS / f"{n}_summary.json" for n in names] if names
             else sorted(RESULTS.glob("*_summary.json"), key=lambda p: p.stat().st_mtime))
    if not files:
        sys.exit("No *_summary.json files in results/. Run device_eval first.")

    header = ["run", "split", "n", "exact", "micro P", "micro R", "micro F1",
              "DRS", "lenient F1", "clean fmt", "invalid", "latency"]
    rows = []
    for f in files:
        if not f.exists():
            print(f"missing: {f}")
            continue
        s = json.loads(f.read_text())
        st, le, run = s["strict"], s["lenient"], s["run"]
        rows.append([run["name"], run["split"], str(s["n"]),
                     pct(st["exact_match"]), pct(st["micro_precision"]),
                     pct(st["micro_recall"]), pct(st["micro_f1"]),
                     f"{st['drs']:+.3f}", pct(le["micro_f1"]),
                     pct(s["clean_format_rate"]), pct(s["invalid_label_rate"]),
                     f"{s['latency_median_s']:.2f}s"])

    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |"
    print(line(header))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print(line(r))
    print("\nOnly compare runs scored on the same split and the same number of commands.")


if __name__ == "__main__":
    main()
