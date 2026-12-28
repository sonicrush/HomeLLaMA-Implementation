"""Module 8: analysis of the optional user study (the paper's Sec. VII-A survey, see EVALUATION.md).

Input: a CSV with one row per participant and system, and a 1-5 rating per metric:

  participant,system,plan_satisfaction,profile_correctness,personalization_fit,privacy_assurance
  p01,homellama,5,4,5,5
  p01,cloud,4,3,3,2
  ...

  python -m homellama.evaluation.userstudy ratings.csv [--reference homellama]

Prints the mean, SD and 95% bootstrap CI of every metric for every system, and a Wilcoxon
signed-rank test of the reference system against each other one (paired by participant,
Holm-corrected over all comparisons). Writes the same to ratings_summary.json.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from . import stats

METRICS = ("plan_satisfaction", "profile_correctness", "personalization_fit", "privacy_assurance")


def analyse(rows, reference="homellama", metrics=METRICS):
    by = defaultdict(dict)                     # (system, metric) -> {participant: score}
    for r in rows:
        for m in metrics:
            if r.get(m, "").strip():
                score = float(r[m])
                if not 1 <= score <= 5:
                    raise ValueError(f"{r['participant']} {r['system']} {m}: {score} is not on the 1-5 scale")
                by[(r["system"], m)][r["participant"]] = score
    systems = sorted({s for s, _ in by})
    out = {"systems": {}, "comparisons": []}
    for s in systems:
        out["systems"][s] = {}
        for m in metrics:
            vals = list(by[(s, m)].values())
            mean, lo, hi = stats.mean_ci(vals, seed=0)
            out["systems"][s][m] = {"n": len(vals), "mean": mean, "sd": stats.describe(vals).get("sd"), "ci95": [lo, hi]}
    for s in systems:
        if s == reference:
            continue
        for m in metrics:
            shared = sorted(set(by[(reference, m)]) & set(by[(s, m)]))
            if len(shared) < 2:
                continue
            a = [by[(reference, m)][p] for p in shared]
            b = [by[(s, m)][p] for p in shared]
            w = stats.wilcoxon(a, b)
            out["comparisons"].append({"other": s, "metric": m, "n": len(shared), "mean_diff": stats.mean(a) - stats.mean(b),
                                       "p": w["p"]})
    for c, p in zip(out["comparisons"], stats.holm([c["p"] for c in out["comparisons"]])):
        c["p_holm"] = p
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m homellama.evaluation.userstudy", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--reference", default="homellama")
    args = ap.parse_args(argv)
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    res = analyse(rows, args.reference)
    for s, ms in res["systems"].items():
        print(f"{s}:")
        for m, v in ms.items():
            print(f"  {m:22s} {v['mean']:.2f} ± {v['sd'] or 0:.2f}  [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]  n={v['n']}")
    for c in res["comparisons"]:
        print(f"{args.reference} vs {c['other']}, {c['metric']}: difference {c['mean_diff']:+.2f}, "
              f"Wilcoxon p {c['p']:.3f} (Holm {c['p_holm']:.3f}), n={c['n']}")
    out = Path(args.csv).with_name(Path(args.csv).stem + "_summary.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
