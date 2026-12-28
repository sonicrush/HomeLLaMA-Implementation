"""Module 8: turn the experiment summaries into report tables (Markdown, plus CSV for charts).

  python -m homellama.evaluation.suite report --name final
"""
import csv
import json
from pathlib import Path

# What the HomeLLaMA paper reports (arXiv:2507.08878), for side-by-side comparison. Its figures
# give more values only as charts; these are the numbers stated in the text.
PAPER = {
    "benchmark": "DevFinder: 100 IFTTT commands, human-labelled, 39 devices (not published)",
    "drs": "0.51 at temperature 0.1 and 0.55 at 0.7 (FP16); comparable to GPT-3.5 (HomeGPT), "
           "above the on-device TT-Gemma and TT-Phi-2",
    "cloud_latency_s": 4.97,
    "memory": "under 16 GB GPU memory at FP16, INT8 and INT4",
    "privacy": "attack success far below the 100% of direct queries, falling as N grows (N = 2, 4, 9, 19)",
    "survey": "personalization and profile scores about 4.35 / 5 (n = 100)",
}


def f(x, d=3):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


def pct(x, d=1):
    return "-" if x is None else f"{100 * x:.{d}f}%"


def with_ci(m, d=3, as_pct=False):
    if not m:
        return "-"
    v = m.get("mean", m.get("rate"))
    lo, hi = m["ci95"]
    if as_pct:
        return f"{pct(v)} [{pct(lo)}, {pct(hi)}]"
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def p_str(p):
    return "-" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _load(root, name):
    p = Path(root) / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def build_report(root):
    root = Path(root)
    csv_dir = root / "tables"
    csv_dir.mkdir(parents=True, exist_ok=True)
    md = [f"# HomeLLaMA evaluation: {root.name}", ""]
    env = None
    left = []
    for sf in sorted(root.glob("*/summary.json")):
        try:
            for part, u in (json.loads(sf.read_text(encoding="utf-8")).get("unfinished") or {}).items():
                left.append(f"- **{sf.parent.name} / {part}**: {u['done']} of {u['total']} done ({u['why']})")
        except ValueError:
            pass
    if left:
        md += ["> **Not finished yet.** These parts stopped when the cloud stopped answering; they are left out of",
               "> the tables below until a later run completes them:", ""] + left + [""]

    # RQ1
    dev_runs = sorted(p.parent.name for p in root.glob("devices_*/summary.json"))
    if dev_runs:
        md += ["## RQ1. Device identification (paper Sec. VI-B: DRS on DevFinder)", ""]
    for run in dev_runs:
        s = _load(root, run)
        env = env or s.get("environment")
        md += [f"### {s['data']} ({s['n']} commands)", ""]
        head = ["System", "DRS [95% CI]", "Precision", "Recall", "F1 [95% CI]", "Exact match [95% CI]",
                "Valid set", "Invalid names", "Latency median (s)"]
        rows = []
        for name, m in s["systems"].items():
            rows.append([f"{name}: {m['description']}", with_ci(m["drs"]), f(m["precision"]["mean"]),
                         f(m["recall"]["mean"]), with_ci(m["f1"]), with_ci(m["exact"], as_pct=True),
                         pct(m["set_found"]["rate"]), pct(m["invalid_label_rate"]), f(m["latency_s"].get("median"), 2)])
        md += [table(head, rows), ""]
        _csv(csv_dir / f"rq1_{s['data']}.csv", ["system", "drs", "drs_lo", "drs_hi", "precision", "recall", "f1",
                                               "exact", "latency_median_s"],
             [[n, m["drs"]["mean"], *m["drs"]["ci95"], m["precision"]["mean"], m["recall"]["mean"], m["f1"]["mean"],
               m["exact"]["rate"], m["latency_s"].get("median")] for n, m in s["systems"].items()])
        comp = s.get("comparisons")
        if comp:
            md += [f"Paired comparison with **{comp['reference']}** on the same commands (Holm-corrected p):", ""]
            rows = [[n, with_ci({"mean": c["drs_diff"]["diff"], "ci95": [c["drs_diff"]["low"], c["drs_diff"]["high"]]}),
                     p_str(c["drs_wilcoxon"].get("p_holm")), f(c["f1_diff"]["diff"]),
                     f"{c['exact_mcnemar']['a_only']} vs {c['exact_mcnemar']['b_only']}",
                     p_str(c["exact_mcnemar"].get("p_holm"))] for n, c in comp["vs"].items()]
            md += [table(["Other system", f"DRS {comp['reference']} − other [95% CI]", "Wilcoxon p", "F1 difference",
                          "Exact: only ours vs only theirs", "McNemar p"], rows), ""]
        ref = s["systems"].get(comp["reference"] if comp else "adapter") or next(iter(s["systems"].values()))
        cats = [[k, v["drs"]["n"], with_ci(v["drs"]), f(v["f1"]), pct(v["exact"])]
                for k, v in ref["by_category"].items() if "/" not in k]
        md += ["DRS by command type (our adapter):", "", table(["Category", "n", "DRS [95% CI]", "F1", "Exact"], cats), ""]
        _csv(csv_dir / f"rq1_categories_{s['data']}.csv", ["category", "n", "drs", "lo", "hi"],
             [[k, v["drs"]["n"], v["drs"]["mean"], *v["drs"]["ci95"]] for k, v in ref["by_category"].items()])
    if dev_runs:
        md += [f"*Paper (HomeLLaMA, {PAPER['benchmark']}): DRS {PAPER['drs']}.*", ""]

    # RQ2
    s = _load(root, "sensitivity")
    if s:
        md += ["## RQ2. Sensitivity (paper Sec. VI-D)", ""]
        rows = [[t, f(v["drs_mean"]), f(v["drs_sd_over_seeds"]), v["runs"]] for t, v in s["temperature"].items()]
        md += ["Sampling temperature (adapter):", "", table(["Temperature", "Mean DRS", "SD over seeds", "Runs"], rows), ""]
        _csv(csv_dir / "rq2_temperature.csv", ["temperature", "seed", "drs", "lo", "hi"],
             [[r["temperature"], r["seed"], r["drs"]["mean"], *r["drs"]["ci95"]] for r in s["runs"]])
        if s["checkpoints"]:
            rows = [[c["iteration"], with_ci(c["drs"]), f(c["f1"])] for c in s["checkpoints"]]
            md += ["Training checkpoints (greedy):", "", table(["Iteration", "DRS [95% CI]", "F1"], rows), ""]
            _csv(csv_dir / "rq2_checkpoints.csv", ["iteration", "drs", "lo", "hi", "f1"],
                 [[c["iteration"], c["drs"]["mean"], *c["drs"]["ci95"], c["f1"]] for c in s["checkpoints"]])

    # RQ3 / RQ4
    s = _load(root, "system")
    if s:
        env = env or s.get("environment")
        md += ["## RQ3. The whole assistant (beyond the paper: plans, not only device sets)", ""]
        rows = [[n, v["n"], with_ci(v["pass"], as_pct=True), v["partial"], v["fail"], with_ci(v["plan_drs"]),
                 f(v["latency_s"]["total"].get("median"), 2)] for n, v in s["suites"].items()]
        md += [table(["Test set", "n", "Pass [95% CI]", "Partial", "Fail", "Plan DRS [95% CI]", "Median s"], rows), ""]
        _csv(csv_dir / "rq3_suites.csv", ["suite", "n", "pass", "lo", "hi", "plan_drs"],
             [[n, v["n"], v["pass"]["rate"], *v["pass"]["ci95"], v["plan_drs"]["mean"]] for n, v in s["suites"].items()])
        if s["ablations"]:
            rows = []
            for n, v in s["ablations"].items():
                full = s["suites"][n.split("/")[1]]
                d = v["vs_full"]["plan_drs_diff"]
                rows.append([n, pct(full["pass"]["rate"]), pct(v["pass"]["rate"]),
                             p_str(v["vs_full"]["pass_mcnemar"]["p"]),
                             with_ci({"mean": d["diff"], "ci95": [d["low"], d["high"]]})])
            md += ["Ablations (same test cases):", "",
                   table(["Ablation", "Pass, full", "Pass, ablated", "McNemar p", "Plan DRS full − ablated [95% CI]"], rows), ""]
        md += ["## RQ4. Efficiency (paper Sec. VI-C3)", ""]
        rows = []
        for n, v in s["suites"].items():
            for stage in ("step1", "step3", "total"):
                d = v["latency_s"][stage]
                if d.get("n"):
                    rows.append([n, stage, f(d["median"], 2), f(d["p95"], 2), f"{f(d['mean'], 2)} ± {f(d['sd'], 2)}"])
        md += [table(["Test set", "Stage", "Median s", "95th pct s", "Mean ± SD s"], rows), ""]
        if s.get("peak_memory_gb"):
            md += [f"Peak model memory: **{s['peak_memory_gb']:.1f} GB** (paper: {PAPER['memory']}).", ""]
        md += [f"*Paper: cloud assistants averaged about {PAPER['cloud_latency_s']} s per command; HomeLLaMA "
               "slightly slower on average with less variance.*", ""]

    # RQ5
    s = _load(root, "privacy")
    if s:
        md += ["## RQ5. Privacy: PrivShield (paper Sec. IV-C2, VI-B)", "",
               f"Attacker: {s['attacker']}, told that one command is real and the rest are decoys. "
               f"{s['n_commands']} commands × {s['repeats']} repeat(s) per condition. "
               "A direct query (no PrivShield) is identified 100% of the time by construction.", ""]
        if s.get("decoy_pool"):
            md += [f"Disguise version {s.get('disguise_version')}; decoys from the "
                   f"{'pool rewritten by the local model' if s['decoy_pool']['kind'] == 'matched' else 'ready-made list'} "
                   "(*file*, what the app uses), 2 written fresh + the pool (*mixed*), or all written fresh (*live*). "
                   "Besides the AI attacker, two attacks that need no cloud: a style detector and a rule that picks "
                   "the longest line.", ""]
        sa = lambda c, k: with_ci(c["simple_attacks"][k], as_pct=True) if k in c.get("simple_attacks", {}) else "–"
        rows = [[c["n_decoys"], c["source"], with_ci(c["attack_success"], as_pct=True), pct(c["chance"]),
                 p_str(c["p_above_chance"]), sa(c, "style"), sa(c, "longest"), f(c["query_chars"], 0),
                 f(c["prepare_s"].get("median"), 2)] for c in s["conditions"].values()]
        md += [table(["Decoys N", "Decoy source", "AI attacker [95% CI]", "Chance 1/(N+1)", "p (above chance)",
                      "Style detector", "Longest line", "Query chars", "Decoy time s"], rows), ""]
        old = _load(root, "privacy_v1")
        if old:
            md += ["Before the disguise fix (0.8.4; the real command was the only line ending with a full stop):", "",
                   table(["Decoys N", "Decoy source", "AI attacker [95% CI]", "Chance 1/(N+1)", "p (above chance)"],
                         [[c["n_decoys"], c["source"], with_ci(c["attack_success"], as_pct=True), pct(c["chance"]),
                           p_str(c["p_above_chance"])] for c in old["conditions"].values()]), ""]
        _csv(csv_dir / "rq5_attack.csv", ["n", "source", "success", "lo", "hi", "chance", "p_above_chance"],
             [[c["n_decoys"], c["source"], c["attack_success"]["rate"], *c["attack_success"]["ci95"], c["chance"],
               c["p_above_chance"]] for c in s["conditions"].values()])
        if s.get("cost"):
            md += ["Cloud planning time by query size (the paper's privacy/cost trade-off):", "",
                   table(["Decoys N", "Median s", "Mean s"], [[n, f(d.get("median"), 2), f(d.get("mean"), 2)]
                                                            for n, d in s["cost"].items()]), ""]
        md += [f"*Paper: {PAPER['privacy']}.*", ""]
    s = _load(root, "pii")
    if s:
        rows = [[k, with_ci(v, as_pct=True)] for k, v in s["leak_rate"].items()]
        md += ["Personal details planted in commands, still present in what would be sent:", "",
               table(["Kind of detail", "Leak rate [95% CI]"], rows), ""]
        if s.get("meaning"):
            m = s["meaning"]
            md += [f"Meaning kept after rewriting: same devices identified for {with_ci(m['same_devices'], as_pct=True)} "
                   f"of commands; DRS {f(m['drs_original']['mean'])} on the original vs {f(m['drs_rewritten']['mean'])} "
                   f"on the rewrite (difference {f(m['diff']['diff'])} [{f(m['diff']['low'])}, {f(m['diff']['high'])}]).", ""]
    s = _load(root, "utility")
    if s:
        md += ["Does the cloud help? Commands the local plan didn't fully get right, planned again with PrivShield's advice:", "",
               table(["Cases", "Needed help", "Asked cloud", "Fixed", "Improved", "Worse", "Errors"],
                     [[s["n_cases"], s["needed_help"], s["asked_cloud"], s["fixed"], s["improved"], s["worse"], s["errors"]]]), ""]
        if s.get("plan_drs") and s["asked_cloud"] < 5:
            md += [f"Only {s['asked_cloud']} command(s) needed cloud help: too few to measure whether the advice helps.", ""]
        elif s.get("plan_drs"):
            d = s["plan_drs"]
            md += [f"Plan DRS on those cases: {f(d['before']['mean'])} before, {f(d['after']['mean'])} after "
                   f"(difference {f(d['diff']['diff'])} [{f(d['diff']['low'])}, {f(d['diff']['high'])}], p {p_str(d['diff']['p'])}).", ""]
    found = {}
    for sf in sorted(root.glob("*/summary.json")):
        try:
            v = json.loads(sf.read_text(encoding="utf-8")).get("environment", {}).get("homellama")
        except ValueError:
            v = None
        if v:
            found.setdefault(v, []).append(sf.parent.name)
    versions = ", ".join(f"{v} ({', '.join(e)})" for v, e in sorted(found.items())) if len(found) > 1 else None
    if env:
        md += ["## Setup", "", f"Run on {env.get('chip') or env.get('platform')}, Python {env.get('python')}, "
               f"MLX-LM {env.get('mlx_lm')}, HomeLLaMA {versions or env.get('homellama')}, seed {env.get('seed')}. "
               f"Model {env.get('model', '-')}, adapter {env.get('adapter', '-')}.", ""]
    md += ["See EVALUATION.md for the protocol, metric definitions and threats to validity.", ""]
    (root / "report.md").write_text("\n".join(md), encoding="utf-8")
    return root / "report.md"
