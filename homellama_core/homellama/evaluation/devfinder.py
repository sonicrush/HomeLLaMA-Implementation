"""Module 8: a DevFinder-style benchmark, rebuilt the way the HomeLLaMA paper describes its own:
100 test commands whose relevant devices are labelled by people (the paper's DevFinder was not
published, so we recreate it from our held-out test split).

  build   draw 100 commands from data/test.jsonl: half that name a device ("explicit"), half
          goal-style ("implicit"), each spread over label sizes; write blank sheets for two
          annotators (they never see the dataset's labels)
  agree   check both sheets, report agreement (Cohen's kappa, exact, Jaccard), and agreement of
          each annotator with the dataset's AI-made labels; list disagreements to settle
  merge   write the gold benchmark (benchmark/devfinder.jsonl) once disagreements are settled

  python -m homellama.evaluation.devfinder build
  python -m homellama.evaluation.devfinder agree
  python -m homellama.evaluation.devfinder merge

Run from the training folder. Files go to benchmark/ (open the .csv files in Numbers, Excel or
Google Sheets and save them as CSV again).
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from . import stats
from .device_eval import load_split, norm, vocab_from_system

OUT = Path("benchmark")
STYLES = ("explicit", "implicit")
SIZES = ("single", "small", "large")
# words that name a device in a command, besides each device's own name and head noun
_SYNONYMS = {"lights", "lamp", "lamps", "lighting", "ac", "air conditioner", "aircon", "thermostat", "heater",
             "tv", "television", "music", "playlist", "blinds", "shades", "curtains", "garage", "fan", "oven",
             "coffee machine", "washer", "dryer", "kettle", "sprinkler", "sprinklers", "alarm", "fridge",
             "window", "windows", "lock", "locks"}
_GENERIC = {"system", "controller", "control", "monitor", "sensor", "hub", "strip", "device", "station", "unit",
            "panel", "assistant", "opener", "maker", "detector", "quality", "valve", "can", "tray"}


def device_words(vocab):
    """Full device names without "smart" (air purifier, climate control) and their head nouns."""
    words = set(_SYNONYMS)
    for d in vocab:
        name = d.replace("smart ", "", 1)
        words.add(name)
        head = name.split()[-1]
        if head not in _GENERIC and len(head) > 2:
            words.add(head)
    return words


def categorize(command, gold, words):
    """(style, size): does the command name a device itself, and how many devices are relevant."""
    text = command.lower()
    explicit = any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?:s|es)?(?![a-z])", text) for w in words)
    n = len(gold)
    return ("explicit" if explicit else "implicit"), ("single" if n == 1 else "small" if n <= 3 else "large")


def _allocate(cells, n):
    """Split n over cells in proportion to their size (largest remainder)."""
    total = sum(len(v) for v in cells.values())
    quotas = {c: n * len(v) / total for c, v in cells.items()}
    alloc = {c: int(q) for c, q in quotas.items()}
    for c in sorted(quotas, key=lambda c: quotas[c] - alloc[c], reverse=True)[:n - sum(alloc.values())]:
        alloc[c] += 1
    return alloc


def stratified_sample(examples, n, words, seed=7, balanced=True):
    """Half explicit and half implicit commands (balanced), each half spread over label sizes in
    proportion; or every style x size cell in proportion (balanced=False). Seeded."""
    rng = random.Random(seed)
    cells = defaultdict(list)
    for ex in examples:
        cells[categorize(ex["command"], ex["gold"], words)].append(ex)
    if balanced:
        alloc = {}
        for i, style in enumerate(STYLES):
            part = {c: v for c, v in cells.items() if c[0] == style}
            alloc.update(_allocate(part, n // 2 + (n % 2 if i == 0 else 0)))
    else:
        alloc = _allocate(cells, n)
    picked = []
    for c in sorted(cells):
        picked += rng.sample(cells[c], min(alloc.get(c, 0), len(cells[c])))
    rng.shuffle(picked)
    return picked


def parse_devices(text, vocab):
    """Devices written in a sheet cell -> (set of vocabulary names, list of names not understood)."""
    found, unknown = set(), []
    for part in re.split(r"[,;\n]+", text or ""):
        p = norm(part.strip("{} "))
        if not p:
            continue
        for cand in (p, f"smart {p}", p.rstrip("s"), f"smart {p.rstrip('s')}"):
            if cand in vocab:
                found.add(cand)
                break
        else:
            unknown.append(part.strip())
    return found, unknown


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _read_sheet(path, vocab):
    if not path.exists():
        sys.exit(f"Missing {path}. Fill it in first (see benchmark/INSTRUCTIONS.md).")
    out, problems = {}, []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            devices, unknown = parse_devices(row.get("devices", ""), vocab)
            if unknown:
                problems.append(f"{path.name} item {row['id']}: not in devices.txt: {', '.join(unknown)}")
            if not devices and not unknown:
                problems.append(f"{path.name} item {row['id']}: no devices given")
            out[row["id"]] = devices
    return out, problems


INSTRUCTIONS = """# Labelling the DevFinder-style benchmark

Two people label the same 100 commands **separately**, without talking about them and without
looking at the dataset's labels. One fills `devfinder_annotator_A.csv`, the other
`devfinder_annotator_B.csv`.

For each command, write in the `devices` column every device the home should use to carry it
out, chosen from `devices.txt`, separated by commas (the word "smart" may be left out):

- Include a device only if using it directly serves the command ("make it cozy for reading":
  light, curtain, maybe speaker; not the vacuum).
- Name the device type, not a room or brand ("smart light", not "kitchen light").
- If nothing in the list fits, write `none` in the notes column and leave devices empty.
- Take about as long as you need; around 20-30 minutes for all 100 is typical.

Then run `python -m homellama.evaluation.devfinder agree`. It reports how well you agree and
writes `devfinder_adjudicate.csv` with the commands you disagreed on. Settle each one together
(or ask a third person), write the agreed devices in its `final` column, and run
`python -m homellama.evaluation.devfinder merge` to create `devfinder.jsonl`.
"""


def build(args):
    examples = load_split(Path(args.data_dir) / "test.jsonl")
    system = examples[0]["prompt_messages"][0]["content"]
    vocab = vocab_from_system(system)
    words = device_words(vocab)
    picked = stratified_sample(examples, args.n, words, args.seed, balanced=not args.proportional)
    OUT.mkdir(exist_ok=True)
    for who in ("A", "B"):
        p = OUT / f"devfinder_annotator_{who}.csv"
        if p.exists() and not args.force:
            sys.exit(f"{p} already exists (use --force to overwrite it).")
    draft, items = {}, []
    for i, ex in enumerate(picked, 1):
        iid = f"d{i:03d}"
        style, size = categorize(ex["command"], ex["gold"], words)
        draft[iid] = {"command": ex["command"], "test_line": ex["line"], "dataset_label": sorted(ex["gold"]),
                      "style": style, "size": size}
        items.append([iid, ex["command"]])
    for who in ("A", "B"):
        _write_csv(OUT / f"devfinder_annotator_{who}.csv", ["id", "command", "devices", "notes"],
                   [row + ["", ""] for row in items])
    (OUT / "devices.txt").write_text("\n".join(sorted(vocab)) + "\n", encoding="utf-8")
    (OUT / "INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    (OUT / "devfinder_draft.json").write_text(json.dumps(
        {"seed": args.seed, "source": str(Path(args.data_dir) / "test.jsonl"), "system_prompt": system,
         "made": datetime.now().isoformat(timespec="seconds"), "items": draft}, indent=2), encoding="utf-8")
    cells = Counter((d["style"], d["size"]) for d in draft.values())
    how = "in proportion to the split" if args.proportional else "half explicit, half implicit"
    print(f"Drew {len(picked)} of {len(examples)} test commands (seed {args.seed}; {how}):")
    for c in sorted(cells):
        print(f"  {c[0]:9s} {c[1]:7s} {cells[c]:3d}")
    print(f"Wrote {OUT}/devfinder_annotator_A.csv and _B.csv, devices.txt and INSTRUCTIONS.md.")


def agree(args):
    draft = json.loads((OUT / "devfinder_draft.json").read_text())
    vocab = set((OUT / "devices.txt").read_text().split("\n")) - {""}
    a, pa = _read_sheet(OUT / "devfinder_annotator_A.csv", vocab)
    b, pb = _read_sheet(OUT / "devfinder_annotator_B.csv", vocab)
    if pa or pb:
        print("Fix these first:\n  " + "\n  ".join(pa + pb))
        sys.exit(1)
    ids = sorted(draft["items"])
    dataset = {i: set(draft["items"][i]["dataset_label"]) for i in ids}
    vlist = sorted(vocab)

    def compare(x, y):
        exact = [x[i] == y[i] for i in ids]
        jac = [len(x[i] & y[i]) / len(x[i] | y[i]) if (x[i] | y[i]) else 1.0 for i in ids]
        kappa = stats.cohen_kappa([d in x[i] for i in ids for d in vlist], [d in y[i] for i in ids for d in vlist])
        return {"exact": sum(exact) / len(ids), "jaccard": sum(jac) / len(ids), "kappa": kappa}

    report = {"A_vs_B": compare(a, b), "A_vs_dataset": compare(a, dataset), "B_vs_dataset": compare(b, dataset)}
    for k, v in report.items():
        print(f"  {k:13s} exact {v['exact']:.2f}   mean Jaccard {v['jaccard']:.2f}   Cohen's kappa {v['kappa']:.2f}")
    print("  (kappa above 0.6 is usually called substantial agreement, above 0.8 almost perfect)")
    rows = [[i, draft["items"][i]["command"], ", ".join(sorted(a[i])), ", ".join(sorted(b[i])),
             ", ".join(sorted(a[i] & b[i])), ""] for i in ids if a[i] != b[i]]
    _write_csv(OUT / "devfinder_adjudicate.csv", ["id", "command", "annotator_A", "annotator_B", "both_agree_on", "final"], rows)
    (OUT / "devfinder_agreement.json").write_text(json.dumps(report, indent=2))
    print(f"{len(rows)} disagreements written to {OUT}/devfinder_adjudicate.csv: fill its 'final' column, then run merge.")


def merge(args):
    draft = json.loads((OUT / "devfinder_draft.json").read_text())
    vocab = set((OUT / "devices.txt").read_text().split("\n")) - {""}
    a, _ = _read_sheet(OUT / "devfinder_annotator_A.csv", vocab)
    b, _ = _read_sheet(OUT / "devfinder_annotator_B.csv", vocab)
    settled = {}
    adj = OUT / "devfinder_adjudicate.csv"
    if adj.exists():
        with open(adj, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                devices, unknown = parse_devices(row.get("final", ""), vocab)
                if unknown:
                    sys.exit(f"Item {row['id']}: not in devices.txt: {', '.join(unknown)}")
                if devices:
                    settled[row["id"]] = devices
    gold, missing = {}, []
    for i in sorted(draft["items"]):
        if a[i] == b[i]:
            gold[i] = a[i]
        elif i in settled:
            gold[i] = settled[i]
        elif args.rule == "intersection" and a[i] & b[i]:
            gold[i] = a[i] & b[i]
        else:
            missing.append(i)
    if missing:
        sys.exit(f"{len(missing)} disagreements are not settled yet (fill 'final' in {adj}): {', '.join(missing[:10])}")
    system = draft["system_prompt"]
    with open(OUT / "devfinder.jsonl", "w", encoding="utf-8") as f:
        for i, devices in gold.items():
            item = draft["items"][i]
            f.write(json.dumps({"id": i, "style": item["style"], "size": item["size"], "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": item["command"]},
                {"role": "assistant", "content": "{" + ", ".join(sorted(devices)) + "}"}]}, ensure_ascii=False) + "\n")
    print(f"Wrote {OUT}/devfinder.jsonl with {len(gold)} human-labelled commands "
          f"({sum(a[i] == b[i] for i in gold)} agreed at once, {len(settled)} settled).")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m homellama.evaluation.devfinder", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "agree", "merge"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force", action="store_true", help="build: overwrite existing sheets")
    ap.add_argument("--proportional", action="store_true",
                    help="build: keep the split's own mix of command styles instead of half and half")
    ap.add_argument("--rule", choices=["adjudicated", "intersection"], default="adjudicated",
                    help="merge: how unsettled disagreements are resolved (default: they must be settled)")
    args = ap.parse_args(argv)
    {"build": build, "agree": agree, "merge": merge}[args.step](args)


if __name__ == "__main__":
    main()
