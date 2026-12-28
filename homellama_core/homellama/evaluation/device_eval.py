#!/usr/bin/env python3
"""

Term paper: Section VI-B (DRS, Eq. 5 and 6 of the term paper).

HomeLLaMA device-selection evaluation for MLX-LM (Apple Silicon).

Runs a model over data/test.jsonl (or valid.jsonl) with greedy decoding and the
same system prompt + LLaMA 3 chat template used in training, then scores the
predicted device sets against the labels.

Metrics
  exact match       predicted set == labelled set
  micro P / R / F1  over every predicted / labelled device in the split
  example F1        F1 per command, averaged
  DRS               HomeLLaMA paper, Eq. 7: (|G∩P| - |P-G|) / |P|, range [-1, 1]
                    (an empty prediction scores -1). Note: DRS ignores missed
                    devices, so always read it next to recall.
  invalid labels    predicted names that are not in the 74-device vocabulary
  format            output is exactly one {...} set and nothing else
  latency           seconds per command (median and mean)

Two parsings are scored:
  strict   only the first {...} set in the output counts (what the app will use)
  lenient  any vocabulary device named anywhere in the output counts
           (gives the base model a fair chance when it ignores the format)

Usage (run inside the training folder with the .venv active)
  python -m homellama.evaluation.device_eval --adapter adapters --limit 20 --name smoke
  python -m homellama.evaluation.device_eval --adapter adapters/0001000_adapters.safetensors --name finetuned_1000
  python -m homellama.evaluation.device_eval --adapter none --name base       # no adapter
  python -m homellama.evaluation.compare                                      # table of all runs

Outputs go to results/: <name>_summary.json, <name>_predictions.jsonl,
<name>_per_device.csv
"""

import argparse
import csv
import json
import re
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DEFAULT_MODEL = "mlx-community/Meta-Llama-3-8B-Instruct-4bit"
BRACES = re.compile(r"\{([^{}]*)\}")
CLEAN_SET = re.compile(r"^\s*\{[^{}]*\}\s*$")


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def norm(label):
    """Canonical form of one device name: trimmed, single-spaced, lowercase."""
    s = label.strip().strip("\"'`").strip().rstrip(".").strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def parse_set(text):
    """Labels in the first {...} of text, or None when there is no set."""
    m = BRACES.search(text)
    if m is None:
        return None
    return {x for x in (norm(p) for p in m.group(1).split(",")) if x}


def vocab_from_system(system_prompt):
    """The device list is the first {...} in the training system prompt."""
    labels = parse_set(system_prompt)
    if not labels:
        sys.exit("Could not find the device list in the system prompt.")
    return labels


def build_lenient_regex(vocab):
    names = sorted(vocab, key=len, reverse=True)  # longest first
    alt = "|".join(re.escape(n) for n in names)
    return re.compile(r"(?<![a-z])(" + alt + r")(?:es|s)?(?![a-z])")


def lenient_set(text, rx):
    return set(rx.findall(text.lower()))


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score_example(gold, pred):
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    drs = (tp - fp) / len(pred) if pred else -1.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": f1, "drs": drs, "exact": pred == gold}


def aggregate(scores):
    n = len(scores)
    if n == 0:
        return {}
    tp = sum(s["tp"] for s in scores)
    fp = sum(s["fp"] for s in scores)
    fn = sum(s["fn"] for s in scores)
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    return {
        "exact_match": sum(s["exact"] for s in scores) / n,
        "micro_precision": mp,
        "micro_recall": mr,
        "micro_f1": mf1,
        "example_f1": sum(s["f1"] for s in scores) / n,
        "drs": sum(s["drs"] for s in scores) / n,
    }


def per_device_table(rows):
    counts = defaultdict(Counter)
    for r in rows:
        gold, pred = set(r["gold"]), set(r["pred_strict"])
        for d in gold & pred:
            counts[d]["tp"] += 1
        for d in pred - gold:
            counts[d]["fp"] += 1
        for d in gold - pred:
            counts[d]["fn"] += 1
    table = []
    for d, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        table.append({"device": d, "support": tp + fn, "tp": tp, "fp": fp,
                      "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
                      "f1": round(f1, 4)})
    table.sort(key=lambda x: (-x["support"], x["device"]))
    return table


def summarize(rows, vocab):
    n = len(rows)
    strict = [score_example(set(r["gold"]), set(r["pred_strict"])) for r in rows]
    lenient = [score_example(set(r["gold"]), set(r["pred_lenient"])) for r in rows]
    pred_labels = [d for r in rows for d in r["pred_strict"]]
    invalid = [d for d in pred_labels if d not in vocab]
    lat = [r["latency_s"] for r in rows]
    return {
        "n": n,
        "strict": aggregate(strict),
        "lenient": aggregate(lenient),
        "set_found_rate": sum(r["set_found"] for r in rows) / n,
        "clean_format_rate": sum(r["clean_format"] for r in rows) / n,
        "invalid_label_rate": len(invalid) / len(pred_labels) if pred_labels else 0.0,
        "examples_with_invalid_label": sum(bool(r["invalid"]) for r in rows) / n,
        "top_invalid_labels": Counter(invalid).most_common(10),
        "avg_gold_size": sum(len(r["gold"]) for r in rows) / n,
        "avg_pred_size": sum(len(r["pred_strict"]) for r in rows) / n,
        "latency_median_s": statistics.median(lat),
        "latency_mean_s": sum(lat) / n,
    }


def score_output(raw, gold, vocab, lenient_rx):
    parsed = parse_set(raw)
    pred = parsed if parsed is not None else set()
    return {
        "pred_strict": sorted(pred),
        "pred_lenient": sorted(lenient_set(raw, lenient_rx)),
        "set_found": parsed is not None,
        "clean_format": bool(CLEAN_SET.match(raw)),
        "invalid": sorted(d for d in pred if d not in vocab),
        "exact": pred == gold,
    }


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_split(path, limit=None):
    examples = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            msgs = ex["messages"]
            if msgs[-1]["role"] != "assistant":
                sys.exit(f"{path} line {i}: last message is not the assistant answer")
            gold = parse_set(msgs[-1]["content"])
            if gold is None:
                sys.exit(f"{path} line {i}: label has no {{...}} set")
            examples.append({"line": i, "prompt_messages": msgs[:-1],
                             "command": msgs[-2]["content"], "gold": gold})
            if limit and len(examples) >= limit:
                break
    return examples


# --------------------------------------------------------------------------
# Model (imported lazily so the scoring code runs without MLX)
# --------------------------------------------------------------------------

def resolve_adapter(adapter):
    """Return (adapter_dir or None, temp_dir_to_clean or None)."""
    if adapter is None or adapter.lower() == "none":
        return None, None
    p = Path(adapter).expanduser()
    if p.is_dir():
        if not (p / "adapters.safetensors").exists():
            sys.exit(f"{p} has no adapters.safetensors")
        return str(p), None
    if p.is_file():
        cfg = p.parent / "adapter_config.json"
        if not cfg.exists():
            sys.exit(f"No adapter_config.json next to {p}")
        tmp = Path(tempfile.mkdtemp(prefix="homellama_adapter_"))
        shutil.copy(cfg, tmp / "adapter_config.json")
        shutil.copy(p, tmp / "adapters.safetensors")
        return str(tmp), tmp
    sys.exit(f"Adapter not found: {p}  (run `ls adapters` to see what exists)")


def chat_ids(tokenizer, messages, add_generation_prompt):
    out = tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt, tokenize=True)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


class Generator:
    """Greedy generation; optional reuse of the shared system-prompt KV cache."""

    def __init__(self, model, tokenizer, max_tokens):
        from mlx_lm import generate
        self._generate = generate
        self.model, self.tokenizer, self.max_tokens = model, tokenizer, max_tokens
        self.cache = None
        self.prefix = None

    def plain(self, ids):
        return self._generate(self.model, self.tokenizer, ids,
                              max_tokens=self.max_tokens, verbose=False)

    def enable_prefix_cache(self, prefix_ids):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        self._trim = trim_prompt_cache
        self.cache = make_prompt_cache(self.model)
        self.model(mx.array(prefix_ids)[None], cache=self.cache)
        mx.eval([c.state for c in self.cache])
        self.prefix = list(prefix_ids)

    def cached(self, ids):
        n = len(self.prefix)
        if ids[:n] != self.prefix:
            return self.plain(ids)
        text = self._generate(self.model, self.tokenizer, ids[n:],
                              max_tokens=self.max_tokens, verbose=False,
                              prompt_cache=self.cache)
        extra = self.cache[0].offset - n
        if extra > 0:
            self._trim(self.cache, extra)
        return text

    def __call__(self, ids):
        return self.cached(ids) if self.cache is not None else self.plain(ids)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def pct(x):
    return f"{100 * x:5.1f}%"


def print_summary(name, s):
    st, le = s["strict"], s["lenient"]
    print(f"\n=== {name}  ({s['n']} commands) ===")
    print(f"  exact match        {pct(st['exact_match'])}   (lenient {pct(le['exact_match'])})")
    print(f"  micro precision    {pct(st['micro_precision'])}")
    print(f"  micro recall       {pct(st['micro_recall'])}")
    print(f"  micro F1           {pct(st['micro_f1'])}   (lenient {pct(le['micro_f1'])})")
    print(f"  example F1         {pct(st['example_f1'])}")
    print(f"  DRS (paper)        {st['drs']:+.3f}    (lenient {le['drs']:+.3f})")
    print(f"  set found          {pct(s['set_found_rate'])}")
    print(f"  clean format       {pct(s['clean_format_rate'])}")
    print(f"  invalid labels     {pct(s['invalid_label_rate'])} of predicted labels")
    print(f"  devices/answer     {s['avg_pred_size']:.2f} predicted vs {s['avg_gold_size']:.2f} labelled")
    print(f"  latency            {s['latency_median_s']:.2f} s median, {s['latency_mean_s']:.2f} s mean")
    if s["top_invalid_labels"]:
        print("  invalid names seen:", ", ".join(f"{d} ×{c}" for d, c in s["top_invalid_labels"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default="adapters",
                    help="adapter folder, a checkpoint .safetensors file, or 'none'")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="test", choices=["test", "valid", "train"])
    ap.add_argument("--limit", type=int, default=None, help="score only the first N")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--name", default=None, help="run name for the output files")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="process the full system prompt for every command (slower)")
    args = ap.parse_args()

    data_path = Path(args.data_dir) / f"{args.split}.jsonl"
    if not data_path.exists():
        sys.exit(f"Missing {data_path}. Run this from the HomeLLaMA_Mac_Training folder.")
    examples = load_split(data_path, args.limit)
    system_prompt = examples[0]["prompt_messages"][0]["content"]
    vocab = vocab_from_system(system_prompt)
    lenient_rx = build_lenient_regex(vocab)
    bad_gold = sorted({d for e in examples for d in e["gold"] if d not in vocab})
    if bad_gold:
        print("Warning: labels outside the vocabulary:", bad_gold)

    name = args.name or ("base" if args.adapter.lower() == "none"
                         else Path(args.adapter).stem)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from importlib.metadata import version
        mlx_lm_version = version("mlx-lm")
    except Exception:
        sys.exit("mlx-lm is not installed in this Python. Activate the venv: "
                 "source .venv/bin/activate")

    adapter_dir, tmp = resolve_adapter(args.adapter)
    print(f"mlx-lm {mlx_lm_version} | model {args.model} | adapter {args.adapter} | "
          f"{args.split}: {len(examples)} commands | vocabulary: {len(vocab)} devices")

    from mlx_lm import load
    model, tokenizer = load(args.model, adapter_path=adapter_dir)
    gen = Generator(model, tokenizer, args.max_tokens)

    # Reuse the shared system prompt's KV cache, after checking on the first
    # three commands that it gives the same output as the plain path.
    use_cache = not args.no_prefix_cache
    if use_cache:
        prefix = chat_ids(tokenizer, [examples[0]["prompt_messages"][0]], False)
        gen.enable_prefix_cache(prefix)
        for ex in examples[:3]:
            ids = chat_ids(tokenizer, ex["prompt_messages"], True)
            if gen.cached(ids) != gen.plain(ids):
                print("Note: cached and plain outputs differed; using the plain path.")
                gen.cache = None
                use_cache = False
                break
    print(f"system-prompt cache: {'on' if use_cache else 'off'}\n")

    rows = []
    t_start = time.perf_counter()
    for i, ex in enumerate(examples, 1):
        ids = chat_ids(tokenizer, ex["prompt_messages"], True)
        t0 = time.perf_counter()
        raw = gen(ids)
        dt = time.perf_counter() - t0
        sc = score_output(raw, ex["gold"], vocab, lenient_rx)
        rows.append({"line": ex["line"], "command": ex["command"],
                     "gold": sorted(ex["gold"]), "raw_output": raw,
                     "latency_s": round(dt, 4), **sc})
        if i % 25 == 0 or i == len(examples):
            em = sum(r["exact"] for r in rows) / len(rows)
            el = time.perf_counter() - t_start
            eta = el / i * (len(examples) - i)
            print(f"  {i:4d}/{len(examples)}  exact so far {pct(em)}  "
                  f"elapsed {el / 60:4.1f} min  left ~{eta / 60:4.1f} min", flush=True)

    summary = summarize(rows, vocab)
    summary["run"] = {"name": name, "model": args.model, "adapter": args.adapter,
                      "split": args.split, "limit": args.limit,
                      "max_tokens": args.max_tokens, "prefix_cache": use_cache,
                      "mlx_lm": mlx_lm_version,
                      "date": datetime.now().isoformat(timespec="seconds")}

    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / f"{name}_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    table = per_device_table(rows)
    with open(out_dir / f"{name}_per_device.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()) if table else ["device"])
        w.writeheader()
        w.writerows(table)

    print_summary(name, summary)
    misses = Counter(d for r in rows for d in set(r["gold"]) - set(r["pred_strict"]))
    extras = Counter(d for r in rows for d in set(r["pred_strict"]) - set(r["gold"]))
    print("  most missed:   ", ", ".join(f"{d} ×{c}" for d, c in misses.most_common(6)) or "-")
    print("  most over-added:", ", ".join(f"{d} ×{c}" for d, c in extras.most_common(6)) or "-")
    print(f"\nSaved results/{name}_summary.json, _predictions.jsonl, _per_device.csv")

    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
