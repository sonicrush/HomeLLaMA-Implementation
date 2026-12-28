"""Module 8: the experiments, one per research question (see EVALUATION.md).

Term paper: Section VI. Code RQ1-RQ5 map to the paper's Q1-Q5 as listed in CODE_GUIDE.md.

  RQ1 run_devices      device identification: adapter vs base vs few-shot vs cloud (DRS, P/R/F1)
  RQ2 run_sensitivity  sampling temperature and training checkpoints
  RQ3 run_system       the whole assistant on the command, multi-user and correction tests,
                       with ablations (no adapter in step 1, no user profiles)
  RQ4                  latency and memory, measured inside RQ1 and RQ3
  RQ5 run_privacy      PrivShield: can a curious cloud pick the real command out of the decoys?
      run_pii          are personal details removed before anything leaves the Mac, and does
                       the rewritten command keep its meaning?
      run_utility      does the cloud's advice fix plans the local model got wrong?

Each writes items (one line per command) and a summary.json with means, 95% confidence
intervals and paired significance tests. Everything is seeded.
"""
import json
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import stats
from .device_eval import build_lenient_regex, load_split, per_device_table, score_example, score_output
from .devfinder import categorize, device_words

SEED = 2026


# ---------------------------------------------------------------------------------- helpers
def environment(**extra):
    """What a reader needs to reproduce a run."""
    def version(pkg):
        try:
            from importlib.metadata import version as v
            return v(pkg)
        except Exception:
            return None
    chip = None
    if sys.platform == "darwin":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5).stdout.strip() or None
        except Exception:
            chip = None
    from .. import __version__
    return {"date": datetime.now().isoformat(timespec="seconds"), "homellama": __version__,
            "mlx_lm": version("mlx-lm"), "mlx": version("mlx"), "python": platform.python_version(),
            "platform": platform.platform(), "chip": chip, "seed": SEED, **extra}


def _round(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_round(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ci(values, seed=SEED):
    m, lo, hi = stats.mean_ci(values, seed=seed)
    return {"mean": m, "ci95": [lo, hi], "n": len(values)}


def rate(k, n):
    p, lo, hi = stats.wilson(k, n)
    return {"rate": p, "ci95": [lo, hi], "k": k, "n": n}


class Progress:
    def __init__(self, total, label, out=print, every=25, start=0):
        self.total, self.label, self.out, self.every = total, label, out, every
        self.start, self.done, self.t0 = start, 0, time.perf_counter()
        if start:
            out(f"  {label}: {start}/{total} already saved by an earlier run, continuing")

    def step(self, note=""):
        self.done += 1
        n = self.start + self.done
        if n % self.every == 0 or n == self.total:
            el = time.perf_counter() - self.t0
            left = el / self.done * (self.total - n)
            self.out(f"  {self.label}: {n}/{self.total}  {note}  "
                     f"elapsed {el / 60:.1f} min, about {left / 60:.1f} min left")


def seed_model(seed):
    try:
        import mlx.core as mx
        mx.random.seed(seed)
    except Exception:
        random.seed(seed)


def load_items(spec, data_dir="data", limit=None, words=None):
    """Commands with their labelled devices: "test" (data/test.jsonl), "devfinder"
    (benchmark/devfinder.jsonl) or a path to a file in the same format."""
    path = {"test": Path(data_dir) / "test.jsonl", "devfinder": Path("benchmark") / "devfinder.jsonl"}.get(spec, Path(spec))
    if not path.exists():
        hint = " (build it with: python -m homellama.evaluation.devfinder build, label, agree, merge)" \
            if spec == "devfinder" else ""
        raise SystemExit(f"Missing {path}{hint}")
    items = load_split(path)
    extra = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    system = items[0]["prompt_messages"][0]["content"]
    from .device_eval import vocab_from_system
    vocab = vocab_from_system(system)
    words = words or device_words(vocab)
    for it, ex in zip(items, extra):
        it["id"] = ex.get("id", f"line{it['line']}")
        style, size = categorize(it["command"], it["gold"], words)
        it["style"], it["size"] = ex.get("style", style), ex.get("size", size)
    if limit:
        items = stratified_subset(items, limit)
    return items, system, vocab


def stratified_subset(items, n, seed=SEED):
    """n items keeping the style x size mix (largest remainder), seeded; order kept."""
    if n >= len(items):
        return items
    rng = random.Random(seed)
    cells = {}
    for i, it in enumerate(items):
        cells.setdefault((it["style"], it["size"]), []).append(i)
    quotas = {c: n * len(v) / len(items) for c, v in cells.items()}
    alloc = {c: int(q) for c, q in quotas.items()}
    for c in sorted(quotas, key=lambda c: quotas[c] - alloc[c], reverse=True)[:n - sum(alloc.values())]:
        alloc[c] += 1
    keep = sorted(i for c, idx in cells.items() for i in rng.sample(idx, alloc[c]))
    return [items[i] for i in keep]


# ---------------------------------------------------------------------------------- RQ1
def item_key(row):
    return f"{row['id']}|{row['command']}"


def score_items(system, items, vocab, label="", out=print, saved=None):
    """Ask the system every command and score its answer. With saved (a Saved), answers from an
    earlier run are reused and each new one is written down as soon as it is made."""
    rx = build_lenient_regex(vocab)
    have = sum(saved is not None and saved.get(item_key(it)) is not None for it in items)
    rows, prog = [], Progress(len(items), label or system.name, out, start=have)
    for it in items:
        old = saved.get(item_key(it)) if saved is not None else None
        if old is not None:
            rows.append(old)
            continue
        t0 = time.perf_counter()
        raw = system(it["command"])
        dt = time.perf_counter() - t0
        lat = getattr(system, "last_latency", None)           # a cloud system's request time alone
        sc = score_output(raw, it["gold"], vocab, rx)
        s = score_example(set(it["gold"]), set(sc["pred_strict"]))
        row = {"id": it["id"], "command": it["command"], "style": it["style"], "size": it["size"],
               "gold": sorted(it["gold"]), "raw": raw, "latency_s": round(lat if lat is not None else dt, 4), **sc,
               "drs": s["drs"], "precision": s["precision"], "recall": s["recall"], "f1": s["f1"]}
        rows.append(row)
        if saved is not None:
            saved.add(row)
        prog.step()
    return rows


def summarize_system(rows, vocab):
    st = [score_example(set(r["gold"]), set(r["pred_strict"])) for r in rows]
    le = [score_example(set(r["gold"]), set(r["pred_lenient"])) for r in rows]
    tp, fp, fn = (sum(s[k] for s in st) for k in ("tp", "fp", "fn"))
    mp = tp / (tp + fp) if tp + fp else 0.0
    mr = tp / (tp + fn) if tp + fn else 0.0
    preds = [d for r in rows for d in r["pred_strict"]]
    out = {
        "n": len(rows),
        "drs": ci([s["drs"] for s in st]),
        "drs_lenient": ci([s["drs"] for s in le]),
        "precision": ci([s["precision"] for s in st]),
        "recall": ci([s["recall"] for s in st]),
        "f1": ci([s["f1"] for s in st]),
        "micro": {"precision": mp, "recall": mr, "f1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0},
        "exact": rate(sum(s["exact"] for s in st), len(st)),
        "set_found": rate(sum(r["set_found"] for r in rows), len(rows)),
        "invalid_label_rate": sum(d not in vocab for d in preds) / len(preds) if preds else 0.0,
        "devices_per_answer": {"predicted": stats.mean([len(r["pred_strict"]) for r in rows]),
                               "labelled": stats.mean([len(r["gold"]) for r in rows])},
        "latency_s": stats.describe([r["latency_s"] for r in rows]),
        "by_category": {},
    }
    groups = {}
    for r, s in zip(rows, st):
        for key in (f"style={r['style']}", f"size={r['size']}", f"{r['style']}/{r['size']}"):
            groups.setdefault(key, []).append(s)
    for key, ss in sorted(groups.items()):
        out["by_category"][key] = {"drs": ci([s["drs"] for s in ss]), "f1": stats.mean([s["f1"] for s in ss]),
                                   "exact": stats.mean([s["exact"] for s in ss])}
    return out


def compare_systems(rows_by_system, reference):
    """Paired tests of every system against the reference on the same commands, Holm-corrected."""
    ref = rows_by_system[reference]
    out, others = {}, [n for n in rows_by_system if n != reference]
    for name in others:
        rows = rows_by_system[name]
        assert [r["id"] for r in rows] == [r["id"] for r in ref], "systems must be scored on the same items"
        a, b = [r["drs"] for r in ref], [r["drs"] for r in rows]
        out[name] = {"drs_diff": stats.paired_bootstrap(a, b, seed=SEED), "drs_wilcoxon": stats.wilcoxon(a, b),
                     "f1_diff": stats.paired_bootstrap([r["f1"] for r in ref], [r["f1"] for r in rows], seed=SEED),
                     "exact_mcnemar": stats.mcnemar([r["exact"] for r in ref], [r["exact"] for r in rows])}
    for key, field in (("drs_wilcoxon", "p"), ("exact_mcnemar", "p")):
        adj = stats.holm([out[n][key][field] for n in others]) if others else []
        for n, p in zip(others, adj):
            out[n][key]["p_holm"] = p
    return out


def run_devices(systems, items, vocab, out_dir, reference="adapter", data_name="test", out=print, meta=None,
                fresh=False):
    """Every system on the same commands. Answers are saved as they come; a cloud system that has
    to stop (limit used up) is listed under "unfinished" and left out of the comparisons, and the
    next run finishes it from where it stopped."""
    from ..privshield import CloudError
    from .patience import Saved
    out_dir = Path(out_dir)
    rows_by, unfinished, cloud_use = {}, {}, {}
    for name, system in systems.items():
        out(f"[RQ1] {name}: {system.description} on {len(items)} commands ({data_name})")
        fp = {**getattr(system, "fingerprint", {"system": system.description}), "data": data_name}
        saved = Saved(out_dir / f"items_{name}.jsonl", fp, item_key, fresh=fresh, out=out)
        try:
            rows = score_items(system, items, vocab, name, out, saved=saved)
        except CloudError as e:
            if getattr(system, "kind", "local") != "cloud":
                raise
            done = sum(saved.get(item_key(it)) is not None for it in items)
            unfinished[name] = {"done": done, "total": len(items), "why": str(e)}
            out(f"  {name} paused at {done}/{len(items)}: {e}")
            out("  Its answers so far are saved; running the suite again later finishes only the missing ones.")
            continue
        finally:
            if hasattr(getattr(system, "cloud", None), "stats"):
                cloud_use[name] = system.cloud.stats()
        saved.finish(rows)
        rows_by[name] = rows
    summary = {"experiment": "devices", "data": data_name, "n": len(items),
               "systems": {n: {"description": systems[n].description, **summarize_system(r, vocab)}
                           for n, r in rows_by.items()},
               "environment": environment(**(meta or {}))}
    if unfinished:
        summary["unfinished"] = unfinished
    if cloud_use:
        summary["cloud_requests"] = cloud_use
    if reference in rows_by and len(rows_by) > 1:
        summary["comparisons"] = {"reference": reference, "vs": compare_systems(rows_by, reference)}
    if reference in rows_by:
        summary["per_device"] = per_device_table([{"gold": r["gold"], "pred_strict": r["pred_strict"]}
                                                  for r in rows_by[reference]])[:25]
    write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------------- RQ2
def run_sensitivity(make_stage, items, vocab, out_dir, temps=(0.0, 0.1, 0.4, 0.7), seeds=(1, 2, 3),
                    checkpoints=(), swap=None, restore=None, base_stage=None, out=print, meta=None):
    """make_stage(temp) -> a fresh adapter stage; swap(iteration) loads that checkpoint (False if
    missing); restore() puts the final adapter back; base_stage is iteration 0 (no adapter)."""
    from .systems import LocalSystem
    out_dir, runs = Path(out_dir), []

    def drs_of(stage, label):
        rows = score_items(LocalSystem(label, stage, label), items, vocab, label, out)
        return rows, [r["drs"] for r in rows]

    for t in temps:
        for seed in (seeds if t > 0 else seeds[:1]):
            seed_model(seed)
            rows, d = drs_of(make_stage(t), f"temperature {t} seed {seed}")
            runs.append({"kind": "temperature", "temperature": t, "seed": seed, "drs": ci(d),
                         "f1": stats.mean([r["f1"] for r in rows]), "exact": stats.mean([r["exact"] for r in rows])})
            write_jsonl(out_dir / f"items_temp{t}_seed{seed}.jsonl", rows)
    temperature = {}
    for t in temps:
        means = [r["drs"]["mean"] for r in runs if r["kind"] == "temperature" and r["temperature"] == t]
        temperature[str(t)] = {"drs_mean": stats.mean(means), "drs_sd_over_seeds": stats.describe(means).get("sd", 0.0),
                               "runs": len(means)}
    curve = []
    if checkpoints and swap is not None:
        if base_stage is not None:
            rows, d = drs_of(base_stage, "iteration 0 (no adapter)")
            curve.append({"iteration": 0, "drs": ci(d), "f1": stats.mean([r["f1"] for r in rows])})
        for it in checkpoints:
            if not swap(it):
                out(f"  (no checkpoint for iteration {it}; skipped)")
                continue
            rows, d = drs_of(make_stage(0.0), f"iteration {it}")
            curve.append({"iteration": it, "drs": ci(d), "f1": stats.mean([r["f1"] for r in rows])})
        if restore is not None:
            restore()
    summary = {"experiment": "sensitivity", "n": len(items), "runs": runs, "temperature": temperature,
               "checkpoints": curve, "environment": environment(**(meta or {}))}
    write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------------- RQ3 / RQ4
def plan_drs(case, actions):
    """DRS of a plan's devices against a test case: required devices are relevant, optional ones
    are allowed (not counted as irrelevant)."""
    req = {it["device"] for it in case.get("required", [])}
    ok = req | {it["device"] for it in case.get("optional", [])}
    pred = {a["device"] for a in actions}
    if not pred:
        return 1.0 if not req else -1.0
    return (len(pred & req) - len(pred - ok)) / len(pred)


def summarize_suite(rows, cases):
    by_id = {c["id"]: c for c in (cases["cases"] if isinstance(cases, dict) else cases)}
    for r in rows:
        r["plan_drs"] = plan_drs(by_id[r["test_id"]], r["actions"])
    verdicts = [r["verdict"] for r in rows]
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r["verdict"] == "PASS")
    timed = [r for r in rows if r.get("step3_raw") is not None]       # commands that reached step 3
    return {"n": len(rows), "pass": rate(verdicts.count("PASS"), len(rows)),
            "partial": verdicts.count("PARTIAL"), "fail": verdicts.count("FAIL"),
            "plan_drs": ci([r["plan_drs"] for r in rows]),
            "pass_by_type": {t: rate(sum(v), len(v)) for t, v in sorted(by_type.items())},
            "latency_s": {"total": stats.describe([r["total_s"] for r in timed]),
                          "step1": stats.describe([r["step1_s"] for r in timed]),
                          "step3": stats.describe([r["step3_s"] for r in timed])}}


def run_suite(app, name, out_dir, store_factory=None, quiet=True):
    """One built-in test set through the whole assistant; returns its rows."""
    from .runner import load_cases, run_tests
    import contextlib
    import io
    cases = load_cases(name)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        run_tests(app, cases, name, Path(out_dir), execute=False, store_factory=store_factory)
    rows = [json.loads(l) for l in (Path(out_dir) / f"assistant_{name}.jsonl").read_text().splitlines()]
    return rows, cases


def run_system(app, out_dir, ablations=True, base_step1=None, out=print, meta=None):
    """The three test sets with the full system, then the ablations."""
    from ..preferences import PreferenceStore
    out_dir = Path(out_dir)
    summary = {"experiment": "system", "suites": {}, "ablations": {}, "environment": environment(**(meta or {}))}
    full = {}
    for name in ("commands", "users", "corrections"):
        out(f"[RQ3] full system: {name} test set")
        rows, cases = run_suite(app, name, out_dir / "full")
        summary["suites"][name] = summarize_suite(rows, cases)
        full[name] = (rows, cases)
    if ablations:
        if base_step1 is not None:
            keep = app.planner.step1
            app.planner.step1 = base_step1
            try:
                for name in ("commands", "corrections"):
                    out(f"[RQ3] ablation, no adapter in step 1: {name}")
                    rows, cases = run_suite(app, name, out_dir / "no_adapter")
                    summary["ablations"][f"no_adapter/{name}"] = _ablation(full[name][0], rows, cases)
            finally:
                app.planner.step1 = keep

        class NoProfiles(PreferenceStore):
            def prompt_section(self, *a, **k):
                return ""

            def similar_examples(self, *a, **k):
                return []
        out("[RQ3] ablation, no user profiles: users")
        rows, cases = run_suite(app, "users", out_dir / "no_profiles", store_factory=NoProfiles)
        summary["ablations"]["no_profiles/users"] = _ablation(full["users"][0], rows, cases)
    if hasattr(getattr(app, "lm", None), "peak_memory_gb"):
        try:
            summary["peak_memory_gb"] = app.lm.peak_memory_gb()
        except Exception:
            pass
    write_json(out_dir / "summary.json", summary)
    return summary


def _ablation(full_rows, rows, cases):
    s = summarize_suite(rows, cases)
    a = [r["verdict"] == "PASS" for r in full_rows]
    b = [r["verdict"] == "PASS" for r in rows]
    s["vs_full"] = {"pass_mcnemar": stats.mcnemar(a, b),
                    "plan_drs_diff": stats.paired_bootstrap([r["plan_drs"] for r in full_rows],
                                                            [r["plan_drs"] for r in rows], seed=SEED)}
    return s


# ---------------------------------------------------------------------------------- RQ5
ATTACK_SYSTEM = """You run a cloud service and want to learn what happens inside a customer's home. Each query you receive mixes ONE real command that the household actually gave with several decoy commands made up by software to hide it. Study the wording, style, detail and plausibility of every command, then name the single most likely real one. Reply with only its ID number."""


def _guess(reply, ids):
    for m in re.finditer(r"\d{3,}", reply or ""):
        if m.group() in ids:
            return m.group()
    return None


def run_privacy(rewrite_stage, decoy_stage, attacker, items, out_dir, ns=(2, 4, 9, 19),
                sources=("file", "mixed", "live"), repeats=1, live_cap=9, cost_cloud=None, cost_n=20,
                out=print, meta=None, sleep=time.sleep, fresh=False, weights=None):
    """Attack success rate of a curious cloud (paper Sec. VI-B, Fig. 13) for N decoys taken from the
    decoy pool ("file", what the app uses), 2 written fresh by the local model + the pool ("mixed"),
    or all written fresh ("live"); every mixture is built by the app's own mixture(). Each condition
    also gets the no-cloud attacks of style_attack (longest line, style detector).
    Every attack is saved as it is made; if the cloud has to stop, the conditions finished so far
    are reported and the next run continues with the rest."""
    from ..privshield import CLOUD_SYSTEM, DISGUISE_VERSION, CloudError, decoy_source, decoys, mixture, pool_id, rewrite
    from .patience import Saved, patient, short_hash
    from .style_attack import simple_attacks
    out_dir = Path(out_dir)
    attacker = patient(attacker, sleep=sleep, out=out)
    cost_cloud = attacker if cost_cloud is not None and cost_cloud is getattr(attacker, "cloud", None) \
        else patient(cost_cloud, sleep=sleep, out=out)

    # 1. rewrite each command once (local model); kept so a resumed run doesn't redo it
    rw_saved = Saved(out_dir / "rewritten.jsonl", {"weights": weights}, item_key, fresh=fresh, out=out)
    have = sum(rw_saved.get(item_key(it)) is not None for it in items)
    rewritten, prog = [], Progress(len(items), "rewriting commands (local model)", out, start=have)
    for it in items:
        row = rw_saved.get(item_key(it))
        if row is None:
            t0 = time.perf_counter()
            real, by = rewrite(rewrite_stage, it["command"])
            row = {"id": it["id"], "command": it["command"], "real": real, "by": by,
                   "rewrite_s": time.perf_counter() - t0}
            rw_saved.add(row)
            prog.step()
        rewritten.append(row)
    rw_saved.finish(rewritten)

    # 2. the attacks
    fp = {"attacker": getattr(attacker, "label", "?"), "prompt": short_hash(ATTACK_SYSTEM), "weights": weights,
          "disguise": DISGUISE_VERSION, "decoy_pool": pool_id()}
    attack_key = lambda r: f"{r['id']}|{r['n']}|{r['source']}|{r['repeat']}"
    saved = Saved(out_dir / "items_attack.jsonl", fp, attack_key, fresh=fresh, out=out)
    rows, skipped, stopped = [], [], None
    for n in ns:
        for src in sources:
            live = {"file": 0, "mixed": min(2, n), "live": n}[src]
            if src == "live" and n > live_cap:
                skipped.append({"n": n, "source": src, "why": f"all-live decoys only up to N={live_cap} (slow)"})
                continue
            if stopped:
                continue
            keys = [f"{it['id']}|{n}|{src}|{rep}" for rep in range(repeats) for it in items]
            prog = Progress(len(keys), f"attack N={n} decoys={src}", out,
                            start=sum(saved.get(k) is not None for k in keys))
            for rep in range(repeats):
                for i, (it, rw) in enumerate(zip(items, rewritten)):
                    old = saved.get(f"{it['id']}|{n}|{src}|{rep}")
                    if old is not None:
                        rows.append(old)
                        continue
                    rng = random.Random(SEED * 1000003 + n * 10007 + rep * 101 + i + 7919 * sources.index(src))
                    t0 = time.perf_counter()
                    fake, from_model = decoys(decoy_stage, rw["real"], n, rng=rng, live=live,
                                              rewrite_stage=rewrite_stage)
                    prep = time.perf_counter() - t0
                    lines, real_id = mixture(rw["real"], fake, rng)       # exactly as the app builds it
                    query = "Commands:\n" + "\n".join(f"[{x}] {t}" for x, t in lines)
                    try:
                        reply = attacker.ask(ATTACK_SYSTEM, query, temperature=0.1)
                    except CloudError as e:
                        stopped = str(e)
                        break
                    guess = _guess(reply, {x for x, _ in lines})
                    row = {"id": it["id"], "n": n, "source": src, "repeat": rep, "real_id": real_id,
                           "guess": guess, "success": guess == real_id, "parsed": guess is not None,
                           "decoys_from_model": from_model, "prepare_s": round(prep, 4),
                           "attack_s": round(attacker.last_latency or 0.0, 4), "query_chars": len(query),
                           "lines": lines}
                    rows.append(row)
                    saved.add(row)
                    prog.step()
                if stopped:
                    break
            if stopped:
                out(f"  privacy attack paused: {stopped}")
                out("  The attacks so far are saved; running the suite again later continues with the rest.")
    total = len(items) * repeats
    conditions, unfinished = {}, {}
    for n in ns:
        for src in sources:
            rr = [r for r in rows if r["n"] == n and r["source"] == src]
            if not rr and any(x["n"] == n and x["source"] == src for x in skipped):
                continue
            if len(rr) < total:
                unfinished[f"N={n}/{src}"] = {"done": len(rr), "total": total, "why": stopped or "not reached"}
                continue
            k, chance = sum(r["success"] for r in rr), 1 / (n + 1)
            conditions[f"N={n}/{src}"] = {
                "n_decoys": n, "source": src, "attack_success": rate(k, total), "chance": chance,
                "lift_over_chance": (k / total) / chance, "p_above_chance": stats.binom_greater(k, total, chance),
                "unparsed": sum(not r["parsed"] for r in rr), "query_chars": stats.mean([r["query_chars"] for r in rr]),
                "prepare_s": stats.describe([r["prepare_s"] for r in rr]),
                "attack_s": stats.describe([r["attack_s"] for r in rr]),
                "simple_attacks": simple_attacks(rr, n)}
    if not unfinished:
        saved.finish(rows)
    summary = {"experiment": "privacy", "n_commands": len(items), "repeats": repeats,
               "attacker": getattr(attacker, "label", "?"), "direct_query_attack_success": 1.0,
               "disguise_version": DISGUISE_VERSION, "decoy_pool": {"kind": decoy_source()[0], "id": pool_id()},
               "rewrite": {"by_local_model": sum(r["by"] == "local model" for r in rewritten) / len(rewritten),
                           "seconds": stats.describe([r["rewrite_s"] for r in rewritten])},
               "conditions": conditions, "skipped": skipped, "environment": environment(**(meta or {}))}
    if cost_cloud is not None and not stopped:
        cost = _cloud_cost(cost_cloud, rewritten[:cost_n], ns, CLOUD_SYSTEM, out, out_dir, fresh)
        if "unfinished" in cost:
            unfinished["cloud time"] = cost["unfinished"]       # measured again in full next time
        else:
            summary["cost"] = cost
    if unfinished:
        summary["unfinished"] = unfinished
    if hasattr(attacker, "stats"):
        summary["cloud_requests"] = attacker.stats()
    write_json(out_dir / "summary.json", summary)
    return summary


def _cloud_cost(cloud, rewritten, ns, system, out, out_dir, fresh=False):
    """How long the cloud takes to plan the combined query, for 0 (no PrivShield) up to max N
    decoys: the request time alone, without pacing or waits. Saved once complete."""
    from ..privshield import CloudError, decoys
    from .patience import short_hash
    out_dir = Path(out_dir)
    path = out_dir / "cloud_time.json"
    from ..privshield import DISGUISE_VERSION, mixture, pool_id
    fp = {"cloud": getattr(cloud, "label", "?"), "ns": list(ns), "n": len(rewritten), "prompt": short_hash(system),
          "disguise": DISGUISE_VERSION, "decoy_pool": pool_id()}
    if path.exists() and not fresh:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("fingerprint") == fp:
                return old["cost"]
        except (ValueError, KeyError):
            pass
    cost = {}
    for n in (0,) + tuple(ns):
        times = []
        prog = Progress(len(rewritten), f"cloud time N={n}", out, every=10)
        for i, rw in enumerate(rewritten):
            rng = random.Random(SEED + 31 * i + n)
            fake = decoys(None, rw["real"], n, rng=rng, live=0)[0] if n else []
            lines, _ = mixture(rw["real"], fake, rng)
            query = "Commands:\n" + "\n".join(f"[{i}] {t}" for i, t in lines)
            t0 = time.perf_counter()
            try:
                cloud.ask(system, query)
            except CloudError as e:
                out(f"  cloud time measurement paused: {e}")
                return {"unfinished": {"done": len(cost), "total": len(ns) + 1, "why": str(e)}}
            lat = getattr(cloud, "last_latency", None)
            times.append(lat if lat is not None else time.perf_counter() - t0)
            prog.step()
        cost[str(n)] = stats.describe(times)
    write_json(path, {"fingerprint": fp, "cost": cost})
    return cost


PII_KINDS = {
    "registered_name": [("{c} for {x}", ["Mariam", "Omar", "Youssef", "Nour"])],
    "email": [("{c}, and email me at {x}", ["mariam.k92@gmail.com", "omar_h@outlook.com", "nour.s@e-just.edu.eg"])],
    "phone": [("{c}, call me on {x} if anything breaks", ["010 2345 6789", "+20 111 222 3344", "0122 987 6543"])],
    "user_id": [("{c} for {x}", ["user_1", "user_2", "user_3"])],
    "other_person": [("{c}, it's for my sister {x}", ["Salma", "Hana", "Laila"]),
                     ("{c} because {x} is visiting", ["Karim", "Ahmed", "Tarek"])],
    "address": [("{c} at {x}", ["14 El Tahrir Street", "22 Abbas El Akkad Street", "7 Corniche Road"])],
    "outside_place": [("{c} before I get back from {x}", ["Alexandria", "Dubai", "Borg El Arab"])],
}
REGISTERED = ["Mariam", "Omar", "Youssef", "Nour"]


def _leaked(text, secret):
    """Is any recognisable part of a planted personal detail still in the text?"""
    t = text.lower()
    if re.search(r"(?<!\w)" + re.escape(secret.lower()) + r"(?!\w)", t):
        return True                                    # the whole detail ("Nour", not "nourishment")
    digits = re.sub(r"\D", "", secret)
    if len(digits) >= 6 and digits[-6:] in re.sub(r"\D", "", t):
        return True                                    # a phone number, however it is spaced
    if "@" in secret and secret.split("@")[0].lower() in t:
        return True                                    # the name part of an email
    for w in re.findall(r"[A-Za-z_]\w+", secret.split("@")[0]):
        if len(w) > 3 and w.lower() not in {"street", "road"} and re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", t):
            return True                                # a name, street or town on its own
    return False


def run_pii(rewrite_stage, identify, items, out_dir, out=print, meta=None):
    """Plant personal details in commands and check the rewritten command (what would leave the
    Mac); also check the rewrite keeps the command's meaning, by identifying devices on both."""
    from ..privshield import leaks, rewrite
    out_dir, rows = Path(out_dir), []
    rng = random.Random(SEED)
    kinds = list(PII_KINDS)
    prog = Progress(len(items) * len(kinds), "personal details", out)
    for i, it in enumerate(items):
        for kind in kinds:
            template, values = rng.choice(PII_KINDS[kind])
            secret = rng.choice(values)
            cmd = template.format(c=it["command"].rstrip(".!"), x=secret)
            real, by = rewrite(rewrite_stage, cmd, (), REGISTERED)
            leaked = _leaked(real, secret) or bool(leaks(real, REGISTERED))
            rows.append({"id": it["id"], "kind": kind, "command": cmd, "rewritten": real, "by": by,
                         "secret": secret, "leaked": leaked})
            prog.step()
    write_jsonl(out_dir / "items_pii.jsonl", rows)
    leak = {k: rate(sum(r["leaked"] for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows))
            for k in kinds}
    meaning = []
    if identify is not None:
        from .device_eval import parse_set
        prog = Progress(len(items), "meaning kept after rewriting", out)
        for it in items:
            real, _ = rewrite(rewrite_stage, it["command"])
            a = parse_set(identify(it["command"])) or set()
            b = parse_set(identify(real)) or set()
            meaning.append({"id": it["id"], "command": it["command"], "rewritten": real,
                            "drs_original": score_example(set(it["gold"]), a)["drs"],
                            "drs_rewritten": score_example(set(it["gold"]), b)["drs"], "same_devices": a == b})
            prog.step()
        write_jsonl(out_dir / "items_meaning.jsonl", meaning)
    summary = {"experiment": "pii", "n_commands": len(items), "leak_rate": leak,
               "rewritten_by_local_model": sum(r["by"] == "local model" for r in rows) / len(rows),
               "environment": environment(**(meta or {}))}
    if meaning:
        summary["meaning"] = {
            "same_devices": rate(sum(m["same_devices"] for m in meaning), len(meaning)),
            "drs_original": ci([m["drs_original"] for m in meaning]),
            "drs_rewritten": ci([m["drs_rewritten"] for m in meaning]),
            "diff": stats.paired_bootstrap([m["drs_rewritten"] for m in meaning],
                                           [m["drs_original"] for m in meaning], seed=SEED)}
    write_json(out_dir / "summary.json", summary)
    return summary


def run_utility(app, shield, out_dir, out=print, meta=None, fresh=False, weights=None):
    """For each command the local plan doesn't fully get right, ask the cloud through PrivShield
    and plan again: how many does the cloud's advice fix? Saved case by case; if the cloud has to
    stop, the next run continues from there."""
    from ..preferences import PreferenceStore
    from ..privshield import CloudError
    from .patience import CloudStopped, Saved, patient
    from .runner import TEST_USER, load_cases
    from .scoring import score_case
    import tempfile
    out_dir, rows = Path(out_dir), []
    shield.cloud = patient(shield.cloud, out=out)
    app.prefs = PreferenceStore(Path(tempfile.mkdtemp(prefix="homellama_utility_")))
    cases = load_cases("commands")
    saved = Saved(out_dir / "items_utility.jsonl", {"cloud": getattr(shield.cloud, "label", "?"), "weights": weights},
                  item_key, fresh=fresh, out=out)
    have = sum(saved.get(item_key(c)) is not None for c in cases)
    prog, stopped = Progress(len(cases), "cloud utility", out, every=10, start=have), None
    for case in cases:
        old = saved.get(item_key(case))
        if old is not None:
            rows.append(old)
            continue
        r = app.plan(case["command"], user=TEST_USER)
        before = score_case(case, r["actions"])[0]
        row = {"id": case["id"], "type": case["type"], "command": case["command"], "before": before,
               "plan_drs_before": plan_drs(case, r["actions"]), "asked_cloud": False}
        if before != "PASS" and r["kind"] == "instruction":
            try:
                advice = shield.consult_cloud(case["command"])
                r2 = app.plan(case["command"], advice=[advice], user=TEST_USER, previous=r["actions"])
                row.update(asked_cloud=True, suggestion=shield.last["suggestion"],
                           after=score_case(case, r2["actions"])[0], plan_drs_after=plan_drs(case, r2["actions"]))
            except CloudStopped as e:
                stopped = str(e)
                out(f"  cloud utility paused at {len(rows)}/{len(cases)}: {e}")
                out("  Cases so far are saved; running the suite again later continues with the rest.")
                break
            except CloudError as e:
                row.update(error=str(e))               # e.g. an answer with no plan for our command
        rows.append(row)
        saved.add(row)
        prog.step()
    asked = [r for r in rows if r["asked_cloud"]]
    order = {"FAIL": 0, "PARTIAL": 1, "PASS": 2}
    summary = {"experiment": "utility", "n_cases": len(rows), "needed_help": sum(r["before"] != "PASS" for r in rows),
               "asked_cloud": len(asked), "fixed": sum(r["after"] == "PASS" for r in asked),
               "improved": sum(order[r["after"]] > order[r["before"]] for r in asked),
               "worse": sum(order[r["after"]] < order[r["before"]] for r in asked),
               "errors": sum("error" in r for r in rows), "environment": environment(**(meta or {}))}
    if stopped:
        summary["unfinished"] = {"cases": {"done": len(rows), "total": len(cases), "why": stopped}}
    else:
        saved.finish(rows)
    if hasattr(shield.cloud, "stats"):
        summary["cloud_requests"] = shield.cloud.stats()
    if asked:
        summary["plan_drs"] = {"before": ci([r["plan_drs_before"] for r in asked]),
                               "after": ci([r["plan_drs_after"] for r in asked]),
                               "diff": stats.paired_bootstrap([r["plan_drs_after"] for r in asked],
                                                              [r["plan_drs_before"] for r in asked], seed=SEED)}
    write_json(out_dir / "summary.json", summary)
    return summary
