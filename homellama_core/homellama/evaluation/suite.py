"""Module 8: the evaluation suite. Run from the training folder with the .venv active.

  python -m homellama.evaluation.suite devices      RQ1 adapter vs base vs few-shot vs cloud (~60 min)
  python -m homellama.evaluation.suite sensitivity  RQ2 temperature and checkpoints        (~35 min)
  python -m homellama.evaluation.suite system       RQ3/RQ4 whole assistant + ablations    (~6 min)
  python -m homellama.evaluation.suite privacy      RQ5 attack success vs decoys           (~60 min)
  python -m homellama.evaluation.suite pii          RQ5 personal details, meaning kept     (~8 min)
  python -m homellama.evaluation.suite utility      RQ5 does the cloud's advice help        (~3 min)
  python -m homellama.evaluation.suite report       rebuild results/eval/NAME/report.md
  python -m homellama.evaluation.suite all          everything above, in that order

Results: results/eval/NAME/<experiment>/summary.json (+ one line per command), and report.md,
which is rebuilt after every experiment. Answers are saved as they are made: running the same
command again skips finished experiments and continues unfinished ones where they stopped (for
example after the cloud's free daily limit ran out). --fresh starts everything over. Times are rough, for the M4 MacBook Pro. The protocol,
metrics and statistics are described in EVALUATION.md.
The cloud parts (cloud baseline, privacy, utility) need the Z.ai key (see README).
"""
import argparse
import time
from pathlib import Path

from ..config import DECOYS, DEFAULT_ADAPTER, DEFAULT_HOME, DEFAULT_MODEL
from .report import build_report

LOCAL = ("adapter", "base", "fewshot")


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m homellama.evaluation.suite", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["devices", "sensitivity", "system", "privacy", "pii", "utility",
                                           "report", "all"])
    ap.add_argument("--name", default="final", help="results go to results/eval/NAME (default final)")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore saved results and redo everything asked for")
    ap.add_argument("--keep-trying", type=float, default=12, metavar="HOURS",
                    help="when the cloud keeps refusing (overloaded, too many requests), wait and try the unfinished "
                         "cloud parts again, for up to this many hours in all (0: stop after one try)")
    ap.add_argument("--retry-every", type=int, default=10, metavar="MIN", help="minutes between those tries")
    ap.add_argument("--data", default=None,
                    help="devices: test, devfinder or a file; several with commas (default: test, plus devfinder if built)")
    ap.add_argument("--systems", default="adapter,base,fewshot,cloud", help="devices: which systems")
    ap.add_argument("--limit", type=int, default=None, help="devices: a stratified subset of N commands")
    ap.add_argument("--temps", default="0,0.1,0.4,0.7", help="sensitivity: temperatures")
    ap.add_argument("--seeds", default="1,2,3", help="sensitivity: seeds for each temperature above 0")
    ap.add_argument("--subset", type=int, default=200, help="sensitivity: commands per run (stratified)")
    ap.add_argument("--checkpoints", default="100,200,400,600,800,1000",
                    help="sensitivity: adapter iterations to compare ('' to skip)")
    ap.add_argument("--no-ablations", action="store_true", help="system: skip the ablations")
    ap.add_argument("--ns", default="2,4,9,19", help="privacy: numbers of decoys")
    ap.add_argument("--sources", default="file,mixed,live", help="privacy: decoy sources")
    ap.add_argument("--repeats", type=int, default=1, help="privacy: decoy draws per command")
    ap.add_argument("--live-cap", type=int, default=DECOYS, help="privacy: all-live decoys only up to this N")
    ap.add_argument("--privacy-limit", type=int, default=100, help="privacy: commands (stratified)")
    ap.add_argument("--decoy-pool", type=int, default=1000, metavar="N",
                    help="privacy: if the decoy pool doesn't exist yet, rewrite N training commands for it (about 15 min)")
    ap.add_argument("--cost-n", type=int, default=20, help="privacy: commands for the cloud-time measurement (0 skips)")
    ap.add_argument("--pii-limit", type=int, default=50, help="pii: commands")
    ap.add_argument("--cloud", default="zai", help="cloud baseline and PrivShield cloud (zai, gemini, simulated)")
    ap.add_argument("--cloud-model", default=None)
    ap.add_argument("--attacker", default=None, help="privacy: the attacker's cloud (default: same as --cloud)")
    return ap


def _ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def _floats(text):
    return [float(x) for x in text.split(",") if x.strip()]


_CLOUDS = {}
SLEEP = time.sleep          # tests replace this, so waits take no time


def _cloud(choice, model):
    """One patient connection per provider for the whole run, so a used-up limit is noticed once."""
    from ..privshield import make_cloud
    from .patience import PatientCloud
    if (choice, model) in _CLOUDS:
        return _CLOUDS[(choice, model)], ""
    cloud = make_cloud(choice, model)
    if cloud is None or not cloud.available:
        return None, (cloud.status() if cloud is not None else f"no cloud for {choice!r}")
    _CLOUDS[(choice, model)] = PatientCloud(cloud, sleep=lambda s: SLEEP(s))
    return _CLOUDS[(choice, model)], ""


def _weights_id(model, adapter):
    """Names the model and adapter file, so saved answers are reused only for the same weights."""
    a = Path(adapter)
    f = a / "adapters.safetensors" if a.is_dir() else a
    try:
        st = f.stat()
        return f"{model}|{f.name}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        return f"{model}|{adapter}"


def _finished(folder):
    """Has this experiment already been run to the end (and nothing is waiting to be finished)?"""
    import json
    f = Path(folder) / "summary.json"
    if not f.exists():
        return False
    try:
        return "unfinished" not in json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return False


def _archive_old_privacy(root):
    """Results made with an older disguise are kept as privacy_v<old>, so the notebook can compare."""
    import json
    from ..privshield import DISGUISE_VERSION
    folder = Path(root) / "privacy"
    f = folder / "summary.json"
    if not folder.exists():
        return None
    try:
        old = json.loads(f.read_text(encoding="utf-8")).get("disguise_version", 1) if f.exists() else None
    except ValueError:
        old = None
    if old is None:
        meta = folder / "items_attack.meta.json"
        try:
            old = json.loads(meta.read_text(encoding="utf-8")).get("disguise", 1) if meta.exists() else 1
        except ValueError:
            old = 1
    if old == DISGUISE_VERSION:
        return None
    target = Path(root) / f"privacy_v{old}"
    k = 2
    while target.exists():
        target, k = Path(root) / f"privacy_v{old}_{k}", k + 1
    folder.rename(target)
    rw = target / "rewritten.jsonl"               # the rewrites themselves didn't change: reuse them
    if rw.exists():
        folder.mkdir()
        for name in ("rewritten.jsonl", "rewritten.meta.json"):
            if (target / name).exists():
                (folder / name).write_bytes((target / name).read_bytes())
    return target


def _ensure_decoy_pool(app, data_dir, size):
    from ..privshield import build_matched_pool, decoy_source
    from ..privshield.build_decoys import training_commands
    kind, path = decoy_source()
    if kind == "matched":
        return path
    print(f"  building the decoy pool: {size} training commands rewritten by the local model "
          f"(about {size * 0.9 / 60:.0f} min, once)")
    path, n = build_matched_pool(app.disguise_stages[0], training_commands(data_dir), size)
    print(f"  saved {n} decoys to {path}")
    return path


def _unfinished_report(root):
    import json
    lines = []
    for f in sorted(Path(root).glob("*/summary.json")):
        try:
            left = json.loads(f.read_text(encoding="utf-8")).get("unfinished") or {}
        except ValueError:
            continue
        for part, u in left.items():
            lines.append(f"  {f.parent.name} / {part}: {u['done']} of {u['total']} done. {u['why']}")
    return lines


def main(argv=None):
    args = build_parser().parse_args(argv)
    _CLOUDS.clear()
    root = Path(args.out) / args.name
    if args.experiment == "report":
        print(f"Wrote {build_report(root)}")
        return
    from ..app import HomeLLaMA
    from ..slm.model import Stage
    from ..slm.parsing import same_types
    from . import experiments as ex
    from .device_eval import load_split
    from .systems import CloudSystem, local_systems
    import tempfile

    print(f"Loading {args.model} with adapter {args.adapter} ...")
    t0 = time.perf_counter()
    app = HomeLLaMA.load(args.model, args.adapter, DEFAULT_HOME, None, tempfile.mkdtemp(prefix="homellama_eval_"),
                         "off", not args.no_cache)
    load_s = time.perf_counter() - t0
    warm = app.warm_up()
    meta = {"model": args.model, "adapter": args.adapter, "load_s": round(load_s, 1), "warmup_s": warm}
    print(f"  loaded in {load_s:.0f}s, warmed up in {warm}s")
    use_cache = not args.no_cache
    weights = _weights_id(args.model, args.adapter)
    todo = ["devices", "sensitivity", "system", "privacy", "pii", "utility"] if args.experiment == "all" \
        else [args.experiment]
    train = None
    folder = {"sensitivity": "sensitivity", "system": "system", "privacy": "privacy", "pii": "pii", "utility": "utility"}
    if args.cloud != "simulated" and {"devices", "privacy", "utility"} & set(todo):
        conds = sum(1 for n in _ints(args.ns) for src in args.sources.split(",")
                    if src.strip() and not (src.strip() == "live" and n > args.live_cap))
        est = (521 if "devices" in todo else 0) \
            + (conds * args.privacy_limit * args.repeats + args.cost_n * (len(_ints(args.ns)) + 1) if "privacy" in todo else 0) \
            + (44 if "utility" in todo else 0)
        print(f"  Cloud requests: about {est} in all (fewer if some are already saved). If the free tier's limit "
              "runs out, those parts pause, everything else carries on, and running the same command later "
              "continues them.")

    started_all, tries = time.perf_counter(), 1
    while True:
        try:
            for exp in todo:
                started = time.perf_counter()
                if exp == "privacy":
                    moved = _archive_old_privacy(root)
                    if moved:
                        print(f"[privacy] results from the earlier disguise moved to {moved.name}; running it again")
                if exp in folder and not args.fresh and _finished(root / folder[exp]):
                    print(f"[{exp}] already finished ({root / folder[exp]}); skipped. Add --fresh to run it again.")
                    continue
                if exp == "devices":
                    specs = args.data.split(",") if args.data else ["test"] + (["devfinder"] if Path("benchmark/devfinder.jsonl").exists() else [])
                    wanted = [s.strip() for s in args.systems.split(",") if s.strip()]
                    train = train or load_split(Path(args.data_dir) / "train.jsonl")
                    for spec in specs:
                        items, system_prompt, vocab = ex.load_items(spec, args.data_dir, args.limit)
                        systems = local_systems(app.lm, system_prompt, train, [w for w in wanted if w in LOCAL],
                                                use_cache=use_cache, weights=weights)
                        if "cloud" in wanted:
                            cloud, why = _cloud(args.cloud, args.cloud_model)
                            if cloud is None:
                                print(f"  (cloud baseline skipped: {why})")
                            elif cloud.stopped:
                                print(f"  (cloud baseline paused for this run: {cloud.stopped})")
                            else:
                                systems["cloud"] = CloudSystem(cloud, system_prompt)
                        name = Path(spec).stem if spec not in ("test", "devfinder") else spec
                        ex.run_devices(systems, items, vocab, root / f"devices_{name}", data_name=name, meta=meta,
                                       fresh=args.fresh)
                elif exp == "sensitivity":
                    items, system_prompt, vocab = ex.load_items("test", args.data_dir, args.subset)
                    sys_msg = [{"role": "system", "content": system_prompt}]
                    adapter = Path(args.adapter)
                    adir = adapter if adapter.is_dir() else adapter.parent

                    def swap(it):
                        f = adir / f"{it:07d}_adapters.safetensors"
                        if not f.exists():
                            return False
                        app.lm.swap_adapter(f)
                        return True

                    def restore():
                        app.lm.swap_adapter(adapter / "adapters.safetensors" if adapter.is_dir() else adapter)
                    ex.run_sensitivity(lambda t: Stage(app.lm, f"temperature {t}", sys_msg, True, 96, use_cache, same_types, t),
                                       items, vocab, root / "sensitivity", _floats(args.temps), _ints(args.seeds),
                                       _ints(args.checkpoints), swap, restore,
                                       Stage(app.lm, "no adapter", sys_msg, False, 96, use_cache, same_types), meta=meta)
                elif exp == "system":
                    from ..slm.prompts import load_step1_system_prompt
                    fixed = getattr(app.step1, "fixed", None) or [{"role": "system", "content": load_step1_system_prompt()}]
                    base_step1 = Stage(app.lm, "step 1 without adapter", fixed, False, 96, use_cache, same_types)
                    ex.run_system(app, root / "system", not args.no_ablations, base_step1, meta=meta)
                elif exp == "privacy":
                    attacker, why = _cloud(args.attacker or args.cloud, args.cloud_model)
                    if attacker is None or attacker.stopped:
                        print(f"  (privacy skipped for now: {why or attacker.stopped})")
                        continue
                    spec = "devfinder" if Path("benchmark/devfinder.jsonl").exists() else "test"
                    items, _, _ = ex.load_items(spec, args.data_dir, args.privacy_limit)
                    _ensure_decoy_pool(app, args.data_dir, args.decoy_pool)
                    rewrite_stage, decoy_stage = app.disguise_stages
                    ex.run_privacy(rewrite_stage, decoy_stage, attacker, items, root / "privacy", _ints(args.ns),
                                   tuple(s.strip() for s in args.sources.split(",") if s.strip()), args.repeats,
                                   args.live_cap, attacker if args.cost_n else None, args.cost_n,
                                   meta={**meta, "data": spec}, fresh=args.fresh, weights=weights)
                elif exp == "pii":
                    items, system_prompt, _ = ex.load_items("test", args.data_dir, args.pii_limit)
                    train = train or load_split(Path(args.data_dir) / "train.jsonl")
                    identify = local_systems(app.lm, system_prompt, train, ["adapter"], use_cache=use_cache)["adapter"]
                    ex.run_pii(app.disguise_stages[0], identify, items, root / "pii", meta=meta)
                elif exp == "utility":
                    shield = app.setup_privshield(args.cloud, args.cloud_model, log_path=root / "utility" / "privshield.jsonl")
                    shared, _ = _cloud(args.cloud, args.cloud_model) if shield.available else (None, "")
                    if shared is not None and shared.stopped:
                        print(f"  (utility skipped for now: {shared.stopped})")
                        continue
                    if shared is not None:
                        shield.cloud = shared
                    if not shield.available:
                        print(f"  (utility skipped: {shield.status()})")
                        continue
                    ex.run_utility(app, shield, root / "utility", meta=meta, fresh=args.fresh, weights=weights)
                print(f"[{exp}] done in {(time.perf_counter() - started) / 60:.1f} min")
                print(f"  report: {build_report(root)}")
        except KeyboardInterrupt:
            print("\nStopped. Everything done so far is saved; the same command continues from here.")
            return
        left = _unfinished_report(root)
        limit = next((c.stopped for c in _CLOUDS.values() if c.stopped), None)
        if not left or limit or args.keep_trying <= 0:
            break
        if (time.perf_counter() - started_all) / 3600 + args.retry_every / 60 > args.keep_trying:
            print(f"\nThe cloud kept refusing for {args.keep_trying:g} h, so this run stops here.")
            break
        at = time.strftime("%H:%M", time.localtime(time.time() + args.retry_every * 60))
        print(f"\nThe cloud is still refusing ({len(left)} part(s) unfinished). Trying them again at {at} "
              f"(in {args.retry_every} min), for up to {args.keep_trying:g} h in all.\n"
              "Everything is saved, so Ctrl-C stops safely at any time.")
        try:
            SLEEP(args.retry_every * 60)
        except KeyboardInterrupt:
            print("\nStopped. Everything done so far is saved; the same command continues from here.")
            return
        args.fresh, tries = False, tries + 1
        print(f"\n--- try {tries} ---")
    if left:
        print("\nNot finished yet (the cloud stopped answering):")
        print("\n".join(left))
        if limit:
            print("Z.ai says a limit is used up, so waiting won't help today. Everything done so far is saved:\n"
                  "run the same command again after the limit resets and only the missing parts are done.")
        else:
            print("Everything done so far is saved. Run the same command again later and only the missing parts are done.")
    else:
        print("\nAll done. Open the notebook to see the results.")


if __name__ == "__main__":
    main()
