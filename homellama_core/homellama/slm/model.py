"""Module 3: the local LLaMA 3 8B (4-bit, MLX) with the fine-tuned LoRA adapter.

Term paper: Sections IV-B 5 and V-A (training and serving the adapter).

MLX is imported only when a model is loaded, so everything else runs anywhere."""
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path


def resolve_adapter(adapter):
    if adapter is None or str(adapter).lower() == "none":
        return None, None
    p = Path(adapter).expanduser()
    if p.is_dir():
        if not (p / "adapters.safetensors").exists():
            sys.exit(f"{p} has no adapters.safetensors; pass a checkpoint file instead")
        return str(p), None
    if p.is_file():
        cfg = p.parent / "adapter_config.json"
        if not cfg.exists():
            sys.exit(f"No adapter_config.json next to {p}")
        tmp = Path(tempfile.mkdtemp(prefix="homellama_adapter_"))
        shutil.copy(cfg, tmp / "adapter_config.json")
        shutil.copy(p, tmp / "adapters.safetensors")
        return str(tmp), tmp
    sys.exit(f"Adapter not found: {p}")


class LocalModel:
    def __init__(self, model_id, adapter):
        from mlx_lm import generate, load
        self._generate = generate
        adapter_dir, tmp = resolve_adapter(adapter)
        self.model, self.tokenizer = load(model_id, adapter_path=adapter_dir)
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        self.lora = [m for _, m in self.model.named_modules()
                     if hasattr(m, "lora_a") and hasattr(m, "scale")]
        self.lora_scales = [m.scale for m in self.lora]
        self._adapter_on = True

    def set_adapter(self, on):
        if on == self._adapter_on:
            return
        for m, s in zip(self.lora, self.lora_scales):
            m.scale = s if on else 0.0
        self._adapter_on = on

    def ids(self, messages, add_generation_prompt):
        out = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=True)
        if hasattr(out, "keys"):
            out = out["input_ids"]
        if hasattr(out, "tolist"):
            out = out.tolist()
        if out and isinstance(out[0], list):
            out = out[0]
        return list(out)

    def plain(self, ids, max_tokens, sampler=None):
        kw = {"sampler": sampler} if sampler is not None else {}
        return self._generate(self.model, self.tokenizer, ids, max_tokens=max_tokens, verbose=False, **kw)

    def swap_adapter(self, adapter_file):
        """Load another checkpoint of the same adapter (same rank and layers) in place, e.g.
        adapters/0000500_adapters.safetensors, for a learning curve. Prompt caches made before
        are no longer valid: make new Stages afterwards."""
        self.model.load_weights(str(adapter_file), strict=False)
        self.lora_scales = [m.scale for m in self.lora] if self._adapter_on else self.lora_scales

    def peak_memory_gb(self):
        import mlx.core as mx
        get = getattr(mx, "get_peak_memory", None) or getattr(mx.metal, "get_peak_memory")
        return get() / 1e9

    def decode(self, ids):
        return self.tokenizer.decode(list(ids))

    def make_cache(self, prefix_ids):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        cache = make_prompt_cache(self.model)
        self.model(mx.array(prefix_ids)[None], cache=cache)
        mx.eval([c.state for c in cache])
        return cache

    def cached(self, ids, prefix_ids, cache, max_tokens, sampler=None):
        from mlx_lm.models.cache import trim_prompt_cache
        n = len(prefix_ids)
        kw = {"sampler": sampler} if sampler is not None else {}
        text = self._generate(self.model, self.tokenizer, ids[n:], max_tokens=max_tokens,
                              verbose=False, prompt_cache=cache, **kw)
        extra = cache[0].offset - n
        if extra > 0:
            trim_prompt_cache(cache, extra)
        return text


class Stage:
    """One prompt with fixed leading messages; reuses their KV cache when that is safe.

    The fixed part (system prompt and examples) is read once and kept. Each command then
    only reads its own new text, so a command takes a second or two instead of ~8.
    The first cached answer is checked against a full read of the prompt. Tiny wording
    differences can come from rounding (the prompt is read in different pieces), so the
    check compares what the answers mean (``same``), not their exact characters.
    """

    def __init__(self, lm, name, fixed_messages, adapter_on, max_tokens, use_cache, same=None, temp=0.0):
        self.lm, self.name, self.fixed = lm, name, fixed_messages
        self.adapter_on, self.max_tokens, self.use_cache = adapter_on, max_tokens, use_cache
        self.same = same or (lambda a, b: a == b)
        self.cache, self.prefix, self.checked = None, None, False
        self.temp, self.sampler = temp, None
        if temp > 0:                         # sampled answers differ run to run: no cache check
            from mlx_lm.sample_utils import make_sampler
            self.sampler, self.checked = make_sampler(temp=temp), True
        self.cache_state = "on (not used yet)" if use_cache else "off (--no-cache)"
        self.check_log = Path("logs") / "cache_check.jsonl"

    def _turn_off(self, why, user_text=None, plain=None, cached=None):
        self.use_cache, self.cache, self.cache_state = False, None, f"off: {why}"
        print(f"  note: {self.name} prompt cache is off ({why}); each command will be slower")
        if plain is not None:
            print(f"    full read: {plain[:160]!r}")
            print(f"    cached:    {cached[:160]!r}")
            try:
                self.check_log.parent.mkdir(parents=True, exist_ok=True)
                with open(self.check_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"stage": self.name, "input": user_text, "full_read": plain,
                                        "cached": cached, "date": datetime.now().isoformat(
                                            timespec="seconds")}, ensure_ascii=False) + "\n")
                print(f"    (saved to {self.check_log})")
            except OSError:
                pass

    def __call__(self, user_text):
        self.lm.set_adapter(self.adapter_on)
        ids = self.lm.ids(self.fixed + [{"role": "user", "content": user_text}], True)
        if not self.use_cache:
            return self._plain(ids)
        if self.cache is None:
            fixed_ids = self.lm.ids(self.fixed, False)
            c = min(common_length(ids, fixed_ids), len(ids) - 1)
            self.split = "" if c == len(fixed_ids) else describe_split(self.lm, ids, fixed_ids, c)
            if c < max(1, len(fixed_ids) // 2):
                self._turn_off(f"only {c} of {len(fixed_ids)} fixed tokens match the full prompt; {self.split}")
                return self._plain(ids)
            self.prefix, self.cache = ids[:c], self.lm.make_cache(ids[:c])
            self.fixed_len = len(fixed_ids)
        elif ids[:len(self.prefix)] != self.prefix:
            return self._plain(ids)
        if self.sampler is not None:
            return self.lm.cached(ids, self.prefix, self.cache, self.max_tokens, sampler=self.sampler)
        out = self.lm.cached(ids, self.prefix, self.cache, self.max_tokens)
        if not self.checked:
            self.checked = True
            plain = self.lm.plain(ids, self.max_tokens)
            reuse = f"{len(self.prefix)} of {self.fixed_len} fixed tokens read once"
            if self.split:
                reuse += f"; {self.split}"
            if plain == out:
                self.cache_state = f"on ({reuse})"
            elif self.same(plain, out):
                self.cache_state = f"on ({reuse}; wording differed slightly)"
            else:
                self._turn_off("its first answer meant something different", user_text, plain, out)
                return plain
        return out

    def _plain(self, ids):
        if self.sampler is not None:
            return self.lm.plain(ids, self.max_tokens, sampler=self.sampler)
        return self.lm.plain(ids, self.max_tokens)


def common_length(a, b):
    n, i = min(len(a), len(b)), 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def describe_split(lm, full_ids, fixed_ids, c):
    """Where the fixed part's own tokens stop matching the full prompt (for the speed report)."""
    try:
        alone = lm.decode(fixed_ids[c:c + 3]) or "(nothing)"
        full = lm.decode(full_ids[c:c + 3]) or "(nothing)"
    except Exception:
        alone, full = str(fixed_ids[c:c + 3]), str(full_ids[c:c + 3])
    return f"at token {c} the fixed part alone has {alone!r} where the full prompt has {full!r}"
