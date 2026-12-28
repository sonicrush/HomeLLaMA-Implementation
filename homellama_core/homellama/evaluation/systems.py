"""Module 8: the device-identification systems compared in the evaluation (RQ1, RQ2).

All of them get the same system prompt (the one the adapter was trained with, listing the 74
devices) and the same command, and must answer with a set like {smart light, smart curtain}.

  adapter   LLaMA 3 8B (4-bit) + our LoRA adapter: HomeLLaMA's step 1
  base      the same model with the adapter switched off (zero-shot): what fine-tuning adds
  fewshot   the base model with 5 worked examples from the training split in the prompt:
            a stronger local baseline that needs no training
  cloud     a cloud LLM (Z.ai GLM-4.7-Flash by default) zero-shot, standing in for the paper's
            cloud baselines (HomeGPT on GPT-3.5, Sasha and SAGE on GPT-4)
"""
import random
import time

from ..slm.model import Stage
from ..slm.parsing import same_types


def fewshot_examples(train_examples, k=5, seed=13):
    """k training examples with label sizes 1, 2, 3, 4 and 5+ (one each), chosen with a seed."""
    rng = random.Random(seed)
    buckets = {}
    for ex in train_examples:
        buckets.setdefault(min(len(ex["gold"]), 5), []).append(ex)
    picked = [rng.choice(buckets[b]) for b in sorted(buckets)][:k]
    while len(picked) < k:
        picked.append(rng.choice(train_examples))
    return picked


def answer_text(gold):
    return "{" + ", ".join(sorted(gold)) + "}"


class LocalSystem:
    def __init__(self, name, stage, description, fingerprint=None):
        self.name, self.stage, self.description, self.kind = name, stage, description, "local"
        self.fingerprint = fingerprint or {"system": description}

    def __call__(self, command):
        return self.stage(command)


class CloudSystem:
    """A cloud LLM asked one command at a time, through a PatientCloud: requests are spaced out,
    "too many requests" and "overloaded" answers are waited out, and a used-up daily limit stops
    this system for now (CloudStopped) without losing what was done."""

    def __init__(self, cloud, system_prompt, temperature=0.1, sleep=time.sleep, out=print):
        from .patience import patient, short_hash
        self.cloud = patient(cloud, sleep=sleep, out=out)
        self.system_prompt, self.temperature = system_prompt, temperature
        self.name, self.kind = "cloud", "cloud"
        self.description = f"{self.cloud.label}, zero-shot, temperature {temperature}"
        self.fingerprint = {"system": self.description, "prompt": short_hash(system_prompt)}
        self.last_latency = None

    def __call__(self, command):
        self.last_latency = None
        out = self.cloud.ask(self.system_prompt, command, temperature=self.temperature)
        self.last_latency = self.cloud.last_latency          # the request alone, without pacing or waits
        return out


def local_systems(lm, system_prompt, train_examples, names=("adapter", "base", "fewshot"), temp=0.0,
                  use_cache=True, max_tokens=96, weights=None):
    """The local systems, sharing one loaded model. weights names the model and adapter files, so
    answers saved by an earlier run are reused only if they came from the same weights."""
    from .patience import short_hash
    sys_msg = [{"role": "system", "content": system_prompt}]
    out = {}

    def fp(description):
        return {"system": description, "prompt": short_hash(system_prompt), "weights": weights,
                "temperature": temp, "max_tokens": max_tokens}
    if "adapter" in names:
        out["adapter"] = LocalSystem("adapter", Stage(lm, "eval adapter", sys_msg, True, max_tokens, use_cache,
                                                      same_types, temp), "LLaMA 3 8B 4-bit + LoRA adapter (ours)",
                                         fp("LLaMA 3 8B 4-bit + LoRA adapter (ours)"))
    if "base" in names:
        out["base"] = LocalSystem("base", Stage(lm, "eval base", sys_msg, False, max_tokens, use_cache,
                                                same_types, temp), "LLaMA 3 8B 4-bit, no adapter, zero-shot",
                                      fp("LLaMA 3 8B 4-bit, no adapter, zero-shot"))
    if "fewshot" in names:
        shots = []
        for ex in fewshot_examples(train_examples):
            shots += [{"role": "user", "content": ex["command"]}, {"role": "assistant", "content": answer_text(ex["gold"])}]
        out["fewshot"] = LocalSystem("fewshot", Stage(lm, "eval few-shot", sys_msg + shots, False, max_tokens,
                                                      use_cache, same_types, temp),
                                     "LLaMA 3 8B 4-bit, no adapter, 5 examples in the prompt",
                                     fp("LLaMA 3 8B 4-bit, no adapter, 5 examples in the prompt"))
    return out
