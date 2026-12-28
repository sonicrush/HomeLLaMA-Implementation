"""Stand-ins for the model, so the tests run anywhere in seconds (no MLX, no Home Assistant)."""


class FakeStage:
    """Answers by the first key found in the prompt text; [] otherwise."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, text):
        self.calls.append(text)
        for key, ans in self.answers.items():
            if key in text:
                return ans
        return "[]"


class ReplayStage:
    """Gives back recorded model answers in the order they were recorded."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, text):
        self.calls.append(text)
        if not self.answers:
            raise AssertionError("the pipeline asked the model more often than in the recording")
        return self.answers.pop(0)


class FakeLM:
    """A model whose tokens are characters, for the prompt-cache tests."""

    def __init__(self, plain_text, cached_text):
        self.plain_text, self.cached_text, self.plain_calls, self.cached_calls = plain_text, cached_text, 0, 0

    def set_adapter(self, on):
        pass

    def decode(self, ids):
        return "".join(chr(i) if i > 31 else "<eos>" for i in ids)

    def ids(self, messages, gen):
        out = [ord(c) for m in messages for c in m["content"]]
        return out + ([0] if gen else [])

    def plain(self, ids, n, sampler=None):
        self.plain_calls += 1
        self.last_sampler = sampler
        return self.plain_text

    def make_cache(self, prefix):
        return ["cache"]

    def cached(self, ids, prefix, cache, n, sampler=None):
        self.cached_calls += 1
        self.last_sampler = sampler
        return self.cached_text


class EosLM(FakeLM):
    """The fixed part alone ends with an extra token, like LLaMA 3's template does."""

    def ids(self, messages, gen):
        out = FakeLM.ids(self, messages, gen)
        return out + ([] if gen else [2])


class StartLM(FakeLM):
    """The fixed part alone differs from the very first token."""

    def ids(self, messages, gen):
        out = FakeLM.ids(self, messages, gen)
        return out if gen else [7] + out


def perfect_plan(case):
    """The simplest plan that should PASS a test case."""
    plan = []
    for it in case.get("required", []):
        acts = it["actions"]
        if isinstance(acts, list):
            acts = {a: {} for a in acts}
        a, con = next(iter(acts.items()))
        act = {"device": it["device"], "action": a}
        if con:
            act["value"] = con.get("contains", con.get("eq", con.get("min", con.get("max", (con.get("in") or [None])[0]))))
        plan.append(act)
    return plan
