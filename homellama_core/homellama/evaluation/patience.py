"""Module 8: patient cloud calls and saved progress, so a long evaluation survives the free tier.

PatientCloud wraps a cloud client for long runs:
  * it spaces requests out (the provider's "pace", about 1.2 s for Z.ai's free tier);
  * when the provider says "too many requests" or "overloaded" it waits 5, 10, 20, 40, 60, 60 ... s
    (or as long as the provider asks) and tries again, for up to 15 minutes in all;
  * when the provider says a daily or plan limit is used up, waiting won't help: it raises
    CloudStopped at once and refuses further requests in this run, so the other experiments can
    go on and a later run can pick up where this one stopped.
Its last_latency is the time of the successful request alone (no pacing, no waiting), which is
what the latency results report.

Saved keeps the rows of one system or condition on disk as they are made (NAME.partial.jsonl),
with a small NAME.meta.json describing what made them (model, adapter, prompt, settings). A later
run with the same settings reuses them and only does what is missing; a change in settings, or
--fresh, starts over.
"""
import hashlib
import json
import time
from pathlib import Path

from ..privshield import CloudError


class CloudStopped(CloudError):
    """The cloud part of the evaluation has to stop for now (limit used up, or still refusing
    after the longest wait). Everything done so far is saved."""


def short_hash(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


class PatientCloud:
    def __init__(self, cloud, max_wait_s=900, pace=None, out=print, sleep=time.sleep, clock=time.monotonic):
        self.cloud = cloud
        self.label = getattr(cloud, "label", "cloud")
        self.pace = getattr(cloud, "pace", 0.0) if pace is None else pace
        self.max_wait_s, self.out, self.sleep, self.clock = max_wait_s, out, sleep, clock
        self.stopped = None              # why the cloud can't be used again in this run
        self.last_start = None
        self.last_latency = None
        self.calls = self.waits = 0
        self.waited_s = 0.0

    def __getattr__(self, name):         # name, spoken, status() ... come from the wrapped client
        if name == "cloud":
            raise AttributeError(name)
        return getattr(self.cloud, name)

    @property
    def available(self):
        return getattr(self.cloud, "available", True) and self.stopped is None

    def stats(self):
        return {"requests": self.calls, "waits": self.waits, "waited_s": round(self.waited_s, 1),
                "pace_s": self.pace, "stopped": self.stopped}

    def _pace(self):
        if self.pace and self.last_start is not None:
            gap = self.last_start + self.pace - self.clock()
            if gap > 0:
                self.sleep(gap)

    def ask(self, system, user, temperature=0.3):
        if self.stopped:
            raise CloudStopped(self.stopped, kind="stop")
        waited, attempt = 0.0, 0
        self.last_latency = None
        while True:
            self._pace()
            t0 = self.last_start = self.clock()
            try:
                reply = self.cloud.ask(system, user, temperature=temperature)
            except CloudStopped:
                raise
            except CloudError as e:
                kind = getattr(e, "kind", "other")
                if kind == "stop":
                    self.stopped = str(e)
                    raise CloudStopped(str(e), kind="stop") from None
                if kind not in ("rate", "busy", "network"):
                    raise
                delay = getattr(e, "retry_after", None) or min(60.0, 5.0 * 2 ** attempt)
                if waited + delay > self.max_wait_s:
                    raise CloudStopped(f"{e} (still refusing after {waited / 60:.0f} min of waiting)",
                                       kind="gave_up") from None
                self.out(f"    {e}; waiting {delay:.0f} s, then trying again")
                self.sleep(delay)
                waited += delay
                attempt += 1
                self.waits += 1
                self.waited_s += delay
                continue
            self.last_latency = self.clock() - t0
            self.calls += 1
            return reply


def patient(cloud, sleep=time.sleep, out=print):
    """cloud wrapped in a PatientCloud, unless it already is one (or is None)."""
    if cloud is None or isinstance(cloud, PatientCloud):
        return cloud
    return PatientCloud(cloud, sleep=sleep, out=out)


class Saved:
    """Rows already made for one system or condition, kept on disk as they are made."""

    def __init__(self, path, fingerprint, key, fresh=False, out=print):
        self.path = Path(path)                                        # the finished file, e.g. items_cloud.jsonl
        self.partial = self.path.with_name(self.path.stem + ".partial.jsonl")
        self.meta = self.path.with_name(self.path.stem + ".meta.json")
        self.fp = json.loads(json.dumps(fingerprint, sort_keys=True))
        self.key, self.rows, self.legacy = key, {}, False
        if fresh:
            self._clear()
            return
        if self.meta.exists():
            try:
                same = json.loads(self.meta.read_text(encoding="utf-8")) == self.fp
            except ValueError:
                same = False
            if not same:
                out(f"  (settings changed since {self.path.name} was saved, so it is redone)")
                self._clear()
                return
        else:
            self.legacy = self.path.exists() or self.partial.exists()    # saved by an earlier version
        for f in (self.path, self.partial):
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue                                      # a line cut off by a crash
                    self.rows[self.key(row)] = row

    def _clear(self):
        for f in (self.partial, self.meta):
            f.unlink(missing_ok=True)

    def get(self, key):
        return self.rows.get(key)

    def add(self, row):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.meta.exists():
            self.meta.write_text(json.dumps(self.fp, indent=1, sort_keys=True), encoding="utf-8")
        with open(self.partial, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows[self.key(row)] = row

    def finish(self, rows):
        """All rows are done: write the finished file and drop the partial one."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.meta.write_text(json.dumps(self.fp, indent=1, sort_keys=True), encoding="utf-8")
        self.partial.unlink(missing_ok=True)
