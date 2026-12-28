"""Module 6: PrivShield, the privacy-preserving cloud consultant (paper section IV-C2, Fig. 7).

Term paper: Sections IV-D (design, Fig. 5) and VI-C (attack results).

Module 5 calls consult_cloud() only after the user rejected a plan AND said it may go to the
cloud. Then:

  1. rewrite   the local model removes personal details and filler          (disguise.py)
  2. decoys    N other commands from the decoy pool (training commands rewritten by the same model)
  3. query     all N+1 are written the same way, get random IDs and are shuffled; only the real ID
               stays on this Mac
  4. cloud     the combined query is sent; the cloud plans every command    (cloud.py)
  5. recover   the plan for the real ID is kept and handed back as advice

Nothing else leaves the Mac: no user profile, no device list, no home setup, no user id.
The local model then writes the final plan from the advice, with this home's own devices.

prepare() does steps 1 to 3 without sending anything, so the page can show the exact query
before the user agrees; consult_cloud() then sends that same query.
"""
import json
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..config import DECOYS, DECOYS_LIVE
from ..slm.prompts import CLOUD_PREFIX
from .cloud import CloudError
from .disguise import decoys, leaks, mixture, rewrite, scrub

CLOUD_SYSTEM = """You plan actions for smart-home commands. For every command below, say in one or two short sentences what the smart home should do: which kinds of devices (lights, lamps, blinds, AC, fan, speaker, TV, locks, ...), in which room if one is named, and what settings (on or off, brightness %, temperature in °C, volume %, open or closed). Plan each command on its own. Reply with only a JSON object that maps each command's ID to its plan, for example {"482": "Turn on the hall light at 60%."}"""

# Module 5 may add its own note to the advice; it is not the user's and is never sent.
_NOT_USER = ("User declined cloud assistance",)


def user_corrections(advice):
    """The user's own corrections from Module 5's advice list (not cloud answers or system notes)."""
    return [a for a in advice if a and a.strip() and not a.startswith(CLOUD_PREFIX)
            and not a.startswith(_NOT_USER)]


@dataclass
class Disguise:
    command: str
    corrections: list
    rewritten: str
    rewritten_by: str
    decoys: list
    decoys_from_model: int
    lines: list                 # [(id, text)] in the order they are sent
    real_id: str                # kept on this Mac only
    seconds: float
    made: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def query(self):
        """Exactly what the cloud receives, after the instructions."""
        return "Commands:\n" + "\n".join(f"[{i}] {t}" for i, t in self.lines)

    def view(self):
        """For the page: the lines as sent, with this Mac's private note of which one is real."""
        return {"lines": [{"id": i, "text": t, "yours": i == self.real_id} for i, t in self.lines],
                "rewritten": self.rewritten, "rewritten_by": self.rewritten_by,
                "decoys": len(self.decoys), "decoys_from_model": self.decoys_from_model,
                "seconds": self.seconds}


def parse_reply(text, ids):
    """{id: plan} from the cloud's answer: a JSON object, or lines like "[482] ..." / "482: ...". """
    t = re.sub(r"```(?:json)?", "", text or "").strip()
    found = {}
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(t[start:end + 1])
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = re.sub(r"\D", "", str(k))
                if isinstance(v, (list, dict)):
                    v = "; ".join(str(x) for x in (v.values() if isinstance(v, dict) else v))
                if key in ids and str(v).strip():
                    found[key] = str(v).strip()
    if not found:
        for m in re.finditer(r"^[^\w\[]*(?:\[(\d{3,})\]\s*[:.)\-–]?|(\d{3,})\s*[:.)\-–])\s*(.+)$", t, flags=re.M):
            key = m.group(1) or m.group(2)
            if key in ids:
                found.setdefault(key, m.group(3).strip().strip('",'))
    return found


class PrivShield:
    """Implements Module 5's PrivShield protocol: consult_cloud(command, advice) -> advice text."""

    def __init__(self, cloud, rewrite_stage=None, decoy_stage=None, n_decoys=DECOYS, private_terms=None,
                 log_path=None, rng=None, live_decoys=DECOYS_LIVE):
        self.cloud, self.rewrite_stage, self.decoy_stage = cloud, rewrite_stage, decoy_stage
        self.n_decoys, self.log_path = n_decoys, Path(log_path) if log_path else None
        self.live_decoys = live_decoys       # how many of them the local model writes fresh
        self.private_terms = private_terms or (lambda: [])
        self.rng = rng or random.SystemRandom()
        self.prepared, self.last = None, None

    @property
    def available(self):
        return self.cloud is not None and self.cloud.available

    @property
    def spoken(self):
        return getattr(self.cloud, "spoken", "the cloud")

    def status(self):
        if self.cloud is None:
            return "Cloud help is off: nothing leaves this Mac."
        return self.cloud.status()

    def prepare(self, command, advice=()):
        """Steps 1-3, all on this Mac. Nothing is sent."""
        t0 = time.perf_counter()
        terms = list(self.private_terms())
        corrections = user_corrections(advice)
        real, by = rewrite(self.rewrite_stage, command, corrections, terms)
        fake, from_model = decoys(self.decoy_stage, real, self.n_decoys, terms, self.rng, self.live_decoys,
                                  rewrite_stage=self.rewrite_stage)
        lines, real_id = mixture(real, fake, self.rng)
        for i, t in lines:                                   # last check before anything can leave
            if leaks(t, terms):
                raise CloudError("a personal detail was still in the query, so nothing was sent")
        self.prepared = Disguise(command, corrections, real, by, fake, from_model, lines, real_id,
                                 round(time.perf_counter() - t0, 2))
        self._key = (command, tuple(advice))
        return self.prepared

    def consult_cloud(self, command, advice=()):
        """Steps 4-5: send the prepared query (or prepare one now), recover our plan by its ID."""
        if not self.available:
            raise CloudError(self.status())
        d = self.prepared if self.prepared is not None and self._key == (command, tuple(advice)) else None
        d = d or self.prepare(command, advice)
        t0 = time.perf_counter()
        try:
            reply = self.cloud.ask(CLOUD_SYSTEM, d.query())
            plans = parse_reply(reply, {i for i, _ in d.lines})
            plan = plans.get(d.real_id)
            if not plan:
                raise CloudError(f"{self.cloud.label}'s answer had no plan for our command")
        except CloudError as e:
            self._log(d, error=str(e), seconds=round(time.perf_counter() - t0, 2))
            raise
        finally:
            self.prepared = None
        seconds = round(time.perf_counter() - t0, 2)
        self.last = {"disguise": d.view(), "provider": self.cloud.label, "suggestion": plan,
                     "answered": len(plans), "seconds": seconds}
        self._log(d, suggestion=plan, answered=len(plans), seconds=seconds)
        return f"{CLOUD_PREFIX} (from {self.cloud.label}, via PrivShield): {scrub(plan)}"

    def _log(self, d, **extra):
        """A local record for evaluating PrivShield (Module 8). It stays on this Mac."""
        if self.log_path is None:
            return
        row = {"time": datetime.now().isoformat(timespec="seconds"), "provider": self.cloud.label,
               "command": d.command, "corrections": d.corrections, "rewritten": d.rewritten,
               "rewritten_by": d.rewritten_by, "lines": d.lines, "real_id": d.real_id,
               "decoys_from_model": d.decoys_from_model, "prepare_s": d.seconds, **extra}
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass
