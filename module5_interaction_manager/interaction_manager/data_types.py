"""Shared data structures of the InteractionManager module (the contract).

These dataclasses are the ONLY things that cross the module boundary:

* :class:`ActionPlan` / :class:`PlanAction` -- what the local SLM produces
  and what the device controller executes.
* :class:`UserDecision` -- the three paper decisions (Accept / Advice /
  Reject, HomeLLaMA paper section IV-C).
* :class:`AdviceEntry` -- accumulated natural-language feedback (user
  advice, recovered cloud recommendation, system notes).  The full list is
  passed to the SLM on every regeneration, which is how the paper's
  "incorporating the user's advice into the prompt" is implemented.
* :class:`InteractionRecord` -- the locally saved record of an ACCEPTED
  interaction: the original command + the final approved plan (+ advice
  history, provenance, timings).  This is exactly the input the User
  Preference Learning module (paper section IV-D) needs to build user
  profiles.

Everything is plain Python (dataclasses + stdlib) so the module has ZERO
runtime dependencies and serialises to JSON without custom encoders.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from .exceptions import ConfigError


def now_iso() -> str:
    """Local-time ISO-8601 timestamp (consistent with Module 1)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# The plan (SLM output -> controller input)
# ---------------------------------------------------------------------------

@dataclass
class PlanAction:
    """One executable step inside an :class:`ActionPlan`.

    ``device``  smart-home entity id, e.g. ``"light.living_room"``.
    ``action``  the verb, e.g. ``"turn_on"``, ``"set"``.
    ``params``  free-form parameters, e.g. ``{"brightness": 100}``.

    The InteractionManager treats actions as opaque; translating them to
    MQTT/Home-Assistant calls is the device controller's job (Module 4).
    """

    device: str
    action: str
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"device": self.device, "action": self.action, "params": self.params}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlanAction":
        if not isinstance(d, dict) or "device" not in d or "action" not in d:
            raise ConfigError(f"PlanAction dict must have 'device' and 'action', got {d!r}")
        params = d.get("params") or {}
        if not isinstance(params, dict):
            raise ConfigError(f"PlanAction params must be a dict, got {params!r}")
        return cls(device=str(d["device"]), action=str(d["action"]), params=dict(params))

    def summary(self) -> str:
        """One-line human-readable form used by the CLI demo."""
        text = f"{self.device}: {self.action}"
        if self.params:
            text += f" {json.dumps(self.params, ensure_ascii=False, sort_keys=True)}"
        return text


@dataclass
class ActionPlan:
    """An action plan proposed by the local SLM, awaiting a user decision.

    The plan is the unit of the whole module: it is presented to the user,
    revised on advice, only executed after an explicit ACCEPT, and its
    final approved form is persisted in the interaction record.

    ``source`` is stamped by the manager (not the model) from the advice
    history, so records always tell the truth about how the plan came
    about: ``"local"``, ``"local+user_advice"``, ``"local+cloud_advice"``
    or ``"local+user+cloud_advice"``.

    ``fingerprint()`` hashes the exact ordered action list (sha256 over
    the JSON serialisation).  Two identical plans -> identical
    fingerprint; the duplicate-execution guard is built on it.
    """

    actions: List[PlanAction]
    explanation: str = ""
    source: str = "local"
    revision: int = 0
    plan_id: str = field(default_factory=lambda: _new_id("plan"))
    model_name: str = ""
    created_at: str = field(default_factory=now_iso)

    def __post_init__(self) -> None:
        coerced: List[PlanAction] = []
        for item in self.actions or []:
            if isinstance(item, PlanAction):
                coerced.append(item)
            elif isinstance(item, dict):
                coerced.append(PlanAction.from_dict(item))
            else:
                raise ConfigError(
                    f"ActionPlan actions must be PlanAction or dict, got {type(item).__name__}"
                )
        self.actions = coerced

    def fingerprint(self) -> str:
        payload = json.dumps(
            [a.to_dict() for a in self.actions], sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "actions": [a.to_dict() for a in self.actions],
            "explanation": self.explanation,
            "source": self.source,
            "revision": self.revision,
            "model_name": self.model_name,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ActionPlan":
        if not isinstance(d, dict) or "actions" not in d:
            raise ConfigError(f"ActionPlan dict must contain 'actions', got {d!r}")
        return cls(
            actions=[PlanAction.from_dict(a) for a in d.get("actions", [])],
            explanation=str(d.get("explanation", "")),
            source=str(d.get("source", "local")),
            revision=int(d.get("revision", 0)),
            plan_id=str(d.get("plan_id") or _new_id("plan")),
            model_name=str(d.get("model_name", "")),
            created_at=str(d.get("created_at", "")),
        )


# ---------------------------------------------------------------------------
# The three user decisions (paper section IV-C)
# ---------------------------------------------------------------------------

#: Tolerant aliases so CLIs / voice frontends can pass "1", "a", "yes", ...
_DECISION_ALIASES = {
    "1": "accept", "a": "accept", "accept": "accept", "yes": "accept", "y": "accept",
    "2": "advice", "d": "advice", "advice": "advice",
    "3": "reject", "r": "reject", "reject": "reject",
}


class UserDecision(Enum):
    """The three decisions the user can take on every proposed plan."""

    ACCEPT = "accept"
    ADVICE = "advice"
    REJECT = "reject"

    @classmethod
    def from_str(cls, value: str) -> "UserDecision":
        """Tolerant parser for CLIs and voice frontends ("1"/"a"/"accept"...)."""
        key = str(value).strip().lower()
        if key in _DECISION_ALIASES:
            return cls(_DECISION_ALIASES[key])
        raise ConfigError(
            f"Unknown user decision {value!r}; expected accept (1/a), "
            f"advice (2/d) or reject (3/r)"
        )


# ---------------------------------------------------------------------------
# Advice entries (accumulated context for regeneration)
# ---------------------------------------------------------------------------

@dataclass
class AdviceEntry:
    """One piece of natural-language feedback added to the command context.

    ``source`` is ``"user"`` (ADVICE decision), ``"cloud"`` (recovered
    PrivShield recommendation after a REJECT with permission) or
    ``"system"`` (internal notes, e.g. "cloud declined, regenerate
    locally" when the ``regenerate`` policy is active).
    """

    text: str
    source: str = "user"
    at: str = field(default_factory=now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "source": self.source, "at": self.at}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AdviceEntry":
        return cls(text=str(d.get("text", "")), source=str(d.get("source", "user")),
                  at=str(d.get("at", "")))


# ---------------------------------------------------------------------------
# The persisted record of an accepted interaction (input for Module 7)
# ---------------------------------------------------------------------------

@dataclass
class InteractionRecord:
    """What gets saved locally when (and only when) a plan is ACCEPTED.

    Fields the paper's User Preference Learning (section IV-D) needs are
    ``user_id``, ``command`` and ``plan`` (the final approved plan);
    everything else is provenance and diagnostics for evaluation
    (Module 8): advice history, whether the cloud was consulted, revision
    count, per-step state history, duration.
    """

    record_id: str = field(default_factory=lambda: _new_id("rec"))
    session_id: str = ""
    user_id: Optional[str] = None
    command: str = ""
    created_at: str = field(default_factory=now_iso)
    duration_seconds: float = 0.0
    advice_history: List[Dict[str, Any]] = field(default_factory=list)
    cloud_consulted: bool = False
    revision_count: int = 0
    plan: Dict[str, Any] = field(default_factory=dict)
    plan_fingerprint: str = ""
    status: str = "completed"          # "completed" | "execution_failed"
    execution_result: Dict[str, Any] = field(default_factory=dict)
    executed_at_epoch: float = field(default_factory=time.time)
    state_history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def is_success(self) -> bool:
        return self.status == "completed"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InteractionRecord":
        if not isinstance(d, dict):
            raise ConfigError(f"InteractionRecord must be a dict, got {type(d).__name__}")
        valid = {f.name for f in fields(cls)}
        unknown = set(d) - valid
        if unknown:
            raise ConfigError(f"Unknown InteractionRecord keys {sorted(unknown)}")
        return cls(**d)
