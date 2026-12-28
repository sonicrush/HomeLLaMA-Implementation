"""Configuration for the InteractionManager module (dataclass + JSON).

Every knob has a working default, so ``InteractionManager(model=...,
controller=...)`` works with zero configuration.  A JSON file can
override any subset (see ``config.example.json`` and ``from_json``).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Union

from .exceptions import ConfigError

#: What to do when the user REJECTS a plan but denies cloud permission.
#: * "explain"    -- tell the user we stay local, re-present the plan,
#:                    let them accept / advise / cancel (default).
#: * "regenerate" -- additionally regenerate locally with a system advice
#:                    ("user declined cloud; produce your best local plan").
CLOUD_DENIED_POLICIES = ("explain", "regenerate")


@dataclass
class InteractionManagerConfig:
    """All tunables of the interaction loop.

    ``records_path``                 -- where accepted interactions are
                                      saved (JSON Lines).  Contains user
                                      commands -> keep it local, it is
                                      git-ignored.
    ``save_records``                 -- master switch for persistence.
    ``save_failed_executions``       -- also save records whose execution
                                      failed (status="execution_failed");
                                      useful for debugging, off for the
                                      strictest privacy posture.
    ``prevent_duplicate_execution``  -- enable the fingerprint guard.
    ``duplicate_window_seconds``     -- re-executing an identical plan
                                      within this window after the last
                                      execution raises
                                      DuplicatePlanExecutionError (unless
                                      force=True).  Guards against double
                                      taps / replayed accepts, while still
                                      allowing the same command later.
    ``cloud_denied_policy``          -- see CLOUD_DENIED_POLICIES.
    ``max_revisions``                -- safety valve against endless
                                      advice loops.
    ``store_state_history_in_records`` -- include the per-event state
                                      transition log in records (good for
                                      evaluation; disable to shrink files).
    """

    records_path: str = os.path.join("interaction_data", "interaction_records.jsonl")
    save_records: bool = True
    save_failed_executions: bool = True
    prevent_duplicate_execution: bool = True
    duplicate_window_seconds: float = 30.0
    cloud_denied_policy: str = "explain"
    max_revisions: int = 20
    store_state_history_in_records: bool = True

    def __post_init__(self) -> None:
        if self.cloud_denied_policy not in CLOUD_DENIED_POLICIES:
            raise ConfigError(
                f"cloud_denied_policy must be one of {CLOUD_DENIED_POLICIES}, "
                f"got {self.cloud_denied_policy!r}"
            )
        if self.duplicate_window_seconds < 0:
            raise ConfigError("duplicate_window_seconds must be >= 0")
        if self.max_revisions < 1:
            raise ConfigError("max_revisions must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InteractionManagerConfig":
        """Build from a dict; unknown keys raise (typos must not pass)."""
        if not isinstance(d, dict):
            raise ConfigError(f"Config must be a dict, got {type(d).__name__}")
        valid = {f.name for f in fields(cls)}
        unknown = set(d) - valid
        if unknown:
            raise ConfigError(
                f"Unknown config key(s) {sorted(unknown)}; valid keys are {sorted(valid)}"
            )
        return cls(**d)

    @classmethod
    def from_json(cls, path: str) -> "InteractionManagerConfig":
        with open(path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise ConfigError(f"Invalid JSON in {path}: {e}") from e
        if not isinstance(data, dict):
            raise ConfigError(f"Config root of {path} must be a JSON object")
        return cls.from_dict(data)


def coerce_config(
    value: Union[None, "InteractionManagerConfig", Dict[str, Any]]
) -> InteractionManagerConfig:
    """Normalise ``None | dataclass | dict`` into a config instance."""
    if value is None:
        return InteractionManagerConfig()
    if isinstance(value, InteractionManagerConfig):
        return value
    if isinstance(value, dict):
        return InteractionManagerConfig.from_dict(value)
    raise ConfigError(
        f"Expected None, a dict or an InteractionManagerConfig, got {type(value).__name__}"
    )
