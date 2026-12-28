"""Local persistence of accepted interaction records (JSON Lines).

Why JSON Lines (one JSON object per line) and not a single JSON array:
records are *appended* one by one at accept-time, appending never has to
rewrite or re-parse the whole history, and a corrupted line costs one
record instead of the whole file.  The format is also what the paper's
User Preference Learning module (section IV-D) will read to build user
profiles: for each record it needs ``user_id``, ``command`` and ``plan``
-- all present.

The store additionally maintains an in-memory index
``fingerprint -> last executed epoch`` (loaded from disk at startup) --
the data structure behind the duplicate-execution guard.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .data_types import InteractionRecord
from .exceptions import ConfigError

logger = logging.getLogger("interaction_manager.record_store")


class InteractionRecordStore:
    """Append-only JSONL store for :class:`InteractionRecord` objects."""

    def __init__(
        self,
        path: str,
        enabled: bool = True,
        now_fn: Callable[[], float] = time.time,
    ):
        self._path = Path(path)
        self._enabled = enabled
        self._now = now_fn
        #: fingerprint -> epoch of the last *successful* execution
        self._executed: Dict[str, float] = {}
        if self._enabled:
            self._index_existing()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #
    def append(self, record: InteractionRecord) -> bool:
        """Persist one record.  Returns False (and does nothing) when the
        store is disabled (``save_records: false``)."""
        if not isinstance(record, InteractionRecord):
            raise ConfigError(f"append expects InteractionRecord, got {type(record).__name__}")
        if not self._enabled:
            logger.debug("record store disabled; not saving record %s", record.record_id)
            return False
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        if record.status == "completed":
            # Stamp with the STORE's clock (injectable in tests), so the
            # duplicate guard is deterministic under a fake clock.
            self._executed[record.plan_fingerprint] = self._now()
        logger.debug("saved record %s (%s) -> %s", record.record_id, record.status, self._path)
        return True

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #
    def load_all(self) -> List[InteractionRecord]:
        """All records, oldest first.  Corrupted lines are skipped with a
        warning (the file must never take the whole system down)."""
        if not self._path.exists():
            return []
        records: List[InteractionRecord] = []
        with open(self._path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(InteractionRecord.from_dict(json.loads(line)))
                except (ConfigError, json.JSONDecodeError) as e:
                    logger.warning("skipping corrupted record line %d: %s", lineno, e)
        return records

    # ------------------------------------------------------------------ #
    # Duplicate-execution guard
    # ------------------------------------------------------------------ #
    def was_executed_within(
        self, fingerprint: str, window_seconds: float
    ) -> Optional[float]:
        """Return the epoch of the last successful execution of this exact
        plan fingerprint if it happened within ``window_seconds`` of now,
        else ``None``."""
        executed_at = self._executed.get(fingerprint)
        if executed_at is None:
            return None
        if self._now() - executed_at <= window_seconds:
            return executed_at
        return None

    def executed_fingerprints(self) -> Dict[str, float]:
        """Snapshot of the fingerprint index (for tools/tests)."""
        return dict(self._executed)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _index_existing(self) -> None:
        for record in self.load_all():
            if record.status == "completed":
                self._executed[record.plan_fingerprint] = record.executed_at_epoch
        if self._executed:
            logger.debug("indexed %d executed plan fingerprints", len(self._executed))
