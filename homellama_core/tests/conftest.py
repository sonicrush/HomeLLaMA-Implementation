import json

import pytest

from homellama.config import CASES_DIR, DEFAULT_HOME
from homellama.devices import Home


@pytest.fixture(autouse=True)
def private_decoy_pool(tmp_path, monkeypatch):
    """Every test gets its own (empty) decoy-pool location, never the real ~/.homellama."""
    from homellama.privshield import disguise
    path = tmp_path / "decoy_pool" / "decoys_rewritten.txt"
    monkeypatch.setattr(disguise, "MATCHED_DECOY_FILE", path)
    return path


@pytest.fixture(scope="session")
def home():
    return Home(DEFAULT_HOME)


@pytest.fixture(scope="session")
def command_cases():
    return json.loads((CASES_DIR / "test_commands.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def user_cases():
    return json.loads((CASES_DIR / "test_users.json").read_text(encoding="utf-8"))
