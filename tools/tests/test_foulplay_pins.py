"""S1 (Klaus review 2026-11-29): the version pins that go into result.json.

Klaus: "Pin FoulPlay's commit hash, the poke_engine version and the Smogon
dataset date in result.json. foul-play/ is gitignored, and the second PC
needs the same version." The license check (S1) was still OPEN — the pin
identifies it too.

Hermetic: no network, no server — reads the LOCAL foul-play/ clone (a dev
dependency the FoulPlay adapter tests already require) and pip metadata.

Run:  python -m pytest tools/tests/test_foulplay_pins.py -q
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.foulplay_yardstick import _foulplay_pins  # noqa: E402


def test_pins_are_complete_and_specific():
    pins = _foulplay_pins()
    # FoulPlay commit: full 40-hex SHA + short + subject + date.
    assert re.fullmatch(r"[0-9a-f]{40}", pins["foulplay_commit"])
    assert pins["foulplay_commit_short"]
    assert pins["foulplay_commit_subject"]
    assert pins["foulplay_commit_date"]
    # Our own commit (so the 2nd PC can match the code too).
    assert re.fullmatch(r"[0-9a-f]{40}", pins["our_commit"])
    # The license question is ANSWERED, not guessed.
    assert pins["foulplay_license"].startswith("GPL-3.0")
    # poke-env version from pip metadata (poke_env has no __version__).
    assert pins["poke_env_version"] not in (None, "", "unknown")
    # Smogon dataset date: the local data footprint of the clone.
    assert pins["smogon_data_newest_file"]


def test_pins_survive_a_missing_clone(tmp_path, monkeypatch):
    """A pin failure must NEVER kill a run — with no clone the pins
    degrade to None / 'unknown' instead of raising."""
    import tools.foulplay_yardstick as fy

    monkeypatch.setattr(fy, "ROOT", tmp_path)
    pins = fy._foulplay_pins()
    assert pins["foulplay_commit"] is None
    assert pins["foulplay_license"] == "unreadable"
    assert pins["smogon_data_newest_file"] is None
    # poke-env is still resolvable (it's a real installed dependency).
    assert pins["poke_env_version"] not in (None, "", "unknown")
