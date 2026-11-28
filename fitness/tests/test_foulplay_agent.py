"""S1 (FoulPlay yardstick) — the adapter's decision mapping.

Pins ``FoulPlayAgent._map_decision`` against FoulPlay's REAL wire format
(``fp.modes.base.format_decision``):

    /choose move flamethrower
    /choose move flamethrower terastallize
    /switch 3          (1-based index into FoulPlay's OWN reserve order)

This is the 2026-11-28 pre-smoke catch: the first adapter draft expected the
raw search strings (``move X`` / ``switch <name>``) and would have silently
degraded EVERY decision to the first-legal-move fallback.

Hermetic: no server, no battle, no MCTS (the fp.config import is local;
bootstrap is lazy and never triggered here).

Run:  python -m pytest fitness/tests/test_foulplay_agent.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fitness.foulplay_agent import FoulPlayAgent  # noqa: E402


class _Pkmn:
    def __init__(self, name):
        self.name = name


class _User:
    def __init__(self, reserve):
        self.reserve = reserve


class _FPBattle:
    def __init__(self, reserve):
        self.user = _User(reserve)


class _Mon:
    def __init__(self, sp):
        self.species = sp
        self.base_species = sp


def _st(reserve_names):
    return {"fp_battle": _FPBattle([_Pkmn(n) for n in reserve_names]),
            "side": "p1", "lead": None, "consumed": 0}


def _battle():
    return SimpleNamespace(team={
        "p1a": _Mon("charizard"),
        "p1b": _Mon("gengar"),
        "p1c": _Mon("talonflame"),
    })


AGENT = FoulPlayAgent(fmt="gen9ou", search_time_ms=100,
                      parallelism=1, search_threads=1)


def test_choose_move_wire_format():
    act = AGENT._map_decision(_st([]), "/choose move flamethrower", _battle())
    assert act == {"kind": "move", "move": "flamethrower"}


def test_choose_move_terastallize_wire_format():
    act = AGENT._map_decision(
        _st([]), "/choose move flamethrower terastallize", _battle())
    assert act == {"kind": "tera", "move": "flamethrower"}


def test_switch_index_resolves_via_foulplay_reserve():
    # active = charizard; FoulPlay's reserve order = [gengar, talonflame]
    st = _st(["gengar", "talonflame"])
    assert AGENT._map_decision(st, "/switch 1", _battle()) == \
        {"kind": "switch", "species": "gengar"}
    assert AGENT._map_decision(st, "/switch 2", _battle()) == \
        {"kind": "switch", "species": "talonflame"}


def test_switch_index_out_of_range_degrades():
    st = _st(["gengar"])
    assert AGENT._map_decision(st, "/switch 5", _battle()) is None


def test_defensive_raw_search_strings():
    st = _st([])
    assert AGENT._map_decision(st, "move flamethrower", _battle()) == \
        {"kind": "move", "move": "flamethrower"}
    assert AGENT._map_decision(st, "move flamethrower-tera", _battle()) == \
        {"kind": "tera", "move": "flamethrower"}
    assert AGENT._map_decision(st, "switch gengar", _battle()) == \
        {"kind": "switch", "species": "gengar"}


def test_unknown_decision_degrades_to_none():
    assert AGENT._map_decision(_st([]), "??? nothing", _battle()) is None
    assert AGENT._map_decision(_st([]), "", _battle()) is None


def test_marker_contract():
    """the harness hook: decides_from_battle must be truthy (the dispatch
    marker gui.m1_gate_main checks)."""
    assert getattr(AGENT, "decides_from_battle", False) is True
