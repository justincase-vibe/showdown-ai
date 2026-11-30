"""Tests for the panic-isolated FoulPlay move selection (fitness/fp_mcts_isolated).

Covers the two things that matter:
  1. HAPPY PATH  — isolated_pick_move returns a valid ``[message, rqid]`` decision
     (the whole sampling + per-world subprocess + combine pipeline works).
  2. DROP-ISOLATION — when ONE world's worker process dies (simulating the rare
     poke_engine Rust panic), the dispatcher still produces a valid decision from
     the surviving worlds AND records the dropped world in STATS.

These drive a REAL FoulPlay bootstrap (native team-preview search + dataset init)
against the yardstick's panicking opponent team, then a mid-battle decision.
Search budget is small (300ms) to keep the test fast.

Run:  python -m pytest fitness/tests/test_fp_isolated.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "foul-play"))

import fitness.fp_mcts_isolated as iso  # noqa: E402


USER_TEAM = ["ironcrown", "kingambit", "irontreads", "ironvaliant", "dragapult", "greattusk"]
OPP_TEAM = ["gliscor", "darkrai", "gholdengo", "tinglu", "zamazenta", "dragonite"]
_MOVES = ["thunderbolt", "earthquake", "ironhead", "roost"]


def _mk_pkmn(sp):
    return SimpleNamespace(
        base_species=sp, species=sp, item="", ability="", nature="serious",
        evs={"hp": 0, "atk": 252, "def": 0, "spa": 0, "spd": 0, "spe": 252},
        current_hp=100, max_hp=100, stats={},
        moves={"m%d" % i: SimpleNamespace(name=_MOVES[i], id=_MOVES[i]) for i in range(4)},
    )


def _fake_battle():
    team = {"p%d" % i: _mk_pkmn(sp) for i, sp in enumerate(USER_TEAM)}
    return SimpleNamespace(
        team=team, active_pokemon=team["p0"],
        available_moves=[SimpleNamespace(name=_MOVES[i], id=_MOVES[i], type="normal")
                         for i in range(4)],
        trapped=False, maybe_trapped=False, force_switch=False, wait=False,
        _replay_data=[],
        teampreview_opponent_team={("p%d" % i): SimpleNamespace(base_species=sp, species=sp)
                                   for i, sp in enumerate(OPP_TEAM)},
    )


def _boot():
    from fitness.foulplay_agent import FoulPlayAgent
    agent = FoulPlayAgent(fmt="gen9ou", search_time_ms=300,
                          parallelism=2, search_threads=1, isolated=True)
    st = agent._bootstrap(_fake_battle(), "gen9ou", "p1")
    fp_battle = st["fp_battle"]

    def _set_active(battler, want):
        res = list(battler.reserve or [])
        target = None
        for p in res:
            if getattr(p, "name", None) == want:
                target, res = p, [x for x in res if x is not p]
                break
        if target is None and res:
            target = res.pop(0)
        if target is not None:
            battler.active = target
            battler.reserve = res

    _set_active(fp_battle.opponent, "gliscor")
    _set_active(fp_battle.user, "ironcrown")
    fp_battle.team_preview = False
    fp_battle.started = True
    agent._st = st
    return agent, fp_battle


def test_isolated_happy_path():
    agent, fp_battle = _boot()
    res = iso.isolated_pick_move(fp_battle, search_threads=1)
    assert isinstance(res, list) and len(res) == 2, res
    msg = res[0]
    assert msg.startswith("/choose move ") or msg.startswith("/switch "), msg
    assert iso.STATS["decisions"] >= 1


def test_isolated_drops_failing_world_and_succeeds(monkeypatch):
    agent, fp_battle = _boot()
    before_dropped = iso.STATS["dropped_worlds"]

    real_popen = iso.subprocess.Popen
    calls = {"n": 0}

    class _Dead:
        returncode = 1

        def __init__(self, *a, **k):
            pass

        def wait(self, timeout=None):
            return 1

        def kill(self):
            pass

    def fake_popen(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:  # world 0 "panics" (dies, no out_file)
            return _Dead()
        return real_popen(*a, **k)

    iso.subprocess.Popen = fake_popen
    try:
        res = iso.isolated_pick_move(fp_battle, search_threads=1)
    finally:
        iso.subprocess.Popen = real_popen

    assert isinstance(res, list) and len(res) == 2, res
    assert res[0].startswith("/choose move ") or res[0].startswith("/switch ")
    # the dead world was recorded as dropped, and the decision still succeeded
    assert iso.STATS["dropped_worlds"] >= before_dropped + 1, iso.STATS
    assert iso.STATS["all_worlds_failed"] == 0, iso.STATS
