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


def test_switch_index_is_stable_team_order_not_reserve_position():
    """``/switch N`` = Nth member of the ORIGINAL team (1-based, active
    included) — the order our ``battle.team`` uses — NOT the position in the
    current FoulPlay reserve list (2026-11-30 fix). active=charizard(pos1),
    gengar(pos2), talonflame(pos3); FoulPlay's reserve order is the other two."""
    st = _st(["talonflame", "gengar"])  # reserve listed in a different order
    assert AGENT._map_decision(st, "/switch 2", _battle()) == \
        {"kind": "switch", "species": "gengar"}
    assert AGENT._map_decision(st, "/switch 3", _battle()) == \
        {"kind": "switch", "species": "talonflame"}


def test_switch_index_forme_mismatch_resolves_via_our_team():
    """The live-yardstick fallback case (2026-11-30): FoulPlay's reserve name
    is a FORME (``landorustherian``) but our team carries the base form
    (``landorus``), and the reserve list order differs from team order. The
    index is the stable original-team position, so resolve via OUR team + OUR
    (base) name and it must map cleanly instead of degrading to a fallback."""
    team = SimpleNamespace(team={
        "a": _Mon("hawlucha"), "b": _Mon("gholdengo"), "c": _Mon("kyurem"),
        "d": _Mon("landorus"), "e": _Mon("rillaboom"), "f": _Mon("samurott")})
    # FoulPlay reserve in a DIFFERENT order than the team, with a forme name.
    st = {"fp_battle": _FPBattle([_Pkmn("gholdengo"), _Pkmn("kyurem"),
                                  _Pkmn("rillaboom"),
                                  _Pkmn("landorustherian"), _Pkmn("hawlucha")]),
          "side": "p1", "lead": None, "consumed": 0}
    assert AGENT._map_decision(st, "/switch 4", team) == \
        {"kind": "switch", "species": "landorus"}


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


# ──────────────────────────────────────────────────────────────────────
# PARALLELISM REGRESSION (2026-11-29)
#
# The 12-battle eval smoke at 2 SERVERS threw 73x
# "'list' object has no attribute 'get'" + KeyError 'switchglimmora';
# the SAME battles at 1 server ran clean (0 errors, 60 decides).
# Root cause (FoulPlay, read-only): per-format datasets + search config
# live on PROCESS-GLOBAL singletons (fp.modes.BATTLE_MODES /
# FoulPlayConfig) that start_battle RE-INITIALIZES per battle — two
# overlapping decides corrupt each other's dataset/config.
#
# The adapter's contract: the FoulPlay-touching section of decide() (config
# apply + bootstrap + MCTS turn) must be serialized per process.
# These tests probe exactly that contract, hermetically (bootstrap and the
# MCTS turn are faked; the probe detects overlapping critical sections).
# test_probe_catches_the_race_without_lock proves the probe has teeth by
# re-running it with the lock disabled — if that test ever fails, the two
# regression tests above are VACUOUS and must not be trusted.
# ──────────────────────────────────────────────────────────────────────
import asyncio  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from contextlib import nullcontext  # noqa: E402


class _Probe:
    """Detects overlapping FoulPlay critical sections across threads and
    records which FoulPlayConfig a bootstrap observed."""

    def __init__(self):
        self.active: list = []
        self.overlaps: list = []
        self.seen_config: Dict[str, int] = {}

    def enter(self, agent_id, phase, config=None):
        self.active.append((agent_id, phase))
        if len(self.active) > 1:
            self.overlaps.append(list(self.active))
        if config is not None:
            self.seen_config[agent_id] = config

    def exit(self, agent_id, phase):
        self.active.remove((agent_id, phase))


def _current_search_ms() -> int:
    from fp.config import FoulPlayConfig  # importable after AGENT build
    return FoulPlayConfig.search_time_ms


def _fake_foulplay(monkeypatch, probe, hold_s: float = 0.1) -> None:
    """Replace bootstrap + MCTS turn with critical-section probes.

    Fake bootstrap models the REAL one's effect on shared state (wipe +
    re-init the process-global dataset from this battle's roster); the
    fake turn models the REAL one's READ of it. Both live inside the
    adapter's critical section — their overlap is exactly the 2026-11-29
    corruption."""

    def fake_bootstrap(self, battle, fmt, side):
        probe.enter(self._probe_id, "bootstrap", config=_current_search_ms())
        time.sleep(hold_s)
        probe.exit(self._probe_id, "bootstrap")
        return {"fp_battle": object(), "side": side, "lead": None,
                "consumed": 0}

    async def fake_fp_turn(self, st, new_lines, battle, side):
        probe.enter(self._probe_id, "turn")
        await asyncio.sleep(hold_s)
        probe.exit(self._probe_id, "turn")
        return "move flamethrower"

    monkeypatch.setattr(FoulPlayAgent, "_bootstrap", fake_bootstrap)
    monkeypatch.setattr(FoulPlayAgent, "_fp_turn", fake_fp_turn)


def _make_agents(n: int, **kw) -> list:
    ids = kw.get("probe_ids") or list(range(n))
    agents = []
    for i in range(n):
        a = FoulPlayAgent(fmt="gen9ou", search_time_ms=kw.get("ms", 100),
                          parallelism=1, search_threads=1)
        a._probe_id = ids[i]
        agents.append(a)
    return agents


def _run_concurrent_decides(agents: list):
    barrier = threading.Barrier(len(agents))  # maximize overlap
    results = [None] * len(agents)

    def run(i):
        barrier.wait(timeout=10)
        results[i] = agents[i].decide(battle=_battle(), side="p1")

    threads = [threading.Thread(target=run, args=(i,), daemon=True)
               for i in range(len(agents))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    return results


def test_decide_critical_sections_do_not_overlap(monkeypatch):
    """4 concurrent fresh-brain decides (the 2-server smoke shape) must not
    interleave their FoulPlay sections — with shared-singleton datasets,
    interleaving IS the 73-error corruption."""
    probe = _Probe()
    _fake_foulplay(monkeypatch, probe)
    agents = _make_agents(4)
    results = _run_concurrent_decides(agents)
    assert probe.overlaps == [], \
        f"overlapping FoulPlay critical sections: {probe.overlaps[:3]}"
    for a in agents:
        assert a.counters["error"] == 0
    assert results == [{"kind": "move", "move": "flamethrower"}] * 4


def test_search_config_apply_is_per_agent_under_lock(monkeypatch):
    """S1 runs two search arms (1500ms / 500ms) in ONE process. The
    process-global FoulPlayConfig must hold the CALLING agent's value inside
    its critical section — the constructors race (last one wins), so the
    apply must happen inside the locked section, not in __init__."""
    probe = _Probe()
    _fake_foulplay(monkeypatch, probe)
    a = FoulPlayAgent(fmt="gen9ou", search_time_ms=1500,
                      parallelism=1, search_threads=1)
    a._probe_id = "arm1500"
    b = FoulPlayAgent(fmt="gen9ou", search_time_ms=500,
                      parallelism=1, search_threads=1)
    b._probe_id = "arm500"
    assert _current_search_ms() == 500  # constructors raced; last wins
    results = _run_concurrent_decides([a, b])
    assert probe.seen_config["arm1500"] == 1500, \
        "the 1500ms arm decided with another arm's FoulPlayConfig"
    assert probe.seen_config["arm500"] == 500
    assert results == [{"kind": "move", "move": "flamethrower"}] * 2


def test_probe_catches_the_race_without_lock(monkeypatch):
    """Teeth check: with the lock disabled, concurrent decides MUST overlap.
    If this ever passes with empty overlaps, the probe is broken and
    test_decide_critical_sections_do_not_overlap is vacuous."""
    import fitness.foulplay_agent as fa
    monkeypatch.setattr(fa, "_FOULPLAY_LOCK", nullcontext())
    probe = _Probe()
    _fake_foulplay(monkeypatch, probe)
    agents = _make_agents(4)
    _run_concurrent_decides(agents)
    assert probe.overlaps, "probe missed a race it must detect"


# ──────────────────────────────────────────────────────────────────────
# BUG 2 REGRESSION (2026-11-29) — dataset clobbering BETWEEN lock
# acquisitions (the 228/497-error 2-server smoke; 45/73 in the
# instrumented repro). FoulPlay's BATTLE_MODES registry is a
# process-global singleton whose datasets start_battle re-initializes
# per battle; a shared instance lets battle B's bootstrap wipe battle
# A's species data, and A's next decide() crashes in move_usage_rates
# ("'list' object has no attribute 'get'"). The adapter must give each
# brain its own mode instance. The lock (above) cannot fix this — it
# only serializes concurrent access, not interleaving.
# ──────────────────────────────────────────────────────────────────────
class _FakeBattleObj:
    opponent = SimpleNamespace(reserve=[])
    user = SimpleNamespace(reserve=[])


def test_bootstrap_modes_are_per_agent_and_dataset_isolated(monkeypatch):
    """Two brains must get DISTINCT BattleMode instances (per-battle
    datasets). The second clause models the smoke corruption with REAL
    SmogonSets (cached, no MCTS): re-initing B's datasets must not
    remove A's species — with the old shared singleton it did."""
    from fp.format_spec import FormatSpec
    from fp.modes.standard_battle import StandardBattleMode

    recorded: list = []

    def fake_start_battle(self, ps_client, battle_type, team_dict):
        async def _run():
            recorded.append(self)
            return _FakeBattleObj()
        return _run()

    monkeypatch.setattr(StandardBattleMode, "start_battle", fake_start_battle)

    a = FoulPlayAgent(fmt="gen9ou", search_time_ms=100,
                      parallelism=1, search_threads=1)
    b = FoulPlayAgent(fmt="gen9ou", search_time_ms=100,
                      parallelism=1, search_threads=1)
    sa = a._bootstrap(_battle(), "gen9ou", "p1")
    sb = b._bootstrap(_battle(), "gen9ou", "p1")

    assert sa["mode"] is not sb["mode"], \
        "shared BattleMode: battle B's start_battle would wipe battle A's datasets"
    assert type(sa["mode"]) is StandardBattleMode
    assert type(sb["mode"]) is StandardBattleMode
    assert recorded == [sa["mode"], sb["mode"]], \
        "start_battle must run on the brain's OWN mode instance"

    # behavioral model of the corruption: start_battle re-inits the mode's
    # datasets from THAT battle's roster. With per-agent instances both
    # rosters survive; the crash signature (A's species absent) is gone.
    fs = FormatSpec.from_format_string("gen9ou")
    sa["mode"].smogon_sets.initialize(fs, {"ceruledge", "glimmora"})
    sb["mode"].smogon_sets.initialize(fs, {"dragonite", "clefable"})
    a_raw = sa["mode"].smogon_sets.raw_pkmn_sets
    b_raw = sb["mode"].smogon_sets.raw_pkmn_sets
    assert "ceruledge" in a_raw and "glimmora" in a_raw, \
        "battle A's species missing after battle B's re-init (the smoke bug)"
    assert "dragonite" in b_raw and "clefable" in b_raw

    from fp.battle.state import Pokemon
    p = Pokemon.from_switch_string("Ceruledge")
    assert sa["mode"].smogon_sets.move_usage_rates(p), \
        "move_usage_rates still crashes for battle A's opponent"
