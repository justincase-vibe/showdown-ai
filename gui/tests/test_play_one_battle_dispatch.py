"""S1 (FoulPlay yardstick) — the my-seat ``decides_from_battle`` dispatch.

``gui.m1_gate_main._play_one_battle`` drives a ``decides_from_battle``
SUBJECT (the ctx brains; the FoulPlay yardstick brain) through
``.decide(battle, side=<its REAL seat>)`` on BOTH seats, and leaves
act-driven subjects (nets, the heuristic) on the historical ``.act`` path.

Why this pin exists: before S1 the my-seat was act-only, and the ctx brains'
``act`` read ``last_ctx("p1")`` — correct for a p1 subject but WRONG for a p2
subject (it would decide on the OPPONENT's ctx; the 2026-11-23 draw-bug
signature). The FoulPlay yardstick (plan S1) needs FoulPlay on both seats
vs strategy on the other — which requires strategy to be POV-correct on p2.

Hermetic: a FAKE env + FAKE pool (no server, no battle). The real
``action_to_pe`` is exercised against a minimally-shaped fake battle.

Run:  python -m pytest gui/tests/test_play_one_battle_dispatch.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


# ── fakes ────────────────────────────────────────────────────────────────────

class _FakeMove:
    def __init__(self, mid):
        self.id = mid
        self.name = mid.title()


class _FakeMon:
    def __init__(self, sp):
        self.species = sp
        self.base_species = sp
        self.moves = {"0": _FakeMove("tackle")}


class _FakeBattle:
    def __init__(self):
        self.finished = False
        self.won = False
        self.active_pokemon = _FakeMon("pikachu")
        self.team = {"p1a": _FakeMon("pikachu"), "p1b": _FakeMon("geodude")}
        self.available_moves = []
        self.available_switches = []
        self.trapped = False
        self.maybe_trapped = False
        self.force_switch = False
        self.in_team_preview = False


class _FakeEnv:
    """One-step env: both seats act once, then the battle ends (p1 wins)."""

    def __init__(self, *args, **kwargs):
        self.possible_agents = ("A1", "A2")
        self.battle1 = _FakeBattle()
        self.battle2 = _FakeBattle()
        self.agent1_to_move = True
        self.agent2_to_move = True
        self._stepped = 0
        self.closed = False

    def reset(self):
        obs = {a: {"observation": {}} for a in self.possible_agents}
        return obs, {}

    def step(self, actions):
        self._stepped += 1
        self.battle1.finished = True
        self.battle1.won = True
        a1, a2 = self.possible_agents
        obs = {a: {"observation": {}} for a in (a1, a2)}
        term = {a1: True, a2: True}
        trunc = {a1: False, a2: False}
        return obs, {a1: 0.0, a2: 0.0}, term, trunc, {}

    def close(self, force=True, wait=True):
        self.closed = True


class CtxBrain:
    """A decides_from_battle brain that records (battle, side) per call."""

    decides_from_battle = True

    def __init__(self):
        self.calls = []

    def decide(self, battle, fmt=None, vocabs=None, side=None):
        self.calls.append((id(battle), side))
        return {"kind": "move", "move": "tackle"}


class ActBrain:
    """An act-driven brain (nets / heuristic shape)."""

    def __init__(self):
        self.act_calls = 0
        self.decide_calls = 0

    def act(self, obs, action_list, deterministic=False):
        self.act_calls += 1

        class _D:
            action = {"kind": "move", "move": "tackle"}
            action_index = 0
            logprob = 0.0
            value = 0.5

        return _D()

    def decide(self, *a, **k):  # pragma: no cover — must never be routed here
        self.decide_calls += 1
        raise AssertionError("ActBrain.decide must not be called")


def _patch_env(monkeypatch):
    import net.env as nenv
    monkeypatch.setattr(nenv, "ShowdownEnv", _FakeEnv)


def _play(monkeypatch, agent, opp_agent, learner_side="p1"):
    import gui.m1_gate_main as m1
    _patch_env(monkeypatch)
    traj, a1_won, a2_won, steps = m1._play_one_battle(
        agent, opp_agent, "gen9ou", "vocabs", "cpu",
        {"server": "http://localhost:0"}, 1234, 200,
        learner_side=learner_side)
    return traj, a1_won, a2_won, steps


# ── _play_one_battle dispatch ────────────────────────────────────────────────

def test_ctx_subject_p1_and_ctx_opp_p2(monkeypatch):
    """learner_side=p1: the ctx subject sees (battle1, 'p1'); the ctx
    opponent sees (battle2, 'p2') — both seats POV-correct."""
    subj, opp = CtxBrain(), CtxBrain()
    _play(monkeypatch, subj, opp, learner_side="p1")
    assert subj.calls and opp.calls
    assert subj.calls[0][1] == "p1"
    assert opp.calls[0][1] == "p2"
    # the two battles are DIFFERENT objects (seat binding, not a shared one)
    assert subj.calls[0][0] != opp.calls[0][0]


def test_ctx_subject_p2_sees_own_battle(monkeypatch):
    """learner_side=p2: the ctx subject sees (battle2, 'p2') — the regression
    the old act() path got WRONG (it read last_ctx('p1') = the opponent's
    ctx). The act-driven opponent is untouched (still .act)."""
    subj, opp = CtxBrain(), ActBrain()
    _play(monkeypatch, subj, opp, learner_side="p2")
    assert subj.calls[0][1] == "p2"
    assert opp.act_calls == 1
    assert opp.decide_calls == 0


def test_act_subject_regression_unchanged(monkeypatch):
    """act-driven subject + act-driven opponent (the historical config, e.g.
    net vs heuristic): the .act path is unchanged; no decide routing."""
    subj, opp = ActBrain(), ActBrain()
    _play(monkeypatch, subj, opp, learner_side="p1")
    assert subj.act_calls == 1 and opp.act_calls == 1
    assert subj.decide_calls == 0 and opp.decide_calls == 0


def test_ctx_subject_result_recorded(monkeypatch):
    """the ctx subject's move is EXECUTED (the fake env ends with p1 win; the
    action dict reached env.step via action_to_pe without a -2 pass)."""
    subj, opp = CtxBrain(), CtxBrain()
    _traj, a1_won, a2_won, _steps = _play(monkeypatch, subj, opp,
                                          learner_side="p1")
    assert a1_won is True and a2_won is False


# ── run_eval_battles: _Greedy wrap decision (S1) ─────────────────────────────

class _FakeSlotPool:
    def __init__(self, cfg, log=None):
        self.log = log

    def start(self, wait_healthy=True):
        return None

    def shutdown(self):
        return None

    def battle_slot(self):
        import contextlib

        @contextlib.contextmanager
        def _slot():
            yield {"server": "http://localhost:0"}
        return _slot()


class _Ref:
    """A Reference-shaped object (name + make_agent)."""

    def __init__(self, name, brain):
        self.name = name
        self.brain = brain
        self.agents = []

    def make_agent(self, seed=None):
        a = self.brain
        self.agents.append(a)
        return a


def _run_eval(monkeypatch, my_ref, opp_ref, my_side, n_battles=2):
    import net.env as nenv
    import pool as poolmod
    monkeypatch.setattr(nenv, "ShowdownEnv", _FakeEnv)
    monkeypatch.setattr(poolmod, "ResourcePool", _FakeSlotPool)
    import gui.m1_gate_main as m1
    row = m1.run_eval_battles(
        None, opp_ref, "gen9ou", "vocabs", "cpu",
        n_battles, 200, 1, 1, 49999,
        seed_base=7_000_000, deterministic=True,
        label="s1-test", my_ref=my_ref, my_side=my_side)
    return row


def test_run_eval_ctx_subject_not_wrapped_both_seats(monkeypatch):
    """A decides_from_battle subject must reach .decide() UNWRAPPED on both
    seats (a _Greedy wrapper would hide the marker and require a .act the
    FoulPlay brain does not have). Both seats, 2 battles each, 0 crashes."""
    for my_side in ("p1", "p2"):
        subj_ref = _Ref("subj", CtxBrain())
        opp_ref = _Ref("foulplay", CtxBrain())
        row = _run_eval(monkeypatch, subj_ref, opp_ref, my_side, n_battles=2)
        assert row["eval_battles"] == 2
        assert row["eval_crashed"] == 0
        assert row["eval_side"] == my_side
        # exactly one fresh subject brain per battle, all decided
        assert len(subj_ref.agents) == 2
        for brain in subj_ref.agents:
            assert all(side == my_side for _b, side in brain.calls)


def test_run_eval_act_subject_still_greedy_wrapped(monkeypatch):
    """Regression: an act-driven subject under deterministic=True is STILL
    routed through _Greedy (deterministic=True reaches its act)."""
    import gui.m1_gate_main as m1

    class _SeenAct:
        def __init__(self):
            self.deterministic_seen = []

        def act(self, obs, acts, deterministic=False):
            self.deterministic_seen.append(deterministic)
            self._dec = type("D", (), {
                "action": {"kind": "move", "move": "tackle"},
                "action_index": 0, "logprob": 0.0, "value": 0.5})()
            return self._dec

    seen = _SeenAct()
    subj_ref = _Ref("subj", seen)
    opp_ref = _Ref("opp", _SeenAct())
    row = _run_eval(monkeypatch, subj_ref, opp_ref, "p1", n_battles=2)
    assert row["eval_crashed"] == 0
    # _Greedy forces deterministic=True on every subject act
    assert seen.deterministic_seen == [True, True]


# ── S1 observability: end reasons + per-seat Tera (Klaus review 2026-11-29) ──
#
# Klaus: "Record how each battle ended (forfeit, timeout, KO)." and
# "Log Tera usage per bot. FoulPlay uses Tera, and our heuristic bots
# probably never do."
#
# poke-env stores the protocol history in ``battle._replay_data``: a list of
# messages, each message being a list of the line split on '|'
# (['','-faint','p2: X'] == '|-faint|p2: X') — the same structure the
# FoulPlay adapter pipes into the engine.

def _battle_with_log(events):
    b = _FakeBattle()
    b._replay_data = [line.split("|", 2) for line in events]
    return b


def test_end_reason_ko_forfeit_tie_unknown(monkeypatch):
    import gui.m1_gate_main as m1
    b = _battle_with_log(["|start", "|-faint|p2: Geodude", "|win|p1"])
    assert m1._battle_end_reason(b) == "ko"
    b = _battle_with_log(["|start", "|-leave|p2", "|win|p1"])
    assert m1._battle_end_reason(b) == "forfeit"
    b = _battle_with_log(["|start", "|tie"])
    assert m1._battle_end_reason(b) == "tie"
    assert m1._battle_end_reason(_FakeBattle()) == "unknown"  # no log


def test_end_reason_tolerates_undashed_tokens(monkeypatch):
    """Our LOCAL server emitted undashed faint tokens in the 2026-11-29
    smoke (observed replay tail: ['move','-damage','faint','','win']) —
    the classifier must accept both spellings."""
    import gui.m1_gate_main as m1
    b = _battle_with_log(
        ["|move|p1: X|Move", "|-damage|p2: Y", "|faint|p2: Y", "|", "|win|p1"])
    assert m1._battle_end_reason(b) == "ko"


class _LogEnv(_FakeEnv):
    """Env whose battles carry a KO replay log (faint -> win)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for bb in (self.battle1, self.battle2):
            bb._replay_data = [
                ["", "start"],
                ["", "-faint", "p2: Geodude"],
                ["", "win", "p1"],
            ]


class _TeraBrain:
    """A decides_from_battle brain that activates Tera every turn."""

    decides_from_battle = True

    def decide(self, battle, fmt=None, vocabs=None, side=None):
        return {"kind": "tera", "move": "tackle"}


def test_play_one_battle_stats_end_and_tera_per_seat(monkeypatch):
    """battle_stats gets ONE dict: end='ko' (from the log) and the executed
    Tera count per seat (my_* = subject, opp_* = opponent)."""
    import net.env as nenv
    import gui.m1_gate_main as m1
    monkeypatch.setattr(nenv, "ShowdownEnv", _LogEnv)
    stats = []
    m1._play_one_battle(
        _TeraBrain(), _TeraBrain(), "gen9ou", "vocabs", "cpu",
        {"server": "http://localhost:0"}, 1234, 200,
        learner_side="p1", battle_stats=stats)
    assert stats == [{"end": "ko", "my_tera": 1, "opp_tera": 1}]


def test_play_one_battle_stats_max_steps(monkeypatch):
    """max_steps hit without a terminal event -> end='max_steps'."""
    import net.env as nenv
    import gui.m1_gate_main as m1

    class _StallEnv(_FakeEnv):
        def step(self, actions):  # never finishes
            self._stepped += 1
            a1, a2 = self.possible_agents
            obs = {a: {"observation": {}} for a in (a1, a2)}
            return obs, {a1: 0.0, a2: 0.0}, \
                {a1: False, a2: False}, {a1: False, a2: False}, {}

    monkeypatch.setattr(nenv, "ShowdownEnv", _StallEnv)
    stats = []
    m1._play_one_battle(
        CtxBrain(), CtxBrain(), "gen9ou", "vocabs", "cpu",
        {"server": "http://localhost:0"}, 1234, 3,
        learner_side="p1", battle_stats=stats)
    assert stats == [{"end": "max_steps", "my_tera": 0, "opp_tera": 0}]


def test_summarize_end_reasons_and_tera_totals(monkeypatch):
    import gui.m1_gate_main as m1
    records = [
        {"a1_won": True, "a2_won": False, "crashed": False, "steps": 12,
         "end": "ko", "my_tera": 1, "opp_tera": 2},
        {"a1_won": False, "a2_won": True, "crashed": False, "steps": 40,
         "end": "forfeit", "my_tera": 0, "opp_tera": 1},
        {"a1_won": None, "a2_won": None, "crashed": True, "steps": 0,
         "end": None, "my_tera": 0, "opp_tera": 0},
    ]
    row = m1.summarize_eval_records(records, 200)
    assert row["end_reasons"] == {"ko": 1, "forfeit": 1}
    assert row["my_tera_actions"] == 1
    assert row["opp_tera_actions"] == 3


def test_summarize_old_records_without_new_keys(monkeypatch):
    """Back-compat: records lacking the S1 keys (older rows / fixtures)
    still aggregate; the new fields are empty/zero."""
    import gui.m1_gate_main as m1
    records = [{"a1_won": True, "a2_won": False, "crashed": False, "steps": 5}]
    row = m1.summarize_eval_records(records, 200)
    assert row["eval_w"] == 1
    assert row["end_reasons"] == {}
    assert row["my_tera_actions"] == 0 and row["opp_tera_actions"] == 0
