"""S1 (Klaus review 2026-11-29): arm expansion for the yardstick runner.

Klaus: "Add sampled r80 and a second FoulPlay search setting (for example
500 ms) to see how much search matters." — each search budget and each
policy mode is its own arm; 'sampled' is a no-op for deterministic
opponents and must be skipped (not run, not silently equal).

Hermetic: pure function, no pools, no servers.

Run:  python -m pytest tools/tests/test_foulplay_arms.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.foulplay_yardstick import _expand_arms  # noqa: E402


def test_klaus_measurement_shape_16_arms():
    """The S1 measurement run: heuristic/strategy/r80 x both seats x
    {1500,500}ms x {greedy,sampled}, with ONLY r80 (the net) sampled."""
    arms = _expand_arms(
        opps=["heuristic", "strategy", "r80"],
        seats=["p1", "p2"],
        ms_list=[1500, 500],
        modes=["greedy", "sampled"],
        net_opps={"r80"})
    # 3 opps x 2 seats x 2 ms = 12 greedy arms + r80's 4 sampled arms = 16
    assert len(arms) == 16
    greedy = [a for a in arms if a[3] == "greedy"]
    sampled = [a for a in arms if a[3] == "sampled"]
    assert len(greedy) == 12
    assert len(sampled) == 4
    # sampled arms exist ONLY for the net
    assert all(a[0] == "r80" for a in sampled)
    # every arm carries both search settings for its opp
    for opp in ("heuristic", "strategy", "r80"):
        assert {a[2] for a in arms if a[0] == opp} == {1500, 500}
    # seat coverage
    assert {a[1] for a in arms} == {"p1", "p2"}
    # no duplicates
    assert len(set(arms)) == len(arms)


def test_single_setting_greedy_only_reproduces_legacy_pairs():
    """Defaults (1500ms, greedy) == the historical (opp, seat) pairs."""
    arms = _expand_arms(
        opps=["heuristic", "strategy", "r80"],
        seats=["p1", "p2"],
        ms_list=[1500],
        modes=["greedy"],
        net_opps={"r80"})
    assert arms == [(o, s, 1500, "greedy")
                    for s in ("p1", "p2")
                    for o in ("heuristic", "strategy", "r80")]


def test_no_net_opps_drops_all_sampled_arms():
    arms = _expand_arms(
        opps=["heuristic", "strategy"],
        seats=["p1"],
        ms_list=[1500],
        modes=["greedy", "sampled"],
        net_opps=set())
    assert all(a[3] == "greedy" for a in arms)
    assert len(arms) == 2
