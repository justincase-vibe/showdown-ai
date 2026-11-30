"""Panic-isolated FoulPlay move selection.

Why this exists
---------------
FoulPlay's own ``find_best_move`` (``foul-play/fp/search/main.py``) runs every
sampled world in ONE shared ``ProcessPoolExecutor``. poke_engine 0.0.48 has a
rare, position-specific Rust panic (``generate_instructions.rs:2182`` /
``mcts_threaded.rs:96``) that, when it hits, surfaces as a ``PicklingError``
and — worse — can break the whole pool, so a single panicking world tanks the
ENTIRE decision (FoulPlay "passes the turn"). Observed rate ~0.14%/decision in
the yardstick, correlated with the opponent active (gliscor / dragonite /
gholdengo / corviknight).

The fix (FoulPlay stays READ-ONLY — we only CALL its public functions)
---------------------------------------------------------------------
Run each sampled world in its OWN subprocess (fp_mcts_world.py), in parallel.
A panic now kills only that one worker; the parent drops it and combines the
worlds that succeeded. With N>=2 worlds the all-fail rate falls to roughly
(0.0014)^N, i.e. the yardstick effectively never degrades for this reason, and
every dropped world is LOGGED with its opponent species/moves for observability
(we keep a running record of the poke_engine bug's fingerprints).

Public API
----------
isolated_pick_move(battle, search_threads=2)  -> same shape as fp.modes.base.async_pick_move
    (a ``[message, rqid]`` list) so the adapter can swap it in directly.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from typing import Any, List, Optional, Tuple

log = logging.getLogger("fp_mcts_isolated")

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, os.pardir))
_WORKER = os.path.join(_HERE, "fp_mcts_world.py")
_PY = sys.executable or "python"

# running observability counters (dropped worlds, all-world failures) — the
# yardstick runner can read these to report the poke_engine-panic fingerprint.
STATS: dict = {"dropped_worlds": 0, "all_worlds_failed": 0, "decisions": 0}


def _reconstruct_mcts_result(out: dict) -> Any:
    from poke_engine import MctsResult, MctsSideResult
    return MctsResult(
        side_one=[MctsSideResult(m[0], m[1], m[2]) for m in out["side_one"]],
        side_two=[MctsSideResult(m[0], m[1], m[2]) for m in out["side_two"]],
        total_visits=int(out["total_visits"]),
    )


def _world_desc(battle: Any) -> str:
    """A short, log-safe description of the world (for dropped-world observability)."""
    try:
        oa = battle.opponent.active
        user_a = battle.user.active
        parts = [
            "opp.active=%s" % getattr(oa, "name", "?"),
            "opp.moves=%s" % [m.name for m in (getattr(oa, "moves", None) or [])],
            "opp.ability=%s" % getattr(oa, "ability", ""),
            "opp.item=%s" % getattr(oa, "item", ""),
            "user.active=%s" % getattr(user_a, "name", "?"),
        ]
        return " ".join(parts)
    except Exception:  # noqa: BLE001
        return "(desc unavailable)"


def isolated_find_best_move(battle: Any, search_threads: int = 2,
                            world_timeout_pad_s: float = 60.0) -> str:
    """FoulPlay's find_best_move, but each world is panic-isolated in a subprocess."""
    from fp.search.main import select_move_from_mcts_results
    from fp.search.poke_engine_helpers import battle_to_poke_engine_state

    battle_copy = deepcopy(battle)
    if battle_copy.team_preview:
        battle_copy.user.active = battle_copy.user.reserve.pop(0)
        battle_copy.opponent.active = battle_copy.opponent.reserve.pop(0)

    num_battles, search_time = battle_copy.mode.search_params(battle_copy)
    battles = battle_copy.mode.prepare_battles(battle_copy, num_battles)

    # Build the per-world state strings up front (a data gap here is a Python
    # exception, NOT a poke_engine panic — handle it as a dropped world too).
    jobs: List[Tuple[int, float, Optional[str], str]] = []  # (idx, chance, state_or_None, desc)
    for idx, (b, chance) in enumerate(battles):
        try:
            sstr = battle_to_poke_engine_state(b).to_string()
        except Exception as exc:  # noqa: BLE001
            log.warning("isolated MCTS world %d: state conversion failed: %s: %s",
                        idx, type(exc).__name__, exc)
            STATS["dropped_worlds"] += 1
            jobs.append((idx, chance, None, _world_desc(b) + " [state-conv-error]"))
            continue
        jobs.append((idx, chance, sstr, _world_desc(b)))

    tmpdir = tempfile.mkdtemp(prefix="fp_mcts_")
    procs = []
    for (idx, chance, sstr, desc) in jobs:
        if sstr is None:
            continue
        state_file = os.path.join(tmpdir, "s%d.txt" % idx)
        out_file = os.path.join(tmpdir, "r%d.json" % idx)
        with open(state_file, "w", encoding="utf-8") as f:
            f.write(sstr)
        p = subprocess.Popen(
            [_PY, _WORKER, state_file, str(search_time), str(search_threads), out_file],
            cwd=_REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append((idx, chance, p, state_file, out_file, sstr, desc))

    # parallel wait; a world that panics just exits non-zero with no out_file
    results = []
    timeout_s = max(5.0, search_time / 1000.0 + world_timeout_pad_s)
    for (idx, chance, p, state_file, out_file, sstr, desc) in procs:
        try:
            rc = p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = -9
        ok = (rc == 0) and os.path.exists(out_file)
        if ok:
            try:
                with open(out_file, "r", encoding="utf-8") as f:
                    out = json.load(f)
                results.append((_reconstruct_mcts_result(out), chance, idx))
            except Exception as exc:  # noqa: BLE001
                log.warning("isolated MCTS world %d: bad result file: %s", idx, exc)
                STATS["dropped_worlds"] += 1
        else:
            STATS["dropped_worlds"] += 1
            log.warning("isolated MCTS world %d DROPPED (rc=%s) | %s", idx, rc, desc)
            # persist the panicking world's state for the poke_engine bug report
            try:
                with open(os.path.join(tmpdir, "dropped_w%d_state.txt" % idx), "w",
                          encoding="utf-8") as f:
                    f.write(sstr)
            except OSError:
                pass

    if not results:
        STATS["all_worlds_failed"] += 1
        raise RuntimeError(
            "isolated MCTS: ALL %d worlds failed (poke_engine panics / data gaps)"
            % len(procs))

    return select_move_from_mcts_results(results)


def isolated_pick_move(battle: Any, search_threads: int = 2) -> List[Any]:
    """Drop-in for ``fp.modes.base.async_pick_move`` (returns ``[message, rqid]``)."""
    from fp.modes.base import format_decision
    from fp.battle.state import LastUsedMove

    battle_copy = deepcopy(battle)
    if not battle_copy.team_preview:
        battle_copy.user.update_from_request_json(battle_copy.request_json)

    STATS["decisions"] += 1
    best_move = isolated_find_best_move(battle_copy, search_threads=search_threads)

    battle.user.last_selected_move = LastUsedMove(
        battle.user.active.name,
        best_move.removesuffix("-tera").removesuffix("-mega"),
        battle.turn,
    )
    return format_decision(battle_copy, best_move)
