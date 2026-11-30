"""FoulPlay yardstick agent (Track S, S1 / CP3).

Wraps the EXTERNAL FoulPlay MCTS engine (``foul-play/``, kept READ-ONLY per
plan) behind the ``decides_from_battle`` contract the harness uses for
opponent brains (``gui/m1_gate_main.py::_play_one_battle`` calls
``opp_agent.decide(battle=..., fmt=..., vocabs=..., side=...)`` and maps the
returned dict through ``net.env.action_to_pe``).

Integration design (FoulPlay untouched, verified read-only from source):

* Battle bootstrap: the native ``StandardBattleMode.start_battle`` flow driven
  by a scripted fake PS client (battle-tag line, player line, clearpoke +
  opponent preview lines, first request JSON synthesized from the live
  poke-env battle). This runs FoulPlay's REAL team-preview lead search and
  dataset init; the chosen lead is captured from the ``/team`` command the
  fake client records and re-used when the harness asks for our lead.
* Mid-battle: raw Showdown protocol lines (``battle._replay_data``) are piped
  into ``fp.battle.protocol.async_update_battle`` incrementally; a FRESH
  request JSON is synthesized from the live battle object (legal moves,
  force-switch, trapped, HP) before every ``async_pick_move`` so legality
  always matches what the server will accept.
* Decisions: FoulPlay's ``move X`` / ``move X-tera`` / ``switch X`` strings
  are mapped to our action dicts (``{"kind","move"}`` /
  ``{"kind","species"}``) — the same shape ``build_action_list`` emits.
  Item/ability choices and anything unresolvable degrade to the first legal
  move (counted in ``counters`` for the C5-style fallback report).
* Concurrency (2026-11-29 fixes, both required):
  - BUG 1: FoulPlayConfig (search_time_ms / parallelism) is process-global
    and S1 runs 1500ms + 500ms arms in ONE process -> the
    FoulPlay-touching section of ``decide()`` is serialized by one
    process-wide lock (``_FOULPLAY_LOCK``) covering config-apply +
    bootstrap + the MCTS turn.
  - BUG 2: the per-format datasets live on the PROCESS-GLOBAL
    ``fp.modes.BATTLE_MODES`` singleton that ``start_battle`` re-initializes
    per battle, so two battles in one process wipe each other's datasets
    between lock acquisitions (the 228/497-error 2-server smoke). Each
    brain therefore gets its OWN ``BattleMode`` instance (``_new_mode``)
    and thus its own datasets; battles still overlap against each other.

Config knobs (per-battle): ``search_time_ms``, ``parallelism`` (sampled
worlds), ``search_threads`` (poke-engine MCTS threads per world). Per-decision
cost ≈ parallelism × search_time_ms — recorded by the yardstick runner.

Never raises: any internal failure degrades to ``None`` (harness passes the
turn) and increments ``counters["error"]``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional

log = logging.getLogger("foulplay_agent")

# Repo root (fitness/ -> repo). FoulPlay lives at <repo>/foul-play (read-only).
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
_FP_DIR = os.path.join(_REPO_ROOT, "foul-play")

# ──────────────────────────────────────────────────────────────────────
# PARALLELISM FIX (2026-11-29) — regression: 12-battle eval smoke at 2
# servers threw 73x "'list' object has no attribute 'get'" +
# KeyError 'switchglimmora'; the SAME battles at 1 server: 0 errors.
#
# Root cause (FoulPlay source, read-only):
#   * fp.modes.BATTLE_MODES is a process-global dict: battle_mode() hands
#     EVERY battle in the process the SAME StandardBattleMode singleton;
#   * StandardBattleMode.start_battle() RE-INITIALIZES that singleton's
#     team_datasets / smogon_sets (TeamDatasets.initialize: "self.pkmn_sets
#     = {}" + rebuild from THIS battle's roster only);
#   * every MCTS decision READS those datasets
#     (dataset_possibilities -> get_pkmn_sets_from_pkmn_name);
#   * FoulPlayConfig (search_time_ms / parallelism) is likewise global, and
#     S1 runs TWO search-budget arms (1500ms / 500ms) in ONE process.
# Two battles whose bootstrap/decide overlap therefore corrupt each other's
# dataset and each other's config.
#
# FoulPlay is READ-ONLY, so we serialize on OUR side: one process-wide
# lock held across config-apply + bootstrap + the MCTS decision (decide()).
# Battles still overlap against each other (servers, our brains, networking);
# only FoulPlay's own decisions queue. Deliberately NON-reentrant: nothing
# inside the critical section re-enters decide() (the MCTS workers are
# child PROCESSES and never touch this lock).
#
# NOTE: this lock does NOT fix the dataset-clobbering between lock
# acquisitions (battle B's bootstrap wiping battle A's smogon dataset
# while A is between decisions) — that needs per-brain mode instances,
# see _FoulPlayAgent._new_mode (BUG 2, same day).
# ──────────────────────────────────────────────────────────────────────
_FOULPLAY_LOCK = threading.Lock()


def _ensure_fp_importable() -> None:
    if _FP_DIR not in sys.path:
        sys.path.insert(0, _FP_DIR)
    # Windows console/files default to the cp1252 ("charmap") codec. The
    # battle log can contain non-cp1252 characters — e.g. a Showdown chat /
    # marker line "|c|\u2606..." (U+2606, white star) — and FoulPlay (and
    # poke-engine) log/echo protocol lines. Writing such a line to a cp1252
    # stream raises UnicodeEncodeError and aborts the whole decision, which
    # (because consumed is advanced up-front) also permanently drops the
    # |switch|/|request| lines of that batch -> user.active stays None for the
    # rest of the battle. Force UTF-8 on the std streams so NO write can ever
    # raise again. Idempotent; errors="replace" is a belt-and-suspenders guard.
    # This is our own process; FoulPlay stays read-only.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass
    # FoulPlay reads PWD-relative data paths in places; make the repo CWD.
    try:
        os.chdir(_REPO_ROOT)
    except OSError:
        pass


def _norm(name: str) -> str:
    return (
        str(name)
        .replace(" ", "")
        .replace("-", "")
        .replace(".", "")
        .replace("'", "")
        .replace("%", "")
        .replace("*", "")
        .replace(":", "")
        .lower()
    )


def _type_str(t: Any) -> str:
    """poke-env ``Move.type`` is a ``PokemonType`` ENUM (not a str) and is
    NOT JSON-serializable — its ``__str__`` is even a debug string. The enum
    NAME is the canonical type spelling (``FIRE`` -> ``"fire"``)."""
    if t is None:
        return "Normal"
    name = getattr(t, "name", None)
    if isinstance(name, str) and name.isupper():
        return name.lower()
    return str(t).title()


class _FakePSClient:
    """Scripted stand-in for FoulPlay's PS websocket client (bootstrap only)."""

    def __init__(self, messages: List[str]):
        self.q = list(messages)
        self.sent: List[tuple] = []

    async def receive_message(self) -> str:
        if not self.q:
            raise RuntimeError("FoulPlay bootstrap: scripted messages exhausted")
        return self.q.pop(0)

    async def send_message(self, room: str, message_list: List[str]) -> None:
        self.sent.append((room, list(message_list)))


class FoulPlayAgent:
    """One FoulPlay-driven brain for ONE battle (create fresh per battle)."""

    decides_from_battle = True

    def __init__(
        self,
        fmt: str = "gen9ou",
        search_time_ms: int = 1500,
        parallelism: int = 2,
        search_threads: int = 2,
        seed: Optional[int] = None,
        isolated: bool = True,
    ):
        self.fmt = fmt
        self.search_time_ms = search_time_ms
        self.parallelism = parallelism
        self.search_threads = search_threads
        self.seed = seed
        # isolated=True -> panic-isolated per-world MCTS (fp_mcts_isolated).
        # isolated=False -> FoulPlay's native async_pick_move (shared pool).
        self.isolated = isolated
        self._st: Optional[Dict[str, Any]] = None
        self.counters: Dict[str, int] = {
            "decides": 0,
            "fallback_first_move": 0,
            "passed": 0,
            "error": 0,
        }
        self.decision_times: List[float] = []
        _ensure_fp_importable()
        self._apply_config()

    # ──────────────────────────────────────────────────────────────────────
    # FoulPlay global config (module-level; set once per process, same values
    # for the life of the yardstick run)
    # ──────────────────────────────────────────────────────────────────────
    def _apply_config(self) -> None:
        from fp.config import FoulPlayConfig, SaveReplay

        FoulPlayConfig.username = "FoulPlayBot"
        FoulPlayConfig.password = None
        FoulPlayConfig.user_id = ""
        FoulPlayConfig.avatar = ""
        FoulPlayConfig.pokemon_format = self.fmt
        FoulPlayConfig.smogon_stats = None
        FoulPlayConfig.search_time_ms = self.search_time_ms
        FoulPlayConfig.parallelism = self.parallelism
        FoulPlayConfig.team_preview_search_time_ms = None
        FoulPlayConfig.team_preview_search_parallelism = None
        FoulPlayConfig.search_threads = self.search_threads
        FoulPlayConfig.run_count = 1
        FoulPlayConfig.team_name = "yardstick"
        FoulPlayConfig.team_list = None
        FoulPlayConfig.user_to_challenge = ""
        FoulPlayConfig.save_replay = SaveReplay.never
        FoulPlayConfig.room_name = ""
        FoulPlayConfig.log_to_file = False

    # ──────────────────────────────────────────────────────────────────────
    # public contract
    # ──────────────────────────────────────────────────────────────────────
    def decide(
        self,
        battle: Any,
        fmt: Optional[str] = None,
        vocabs: Optional[Any] = None,
        side: Optional[str] = None,
    ) -> Optional[Dict]:
        """One decision from the live battle. Never raises.

        The FoulPlay-touching section (config-apply + bootstrap + MCTS
        decision) runs under ``_FOULPLAY_LOCK`` — see its definition for
        the 2026-11-29 parallelism regression this fixes."""
        self.counters["decides"] += 1
        try:
            side = side or "p1"
            with _FOULPLAY_LOCK:
                # Re-apply under the lock: FoulPlayConfig is process-global
                # and S1's search arms (1500ms / 500ms) share the process —
                # the apply must be part of this agent's critical section,
                # not a best-effort in __init__.
                self._apply_config()
                if self._st is None:
                    self._st = self._bootstrap(battle, self.fmt, side)
                st = self._st
                lines = self._replay_lines(battle)
                new_lines = lines[st["consumed"] :]
                st["consumed"] = len(lines)

                t0 = time.time()
                decision = asyncio.run(self._fp_turn(st, new_lines, battle, side))
                self.decision_times.append(time.time() - t0)

            if decision is None:
                self.counters["passed"] += 1
                return None
            act = self._map_decision(st, decision, battle)
            if act is None:
                self.counters["fallback_first_move"] += 1
                act = self._first_legal_move(battle)
            if act is None:
                self.counters["passed"] += 1
            return act
        except Exception as exc:  # noqa: BLE001 — degrade, never kill the battle
            self.counters["error"] += 1
            # exc_info: the FIRST failure of a battle gets a full traceback in
            # the log (Klaus: FoulPlay's error counts matter; a data gap must
            # be diagnosable, not just counted). Later repeats stay one line —
            # the first one already shows where.
            if self.counters["error"] == 1:
                log.warning("FoulPlayAgent.decide failed: %s: %s",
                            type(exc).__name__, exc, exc_info=True)
            else:
                log.warning("FoulPlayAgent.decide failed: %s: %s",
                            type(exc).__name__, exc)
            # Bug-2 diagnostics (2026-11-29): identify WHICH pkmn failed to
            # resolve against the live smogon dataset + what that dataset
            # contains. This is the 'species-sampling crash' signature:
            # opponent pkmn absent from raw_pkmn_sets -> [].get() crash.
            try:
                if self._st is not None:
                    fpb = self._st.get("fp_battle")
                    sm = getattr(self._st.get("mode"), "smogon_sets", None)
                    raw_keys = (sorted(getattr(sm, "raw_pkmn_sets", {}).keys())
                                if sm is not None else [])
                    oppb = getattr(fpb, "opponent", None) if fpb is not None else None
                    active = getattr(oppb, "active", None) if oppb is not None else None
                    reserve = [getattr(p, "name", "?")
                               for p in (getattr(oppb, "reserve", None) or [])]
                    log.warning(
                        "FPP-DEBUG decide-error %s: opp-active=%r "
                        "opp-reserve=%s raw_n=%d raw=%s",
                        type(exc).__name__, getattr(active, "name", None),
                        reserve, len(raw_keys), raw_keys)
            except Exception:  # noqa: BLE001
                pass
            return None

    # ──────────────────────────────────────────────────────────────────────
    # bootstrap (FoulPlay native start_battle, scripted)
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _new_mode(battle_type: Any) -> Any:
        """A FRESH ``BattleMode`` instance for this brain (per-battle state).

        BUG 2 (2026-11-29, the dominant smoke failure — 228/497 decides in
        the 2-server smoke, 45/73 in the instrumented repro): FoulPlay's
        ``fp.modes.BATTLE_MODES`` registry is a PROCESS-GLOBAL singleton,
        and ``StandardBattleMode.start_battle`` RE-INITIALIZES that
        instance's ``team_datasets`` / ``smogon_sets`` from THAT battle's
        roster (wipe + rebuild; ``SmogonSets.initialize`` even keeps the
        OLD filtered dict when the new roster is a subset). Two battles in
        one process therefore destroy each other's datasets BETWEEN lock
        acquisitions: battle B's bootstrap rewrites ``raw_pkmn_sets`` to
        B's species, and battle A's next ``decide()`` then crashes in
        ``move_usage_rates`` (``get_pkmn_by_name_in_dict`` -> ``[]`` ->
        ``[].get()``) on A's opponent. The 2026-11-29 lock (bug 1) only
        serialized concurrent access — it could not stop this interleaving,
        which is why the 1-server run was clean and every >=2-server run
        was not (not seed luck: concurrency count).

        Fix (FoulPlay stays read-only): each brain owns its mode instance,
        hence its datasets. ``battle.mode = self`` in ``start_battle_common``
        routes ALL downstream FoulPlay code (prepare_battles /
        sample_pokemon / move_usage_rates) through this instance; nothing
        in the per-turn path re-fetches the registry (verified: only
        FoulPlay's own CLI entrypoints do). The remaining process-global
        (``FoulPlayConfig``) is still guarded by ``_FOULPLAY_LOCK``.
        """
        from fp.modes import battle_mode
        shared = battle_mode(battle_type)
        return type(shared)()

    def _bootstrap(self, battle: Any, fmt: str, side: str) -> Dict[str, Any]:
        _ensure_fp_importable()
        from fp.battle.state import Battle  # noqa: F401 (import sanity)
        from fp.format_spec import FormatSpec

        fmt_spec = FormatSpec.from_format_string(fmt)
        mode = self._new_mode(fmt_spec.battle_type)

        own_team = list((getattr(battle, "team", None) or {}).values())
        if not own_team:
            raise RuntimeError("FoulPlay bootstrap: battle.team is empty")

        opp_side = "p2" if side == "p1" else "p1"
        opp_preview = self._opponent_preview(battle, opp_side)

        team_dict = self._team_dict(own_team)
        first_request = self._synth_request(battle, side)

        tag = "battle-{}-foulplay-local".replace(" ", "")
        tag = "battle-gen9ou-fplocal01" if fmt == "gen9ou" else f"battle-{fmt}-fplocal01"
        messages = [
            f">{tag}||||FoulPlayBot vs. YardstickOpp",
            f"|player|{opp_side}|YardstickOpp|5",
            "|clearpoke\n" + "\n".join(f"|poke|{opp_side}|{p}" for p in opp_preview)
            if opp_preview
            else "|clearpoke",
            "|request|" + json.dumps(first_request),
        ]
        fake = _FakePSClient(messages)

        # FoulPlay native flow: datasets (network, cached) + MCTS lead pick.
        battle_obj = asyncio.run(
            mode.start_battle(fake, fmt, team_dict)
        )
        # Bug-2 diagnostics (2026-11-29): what did FoulPlay actually see at
        # bootstrap? If the opponent preview is incomplete, its smogon
        # dataset is missing species and every later decide() on that battle
        # crashes in move_usage_rates. Grep FPP-DEBUG in the run log.
        try:
            sm = mode.smogon_sets
            raw_keys = sorted(getattr(sm, "raw_pkmn_sets", {}).keys())
            oppb = battle_obj.opponent
            log.warning(
                "FPP-DEBUG bootstrap: preview_n=%d preview=%s opp_reserve=%s "
                "user_reserve=%s raw_n=%d raw=%s",
                len(opp_preview), opp_preview,
                [getattr(p, "name", "?") for p in (oppb.reserve or [])],
                [getattr(p, "name", "?") for p in (battle_obj.user.reserve or [])],
                len(raw_keys), raw_keys)
        except Exception:  # noqa: BLE001
            pass

        lead_species = self._capture_lead(fake, own_team)
        return {
            "fp_battle": battle_obj,
            "mode": mode,
            "side": side,
            "consumed": 0,
            "lead": lead_species,
        }

    def _capture_lead(self, fake: _FakePSClient, own_team: List[Any]) -> Optional[str]:
        """Recover FoulPlay's MCTS lead choice from the /team command it sent."""
        for _room, msgs in fake.sent:
            for m in msgs:
                if isinstance(m, str) and m.startswith("/team "):
                    digits = m.split(" ", 1)[1].split("|")[0]
                    if digits and digits[0].isdigit():
                        idx = int(digits[0])
                        if 1 <= idx <= len(own_team):
                            mon = own_team[idx - 1]
                            sp = getattr(mon, "base_species", None) or getattr(mon, "species", None)
                            return sp
        return None

    # ──────────────────────────────────────────────────────────────────────
    # one async turn: pipe REAL protocol lines -> MCTS pick
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _replay_lines(battle: Any) -> List[str]:
        """The raw protocol log as STRINGS.

        poke-env stores ``Battle._replay_data`` as ``List[List[str]]`` (split
        messages appended in ``parse_message``) — the first adapter draft
        filtered ``isinstance(ln, str)`` and therefore saw ZERO lines (the
        2026-11-28 smoke failure: FoulPlay's actives stayed None). Accept
        both shapes for robustness.
        """
        out: List[str] = []
        for entry in (getattr(battle, "_replay_data", None) or []):
            if isinstance(entry, str):
                line = entry
            elif isinstance(entry, (list, tuple)):
                line = "|".join(str(part) for part in entry)
            else:
                continue
            if line.strip():
                out.append(line)
        return out

    @staticmethod
    def _is_request(line: str) -> bool:
        parts = line.split("|", 2)
        return len(parts) >= 2 and parts[1].strip() == "request"

    async def _fp_turn(
        self, st: Dict[str, Any], new_lines: List[str], battle: Any, side: str
    ) -> Optional[str]:
        from fp.battle.protocol import async_update_battle, process_battle_updates
        from fp.modes.base import async_pick_move

        fp_battle = st["fp_battle"]

        request_seen = False
        for ln in new_lines:
            if self._is_request(ln):
                request_seen = True
            # FoulPlay's update_battle ACCUMULATES non-request lines into
            # battle.msg_list and only APPLIES them (process_battle_updates)
            # when a |request| line is processed — its native sync point. A
            # batch that ends BEFORE the request (e.g. the battle-start batch,
            # which ends at the lead switch-in) leaves the |switch|/|move|/
            # |-damage| lines unapplied -> user.active stays None and
            # async_pick_move crashes in update_from_request_json.
            await async_update_battle(fp_battle, ln)

        if not request_seen:
            # Flush the accumulated lines now (update_battle would only have
            # done it on a |request|, which this batch did not contain).
            # process_battle_updates clears fp_battle.msg_list only on SUCCESS;
            # on a FoulPlay data gap (e.g. an unmodelled forme such as
            # Slowking-Galar -> KeyError) it leaves the partially-applied list
            # in place, so the next decision would RE-apply those lines and
            # double-count damage/switches. Clear it regardless: dropping the
            # unapplied tail is the safer degrade (FoulPlay read-only).
            try:
                process_battle_updates(fp_battle)
            except Exception as exc:  # noqa: BLE001 — degrade, never kill
                log.warning("FoulPlay process_battle_updates failed: %s: %s",
                            type(exc).__name__, exc)
            try:
                fp_battle.msg_list.clear()
            except Exception:  # noqa: BLE001
                pass

        # LEAD-PICK (the first decision): our own lead has not switched in yet
        # (user.active is None), so play the lead we pre-picked in bootstrap
        # (FoulPlay's native team-preview MCTS, captured from its /team cmd).
        # poke-env's in_team_preview flag is unreliable here — it reads False
        # even at the lead-pick moment — so we key off user.active instead.
        if fp_battle.user.active is None and st.get("lead") is not None:
            return f"switch {st['lead']}"

        if not request_seen:
            # Move-pick but the log had no request line yet: synthesize one
            # from the LIVE battle (legality / HP / flags from poke-env).
            rq = self._synth_request(battle, side)
            fp_battle.request_json = rq
            fp_battle.rqid = rq["rqid"]
            fp_battle.force_switch = bool(getattr(battle, "force_switch", False))
            fp_battle.wait = bool(getattr(battle, "wait", False))
        # else: FoulPlay's native `request` handler already set request_json /
        # rqid / force_switch / wait from the REAL server request JSON.

        if getattr(self, "isolated", True):
            # panic-isolated per-world MCTS (each world in its own subprocess),
            # so a rare poke_engine Rust panic drops ONE world, not the decision.
            from fitness.fp_mcts_isolated import isolated_pick_move
            move = isolated_pick_move(fp_battle, search_threads=self.search_threads)
        else:
            move = await async_pick_move(fp_battle)
        if isinstance(move, list):
            move = move[0] if move else None
        return move

    # ──────────────────────────────────────────────────────────────────────
    # live-battle -> FoulPlay data synthesis
    # ──────────────────────────────────────────────────────────────────────
    def _opponent_preview(self, battle: Any, opp_side: str) -> List[str]:
        """Opponent preview species (display names), best effort."""
        # 1) poke-env's tracked preview
        try:
            opp_preview = getattr(battle, "teampreview_opponent_team", None)
            if opp_preview:
                out = []
                for mon in opp_preview.values() if hasattr(opp_preview, "values") else opp_preview:
                    sp = getattr(mon, "base_species", None) or getattr(mon, "species", None) or str(mon)
                    out.append(sp)
                if out:
                    return out
        except Exception:  # noqa: BLE001
            pass
        # 2) |poke| lines from the room log (List[List[str]] -> strings)
        out: List[str] = []
        try:
            for ln in self._replay_lines(battle):
                parts = ln.split("|")
                if len(parts) >= 4 and parts[1] == "poke" and parts[2] == opp_side:
                    sp = parts[3].strip()
                    if sp and sp not in out:
                        out.append(sp)
        except Exception:  # noqa: BLE001
            pass
        return out

    def _team_dict(self, own_team: List[Any]) -> List[Dict]:
        evs = {"hp": 0, "atk": 252, "def": 0, "spa": 252, "spd": 0, "spe": 4}
        out = []
        for mon in own_team:
            sp = getattr(mon, "base_species", None) or getattr(mon, "species", None) or "pikachu"
            moves = []
            try:
                moves = [m.name for m in list((getattr(mon, "moves", {}) or {}).values())[:4]]
            except Exception:  # noqa: BLE001
                moves = []
            nature = getattr(mon, "nature", None)
            mon_evs = getattr(mon, "evs", None)
            evs_d = dict(evs)
            if isinstance(mon_evs, dict):
                for k in ("hp", "atk", "def", "spa", "spd", "spe"):
                    try:
                        evs_d[k] = int(mon_evs.get(k, evs_d.get(k, 0)) or 0)
                    except (TypeError, ValueError):
                        pass
            out.append(
                {
                    "species": sp,
                    "item": getattr(mon, "item", None) or "",
                    "ability": getattr(mon, "ability", None) or "",
                    "moves": moves,
                    "nature": nature or "serious",
                    "evs": evs_d,
                }
            )
        return out

    def _synth_request(self, battle: Any, side: str) -> Dict:
        """A request JSON in the shape FoulPlay's `request` handler expects,
        built from the LIVE poke-env battle (our seat)."""
        team = list((getattr(battle, "team", None) or {}).values())
        active = getattr(battle, "active_pokemon", None)
        side_pokemon = []
        for i, mon in enumerate(team):
            sp = getattr(mon, "base_species", None) or getattr(mon, "species", None) or f"pkmn{i}"
            hp = int(getattr(mon, "current_hp", 0) or 0)
            max_hp = int(getattr(mon, "max_hp", 0) or 0) or max(hp, 1)
            moves = []
            try:
                moves = [m.name for m in list((getattr(mon, "moves", {}) or {}).values())[:4]]
            except Exception:  # noqa: BLE001
                moves = []
            stats: Dict[str, int] = {}
            try:
                st = getattr(mon, "stats", None)
                if st:
                    for k in ("atk", "def", "spa", "spd", "spe"):
                        v = st.get(k) if hasattr(st, "get") else getattr(st, k, None)
                        if v:
                            stats[k] = int(v)
            except Exception:  # noqa: BLE001
                pass
            side_pokemon.append(
                {
                    "ident": f"{side}{chr(97 + i)}: {sp}",
                    "details": sp,
                    "active": mon is active,
                    "baseAbility": getattr(mon, "ability", None) or "",
                    "ability": getattr(mon, "ability", None) or "",
                    "item": getattr(mon, "item", None) or "",
                    "condition": f"{max(hp, 1)}/{max_hp}",
                    "maxhp": max_hp,
                    "stats": stats,
                    "moves": moves,
                }
            )

        active_moves = []
        try:
            avail = list(getattr(battle, "available_moves", None) or [])
            for m in avail:
                mid = getattr(m, "id", None) or str(m).lower().replace(" ", "")
                active_moves.append(
                    {
                        "move": getattr(m, "name", mid.title()),
                        "id": mid,
                        "pp": 16,
                        "maxpp": 16,
                        "type": _type_str(getattr(m, "type", None)),
                        "disabled": False,
                    }
                )
        except Exception:  # noqa: BLE001
            active_moves = []
        if not active_moves and active is not None:
            try:
                for m in list((getattr(active, "moves", {}) or {}).values())[:4]:
                    mid = getattr(m, "id", None) or str(getattr(m, "name", "")).lower().replace(" ", "")
                    active_moves.append(
                        {"move": getattr(m, "name", mid.title()), "id": mid,
                         "pp": 16, "maxpp": 16,
                         "type": _type_str(getattr(m, "type", None)),
                         "disabled": False})
            except Exception:  # noqa: BLE001
                pass

        return {
            "rqid": f"fp-{abs(hash((side, id(battle)))) % 10**8}",
            "active": [
                {
                    "id": "active0",
                    "moves": active_moves,
                    "trapped": bool(getattr(battle, "trapped", False)),
                    "maybeTrapped": bool(getattr(battle, "maybe_trapped", False)),
                    "mustSubstitute": False,
                }
            ],
            "side": {"id": side, "name": "FoulPlayBot", "pokemon": side_pokemon},
        }

    # ──────────────────────────────────────────────────────────────────────
    # decision mapping
    # ──────────────────────────────────────────────────────────────────────
    def _first_legal_move(self, battle: Any) -> Optional[Dict]:
        try:
            avail = list(getattr(battle, "available_moves", None) or [])
            if avail:
                m = avail[0]
                mid = getattr(m, "id", None)
                if mid:
                    return {"kind": "move", "move": mid}
            active = getattr(battle, "active_pokemon", None)
            if active is not None:
                for m in list((getattr(active, "moves", {}) or {}).values())[:4]:
                    mid = getattr(m, "id", None)
                    if mid:
                        return {"kind": "move", "move": mid}
        except Exception:  # noqa: BLE001
            pass
        return None

    def _map_decision(self, st: Dict[str, Any], decision: str,
                      battle: Any) -> Optional[Dict]:
        """Map FoulPlay's REAL wire format (``fp.modes.base.format_decision``)
        to our action dicts:

          ``/choose move flamethrower``            -> {"kind":"move", ...}
          ``/choose move flamethrower terastallize`` -> {"kind":"tera", ...}
          ``/switch 3``                            -> switch (1-based index
                                                      into FoulPlay's OWN
                                                      reserve order)

        The raw search strings (``move X`` / ``switch <name>`` / ``move X-tera``)
        are accepted defensively in case a FoulPlay version emits them."""
        d = decision.strip()
        # ── the real format_decision output ──
        if d.startswith("/choose move "):
            rest = d[len("/choose move "):].strip()
            tera = rest.endswith(" terastallize")
            if tera:
                rest = rest[: -len(" terastallize")].strip()
            # gen9 has no mega/z in OU; strip defensively if present
            for suffix in (" mega", " zmove"):
                if rest.endswith(suffix):
                    rest = rest[: -len(suffix)].strip()
            if not rest:
                return None
            return {"kind": "tera" if tera else "move", "move": rest}
        if d.startswith("/switch "):
            return self._switch_action_index(st, d[len("/switch "):].strip(),
                                             battle)
        # ── defensive: raw search strings ──
        if d.startswith("move "):
            rest = d[len("move "):]
            tera = rest.endswith("-tera")
            mid = rest[: -len("-tera")] if tera else rest
            if not mid:
                return None
            return {"kind": "tera" if tera else "move", "move": mid}
        if d.startswith("switch "):
            target = d[len("switch "):].strip()
            if target.isdigit():
                return self._switch_action_index(st, target, battle)
            return self._switch_action_name(target, battle)
        if d in ("terastallize", "tera", "/terastallize"):
            act = self._first_legal_move(battle)
            if act is None:
                return None
            return {"kind": "tera", "move": act["move"]}
        if d.startswith("item ") or d.startswith("ability "):
            # yardstick v0: items/abilities are not exercised; fall back
            return self._first_legal_move(battle)
        return None

    def _switch_action_name(self, target: str, battle: Any) -> Optional[Dict]:
        t = _norm(target)
        try:
            for mon in (getattr(battle, "team", None) or {}).values():
                sp = getattr(mon, "base_species", None) or getattr(mon, "species", None)
                if sp and _norm(sp) == t:
                    return {"kind": "switch", "species": sp}
        except Exception:  # noqa: BLE001
            pass
        return None

    def _switch_action_index(self, st: Dict[str, Any], idx_s: str,
                             battle: Any) -> Optional[Dict]:
        """``/switch N`` — N is the STABLE 1-based position in the ORIGINAL
        team order. ``fp.battle.state`` sets ``pkmn.index = index + 1`` over
        the request team list (the active IS included in that count). That is
        the same order our ``battle.team`` uses — NOT the position in the
        current ``user.reserve`` list (which diverges after switches/faints).

        2026-11-30 bug (the yardstick's ``fallback_first_move`` source): the
        old code indexed FoulPlay's current ``user.reserve`` list, so once the
        reserve order differed from team order it picked the WRONG member, and
        the forme name it got (``landorustherian`` / ``deoxysspeed``) then
        failed to match our base-form team (``landorus`` / ``deoxys``) ->
        ``None`` -> first-legal fallback. Resolving via OUR team (original
        order, our own base-form name) fixes both the wrong-member and the
        forme mismatch at once.
        """
        try:
            idx = int(idx_s)
        except (TypeError, ValueError):
            return None
        # 1) OUR team, original order == FoulPlay's index order; use OUR name
        #    (base form) so no forme mismatch can occur.
        team = list((getattr(battle, "team", None) or {}).values())
        if 1 <= idx <= len(team):
            mon = team[idx - 1]
            name = (getattr(mon, "base_species", None)
                    or getattr(mon, "species", None))
            if name:
                act = self._switch_action_name(name, battle)
                if act is not None:
                    return act
        # 2) Defensive: the FoulPlay reserve member carrying this index (by
        #    its stable .index, not list position), name-matched.
        try:
            fpb = st.get("fp_battle")
            for p in (getattr(getattr(fpb, "user", None),
                              "reserve", None) or []):
                if getattr(p, "index", None) == idx:
                    name = getattr(p, "name", None)
                    if name:
                        act = self._switch_action_name(name, battle)
                        if act is not None:
                            return act
        except Exception:  # noqa: BLE001
            pass
        return None
