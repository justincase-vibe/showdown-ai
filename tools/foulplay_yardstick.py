"""S1 — FoulPlay as the local yardstick (plan v2, Track S / CP3).

Runs the EXTERNAL FoulPlay MCTS engine (``foul-play/``, read-only) as the
``decides_from_battle`` OPPONENT BRAIN against our own brains
(heuristic / strategy / r80) on BOTH seats, through the ONE shared battle
loop (``gui.m1_gate_main.run_eval_battles`` — no second implementation).

Contract (plan S1):
  * FoulPlay vs {heuristic, strategy, r80}, n >= 200 per pair at the
    MEASUREMENT stage (the smoke uses small n; same runner, ``--n-per-pair``);
  * BOTH seats (FoulPlay p1 and p2);
  * report W/L/D + n + Wilson 95% (the FIXED math in ``tools.gate_eval``),
    per-decision time, crashes, fallback counters, end reasons, per-bot
    Tera usage (Klaus review 2026-11-29);
  * negatives reported equally (a pair FoulPlay loses is data too).

Arms (Klaus review 2026-11-29: "Add sampled r80 and a second FoulPlay
search setting (for example 500 ms) to see how much search matters."):
  * ``--search-ms-list 1500,500`` — each search budget is its OWN arm;
  * ``--modes greedy,sampled`` — ``sampled`` only applies to NET opponents
    (r80); deterministic opponents (heuristic / strategy) skip the sampled
    arm (their policy has no sampling — sampled would equal greedy and
    waste the budget). Each arm gets a disjoint 100k seed block.

CPU rule (plan §0): NO run estimated > 30 min without an APPROVAL file.
The runner estimates wall time from ``--est-battle-s`` and refuses to start
past the bar unless ``--approval-file`` exists (create it when you approve)
or ``--allow-long`` is given (explicit override, recorded in result.json).

Usage (smoke, ~10-25 min):
    python -m tools.foulplay_yardstick \
        --opps heuristic,strategy,r80 \
        --ckpt runs/20261123T195442Z/checkpoints/m1gate_round80.pt \
        --n-per-pair 2 --seats both \
        --servers 1 --per-server 1 --port-base 49970 \
        --out runs/foulplay_smoke

Usage (measurement, ~hours; create APPROVAL.txt first or pass --allow-long):
    python -m tools.foulplay_yardstick \
        --opps heuristic,strategy,r80 \
        --ckpt runs/20261123T195442Z/checkpoints/m1gate_round80.pt \
        --n-per-pair 200 --seats both \
        --search-ms-list 1500,500 --modes greedy,sampled \
        --servers 8 --per-server 1 --port-base 49970 \
        --device cuda \
        --out runs/foulplay_yardstick
  (= 16 arms: heuristic/strategy x 2 seats x 2 search settings, plus r80 x
    2 seats x 2 settings x 2 modes — the sampled heuristic/strategy arms
    are skipped as no-ops.)

Seeds: each ARM gets a disjoint 100k seed block in the 5_000_000+ space
(disjoint from training 0+, m1-eval 1M+, gate 2M+ spaces).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAIR_SECONDS_BAR = 1800  # 30 min (plan §0 CPU rule)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _foulplay_reference(fmt: str, search_ms: int, parallelism: int,
                        threads: int, registry: List[Any], isolated: bool = True) -> Any:
    """FoulPlay as a pool Reference (fresh brain per battle; the registry
    collects the agents so the runner can report per-decision time + the
    C5-style counters AFTER each pair's battles drain).

    isolated=True (default) -> panic-isolated per-world MCTS (each sampled
    world in its own subprocess), so the rare poke_engine Rust panic drops ONE
    world, not the whole decision. isolated=False -> FoulPlay's native shared
    ProcessPool (reproduces the old degradation)."""
    from fitness.ladder import Reference
    from fitness.foulplay_agent import FoulPlayAgent

    lock = threading.Lock()

    def make_agent(seed: Optional[int] = None) -> Any:
        a = FoulPlayAgent(fmt=fmt, search_time_ms=search_ms,
                          parallelism=parallelism, search_threads=threads,
                          seed=seed, isolated=isolated)
        with lock:
            registry.append(a)
        return a

    return Reference(
        name="foulplay", make_agent=make_agent, weight=1.0,
        description=(f"EXTERNAL FoulPlay MCTS (read-only) "
                     f"search={search_ms}ms x {parallelism} worlds "
                     f"x {threads} threads"))


def _opponent_reference(name: str, fmt: str, vocabs: Any, device: str,
                        ckpt: Optional[Path]) -> Any:
    """heuristic/strategy/... from the M1 pool; r80 = the frozen snapshot."""
    from fitness.m1_pool import build_m1_pool, snapshot_reference

    if name == "r80":
        if not ckpt or not Path(ckpt).is_file():
            raise SystemExit(
                "FATAL: --opps includes 'r80' but --ckpt is missing or not a "
                f"file (got {ckpt!r})")
        return snapshot_reference(str(ckpt), vocabs, device=device, name="r80")

    pool = build_m1_pool(fmt=fmt, vocabs=vocabs, device=device)
    if name not in pool:
        raise SystemExit(f"FATAL: opponent {name!r} not in the M1 pool "
                         f"(have {pool.names()}; or 'r80' with --ckpt)")
    return pool.get(name)


def _expand_arms(opps: List[str], seats: List[str], ms_list: List[int],
                 modes: List[str], net_opps: set) -> List[tuple]:
    """Pure arm expansion (unit-testable without pools or servers).

    arm = (opp, fp_seat, search_ms, mode). ``sampled`` is only meaningful
    for NET opponents (a stochastic policy exists to sample from); for
    deterministic opponents it is a no-op and is SKIPPED so the budget is
    not wasted (Klaus review 2026-11-29: sampled r80 + a 2nd FoulPlay
    search setting).
    """
    arms: List[tuple] = []
    for fp_seat in seats:
        for opp in opps:
            for ms in ms_list:
                for mode in modes:
                    if mode == "sampled" and opp not in net_opps:
                        continue
                    arms.append((opp, fp_seat, ms, mode))
    return arms


def _foulplay_pins() -> Dict[str, Any]:
    """Version pins for result.json (Klaus review 2026-11-29: "Pin
    FoulPlay's commit hash, the poke_engine version and the Smogon dataset
    date in result.json. foul-play/ is gitignored, and the second PC needs
    the same version.") — plus the license fact, which was still OPEN.
    """
    import datetime
    import importlib.metadata
    import subprocess

    def _git(repo: str, *args: str) -> Optional[str]:
        try:
            out = subprocess.run(
                ["git", "-C", repo, *args],
                capture_output=True, text=True, timeout=10)
            return out.stdout.strip() or None
        except Exception:  # noqa: BLE001 — a pin failure must not kill the run
            return None

    fp_dir = str(ROOT / "foul-play")
    pins: Dict[str, Any] = {
        "foulplay_commit": _git(fp_dir, "rev-parse", "HEAD"),
        "foulplay_commit_short": _git(fp_dir, "rev-parse", "--short", "HEAD"),
        "foulplay_commit_subject": _git(fp_dir, "log", "-1", "--format=%s"),
        "foulplay_commit_date": _git(fp_dir, "log", "-1", "--format=%cI"),
        "our_commit": _git(str(ROOT), "rev-parse", "HEAD"),
    }
    # License check (Klaus S1, was OPEN): identify, don't guess.
    try:
        lic = (ROOT / "foul-play" / "LICENSE").read_text(
            encoding="utf-8", errors="replace")[:600]
        if "GNU GENERAL PUBLIC LICENSE" in lic and "Version 3" in lic:
            pins["foulplay_license"] = "GPL-3.0 (copyleft; fine for internal"
            pins["foulplay_license_note"] = (
                "benchmarking; distribution of a combined product would"
                " trigger GPLv3 obligations")
        else:
            pins["foulplay_license"] = "present-but-unrecognised"
    except OSError:
        pins["foulplay_license"] = "unreadable"
    # poke-env has no __version__; read pip metadata ("poke-env" dist name).
    for dist in ("poke-env", "poke_engine"):
        try:
            pins["poke_env_version"] = importlib.metadata.version(dist)
            break
        except importlib.metadata.PackageNotFoundError:
            pins["poke_env_version"] = "unknown"
    # Smogon dataset date: the clone's data dir is the dataset's local
    # footprint — newest file mtime = when THIS copy's data landed; the
    # clone HEAD (a "Data update from smogon/pokemon-showdown" commit) is
    # the upstream data revision. Together they pin the data for PC parity.
    data_dir = ROOT / "foul-play" / "fp" / "data"
    try:
        mt = [p.stat().st_mtime for p in data_dir.rglob("*") if p.is_file()]
        pins["smogon_data_newest_file"] = (
            datetime.datetime.fromtimestamp(max(mt)).strftime("%Y-%m-%d %H:%M:%S")
            if mt else None)
    except OSError:
        pins["smogon_data_newest_file"] = None
    return pins


def _fp_stats_from(registry: List[Any], mark: int) -> Dict[str, Any]:
    """Aggregate the FoulPlay agents created since ``mark`` (one pair's
    battles): per-decision time + fallback counters (the C5 report)."""
    agents = registry[mark:]
    times = [t for a in agents for t in a.decision_times]
    counters: Dict[str, int] = {}
    for a in agents:
        for k, v in a.counters.items():
            counters[k] = counters.get(k, 0) + int(v)
    out = {
        "agents": len(agents),
        "decisions": len(times),
        "decide_ms_median": round(statistics.median(times) * 1000, 1)
        if times else None,
        "decide_ms_p90": (round(sorted(times)[int(0.9 * (len(times) - 1))]
                                * 1000, 1) if times else None),
        "decide_ms_max": round(max(times) * 1000, 1) if times else None,
        "counters": counters,
    }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.foulplay_yardstick")
    ap.add_argument("--opps", default="heuristic,strategy,r80",
                    help="comma list; M1 pool names or 'r80' (needs --ckpt)")
    ap.add_argument("--ckpt", default=None,
                    help="r80 snapshot checkpoint (project-root relative)")
    ap.add_argument("--n-per-pair", type=int, default=1)
    ap.add_argument("--seats", default="both", choices=["both", "p1", "p2"],
                    help="FoulPlay's seat(s); the opponent takes the other")
    ap.add_argument("--search-ms-list", default="1500",
                    help="comma list of FoulPlay per-world search budgets "
                         "(ms); each budget is its own arm (Klaus review "
                         "2026-11-29: a second ~500ms setting shows how "
                         "much search matters)")
    ap.add_argument("--modes", default="greedy",
                    help="comma list: greedy,sampled. sampled only applies "
                         "to NET opponents (r80); deterministic opponents "
                         "skip it (Klaus review 2026-11-29: sampled r80)")
    ap.add_argument("--parallelism", type=int, default=2,
                    help="FoulPlay sampled worlds per decision")
    ap.add_argument("--threads", type=int, default=2,
                    help="poke-engine MCTS threads per world")
    ap.add_argument("--no-isolated", action="store_true",
                    help="DISABLE panic-isolated per-world MCTS (use FoulPlay's "
                         "native shared pool). Default is isolated=True, so a "
                         "rare poke_engine Rust panic drops ONE world, not the "
                         "whole decision.")
    ap.add_argument("--servers", type=int, default=1)
    ap.add_argument("--per-server", type=int, default=1)
    ap.add_argument("--port-base", type=int, default=49970)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--device", default="cuda",
                    help="net side (r80) device; FoulPlay is always CPU")
    ap.add_argument("--est-battle-s", type=float, default=240.0,
                    help="wall-seconds estimate per battle (30 min rule)")
    ap.add_argument("--approval-file", default=str(ROOT / "APPROVAL.txt"),
                    help="must EXIST when the estimate exceeds the 30-min bar")
    ap.add_argument("--allow-long", action="store_true",
                    help="explicit override of the 30-min rule (recorded)")
    ap.add_argument("--out", default=None,
                    help="result dir (default: runs/foulplay_<ts>)")
    args = ap.parse_args(argv)

    if args.n_per_pair <= 0:
        print("FATAL: --n-per-pair must be > 0")
        return 1
    opps = [o.strip() for o in args.opps.split(",") if o.strip()]
    if not opps:
        print("FATAL: empty --opps")
        return 1
    seats = ["p1", "p2"] if args.seats == "both" else [args.seats]
    try:
        ms_list = [int(x) for x in args.search_ms_list.split(",") if x.strip()]
    except ValueError:
        print("FATAL: --search-ms-list must be ints (ms)")
        return 1
    if not ms_list or any(ms <= 0 for ms in ms_list):
        print("FATAL: --search-ms-list must be positive ints (ms)")
        return 1
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if any(m not in ("greedy", "sampled") for m in modes):
        print("FATAL: --modes must be greedy,sampled")
        return 1

    out_dir = Path(args.out) if args.out else (
        ROOT / "runs" / f"foulplay_{time.strftime('%Y%m%dT%H%M%SZ')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── GPU guard (loud, before anything heavy) ──────────────────────────
    if args.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            print("FATAL: device='cuda' requested but "
                  "torch.cuda.is_available() is False")
            return 1
        _log(f"CUDA available: {torch.cuda.get_device_name(0)}")
    # FoulPlay imports must be clean BEFORE the pools boot (fails loud now).
    from fitness.foulplay_agent import FoulPlayAgent  # noqa: F401
    import poke_engine  # noqa: F401 — poke-engine import smoke (SAC hazard)
    _log("FoulPlay adapter + poke-engine import OK")

    t0 = time.time()
    from net.vocab_db import build_vocabs
    vocabs = build_vocabs()

    # Opponent refs: build ONCE per opp (stateless factories; reused across
    # the arms). The probe also decides whether a 'sampled' arm makes sense:
    # only NET opponents (PokeAgent) have a stochastic policy — a ctx brain
    # or the rule heuristic has none, so sampled would equal greedy.
    from net.agent import PokeAgent
    opp_refs: Dict[str, Any] = {}
    net_opps: set = set()
    for opp in opps:
        opp_refs[opp] = _opponent_reference(
            opp, args.format, vocabs, args.device,
            Path(args.ckpt) if args.ckpt else None)
        probe = opp_refs[opp].make_agent(seed=0)
        if isinstance(probe, PokeAgent):
            net_opps.add(opp)

    arms = _expand_arms(opps, seats, ms_list, modes, net_opps)
    n_skipped = (len(seats) * len(opps) * len(ms_list) * len(modes)
                 - len(arms))
    if n_skipped:
        _log(f"    {n_skipped} arm(s) skipped: 'sampled' on a deterministic "
             f"policy is a no-op (sampled == greedy)")
    if not arms:
        print("FATAL: no arms left (all sampled arms skipped?)")
        return 1
    est_seconds = len(arms) * args.n_per_pair * args.est_battle_s \
        + len(arms) * 30  # + pool boot per arm
    long_run = est_seconds > PAIR_SECONDS_BAR
    approved = long_run and (args.allow_long or
                             Path(args.approval_file).is_file())
    if long_run and not approved:
        # NOTE: keep this message cp1252-safe — the Windows console stdout is
        # cp1252 and a '≈' here used to crash the FATAL path with
        # UnicodeEncodeError instead of printing the message (2026-11-29).
        print(f"FATAL (plan §0 CPU rule): {len(arms)} arms ~ "
              f"{est_seconds / 60:.0f} min exceeds the 30-min bar. Create "
              f"{args.approval_file} to approve, or pass --allow-long, or "
              f"shrink --n-per-pair/--seats/--search-ms-list/--modes.")
        return 1

    registry: List[Any] = []
    from gui.m1_gate_main import run_eval_battles

    results: Dict[str, Any] = {
        "task": "S1 foulplay yardstick",
        "format": args.format,
        "device": args.device,
        "n_per_pair": args.n_per_pair,
        "seats": seats,
        "opps": opps,
        "foulplay": {
            "search_ms_list": ms_list,
            "modes": modes,
            "parallelism": args.parallelism,
            "threads": args.threads,
            "isolated_mcts": not args.no_isolated,
            "repo": "foul-play/ (read-only, external)",
            "pins": _foulplay_pins(),
        },
        "est_battle_s": args.est_battle_s,
        "est_wall_s": round(est_seconds, 1),
        "approval": ("allow_long" if args.allow_long else
                     ("approval_file" if long_run else "under_bar")),
        "arms": [f"{o}|{s}|{m}ms|{d}" for (o, s, m, d) in arms],
        "pairs": {},
    }

    exit_ok = True
    for arm_idx, (opp, fp_seat, ms, mode) in enumerate(arms):
        opp_ref = opp_refs[opp]
        # Per-arm FoulPlay ref: the search budget is an ARM property now.
        # (FoulPlayConfig is module-global but set per agent at creation;
        # arms run sequentially, so no cross-arm bleed.)
        fp_ref = _foulplay_reference(args.format, ms,
                                     args.parallelism, args.threads, registry,
                                     isolated=not args.no_isolated)
        my_side = "p2" if fp_seat == "p1" else "p1"  # subject seat = the other
        seed_base = 5_000_000 + arm_idx * 100_000
        label = (f"fp{fp_seat}_{ms}ms_vs_{opp}"
                 + ("_sampled" if mode == "sampled" else ""))
        mark = len(registry)
        _log(f"=== {label}: FoulPlay({fp_seat}, {ms}ms) vs {opp}({my_side}, "
             f"{mode}) — {args.n_per_pair} battles ===")
        try:
            row = run_eval_battles(
                None, fp_ref, args.format, vocabs, args.device,
                args.n_per_pair, args.max_steps,
                args.servers, args.per_server, args.port_base,
                seed_base=seed_base, deterministic=(mode == "greedy"),
                label=label, my_ref=opp_ref, my_side=my_side)
        except Exception as exc:  # noqa: BLE001 — record + keep going
            print(f"FATAL in {label}: {type(exc).__name__}: {exc}",
                  flush=True)
            results["pairs"][label] = {"error": str(exc)}
            exit_ok = False
            continue

        # row is SUBJECT-POV (a1_won = subject win): FoulPlay's W/L is the
        # MIRROR. Crashes/draws are shared.
        w = int(row.get("eval_l", 0))
        l = int(row.get("eval_w", 0))
        d = int(row.get("eval_d", 0))
        n = w + l + d
        crashed = int(row.get("eval_crashed", 0))
        entry: Dict[str, Any] = {
            "foulplay_seat": fp_seat,
            "opponent": opp,
            "opponent_seat": my_side,
            "mode": mode,
            "search_ms": ms,
            "n": n,
            # S1 observability (Klaus review 2026-11-29): how the battles
            # ended + per-bot Tera usage (subject-POV: my_* = OUR bot,
            # opp_* = FoulPlay).
            "end_reasons": dict(row.get("end_reasons", {})),
            "our_bot_tera_actions": int(row.get("my_tera_actions", 0)),
            "foulplay_tera_actions": int(row.get("opp_tera_actions", 0)),
            "foulplay": {"w": w, "l": l, "d": d,
                         "wr": (w / n) if n else None},
            "opponent": {"w": int(row.get("eval_w", 0)),
                         "l": int(row.get("eval_l", 0)),
                         "d": d,
                         "wr": (int(row.get("eval_w", 0)) / n) if n else None},
            "crashed": crashed,
            "subject_row": {k: row[k] for k in row if k.startswith("eval_")},
            "foulplay_stats": _fp_stats_from(registry, mark),
            "seed_base": seed_base,
        }
        if n:
            from tools.gate_eval import wilson_lower, wilson_upper
            entry["foulplay"]["wilson95"] = [round(wilson_lower(w, n), 4),
                                             round(wilson_upper(w, n), 4)]
            entry["opponent"]["wilson95"] = [
                round(wilson_lower(int(row.get("eval_w", 0)), n), 4),
                round(wilson_upper(int(row.get("eval_w", 0)), n), 4)]
        results["pairs"][label] = entry
        stats = entry["foulplay_stats"]
        _log(f"    FoulPlay {w}W/{l}L/{d}D (wr={entry['foulplay']['wr']:.3f}) "
             f"crashed={crashed} decides={stats['decisions']} "
             f"median={stats['decide_ms_median']}ms "
             f"end={entry['end_reasons']} "
             f"tera us/fp={entry['our_bot_tera_actions']}/"
             f"{entry['foulplay_tera_actions']} "
             f"counters={stats['counters']}")

    results["wall_s"] = round(time.time() - t0, 1)
    results["completed_ok"] = exit_ok
    (out_dir / "result.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    # ── report ────────────────────────────────────────────────────────────
    print()
    print("=" * 100)
    print(f"{'arm':<26} {'FP seat':<7} {'W/L/D':<12} {'wr':>6} "
          f"{'95% CI':<16} {'crashed':>8} {'decides':>8} {'med ms':>8} "
          f"{'tera us/fp':>12}")
    print("-" * 100)
    for label, e in results["pairs"].items():
        if "error" in e:
            print(f"{label:<26} ERROR: {e['error']}")
            continue
        f = e["foulplay"]
        ci = f.get("wilson95")
        ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "-"
        st = e["foulplay_stats"]
        print(f"{label:<26} {e['foulplay_seat']:<7} "
              f"{f['w']}/{f['l']}/{f['d']:<7} "
              f"{(f['wr'] if f['wr'] is not None else float('nan')):>6.3f} "
              f"{ci_s:<16} {e['crashed']:>8} {st['decisions']:>8} "
              f"{str(st['decide_ms_median']):>8} "
              f"{str(e.get('our_bot_tera_actions', 0)) + '/' + str(e.get('foulplay_tera_actions', 0)):>12}")
    print("-" * 100)
    print(f"wall={results['wall_s']}s  result={out_dir / 'result.json'}")
    print("=" * 100)
    return 0 if exit_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
