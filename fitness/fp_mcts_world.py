"""Per-world MCTS worker (panic-isolated).

Runs ONE `monte_carlo_tree_search` in a SEPARATE PROCESS. If poke_engine hits
its (rare, position-specific) Rust panic, ONLY this process dies — the parent
dispatcher (fp_mcts_isolated.py) detects the dead child and simply drops that
world, using the worlds that succeeded. This is the "make it run" fix for the
yardstick: a single panicking world no longer tanks the whole decision.

Usage:
  python fp_mcts_world.py <state_file> <ms> <threads> <out_file>

Exit 0 + out_file written  -> success
Any non-zero exit / no file -> failure (parent treats as a dropped world)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile


def main() -> None:
    if len(sys.argv) != 5:
        sys.stderr.write("usage: fp_mcts_world.py <state_file> <ms> <threads> <out_file>\n")
        sys.exit(2)
    state_file, ms, threads, out_file = sys.argv[1:5]
    with open(state_file, "r", encoding="utf-8") as f:
        sstr = f.read()

    from poke_engine import State, monte_carlo_tree_search  # ~1s import; isolated per world

    st = State.from_string(sstr)
    res = monte_carlo_tree_search(st, int(ms), iterations=0, threads=int(threads))

    out = {
        "side_one": [(m.move_choice, m.total_score, m.visits) for m in res.side_one],
        "side_two": [(m.move_choice, m.total_score, m.visits) for m in res.side_two],
        "total_visits": int(res.total_visits),
    }
    # atomic write so a dying worker can't leave a partial file
    d = os.path.dirname(os.path.abspath(out_file))
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as w:
            json.dump(out, w)
        os.replace(tmp, out_file)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


if __name__ == "__main__":
    main()
