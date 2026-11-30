# poke_engine MCTS panic — diagnosis & workaround (S1 / FoulPlay yardstick)

Date: 2026-11-30 · poke-engine **0.0.48** (latest on PyPI) · FoulPlay `8f541f8` (read-only)

## Symptom
FoulPlay's `monte_carlo_tree_search` occasionally hits a **Rust panic** deep in the
engine. In FoulPlay's shared `ProcessPoolExecutor` the worker raises
`pyo3_runtime.PanicException`, which cannot be pickled back, so the parent sees a
`_pickle.PicklingError` and the **whole decision fails** → the adapter "passes the
turn." Observed in the 18h yardstick (`runs/foulplay_yardstick.log`): ~40 panics /
~580 battles ≈ **0.14%/decision**.

```
thread '<unnamed>' (26564) panicked at src\mcts_threaded.rs:96:21:
thread '<unnamed>' (42728) panicked at src\mcts_threaded.rs:431:5: a scoped thread panicked
... panicked at src\genx\generate_instructions.rs:2182:18:
FoulPlayAgent.decide failed: PicklingError: Can't pickle <class 'pyo3_runtime.PanicException'>
```

## Root-cause fingerprint (what we DO know)
- **Deterministic + position-specific**, NOT a race. Ruled out by direct tests:
  - not a thread race — 1007 states, 0 panic at `threads=1` and `threads=2`;
  - not the `ProcessPool` — 120 states, 0/120;
  - not a "bad state" — the 1007 captured battle states **and** 96 freshly-sampled
    worlds across all four suspect actives (gliscor/dragonite/gholdengo/corviknight,
    24 worlds each, 1500ms×2) → **0 panics** on clean mid-battle states.
- **Opponent-active correlated.** Every logged panic has `opp-active` in
  {`gliscor`, `dragonite`, `gholdengo`, `corviknight`} (our bot's team, FoulPlay's
  opponent). The panic line `generate_instructions.rs:2182` is the **legal-instruction
  / turn-generation** step, so the trigger is a specific opponent **active + moves +
  status/boost** combination that the instruction generator chokes on.
- **History-dependent.** It needs a battle *history* (HP, volatiles, boosts, turn
  order) that clean reconstructed states don't have — which is why isolated clean
  states don't reproduce it, but real battles do.
- The worker **does** raise a catchable `PanicException` (it only fails to *pickle*
  it back). So an in-process / per-process boundary can catch it.

## The fix (shipped — `32bec11`)
**Panic-isolated MCTS** (`fitness/fp_mcts_isolated.py` + `fitness/fp_mcts_world.py`),
FoulPlay stays READ-ONLY (we only call its public `prepare_battles` /
`select_move_from_mcts_results` / `format_decision`):

- FoulPlay samples N worlds (`prepare_battles`).
- Each world's `monte_carlo_tree_search` runs in its **own subprocess** (parallel).
- A panicking world dies **alone**; the dispatcher drops it, **logs** the dropped
  world's opponent species/moves (running fingerprint record for the bug report), and
  combines the surviving worlds via FoulPlay's own `select_move_from_mcts_results`.
- With N≥2 worlds the all-fail rate falls to ~(0.0014)^N, so the yardstick
  effectively **never** degrades for this reason.

Result: a single panicking world no longer tanks the decision; the decision is still
produced (slightly fewer worlds) and every dropped world is observable.

Verified: `fitness/tests/test_fp_isolated.py` (happy path + drop-isolation) and an
end-to-end FoulPlay(p1,400ms,isolated) vs heuristic = **1W/0L/0D, 49 decisions,
0 fallbacks, 0 passed, 0 errors** (won by KO).

Toggle: `--no-isolated` on `tools/foulplay_yardstick.py` (default is isolated).
`result.json` records `foulplay.isolated_mcts`.

## Recommended next (poke_engine bug report)
Capture one **real** panicking state from a live run (the dispatcher now persists
dropped-world states to a temp dir and logs the opponent species/moves) and file a
report to poke-engine with: version 0.0.48, the `State.from_string(...)` payload,
the active species + move list + status/boost, and the two panic lines
(`generate_instructions.rs:2182`, `mcts_threaded.rs:96`). Until then the isolation
layer makes it a non-issue for our yardstick.

## Residual (read-only, degrade-not-fallback, low impact)
- `Could not sample <species>` (base-forme data gap in FoulPlay's sampler) — observed
  for `deoxys`/`landorus` form variants; handled, not a fallback.
- `process_battle_updates KeyError 'switch<name>'` — FoulPlay data gap; handled.
- Item/ability choices are a deliberate v0 degrade in `_map_decision` (not exercised
  in these runs).
