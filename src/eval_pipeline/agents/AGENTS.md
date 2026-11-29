# Agents

## Overview

This package is the method registry and the code that runs a wake. A method is a string key. The published comparison is 11 keys. A new method is a new key and a new builder, not a silent change to an old one.

## Key files

| File | Owns |
|---|---|
| `__init__.py` | `AGENT_REGISTRY` and `create_agent` |
| `mas/_delegation.py` | Wakes a child role and tracks stuck streaks |
| `history/shared_subagent.py` | One Librarian session across wakes |
| `observability/call_log.py` | Per call tokens and joules |
| `mas/_runtime.py` | Opens the client and probes energy |

## Conventions

- Caveman and LastN are extra keys that set a switch (`caveman_level`, `last_n_observations`) and leave the base key alone. Follow that shape for a later combination.
- Benchmark names live in `src/eval_pipeline/benchmarks/__init__.py` (`swe_bench`, `swe_bench_live`).
- Imports use `from eval_pipeline...`.

## Gotchas

- Output tokens dominate joules. Cached input is cheap. Shortening a prompt by rewriting the prefix can raise energy.
- A stuck child can loop for the whole timeout. Consecutive stuck ends are capped.
- `episode.energy` stays empty when the server has no `/energy` endpoint.

_Drafted by /audit from the repo, worth a quick human pass. Edit freely: once a line stops matching this draft, later runs treat it as curated and will flag rather than overwrite it._
