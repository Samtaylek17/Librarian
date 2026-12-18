# Librarian

## Research goal

Make multi agent software engineering spend less GPU energy without making it worse. Librarian is a persistent search agent. It is already part of a published comparison of 11 methods on SWE-bench, scored on resolve rate and measured GPU joules. Each new method (Thrift, Reprise, FALCON) is a different bet on one question: can it spend fewer joules on the same tasks?

- **The bar**: one model per run. Resolve rate does not fall and mean episode joules fall, shown on the 100 task slice before any 500 task matrix. A clean negative or inconclusive result is still a result; report it as one.
- **Where joules go**: output tokens cost about 967 mJ each, uncached input about 30 mJ, cached input about 1.36 mJ. Savings come from agents writing less or skipping wasted turns. Any added model output, or work inside the measured episode window, is a cost the method has to win back.
- **Keep the comparison clean**: a new method is a new key, and the 11 published keys stay as they are. Run controls fresh. Never tune prompts or behavior on the 500 Verified tasks; development and smoke checks use tasks outside them.
- **Decisions that change what gets measured** (a prompt, an output format, a limit) belong in a spec under `docs/specs/`, not in a judgment call made while building.

Full scope: `docs/scope/scope.md`.

## Stack

- **Language / Runtime**: Python 3.10 or newer (the local `.venv` uses 3.12)
- **Framework**: OpenHands agents, scored by SWE-bench
- **Key dependencies**: openhands, openai-agents, swebench below 5, docker, vLLM served outside this env
- **Package manager**: uv, with `uv.lock` committed; add dependencies with `uv add`, never by hand

## Build approach

Skateboard (ship the smallest usable comparison first, then grow the same arm).

## Commands

```bash
# Install (creates .venv from uv.lock)
uv sync --locked --extra all --extra dev

# Environment (activate .venv and load .env into the shell)
source .venv/bin/activate && set -a && source .env && set +a

# Serve (one GPU, outside this env)
CUDA_VISIBLE_DEVICES=0 VLLM_PORT=8000 scripts/serving/vllm_serve_energy.sh

# One episode
python scripts/run.py run --agent boad_librarian --benchmark swe_bench --task-id django__django-14631 --base-url http://localhost:8000/v1 --seed 0

# Test
pytest
```

## Specs

Stored in `docs/specs/`. Format: `docs/specs/NNNN-title.md`.

## Rules

- New behavior gets a new key in `src/eval_pipeline/agents/__init__.py`. The 11 published method names stay as they are.
- One vLLM worker per URL. Never put two agents on one worker.
- Formal matrices pass `--reset-prefix-cache`. A warm prefix contaminates joules.
- `third_party/` is vendored and byte identical. Change adapters under `src/`, then run `python scripts/check_third_party_drift.py`.
- Energy comes from `GET /energy` on the serving port. Without it, episode energy stays empty.
- Tests live in `tests/test_*.py`. pytest asyncio mode is auto.
- Scope lives in `docs/scope/scope.md`.

## Agent skills

- [openhands-sdk](.agents/skills/openhands-sdk/): `OpenHands/extensions`, OpenHands agent SDK
- [vllm-deploy-docker](.agents/skills/vllm-deploy-docker/): `vllm-project/vllm-skills`, vLLM in Docker
- [openai-agents-sdk](.agents/skills/openai-agents-sdk/): `laguagu/claude-code-nextjs-skills`, Python Agents SDK
- [pytest-asyncio-patterns](.agents/skills/pytest-asyncio-patterns/): `testland/qa`, async pytest
- [docker-build-strategies](.agents/skills/docker-build-strategies/): `docker/skills`, image builds
- [httpx](.agents/skills/httpx/): `CodeAtCode/oss-ai-skills`, HTTP client

## Context files

- [scripts/serving/AGENTS.md](scripts/serving/AGENTS.md): frozen vLLM image, energy endpoint, and formal run checks
- [src/eval_pipeline/agents/AGENTS.md](src/eval_pipeline/agents/AGENTS.md): method registry, wakes, and per call energy
- [configs/experiments/AGENTS.md](configs/experiments/AGENTS.md): run matrices, FALCON study records, and freezes

_Drafted by /audit from the repo, worth a quick human pass. Edit freely: once a line stops matching this draft, later runs treat it as curated and will flag rather than overwrite it._
