# Librarian

## Stack

- **Language / Runtime**: Python 3.10 or newer (README uses conda with 3.12)
- **Framework**: OpenHands agents, scored by SWE-bench
- **Key dependencies**: openhands, openai-agents, swebench below 5, docker, vLLM served outside this env
- **Package manager**: pip, editable install from pyproject.toml

## Build approach

Skateboard (ship the smallest usable comparison first, then grow the same arm).

## Commands

```bash
# Install
pip install -e ".[all]"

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

_Drafted by /audit from the repo, worth a quick human pass. Edit freely: once a line stops matching this draft, later runs treat it as curated and will flag rather than overwrite it._
