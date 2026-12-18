# Serving

## Overview

This folder serves the model for an eval run. It stays outside the eval virtualenv. Formal numbers need this exact image, the energy endpoint, and a matching fingerprint across workers.

## Key files

| File | Owns |
|---|---|
| `vllm_serve_energy.sh` | Starts one GPU worker with the energy endpoint |
| `vllm_with_energy.py` | Adds `GET /energy` and the dev mode the prefix reset needs |
| `validate_vllm_server.py` | Checks the model id before a reportable run |
| `reproduction_lock.json` | Frozen vLLM image and model revisions |
| `build_vllm_image.sh` | Builds `librarian-vllm:0.19.1` once |

## Commands

```bash
scripts/serving/build_vllm_image.sh
CUDA_VISIBLE_DEVICES=0 VLLM_PORT=8000 scripts/serving/vllm_serve_energy.sh
scripts/serving/validate_vllm_server.py --base-url http://localhost:8000/v1 --expected-model RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
```

## Conventions

- `CUDA_VISIBLE_DEVICES` is exactly one GPU per process.
- Do not install vLLM into the project env. Use the locked image.
- A formal dispatch reads `GET /experiment-info` and refuses mixed fingerprints.
- Under `run_matrix.py --freeze`, workers must match the frozen serving contract (the fingerprint fields except the two repository ones) and the frozen `scripts` tree at their commit, instead of the full fingerprint.

## Gotchas

- `VLLM_SERVER_DEV_MODE=1` is required or `POST /reset_prefix_cache` fails and joules leak across episodes.
- Pilot output is not reportable. Leave the image and flags unchanged after the pilot passes.
- `--no-probe` is only for a dry run.
- `vllm_with_energy.py` is copied into the image at build time. After editing it, rebuild with `build_vllm_image.sh` and restart workers, or `/energy` stays old and every episode's energy window is invalid (`missing_continuity_identity`). A rebuild changes the image ID that freeze records hold.
- The serve script picks its model from `--model`, then `VLLM_MODEL` read from the repo `.env` file, then the Gemma 4 default. A `VLLM_MODEL` exported in the shell is ignored (it prints a note), so a terminal that sourced an old `.env` can't serve a stale model.

_Drafted by /audit from the repo, worth a quick human pass. Edit freely: once a line stops matching this draft, later runs treat it as curated and will flag rather than overwrite it._
