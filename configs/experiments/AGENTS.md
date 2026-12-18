# Experiments

## Overview

Run matrices for `scripts/run_matrix.py`, plus the FALCON study records under `falcon/`. A matrix expands `base` plus the cross product of `matrix` lists (and any explicit `runs`) into one run per combination. The published comparison is defined by the matrices here, so they stay exactly as they are.

## Key files

| File | Owns |
|---|---|
| `README.md` | What each matrix is for, and the shape of a matrix |
| `caveman_500.yaml`, `reprise_100.yaml` | The 500 Verified task list and the 100 task pilot slice; FALCON reads both |
| `falcon/dev_tasks.json` | The 10 calibration and 30 scored development tasks, each with its checked image digest |
| `falcon/swe_bench_test_<rev>.json` | The pinned development dataset snapshot (large, untracked) |
| `falcon/freeze_code_v<n>.json`, `freeze_study_v<n>.json` | Freeze records that `run_matrix.py --freeze` enforces |
| `src/eval_pipeline/benchmarks/falcon_study.py` | Frozen base settings, record digests, matrix generator, freeze checks |

## Commands

```bash
python scripts/make_falcon_matrix.py --set calibration --seed 0     # also --seed 1, --seed 2
python scripts/freeze_falcon_study.py code --url http://localhost:8000/v1
python scripts/freeze_falcon_study.py study --code <freeze_code> --episodes <pass dirs> --table <cost table>
python scripts/pin_falcon_verified.py
python scripts/run_matrix.py --spec <matrix> --freeze <freeze record> --reset-prefix-cache --urls <worker>
```

## Conventions

- Never edit a published matrix. A new experiment is a new file, and a new method is a new agent key.
- Allowed top level keys: `title`, `description`, `base`, `matrix`, `runs`, `log_dir`, and, for generated FALCON matrices, `source`, `images`, `agent_fields`, `dispatch`. Anything else is refused.
- FALCON matrices are generated, never hand written. Per task image digests go in `images`, never `image_digest` in `base`; `falcon_calibration_path` goes only in `agent_fields.falcon`.
- Records under `falcon/` are written once. Each `digest` is the sha256 of the record without `created_at` and `digest`, with keys sorted and compact separators. A change makes a new version, never an edit.
- A matrix with `source.set: scored` runs only with `--freeze` pointing at a study freeze. There is no override flag.

## Gotchas

- Freeze 1 locks the git trees of `src`, `scripts`, `analysis`, and `third_party`. Any code change after it means a new code freeze and a calibration pass from `s0` again.
- Under `--freeze`, the worker must run a commit whose `scripts` tree matches the freeze. Restart workers after committing.
- Never tune prompts or behavior on the 500 Verified tasks; development tasks are drawn to exclude them.

## Related specs

- [0004 FALCON executable diagnosis](../../docs/specs/0004-falcon-executable-diagnosis/index.md), children 0009 (development tasks) and 0010 (study setup and freeze)

_Drafted by /audit from the repo, worth a quick human pass. Edit freely: once a line stops matching this draft, later runs treat it as curated and will flag rather than overwrite it._
