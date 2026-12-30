# 0010. Study setup: model, freeze records, pinned images, and calibration passes

**Date**: 2026-12-16
**Updated**: 2026-12-16, after an independent cross check: serving checks under `--freeze`, finished episodes, table matching, record locations, pass membership, matrix keys, registry details, resume, and a separate pilot code freeze; 2026-12-30, seeds restated as run labels (spec 0014)
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

This spec settles build plan step 4 of spec 0004: how the development study is set up and locked before any scored episode runs. The study model is Gemma 4 26B A4B for every stage, replacing Qwen3.6 (Qwen is no longer allowed). The study is frozen in two steps: a code freeze before the calibration pass, then a study freeze (adding the cost table and the scored matrix) before the 30 scored tasks. `run_matrix.py` refuses to dispatch when anything has drifted from the freeze. Matrix files gain a per task image digest map, and the calibration pass runs up to three seeds, stopping as soon as every probe cost family has five timed executions.

## Context

Spec 0004 names `Qwen/Qwen3.6-35B-A3B-FP8` as the study model. On 2026-12-12 the researcher was told not to use models from Chinese labs, and the repo already swapped its backbones: `reproduction_lock.json` lists only `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` and `mistralai/Devstral-Small-2-24B-Instruct-2512`, and `caveman_500.yaml` and `reprise_100.yaml` use Gemma 4. The live FALCON checks from specs 0007 and 0008 ran on both backbones. No FALCON calibration or scored episode exists yet, so the model can still change without throwing away study data.

Spec 0004 says formal protocols "freeze code, configuration, calibration, dataset revisions, task and model sources, image digests, seeds, and serving metadata", but nothing records a freeze or checks one. What exists today: the serving preflight in `run_matrix.py` refuses a dirty serving tree, a model that doesn't match, and fingerprints that differ between workers. The cost table producer (`analysis/falcon_calibration.py`) and the task manifest (`configs/experiments/falcon/dev_tasks.json`) are each written once with a digest. The step 3 build is finished, and the next code change could quietly land between the calibration pass and the scored run.

Image pinning is half done. Spec 0009 gave `run.py` the flags `--image-digest` and `--benchmark-dataset` and recorded a digest for each of the 40 development tasks. But `run_matrix.py` builds every combination of its matrix lists (`itertools.product`), so a matrix has no way to give each task its own digest, and `benchmark_dataset` is not an allowed matrix field. The 500 Verified tasks still start from `:latest`, which can change between development and the pilot. Also, `falcon_calibration_path` is only valid on the ranked arm, and a cross product would pass it to every arm.

The cost table needs five counted executions per family (`inspection`, `python_reproduction`, `targeted_test`) before a family leaves its 60 second cold start estimate. With at most three probes per round and not every episode reaching a round, one pass over 10 calibration tasks may leave some families short. Spec 0004 doesn't say how many calibration episodes to run, or what settings the matrices use beyond the four `caveman_500` base lines.

## Requirements

**User stories**:

- As the researcher, you can run the calibration pass and the scored study knowing that the code, settings, images, and cost table are exactly what was frozen, or the run refuses to start.
- As a reviewer, you can trace every scored episode to one freeze record and check that nothing changed between calibration and scoring.
- As the pilot (step 5), you start from Verified tasks whose images and dataset revision were pinned during development.

**Acceptance criteria**:

- **AC-68**: Every FALCON study episode (debug, calibration, scored, and later the pilot) uses `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` at the revision and parsers in `scripts/serving/reproduction_lock.json`. Spec 0004's "Model and revision" row names this model. FALCON episodes run before freeze 1 on any model (including the Devstral and Gemma checks from specs 0007 and 0008) are development evidence only and never feed the cost table or a scored result.
- **AC-69**: Development and pilot matrices use this base: `benchmark` `swe_bench`, `model` as AC-68, `max_observation_length` 30000, `max_iterations` 1000, `run_timeout` 36000 (the `caveman_500` base), plus explicit `bash_timeout` 1800, `eval_timeout` 1800, `limit_cpus` 4.0, `limit_memory` `16g`, `limit_memory_swap` `16g`, `temperature` 1.0, `top_p` 0.95, `top_k` 64, `min_p` 0.0, `presence_penalty` 0.0, `repetition_penalty` 1.0, and `benchmark_dataset` set to the pinned snapshot file. The matrix generator refuses to write if the Gemma profile's sampling values in `llm/profiles.py` differ from these.
- **AC-70**: `run_matrix.py` accepts a top level `images` map `{task_id: "sha256:<64 hex>"}` and passes each run's digest as `--image-digest`. It refuses a matrix whose `images` keys differ from its `task_id` list, a malformed digest, or `image_digest` written in `base`, `matrix`, or `runs`. `benchmark_dataset` becomes an allowed field. A matrix without `images` behaves exactly as today; the published matrix files are not edited. The allowed top level keys become `title`, `description`, `base`, `matrix`, `runs`, `source`, `images`, `agent_fields`, and `dispatch`; any other key is refused, and `source.set` must be `calibration` or `scored`.
- **AC-71**: `run_matrix.py` accepts a top level `agent_fields` map `{agent: {field: value}}`, applied after expansion only to runs of that agent. Each field must be an allowed field, and each agent must appear in the matrix. `falcon_calibration_path` becomes an allowed field and is set only this way, only for `falcon`.
- **AC-72**: `scripts/make_falcon_matrix.py` writes development matrices from `dev_tasks.json`: `falcon_dev_calibration_s0.yaml`, `_s1.yaml`, and `_s2.yaml` (the 10 calibration tasks, agent `falcon_graph`, model seed 0, 1, or 2 respectively, which labels three repeat passes; sampling is not seeded, spec 0014), and `falcon_dev_scored.yaml` (the 30 scored tasks, the five arms `boad_librarian_caveman`, `falcon_validation`, `falcon_prose`, `falcon_graph`, and `falcon`, seed 0, and `agent_fields.falcon.falcon_calibration_path` set to the frozen table). Each file carries the AC-69 base, an `images` map taken from the manifest's candidate `image_digest` values, a `source` block (manifest path, manifest digest, set name), and the AC-73 `dispatch` block. It refuses to overwrite a file, and refuses if any listed task's manifest outcome is not `passed`.
- **AC-73**: A matrix `dispatch` block `{group_by: task_id, order_seed: 20261202}` makes one worker run all of a task's runs one after another. Groups are ordered by `sha256(f"{order_seed}:{task_id}")` hex digest ascending, and runs inside a group by `sha256(f"{order_seed}:{task_id}:{agent}:{seed}")`. The plan is reordered into groups once, before dispatch. A worker claims the next unstarted group under the existing dispatch lock and runs it whole; a retry stays in its group on that worker. If a worker is lost partway through a group, or a resumed matrix finds a group half done, the next worker to claim the group runs the remaining runs. Each episode's `agent_raw_output.episode_energy_window.start.url` and `agent_raw_output.episode_energy_window.start.energy.gpu_uuids` show any split. A matrix without `dispatch` keeps today's shared queue.
- **AC-74**: `scripts/freeze_falcon_study.py code --url <worker>` writes `configs/experiments/falcon/freeze_code_v<n>.json` (the next unused `n`, never overwriting). It contains the git tree hashes of `src`, `scripts`, `analysis`, and `third_party`, the blob hash of `pyproject.toml`, the commit (for information only), the model and its lock entry, the serving contract read from the worker, the effective base settings, the task manifest digest, the snapshot file sha256, the harness and Python versions, the sha256 of the three calibration matrices, the seeds, the stopping rule constants, and `reset_prefix_cache` true. It refuses if any frozen code path has uncommitted or untracked changes, or if the worker's serving contract doesn't match the lock entry.
- **AC-75**: `scripts/freeze_falcon_study.py study --code <freeze_code file> --episodes <calibration log dirs> --table <cost table>` writes `freeze_study_v<n>.json`, which embeds the code freeze's path and digest. It refuses unless all of the following hold: every AC-74 check still passes; every calibration episode records that code freeze's digest and one of its calibration matrices; every planned run in each pass that was run has a finished episode, meaning a result JSON that is not `.partial.json` and has an `agent_raw_output.falcon` block (a pass is the set of episodes whose `study_freeze.matrix_sha256` names that pass's matrix, and a pass with only some of its episodes is refused); the passes run match the AC-76 rule; the table's recorded episode list equals those episodes, compared on (`task_id`, `seed`, `episode_id`) with paths resolved relative to the repo first; and the AC-79 Verified pins file exists. A run that can never finish (an infra skip, or out of attempts) makes the study freeze refuse with that reason; the way forward is a new code freeze and a new calibration pass, never dropping the task. The freeze tool computes each episode file's sha256 itself. It records the episodes and their checksums, the counts per family, the passes run, the instruction digests the episodes recorded (`orchestrator`, `issue_analyzer`, `issue_analyzer_diagnostic`, `related_tests_message`, `related_tests_reminder`; every episode that has a key must have the same value for it, and the tree hashes pin the code they come from), the invalid JSON gate result, validation uptake counts by role, the table's path, sha256, and digest, the sha256 of the scored matrix (generated in the same command), the analysis settings (constants in `freeze_falcon_study.py`, copied from spec 0004), and the Verified pins digest.
- **AC-76**: The calibration pass runs `falcon_dev_calibration_s0.yaml` first. After each pass, the counted executions (`observed`, `unknown`, `timeout`) are summed per family over all passes so far by calling `collect` from `analysis/falcon_calibration.py`, the same function the table is built with, so the rule and the table cannot disagree. If every family has at least 5, no further pass runs. Otherwise the next seed's matrix runs, up to `s2` (30 episodes at most). A family still under 5 after `s2` keeps the 60 second cold start, and the freeze records that. The rule reads only counts, never resolve outcomes or energy.
- **AC-77**: The invalid JSON gate of spec 0004's follow up is computed by the study freeze over the frozen calibration pass episodes. If at least 8 rounds have a `generation` record and more than 1 in 4 of them have a `graph_rejection` starting with `not valid JSON`, the study freeze refuses and says to return to `/architect`. With fewer than 8 such rounds, it records "too few" and continues.
- **AC-78**: `run_matrix.py --freeze <file>` verifies, before any episode starts: the freeze file's own digest; for a study freeze, the embedded code freeze's digest; the tree and blob hashes against `HEAD`, with no uncommitted or untracked changes under those paths; the matrix file's sha256 is one the freeze lists for its stage (calibration matrices under a code freeze, the scored matrix under a study freeze); the matrix base equals the frozen base; the snapshot file and (study freeze) cost table sha256; the installed `swebench` version; `--reset-prefix-cache` is passed; and every worker's serving contract. It prints every mismatch with its frozen and current value and exits nonzero. There is no override flag. Further detail: the freeze file's recomputed digest must equal its `digest` field; the base comparison includes the `benchmark_dataset` path as well as its sha256; and `model` may appear only in `base`. Under `--freeze`, the serving checks change. `validate_server_pool`, the worker health check (`is_url_healthy`), and the resume guard in `write_manifest` compare a hash of the frozen contract fields instead of the full fingerprint, so a worker restarted after a docs commit still matches. The worker's `repository_dirty` check is replaced by a check that the worker's commit has the frozen `scripts` tree and no uncommitted change under the frozen paths. The one GPU, image digest, and model revision checks still apply. The freeze check runs again on every resume, `_manifest.json` records the freeze digest, and a resume under a different freeze digest is refused.
- **AC-79**: `scripts/pin_falcon_verified.py` writes `configs/experiments/falcon/verified_pins.json` and a Verified snapshot file `swe_bench_verified_test_<revision>.json`, at the Verified revision recorded in `dev_tasks.json`. The 500 IDs must equal `caveman_500.yaml`'s `matrix.task_id`, and `reprise_100.yaml`'s 100 must be a subset. The 500 must not overlap the 40 development tasks. The snapshot is loaded with `datasets.load_dataset` at that revision and dumped the way spec 0009 writes the development snapshot; its sha256 is taken from the written file. Each digest comes from a registry `HEAD` request on `swebench/sweb.eval.x86_64.<id with __ replaced by _1776_>:latest`, without pulling, using an anonymous token scoped `repository:swebench/sweb.eval.x86_64.<that name>:pull`. A missing manifest (HTTP 404) writes `verified_pins.blocked.json` and exits nonzero. Network errors, HTTP 429, and 5xx responses are retried 3 times, waiting 2, 4, and 8 seconds, then stop the run, writing nothing. It refuses to overwrite.
- **AC-80**: A matrix whose `source.set` is `scored` is refused without `--freeze` pointing at a study freeze. Calibration matrices run without `--freeze` are debug runs: their episodes carry no `study_freeze` record, and the study freeze never reads them.
- **AC-81**: Every episode dispatched with `--freeze` records `agent_raw_output.study_freeze` (`record`, `version`, `digest`, `matrix_sha256`) and `agent_raw_output.image` (`reference`, `digest`), beside `agent_raw_output.falcon`. `run_matrix.py` passes the four fields to `run.py` as one JSON argument, `--study-freeze '<json>'`. `image.reference` is the value `_get_image_name` returns once the digest is applied. Recording changes no tool, prompt, or decision of any arm, including the control.

## Options considered

### Study model

**Option 1: Gemma 4 26B A4B.** A mixture of experts model (only part of the network runs for each token), like the Qwen it replaces, already in the lock and in the latest matrices. Pros: same workers and serving setup as Reprise and the Caveman 500 control; about 4B active parameters keep joules per token low. Cons: its sampling (temperature 1.0) is noisier than Devstral's, so outcomes vary more between runs.

**Option 2: Devstral Small 2 24B.** A dense coding model at temperature 0.15. Pros: a coding specialist, and it makes steadier choices. Cons: every request goes through the `fold_user_after_tool` rewrite, which no control matrix uses; and a dense 24B model costs more joules per output token.

**Option 3: Both, as two studies.** Pros: shows whether the result depends on the backbone. Cons: doubles GPU time before the first pilot, and two candidates make the advancement rule ambiguous.

### Freeze shape

**Option 1: Two freezes (code, then study).** Pros: the calibration samples come from the final code, which spec 0004 requires ("fresh `falcon_graph` executions"). Cons: two records and one more command.

**Option 2: One freeze before scoring.** Pros: simpler. Cons: cost samples could come from code that changed after them, which can't be detected afterwards.

### Source identity

**Option 1: Git tree hashes of the code paths.** Pros: a code edit anywhere under `src`, `scripts`, `analysis`, or `third_party` changes the hash; docs and specs stay editable during the study. Cons: a file outside those paths that affects behavior (none known today) would slip through.

**Option 2: Whole commit, clean tree.** Pros: strictest. Cons: a `verify.md` or scope edit during the study blocks dispatch.

**Option 3: Checksums of a listed file set.** Pros: easy to read. Cons: a forgotten shared module slips through.

### Per task digests in matrices

**Option 1: Top level `images` map.** Pros: the task list stays short; one lookup per run. Cons: a new matrix field to support.

**Option 2: A separate images file.** Pros: a small YAML for 500 tasks. Cons: two files to keep in step.

**Option 3: An explicit `runs:` list.** Pros: no new format. Cons: 150 entries for development (1,000 for the pilot and continuation) are easy to get wrong.

### Calibration run count

**Option 1: Up to three passes, stopping by count.** Pros: spends extra episodes only when a family is short; the rule is fixed in advance. Cons: the episode count isn't known beforehand (10, 20, or 30).

**Option 2: One pass.** Pros: cheapest. Cons: some families may stay at cold start, which weakens the ranked arm.

**Option 3: Always three passes.** Pros: a predictable cost. Cons: may spend 20 episodes that change nothing.

## Decision

**Chosen**: Gemma 4 for every stage; two freezes with git tree hashes, written as JSON once and enforced by the matrix preflight, with no override; a top level `images` map in matrices generated from the manifest; Verified digests pinned now by registry query; calibration in up to three passes stopping by count; the `caveman_500` base with every default written out; task grouped dispatch with seeded arm order; and the prefix cache reset required by the freeze.

**Implementation skills**: `httpx` (`CodeAtCode/oss-ai-skills`, `.agents/skills/httpx/`) for the registry lookup; `pytest-asyncio-patterns` (`testland/qa`, `.agents/skills/pytest-asyncio-patterns/`) for the dispatch tests.

## Rationale

The model choice follows from the research goal: joules come mostly from output tokens, and the comparison only holds when control and candidate share a model. Gemma 4 is the direct replacement for the mixture of experts Qwen (basis: memory of the 2026-12-12 swap; `reproduction_lock.json`), already serves the newest controls, and needs no message rewrite. Using it for development as well matters because the cost table is a wall clock measurement on the frozen candidate's model, and the advancement rule should be decided on the model the pilot runs (basis: spec 0004, *Fixed limits and policy* and *Measurement and experimental protocol*). Devstral stays in the lock for other work.

Two freezes are the only way to honor spec 0004's order, "debug, then fresh calibration samples, then freeze, then score", with a record that proves it. Tree hashes are the right grain: `git rev-parse HEAD:<path>` is cheap and exact, and it lets the spec, scope, and `verify.md` keep moving while code can't (basis: content addressed identity in git). A consequence decides the build order: freeze 1 locks all of `scripts/`, so every new script in this spec has to be written before freeze 1, not between the freezes. Freezing only the runtime files would let a helper edit pass, but a narrower list is exactly how a forgotten file slips through, so the whole tree stays frozen. The development freeze governs development only: the pilot gets its own code freeze in step 5, which carries the frozen cost table forward by its digest, so step 5 tooling can change `scripts/` without invalidating the table. Enforcing at the matrix preflight stops a drifted run before it spends GPU time, and the episode record lets step 5's analyzer check again offline (basis: fail fast; the existing serving preflight in `run_matrix.py`). An override flag would make "frozen" a convention instead of a fact, so there is none: changing anything means a new freeze version with a new digest.

The serving fingerprint hashes `repository_commit`, so any docs commit after freeze 1 would change it on the next worker restart. The serving contract therefore compares the fingerprinted fields one by one, except `repository_commit` and `repository_dirty`, and separately requires that the worker's commit has the frozen `scripts` tree and a clean working tree. Under `--freeze`, the existing fingerprint equality checks (pool validation, worker health, and the resume guard) switch to a hash of those contract fields, so that a docs commit doesn't stall a running matrix; without `--freeze` they work exactly as today. This still catches a serving code change. Runner up: freeze the full fingerprint, which would forbid any commit during the study.

The `images` map fits the matrix's cross product with one lookup per run, and generating it from `dev_tasks.json` removes hand copied hashes (basis: spec 0009, AC-66 and AC-67). Verified digests come from a registry `HEAD` request: Docker Hub answers with the `Docker-Content-Digest` header, which is the same digest `docker inspect` stores in `RepoDigests` after a pull, and `HEAD` requests don't count against anonymous pull limits. Pulling 500 images just to read digests would cost hundreds of GB of disk before they're needed. Pinning now stops `:latest` from moving between development and the pilot. Writing the pilot matrices themselves waits for step 5, because their order and balance rules belong there; the generator gains a `--pins` source then.

The stopping rule for calibration looks only at counts, so it can't leak outcome information into the table, and it caps cost at 30 episodes (basis: a stopping rule fixed in advance). Writing every default into the base turns "same settings" from an assumption into a frozen value. Running a task's five arms on one worker keeps differences between GPUs out of each task's contrasts, which matters even in a descriptive study when the gate is a 10 percent energy saving (basis: blocking in paired designs; spec 0004's paired worker rule for the pilot).

## Feature design

### Timeline

1. Build everything in this spec (build plan steps 1 to 5) and commit it.
2. Pin Verified (`pin_falcon_verified.py`). It writes only under `configs/`, so it can run any time after step 1.
3. Generate the three calibration matrices, then write freeze 1 (`freeze_falcon_study.py code`). Start or restart the worker from the freeze commit (or a later commit with the same `scripts` tree) before dispatch, since the serving contract checks the worker's commit.
4. Run `falcon_dev_calibration_s0.yaml` with `--freeze freeze_code_v<n>.json --reset-prefix-cache`. Count per family; run `s1`, then `s2`, only if the AC-76 rule says so.
5. Build the cost table from exactly those episodes, all passes in one call (`collect` stops on two results for the same task and seed): `python analysis/falcon_calibration.py <pass log dirs> --out configs/experiments/falcon/cost_table_v<n>.json`, using the next unused `n`. Its `collect` reads only `fixed` and `ranked` modes; calibration is `fixed`.
6. Write freeze 2 (`freeze_falcon_study.py study`), which generates `falcon_dev_scored.yaml` and checks the JSON gate.
7. Run `falcon_dev_scored.yaml` with `--freeze freeze_study_v<n>.json --reset-prefix-cache`.

A code change after step 3 means a new freeze 1 version and a calibration pass from `s0` again. The older episodes stay as development evidence and are never mixed in. A gate failure at step 6 returns to `/architect` (AC-77). You run steps 4 and 7 yourself; the build hands over ready commands with log paths.

### Data model

All records are JSON, `schema_version` 1, written once, with `digest` = `"sha256:" + sha256` of the record without `created_at` and `digest`, keys sorted, compact separators (the `dev_tasks.json` convention).

`freeze_code_v<n>.json`:

| Part | Fields |
|---|---|
| Header | `record` `falcon_freeze_code`, `version` n, `created_at`, `digest` |
| Code | `commit` (information only), `trees` {`src`, `scripts`, `analysis`, `third_party`: tree hash}, `pyproject_blob` |
| Model | `name`, `lock_entry` (the model's object in `reproduction_lock.json`), `lock_base_image` |
| Serving contract | every `/experiment-info` field the fingerprint covers except `repository_commit` and `repository_dirty`; `serving_scripts_tree` (the `scripts` tree at the worker's commit) |
| Settings | `base` (AC-69, effective values), `reset_prefix_cache` true |
| Tasks | `dev_tasks` {`path`, `digest`}, `snapshot` {`path`, `sha256`}, `harness_version`, `python_version` (the full `sys.version`, as in `dev_tasks.json`) |
| Calibration plan | `matrices` [{`path`, `sha256`, `seed`}] for s0, s1, s2; `rule` {`min_executions` 5, `max_passes` 3, `families` [3 names]} |
| Seeds | `model` [0, 1, 2] for calibration, 0 for scored (run labels: sampling is not seeded, spec 0014); `order` 20261202 |

`freeze_study_v<n>.json`:

| Part | Fields |
|---|---|
| Header | `record` `falcon_freeze_study`, `version` n, `created_at`, `digest`, `code_freeze` {`path`, `digest`} |
| Calibration | `episodes` [{`path`, `sha256`, `task_id`, `seed`}], `passes_run` [seeds], `counts` {family: n}, `cold_start_families` [names], `instruction_digests` {role: digest}, `uptake` {`orchestrator`, `issue_analyzer`: validations}, `json_gate` {`generation_rounds`, `not_valid_json`, `judged`, `rate`, `passed`} |
| Table | `path`, `sha256`, `digest` (the table's own) |
| Scored | `matrix` {`path`, `sha256`}, `task_ids_digest` |
| Analysis | `primary_measure` `raw_full_window_gpu_joules`, `advancement` {`resolve_loss_allowed` 0, `min_saving` 0.10}, `analysis_seed` 20261202, `bootstrap_resamples` 20000 |
| Verified | `pins` {`path`, `digest`} |

`verified_pins.json`:

| Part | Fields |
|---|---|
| Header | `record` `falcon_verified_pins`, `created_at`, `digest` |
| Dataset | `name` `princeton-nlp/SWE-bench_Verified`, `split` `test`, `revision`, `snapshot` {`path`, `sha256`} |
| Tasks | `task_ids` (500, sorted), `pilot_task_ids` (the 100 from `reprise_100.yaml`, sorted) |
| Images | {task_id: digest}, `method` `registry_head`, `registry` `registry-1.docker.io`, `namespace` `swebench`, `arch` `x86_64` |

Matrix additions (generated files only):

```yaml
source: {manifest: configs/experiments/falcon/dev_tasks.json, manifest_digest: "sha256:...", set: calibration}
base: {...AC-69..., benchmark_dataset: configs/experiments/falcon/swe_bench_test_<rev>.json}
matrix: {task_id: [...], seed: [0], agent: [falcon_graph]}
images: {django__django-13162: "sha256:...", ...}
agent_fields: {falcon: {falcon_calibration_path: configs/experiments/falcon/cost_table_v<n>.json}}   # scored only
dispatch: {group_by: task_id, order_seed: 20261202}
```

Episode additions: `agent_raw_output.study_freeze` {`record`, `version`, `digest`, `matrix_sha256`} and `agent_raw_output.image` {`reference`, `digest`}, only when dispatched with `--freeze`. `_manifest.json` gains `study_freeze_digest`.

### Interface

| Action | Inputs | Output | Errors |
|---|---|---|---|
| `make_falcon_matrix.py` | `--manifest`, `--set calibration --seed N` or `--set scored --table PATH`, `--out` | one matrix file | existing file; a task not `passed`; Gemma profile differs from AC-69 |
| `freeze_falcon_study.py code` | `--url`, matrix paths | `freeze_code_v<n>.json` | dirty code paths; serving contract mismatch; a matrix missing |
| `freeze_falcon_study.py study` | `--code`, `--episodes`, `--table` | `freeze_study_v<n>.json` and `falcon_dev_scored.yaml` | any AC-75 precondition; the JSON gate (AC-77) |
| `pin_falcon_verified.py` | `--manifest dev_tasks.json`, `--out` | `verified_pins.json`, Verified snapshot file | 404 writes the blocked report; network trouble stops; ID sets differ |
| `run_matrix.py --freeze F` | freeze file, matrix, `--reset-prefix-cache`, URLs | dispatch, or a list of mismatches | every AC-78 check |
| `run.py run --study-freeze '<json>'` | one JSON object: `record`, `version`, `digest`, `matrix_sha256` | the episode's `study_freeze` and `image` objects | malformed JSON exits before the episode |

### Value sourcing

| Value | Source |
|---|---|
| Model name, revision, parsers | `reproduction_lock.json` entry for the AC-68 model |
| Base settings | AC-69 constants; sampling checked against `_GEMMA4` in `llm/profiles.py` |
| Task IDs (development) | `dev_tasks.json` `calibration` and `scored` |
| Image digest (development) | `dev_tasks.json` `candidates[repo][i].image_digest` for that ID |
| Image digest (Verified) | `Docker-Content-Digest` header of a `HEAD` request on the tag's manifest, with an anonymous token from `auth.docker.io` scoped `repository:swebench/<repo>:pull` and `Accept` listing the OCI index, OCI manifest, Docker manifest list, and Docker v2 manifest types |
| Dataset snapshot (development) | `dev_tasks.json` `development_dataset.snapshot_file` and `snapshot_sha256` |
| Verified revision | `dev_tasks.json` `verified_dataset.revision` |
| Verified and pilot task IDs | `caveman_500.yaml` and `reprise_100.yaml` `matrix.task_id` |
| Code identity | `git rev-parse HEAD:<path>`; cleanliness from `git status --porcelain -- <paths>` |
| Serving contract | `/experiment-info` from `--url`; `serving_scripts_tree` from `git rev-parse <repository_commit>:scripts` |
| Harness and Python versions | `importlib.metadata.version("swebench")`, `sys.version` |
| Executions per family | `analysis/falcon_calibration.py` `collect` over the calibration episodes (counted statuses only) |
| JSON gate counts | `falcon.rounds` in each calibration episode: rounds with a `generation` record, and those whose `graph_rejection` starts with `not valid JSON` |
| Instruction digests, uptake | each episode's `falcon.instruction_digests` and coverage counts by `caller_role` |
| Group and run order | `sha256` of the AC-73 strings |
| Freeze digest in episodes | `run_matrix.py` reads the freeze file and passes `--study-freeze` |
| Pass an episode belongs to | its `study_freeze.matrix_sha256`, looked up in freeze 1's `matrices` list |
| Worker and GPU of an episode | `agent_raw_output.episode_energy_window.start.url` and `.start.energy.gpu_uuids` |
| Frozen serving contract hash | sha256 over the contract fields, keys sorted, compact separators |
| Analysis constants | named constants in `freeze_falcon_study.py`, copied from spec 0004 |
| Cost table path | `configs/experiments/falcon/cost_table_v<n>.json`, the next unused `n` |

### Key invariants

- No scored development episode exists without a study freeze digest, and every one shares that one digest.
- The cost table's episodes are exactly the frozen calibration pass episodes, all under one code freeze.
- Code under the frozen paths at dispatch equals the code at freeze 1.
- Every run's image is started by digest; no study run uses `:latest`.
- The published matrix files and keys are unchanged.
- Freeze records, pins, matrices, and tables are never overwritten; a change makes a new version.

### Security model

All tools run on the researcher's host. The registry lookup uses an anonymous token and sends no credentials. The Verified snapshot holds public gold patches and lives under `configs/experiments/falcon/`, which no agent container mounts. Freeze records hold no secrets.

### Critical test scenarios

- A matrix with `images` passes the right digest to each run; keys that differ from the task list, a malformed digest, or `image_digest` in `base` are refused; a matrix without `images` builds the same commands as today, verifies **AC-70**
- `agent_fields` reaches only the named agent's runs; an unknown agent or field is refused, verifies **AC-71**
- The generator writes the four files from a scripted manifest, refuses to overwrite, refuses a task not `passed`, and refuses when the profile's temperature differs, verifies **AC-69**, **AC-72**
- Grouped dispatch with two fake workers: each group stays on one worker in the seeded order; a retry stays in the group; a lost worker's remaining runs move whole, verifies **AC-73**
- Code freeze in a temporary git repo: tree hashes are recorded; an untracked file under `src` refuses; an edit under `docs` does not, verifies **AC-74**
- Preflight lists every mismatch (a changed tree, another matrix, a missing `--reset-prefix-cache`, a different serving field) and starts nothing; a scored matrix without `--freeze` is refused, verifies **AC-78**, **AC-80**
- Stopping rule with scripted counts: enough after `s0` (an `s1` episode makes the study freeze refuse); short after `s0` (a missing `s1` refuses); short after `s2` (cold start recorded), verifies **AC-76**
- Study freeze refuses an episode from another code freeze, an unfinished pass, a table built from other episodes, instruction digests that disagree, or a missing pins file; the JSON gate refuses at 3 of 8 and records "too few" at 7 rounds, verifies **AC-75**, **AC-77**
- Registry lookup with a scripted server: 200 gives the header digest; 404 writes the blocked report; 429 then 200 succeeds; repeated 5xx stops and writes nothing; ID sets that differ refuse, verifies **AC-79**
- One real lookup for the 40 development tasks: each registry digest equals its `dev_tasks.json` digest, or the difference is printed (the tag moved after preparation), verifies **AC-79**
- An episode dispatched with `--freeze` records `study_freeze` and `image`; the control's prompts and tools are byte identical with and without it, verifies **AC-81**
- The spec 0004 model row and the matrix base name the AC-68 model; the matrix preflight rejects a worker serving Devstral, verifies **AC-68**

## Build plan

Skateboard: first make one development task runnable from a generated matrix, then add the locks, then the scored dispatch. All code lands before freeze 1.

1. Update spec 0004's model row. Add `benchmark_dataset`, `falcon_calibration_path`, the `images` map, and `agent_fields` to `run_matrix.py`, and write `make_falcon_matrix.py` for the calibration matrices. Check with one debug run of `falcon_dev_calibration_s0.yaml` limited to one task. Satisfies **AC-68**, **AC-69**, **AC-70**, **AC-71**, **AC-72**.
2. Add `--study-freeze` to `run.py` and the episode `study_freeze` and `image` objects. Write `freeze_falcon_study.py code` and the `run_matrix.py --freeze` preflight, including the scored matrix refusal. Satisfies **AC-74**, **AC-78**, **AC-80**, **AC-81**.
3. Add the `dispatch` block to `run_matrix.py`. Satisfies **AC-73**.
4. Write `freeze_falcon_study.py study`: the stopping rule check, the JSON gate, table matching, instruction digest agreement, and scored matrix generation. Satisfies **AC-75**, **AC-76**, **AC-77**.
5. Write `pin_falcon_verified.py` with the httpx registry lookup. Satisfies **AC-79**.
6. Commit, run `scripts/check_third_party_drift.py`, then hand over the commands for the timeline: pins, calibration matrices, freeze 1, the `s0` pass, then (by the count) `s1` and `s2`, the table, freeze 2, and the scored run. Satisfies **AC-74** to **AC-77**, **AC-79** in operation.

## Consequences

**Positive**: a scored result can be traced to one freeze and one code state. Drift is caught before GPU time is spent. Verified images can't change under the study. The cost table and the advancement decision use the pilot's model.

**Tradeoffs**: any code fix after freeze 1, even a small one, costs a whole new calibration pass. The study freeze can't be written until every calibration episode finishes, so a hung episode delays scoring. Grouped dispatch can leave workers idle near the end of a matrix (five long runs in one group). The registry lookup depends on Docker Hub's API answering the same way it does today. The serving contract comparison leaves out `repository_commit`, so it relies on the `scripts` tree check to catch a serving change. A calibration run that fails for good forces a new code freeze and a new calibration pass.

**Neutral**: all earlier FALCON episodes (Qwen, Devstral, and Gemma checks) become development evidence. The pilot's matrices, pairing, and order are still step 5; they will reuse the generator, `images`, `dispatch`, and the freeze tool with a third stage.

## Follow-up

- Step 5 adds a pilot code freeze (new tree hashes, the development cost table carried forward by digest) and generates `falcon_pilot_100.yaml` and the 400 task continuation from `verified_pins.json`.
- If the `s2` pass still leaves a family under 5 executions, report it with the study freeze; the ranked arm then uses the 60 second estimate for that family in scored runs and in the pilot.
- If more than a few development registry digests differ from `dev_tasks.json` at the real lookup, note it in the study write up: the development images were pinned at preparation, so the study is unaffected.

## References

*Project sources*: spec 0004 (`index.md`: *Measurement and experimental protocol*, *Fixed limits and policy*, *Follow-up*), spec 0009 (AC-64, AC-66, AC-67); your AGENTS.md (*Research goal*, *Rules*); `scripts/serving/reproduction_lock.json`; `configs/experiments/caveman_500.yaml` and `reprise_100.yaml`; `configs/experiments/falcon/dev_tasks.json`; `scripts/run_matrix.py` (`expand_spec`, `validate_server_pool`, `write_manifest`); `scripts/serving/vllm_with_energy.py` (`_build_experiment_info`); `analysis/falcon_calibration.py`; `src/eval_pipeline/agents/llm/profiles.py`; `src/eval_pipeline/benchmarks/swe_bench.py` (`_get_image_name`); the model swap of 2026-12-12.

*Practices and standards*: content addressed identity (git tree hashes); fail fast preflight checks; stopping rules fixed in advance; blocking in paired designs; registry manifest digests (`Docker-Content-Digest`).
