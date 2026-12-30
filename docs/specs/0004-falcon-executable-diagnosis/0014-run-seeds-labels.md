# 0014. Run seeds are labels

**Date**: 2026-12-30
**Updated**: 2026-12-30, cross check resolutions applied: episodes record the run's real seed (AC-122); a parse retry's seed no longer sticks to later resends in the study arms; the runner keeps a handle on its model; the guard test is named and checks the constant with the request; old code freeze records are refused; false help text fixed; the constant lives in a leaf module
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

The `seed` you pass to a run has never reached the model server, in any key, published runs included. So seed 0, 1, and 2 label repeat runs; they don't fix what the model samples. Worse, every episode records `seed: 0` whatever its run's seed, which would break calibration passes 1 and 2. This spec keeps the requests as they are, records the run's real seed, says plainly that sampling is not seeded, records `sampling_seeded: false` in every episode and in the code freeze, and adds a test so seeding can't start quietly.

## Context

`VllmLLM` is the model class for every runner (`_ConfiguredModel = VllmLLM` in [llm/__init__.py](../../../src/eval_pipeline/agents/llm/__init__.py)), and `init_mas_runtime` and the vanilla runner pass it the run's seed. `VllmLLM.get_response` then drops it (`_ = self._seed` in [vllm.py](../../../src/eval_pipeline/agents/llm/vllm.py)), and has done so since the first commit (`fd11c67`). The class docstring says the opposite ("Sampling + seed", and "forwarded to vLLM via `extra_body['seed']` so two episodes with the same seed sample identically"), and so does the `run.py --seed` help ("Random seed for reproducibility"). The logged requests confirm it: `extra_body` carries `top_k`, `min_p`, `repetition_penalty`, and `chat_template_kwargs`, and no `seed`. `OpenAICompatLLM` does send the seed, but no runner uses it; Thrift, Reprise, LastN, and FALCON's diagnostic call all go through `VllmLLM`.

The one place a seed is sent is the tool call parse retry in `_logged_create`: after attempt `n` fails to parse, the next request sends `seed = n` (so the second request sends 1). That branch replaces `kwargs`, so the seed stays on every later resend of the same call, transient retries included, and, once spec 0013 is built, its timeout and `context_room` resends.

The run's seed is also lost on the way to the result. The episode runner records `seed=getattr(self.agent, "_seed", 0)` ([episode.py](../../../src/eval_pipeline/pipeline/episode.py), both result builders), but runners store it as `seed` (`BOADLibrarianMASRunner.seed`, `VanillaRunner.seed`), so every episode JSON says `seed: 0`. The study freeze matches episodes to their pass's matrix and seed, and `analysis/falcon_calibration.py collect` refuses two results for the same (mode, task, seed), so the `s1` and `s2` calibration passes (spec 0010) would be refused or collide with `s0`.

So every episode, the 11 published keys' 500 task matrices labeled `seed: 0` included, is an unseeded sample. In the locked vLLM 0.19.1 image, `TopKTopPSampler.forward_cuda` falls back to the PyTorch native path whenever a request has its own generator, and the serving script doesn't set `VLLM_USE_FLASHINFER_SAMPLER` (read from the image's sampler source during this design), so a seed would add only a per request random generator.

Before this spec, seeds appeared in the FALCON study as: spec 0004's "Model seed 0"; spec 0010's calibration passes `s0`, `s1`, `s2` with "Seeds `model` [0, 1, 2]"; spec 0012 AC-102's rerun "with seed 1, then seed 2"; and spec 0013 AC-108's "each attempt is a fresh sample". (Those lines are restated with this spec.)

None of the study's statistics need a fixed sample. Pairs are formed by task, with one episode per task and arm; the calibration passes exist to collect more executions per family, which needs different samples; and the analysis and dispatch order seed (20261202) is a separate, working seed. What the wrong belief costs is honesty, plus the broken seed record.

## Requirements

**User stories**:
- As a reader of the study or the published comparison, I want to know that a run's seed is a label, so that I don't expect a rerun to repeat an episode.
- As the researcher, I want each episode to record the seed its run was given, so that repeat passes can be told apart.
- As the researcher, I want the records to say whether sampling was seeded, so that a later change to seeding is caught.

**Acceptance criteria**:
- **AC-116**: First requests are unchanged in every key: no top level `seed` and no `extra_body.seed`. After attempt `n` fails to parse, the next request sends `extra_body.seed = n`, as today. Under `"unbounded"` a later resend of that call keeps the seed, as today. Under `"bounded"` (spec 0013) every resend that is not a parse retry (transient, timeout, `context_room`) removes `extra_body.seed`, so it is a fresh sample. `VllmLLM` keeps the run's seed as a label only.
- **AC-117**: `SAMPLING_SEEDED = False` is defined in a leaf module, `eval_pipeline/sampling.py` (no imports from `eval_pipeline.agents`), and imported again in `vllm.py`. `init_mas_runtime` and the vanilla runner store the model they build as `runner._llm_model`. In every key, `agent_raw_output.model_calls` (spec 0013, AC-112) gains `sampling_seeded`, copied from the constant.
- **AC-118**: From freeze 3 on, `scripts/freeze_falcon_study.py code` records `sampling_seeded` from `eval_pipeline.sampling`, and `schema_version` stays 1 with the field added. The study freeze (spec 0010, AC-75) refuses a code freeze record without the field ("code freeze <path> has no sampling_seeded; take a new code freeze"). For each finished calibration episode (the check sits after the existing skip of episodes without a FALCON block), it refuses one whose `model_calls.sampling_seeded` is missing, null, or differs from the code freeze's value, with `<episode path>: sampling_seeded_mismatch (episode <value>, code freeze <value>)`. The `seed` field names in matrices, freezes, `run.py --seed`, and log folders stay as they are.
- **AC-119**: Text that claims seeding is corrected: the `VllmLLM` class docstring ("The run's seed is a label. It is not sent, so sampling is not seeded; only a parse retry sends `seed = n` after attempt `n`."), the `run.py --seed` help ("Run label; sampling is not seeded"), a sentence after the first shell block that shows `--seed` in the root `README.md`, and an intro note in `configs/experiments/README.md` saying that `seed` labels a run and sampling is not seeded, published runs included. The matching item in `docs/scope/scope.md` is closed with a pointer to this spec. The published keys and numbers are unchanged.
- **AC-120**: `tests/test_run_seeds.py` builds `boad_librarian` and `falcon_graph` with seed 3 through their registry builders, runs one call through `VllmLLM.get_response` and the wrapped client with a fake `with_raw_response.create`, and checks: `SAMPLING_SEEDED` is `False`; the first request has no top level `seed` and no `extra_body.seed`; a parse failure on attempt 1 gives the second request `extra_body.seed = 1`; and in `falcon_graph`, a transient error after that parse retry gives a resend with no seed. If the constant is ever set to `True`, the test fails until it is updated together with the request shape.
- **AC-121**: Code freeze 3 includes this change, with specs 0012 and 0013.
- **AC-122**: Both result builders in `episode.py` record `seed` as `getattr(agent, "seed", None)`, else `getattr(agent, "_seed", None)`, else 0. A test runs an episode with seed 1 and finds `seed: 1` in its result JSON. Episodes before freeze 3 keep their recorded `seed: 0` and are debug records only.

## Options considered

**Seeds are labels, stated honestly (chosen).** Send nothing new; fix the records and the text. *Pros*: no new behavior to measure; the study control samples exactly as the published keys did; spec 0013's fresh retries become true; no extra calibration cost. *Cons*: no episode can be replayed for debugging; "seed" stays a misleading name, now documented.

**Send the seed in the study arms.** *Pros*: more repeatable episodes for debugging. *Cons*: sampling the published control never had; spec 0013's timeout retries would need their own seed bump to avoid repeating a loop; batching, prefix caching, and kernel order still break exact replay, so the gain is partial.

**A distinct seed per call** (from the run seed, agent, and call index). *Pros*: calls are repeatable without all sharing one seed. *Cons*: the same costs as above, and an episode diverges at the first call that differs, so replay ends early anyway.

**Send the seed in every key.** *Pros*: the code would match its old docstring. *Cons*: the 11 published keys would no longer match the code that produced their numbers, against the project rule.

## Decision

**Chosen option**: seeds stay run labels. First requests send nothing new; parse retries keep `seed = n`; under `"bounded"` other resends drop it. Episodes record their run's real seed. The docstring, the `--seed` help, specs 0004, 0010, 0012, and 0013, and both READMEs say what a seed is; `sampling_seeded: false` is recorded in every episode and in the code freeze, the study freeze checks it, and a guard test ties the constant to the request shape. The name `seed` is kept everywhere.

**Implementation skills**: `pytest-asyncio-patterns` (`testland/qa`, `.agents/skills/pytest-asyncio-patterns/`), for the async fake client test.

## Rationale

The study doesn't need seeded sampling, and adding it would buy partial replay at the price of a behavior the published control never had. Pairs form by task, calibration passes need different samples, and the only seed the analysis relies on (20261202) already works. Keeping today's first requests keeps the study control comparable to the published table. What was broken is the claim and the record, so the fix is to both: the text everywhere a seed is promised, the run's real seed in the result, and a recorded field the freeze checks.

The parse retry seed stays because every published key has it, and it only makes one retry of one prompt repeatable. Dropping it from the other resends in the study arms only is what makes spec 0013's design true there (a looping call gets a fresh sample on retry), without changing a byte for the published keys. The constant sits in a leaf module so the freeze tool can read it without loading every runner. The guard test checks the constant and the request shape together, because the freeze alone only compares the constant with itself; the test is what ties it to behavior. The name stays because renaming would touch matrices, freeze schemas, log folders, and the published configs for no change in behavior.

## Feature design

**Data model sketch**:

| Record | Fields | Notes |
|---|---|---|
| Constant (`eval_pipeline/sampling.py`) | `SAMPLING_SEEDED = False` | Imported again in `vllm.py`; the only source for the fields below |
| `runner._llm_model` | the `VllmLLM` the runner built | Set in `init_mas_runtime` and the vanilla runner |
| Episode result JSON | `seed` | Now the run's seed (AC-122) |
| `agent_raw_output.model_calls` (every key) | adds `sampling_seeded` | Spec 0013, AC-112 block |
| `freeze_code_v<n>.json` (from v3) | adds `sampling_seeded` | `schema_version` stays 1 |
| Study freeze refusals | missing field in the code record; `sampling_seeded_mismatch` per episode | Spec 0010, AC-75 checks |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| episode result | `seed` | `agent.seed`, else `agent._seed`, else 0 |
| episode record | `sampling_seeded` | `SAMPLING_SEEDED`, through `runner._llm_model`'s module |
| code freeze | `sampling_seeded` | `eval_pipeline.sampling.SAMPLING_SEEDED` |
| study freeze check | expected value | the code freeze file at the path the study freeze already embeds |
| study freeze check | episode value | `agent_raw_output.model_calls.sampling_seeded` in each finished calibration episode |
| parse retry | seed | `n`, the number of the attempt that failed |
| bounded resend | seed | removed from `extra_body` unless the resend is a parse retry |

**Key invariants**:
- No key's first request changes; `"unbounded"` resends are byte for byte today's.
- The recorded `sampling_seeded` and the request shape change together or the guard test fails.
- An episode's recorded `seed` is the one its run was given.

**Security model**: no change.

**Configuration required**: none.

**Critical test scenarios**:
- `boad_librarian` and `falcon_graph` with seed 3: the first request has no seed, a parse retry after attempt 1 sends 1, and the `falcon_graph` transient resend after it has none; the `boad_librarian` one keeps it, verifies **AC-116**, **AC-120**
- `model_calls.sampling_seeded` is false in a MAS key and in vanilla, verifies **AC-117**
- The study freeze refuses a v2 code record, an episode with the field missing, null, or `true`, and accepts a matching one, verifies **AC-118**
- An episode with seed 1 records `seed: 1`, verifies **AC-122**

## Build plan

Skateboard: the first step fixes the record the calibration passes need; the rest make every claim honest and lock it in.

1. Record the run's seed in both result builders, with its test. Satisfies **AC-122**.
2. Add `eval_pipeline/sampling.py`, `runner._llm_model`, `model_calls.sampling_seeded`, and the `"bounded"` seed removal on non parse resends. Satisfies **AC-116**, **AC-117**.
3. Add `sampling_seeded` to the code freeze and the two refusals to the study freeze. Satisfies **AC-118**.
4. Correct the docstring, the `--seed` help, and both READMEs; close the scope item. Satisfies **AC-119**.
5. Write `tests/test_run_seeds.py` and the freeze tests; run `pytest`. Satisfies **AC-120**.
6. Take freeze 3 with specs 0012 and 0013. Satisfies **AC-121**.

Specs 0004, 0010, 0012, and 0013 were restated when this spec was written; no build step changes them.

## Consequences

**Positive**:
- Calibration passes 1 and 2 record their own seed, so the study freeze and `collect` can tell passes apart.
- Every record, spec, help text, and README says what a seed does.
- Changing whether sampling is seeded now needs the constant, the request shape, and the guard test to change together.
- In the study arms, a retry after a parse error is a fresh sample, as spec 0013 assumes.

**Negative / tradeoffs**:
- No episode can be replayed; a failure seen once may not come back on a rerun.
- The word "seed" still suggests seeded sampling to a new reader who skips the docs.
- The published comparison's matrices say `seed: 0` for unseeded runs, and their result JSONs say `seed: 0` whatever the run was given; the README note corrects the reading, not the files.
- The freeze check compares a constant with itself; only the guard test ties it to what is sent.
- The study arms' resends now differ from the published keys' after a parse retry (no seed versus a sticky seed), a small sampling difference to state in the report.

**Neutral**:
- The analysis and dispatch order seed (20261202) is unaffected.

## Follow-up

- Whether the published paper needs an erratum or a reproducibility statement about unseeded sampling is your call, outside this spec.
- If any published result was ever split or matched by its recorded `seed`, check it: every result JSON says 0.
- If replay for debugging becomes worth its cost later, seeding the study arms is its own spec (with a seed bump for spec 0013's timeout retries).
