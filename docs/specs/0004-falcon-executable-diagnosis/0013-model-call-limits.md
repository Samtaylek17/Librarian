# 0013. Model call limits in the study arms

**Date**: 2026-12-30
**Updated**: 2026-12-30, cross check resolutions applied: no seed reaches the server, so retries resend as is; the context length resend drops `max_tokens`; the client keeps a record of every call, failed ones included; read timeouts are found by their cause; a capped tool call is rejected rather than run; FALCON's diagnostic call is cut by its round budget first; seeds restated and the model handle named (spec 0014)
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

With Gemma 4, the orchestrator sometimes falls into a repetition loop and keeps generating until the 300 second client timeout. The client then sends the same request again, with no limit. These failed attempts burn GPU time inside the episode window, but they never show up in token counts or per call joules. One control episode in the streak smoke ran 6.2 hours, and its window holds about 300 times the joules its calls account for. From now on, a runner switch on the five study arms caps every model call at 20,480 output tokens, allows at most two retries after a timeout, and then ends the episode. Every key's records now keep every call and every attempt, failed ones included.

## Context

Every MAS runner builds its OpenAI client with `timeout=300.0` and `max_retries=0` ([_runtime.py](../../../src/eval_pipeline/agents/mas/_runtime.py), `init_mas_runtime`), and the vanilla runner does the same ([vanilla.py](../../../src/eval_pipeline/agents/vanilla.py)). No request sets `max_tokens`, so vLLM may generate until the context window (131,072 tokens, `--max-model-len` in [vllm_serve_energy.sh](../../../scripts/serving/vllm_serve_energy.sh)) is full. The retry loop in `_logged_create` ([vllm.py](../../../src/eval_pipeline/agents/llm/vllm.py)) counts `APITimeoutError` as transient. The OpenAI client raises that one type for every httpx timeout (read, connect, write, pool), with the httpx exception as its `__cause__`. `max_manual_retries` is `None`, so there is no retry limit, and a timeout retry resends the same kwargs after a backoff of up to 30 seconds.

No request carries a seed. `VllmLLM.get_response` reads the runner's seed and drops it (`_ = self._seed`), and the logged requests have no `seed` in `extra_body`. Only tool call parse retries send one (`seed = attempt`). So every attempt, and every episode, is already a fresh sample whatever `--seed` says.

When a response stops partway through a tool call, `_repair_broken_tool_call_args` closes the cut JSON so it parses, and the call runs. FALCON's diagnostic generation runs inside a 240 second round budget (`round_seconds` in [runtime/falcon.py](../../../src/eval_pipeline/agents/runtime/falcon.py)), which is shorter than the client timeout, so `asyncio.wait_for` cancels a slow diagnostic call before the client gives up. Spec 0004 fixed the policy as "Generation uses the normal model output ceiling; no Thrift shortening policy or added global decode cap is introduced" (*Fixed limits and policy*).

The attempts are recorded where the analysis never reads them. The HTTP call log (`live_http.jsonl`) has the full `attempts` list, but the agent phase deletes it before grading (spec 0012). `llm_stats.n_attempts` survives in the episode JSON and in `live_calls.jsonl` (whose rows are whole turns), but only for calls that succeeded: a call that raises never reaches `on_llm_end` ([hooks.py](../../../src/eval_pipeline/agents/observability/hooks.py)), so it leaves no turn at all. Per call joules come from the energy headers of the attempt that succeeded (`SUCCESS_ATTEMPT_WINDOW`), so a failed attempt's GPU time lands only in the full episode window (AC-9).

A plain exception from a model call never ends the episode by itself. The delegation tool turns any `Exception` into "`<role> failed: ...`" text for the orchestrator ([_delegation.py](../../../src/eval_pipeline/agents/mas/_delegation.py)), and FALCON's diagnostic generation records it as `generation_failed`. `EpisodeStuckAbort` escapes both because it subclasses `BaseException`, and `AgentRunner.run` ([base.py](../../../src/eval_pipeline/agents/base.py)) and the episode runner ([episode.py](../../../src/eval_pipeline/pipeline/episode.py)) finalize it with the current patch.

Evidence from the local logs (Gemma 4 26B A4B FP8, one GPU):

| Folder | Episode | Extra attempts | Agent seconds | Call seconds | Window kJ | Per call kJ |
|---|---|---|---|---|---|---|
| `falcon_dev_calibration_s0` (freeze 2) | sympy 18273 | 11 | 3849 | 386 | 861 | 41.4 |
| | django 13354 | 7 | 2257 | 92 | 509 | 10.5 |
| | django 14471 | 4 | 1774 | 305 | 376 | 32.8 |
| | 5 more episodes | 1 to 4 each | | | | |
| `falcon_dev_streak_smoke2` (spec 0012 code) | `boad_librarian_caveman_streak` django 13162 | 69 (one call took 46 attempts) | 22359 | 149 | 4928 | 15.7 |
| | `falcon_graph` matplotlib 25667 | 28 | 9959 | 1025 | 2207 | 104.9 |

- 8 of 11 `s0` episodes (the partial sphinx run included) have at least one retried call. Across `s0` and both streak smokes, all 70 retried calls belong to the orchestrator (166 extra attempts). The one `s0` HTTP log that survived (sphinx 7350, partial) shows the failures are `APITimeoutError('Request timed out.')`: 1200 of the 1269 call seconds went to four timed out attempts.
- An affected window draws about 225 W for its whole length (django 13354: 508,582 J over 2,255 s), against an idle of about 120 W. Each hidden 300 second attempt is worth about 67 kJ of window energy, or roughly 70,000 output tokens at the project's 967 mJ per token.
- The runaway is a loop. The longest successful call (25,433 output tokens, 289 s, `finish_reason` `length`, matplotlib 25667) ends in `tail-n 1 | tail-n 1 | ...`. The longest real calls are 18,324 and 17,888 tokens (long reasoning with a tool call). Over 2,691 calls the output token p99 is 3,252, and only 3 calls exceed 16,384. Decode runs at 88 to 176 tokens per second (median 125), so 300 seconds is 26,000 to 53,000 tokens. With no seed sent, the 46 attempt call drew 46 fresh samples and looped in most of them.
- The largest prompt seen is 105,639 tokens (7 calls above 100,000). On a context length 400, vLLM 0.19.1 reports only a lower bound on the prompt ("your prompt contains at least 131073 input tokens", in the serving logs).
- After the partial sphinx `s0` episode stopped, the next three episodes started with `requests.running` 1 and 221 to 231 W at their window start (`start_not_quiescent`), so their windows are invalid. Something kept generating on the worker after its client was gone. Whether vLLM 0.19.1 aborts a request when its client times out is unproven.

The control arm is affected as badly as FALCON, so the gap does not favor one arm. But it adds hours of unrelated GPU time to the episode window, which is the measure the study gate reads (*Measurement and experimental protocol*), and it makes energy per token tables meaningless for the affected episodes.

## Requirements

**User stories**:
- As the researcher, I want a runaway generation to end on its own and have its tokens counted, so that episode joules reflect what the model wrote.
- As the researcher, I want every call and every failed attempt visible in the records, so that the gap between window joules and call joules can be explained.
- As a reader of the comparison, I want every study arm to run under the same call limits, so that a difference between arms can't come from the limits.

**Acceptance criteria**:
- **AC-105**: `BOADLibrarianMASRunner` gains the switch `model_call_limits`, `"unbounded"` (default) or `"bounded"`. `init_mas_runtime` reads it with `getattr(runner, "model_call_limits", "unbounded")`, so every other MAS runner is unbounded, and the vanilla runner is always unbounded. With `"unbounded"` the requests and retries are byte for byte today's: no `max_tokens`, no retry limit, the truncated JSON repair as today. The 11 published keys run `"unbounded"`. The four FALCON keys and `boad_librarian_caveman_streak` force `"bounded"`; passing `"unbounded"` to them raises `ValueError`, the way `orchestrator_text_turns` is forced (spec 0012, AC-92).
- **AC-106**: Under `"bounded"`, `_logged_create` gives every chat completion request on the episode's client (orchestrator, librarian, issue analyzer, FALCON diagnostic generation, any other role) `max_tokens = GENERATION_CAP = 20480`. A caller's own smaller `max_tokens` is kept; an SDK value that is omitted or `None` counts as unset. The client timeout stays 300 seconds.
- **AC-107**: A response that stops at the cap (`finish_reason` `length`) goes back to its caller like any other response: its tokens and per call joules are counted as usual, and the orchestrator's spec 0012 streak rules decide what follows (a text only or empty turn is nudged and counts toward the cap of 10). No new message or prompt text is added. Under `"bounded"`, a `length` response whose tool call arguments don't parse skips the truncated JSON repair: its arguments become `{"_args_unparseable_raw": ...}`, so the tool rejects the call instead of running a cut command, edit, or graph.
- **AC-108**: Under `"bounded"`, a read timeout (an `httpx.ReadTimeout`, raised directly or as the `__cause__` of `APITimeoutError`) is resent as the same request at most `TIMEOUT_RETRIES = 2` times per call, with no backoff sleep. No seed is added, and a seed left by an earlier parse retry is removed (spec 0014, AC-116), so each attempt is a fresh sample. If the third attempt also times out, the call raises `ModelCallTimeout`. Other transient errors (connect, write, or pool timeout, connection errors, 5xx, rate limit) keep today's backoff and lack of a limit, and do not count toward the timeout limit. Parse error retries are unchanged (no limit, `seed = attempt`); AC-114 reports them.
- **AC-109**: `ModelCallTimeout` subclasses `BaseException`, like `EpisodeStuckAbort`, so neither the delegation tool's `except Exception` nor FALCON's handlers can turn it into text. It ends the episode from whichever role raised it. `AgentRunner.run` and the episode runner record the end as `model_call_timeout: <agent_type> after 3 timed out attempts` and grade the saved patch. `<agent_type>` comes from a context variable `_CURRENT_AGENT_TYPE`, set beside `_CURRENT_AGENT` when an agent is invoked ([agent_registry.py](../../../src/eval_pipeline/agents/runtime/agent_registry.py)) and read in `_logged_create` when it raises. FALCON's `_run_round` catches `ModelCallTimeout`, ends the round as `cancelled` with reason `model_call_timeout`, and raises it again, so the runner's existing cleanup and quarantine rules run. The FALCON gate is not consulted (an error end, spec 0012). The energy window is kept and judged by the existing validity rules (an orphan or a stalled server may leave its end non quiescent). The episode is a scored agent outcome (unresolved unless the patch resolves), never an infrastructure rerun. `scripts/episode_meta.py` classes the end as `model_call_timeout`, not `other_error`. FALCON's diagnostic generation does not reach the limit in practice, because its 240 second round budget cancels the call first; that call is recorded as `cancelled` (AC-111) with its tokens uncounted, which this spec accepts.
- **AC-110**: Under `"bounded"`, when a request that carried the cap gets HTTP 400 for context length (the existing `_is_context_overflow_error` test), it is resent once without `max_tokens`, so the server bounds the output to the room left, which is today's behavior for that prompt. The failed 400 attempt is recorded with kind `context_room`. A second context length 400 ends the episode as `ContextWindowExceeded`, as today.
- **AC-111**: In every key, `_logged_create` keeps a per episode list of call records on the model, one per chat call whether it succeeded, raised, or was cancelled (`CancelledError` is recorded, then raised again): {`agent_type`, `started_at`, `ended_at`, `ok`, `finish_reason`, `attempts`}. Each attempt is {`attempt`, `started_at`, `ended_at`, `seconds`, `ok`, `kind`, `error`, `error_cause`, `max_tokens`, `seed`}. `kind` is null for a success, else `timeout`, `transient`, `parse`, `context_room`, `cancelled`, or `error` (not retried). `error` is the first 300 characters of the exception's repr; `error_cause` is the type name of its `__cause__`; `max_tokens` and `seed` are the values sent on that attempt, or null. For a call that succeeds, `llm_stats` also gains `attempts`, `failed_attempt_seconds`, and `max_tokens` (carried on `SUCCESS_ATTEMPT_WINDOW` beside `n_attempts`), so they also appear in `live_calls.jsonl`. The HTTP call log's attempt entries gain `kind`, `error_cause`, `max_tokens`, and `seed`. No request is added, and an `"unbounded"` key sends exactly what it sends today.
- **AC-112**: `AgentRunner._extra_raw_output` writes `agent_raw_output.model_calls` for every runner whose model keeps the call list, reached through `runner._llm_model` (set in `init_mas_runtime` and the vanilla runner, spec 0014, AC-117), summed from that list: `limits` (`"bounded"` or `"unbounded"`), `generation_cap` (20480 or null), `calls` (every chat call, failed and cancelled ones included), `retried_calls` (calls with more than one attempt), `failed_attempts` (attempts with `ok` false), `timeouts` (attempts of kind `timeout`), `failed_attempt_seconds`, `capped_calls` (calls with `finish_reason` `length`), `context_room_retries` (attempts of kind `context_room`), `parse_retries` (attempts of kind `parse`), `cancelled_calls`, and `failed_calls` (the full records of the calls that raised or were cancelled).
- **AC-113**: Before freeze 3, a debug check against the locked serving image on an idle worker (no episode running) records two things in this spec's Follow-up. (1) Orphans: send one chat request that asks for a long answer, with `max_tokens` 8192 and a 5 second client timeout, then read `/energy` `requests.running` every 2 seconds for 120 seconds; record whether the request kept running after the timeout and for how long. (2) Long prompt: send a prompt over 110,592 tokens with `max_tokens` 20480 and record the 400 message word for word, then send it again without `max_tokens` and record the `finish_reason` and output tokens. This is the AC-110 test fixture, and it confirms that vLLM's default bounds output to the room left. If orphans keep running, the cap is what bounds them (at most 20,480 tokens, about 233 seconds at the slowest decode seen), and a server side abort becomes a separate serving decision. Freeze 3 does not wait for that decision.
- **AC-114**: Before freeze 3, the spec 0012 smoke runs again with this change: `falcon_graph` and `boad_librarian_caveman_streak` on `sphinx-doc__sphinx-7350`, `django__django-13162`, and `matplotlib__matplotlib-25667` (seed 0, single `run.py` debug runs, no study freeze). It passes when no attempt in any episode has kind `timeout`, no episode ends `model_call_timeout`, and every call with more than one attempt lists them with `failed_attempt_seconds`. The report gives, per episode, the `model_calls` totals (failed attempts by kind, parse retries, cancelled calls, capped calls), the largest output tokens of any call, window joules, the per call joules sum, `end`, and resolved. A timed out attempt in any episode makes freeze 3 wait and sends this decision back to `/architect`.
- **AC-115**: Code freeze 3 includes this change, and calibration restarts from `s0` under it (with spec 0012, AC-103). The freeze 2 `s0` folder and both streak smoke folders stay debug records and never enter a study freeze.

## Options considered

**Cap plus bounded timeout retry (chosen).** Cap every call at 20,480 output tokens, retry a timeout at most twice, then end the episode. *Pros*: a runaway ends inside the timeout with its tokens counted, so the hidden cost becomes visible cost. The retry limit covers a real server stall. Every normal call is untouched (none seen comes near the cap). *Cons*: amends spec 0004's "no added global decode cap". A real call longer than 20,480 tokens would be cut. An episode can now end on a stall that today would have recovered.

**Bounded retry only, no cap.** *Pros*: no change to what the model may write. *Cons*: each runaway still burns up to 300 seconds per attempt, up to three times, and its tokens stay uncounted. It only bounds the damage.

**Cap only, retries unbounded.** *Pros*: the smallest change. *Cons*: a real stall (server hung, worker restarting) still loops without a limit, the same failure in a rarer form.

**Raise the timeout.** *Pros*: fewer timeouts. *Cons*: runaways then fill the context window (about 1,000 seconds each at the median decode rate), so they cost more, and their tokens stay uncounted.

**Discourage loops in sampling (repetition or presence penalty).** *Pros*: attacks the cause. *Cons*: changes every call's sampling away from the model's recommended settings, with an unknown effect on resolve rate, and still needs a ceiling for the loops it misses.

**Change the shared client for every key.** *Pros*: one client everywhere. *Cons*: the 11 published keys would no longer match the code that produced their numbers, against the project rule.

## Decision

**Chosen option**: a 20,480 token cap on every call plus a timeout retry limit of two, behind the switch `model_call_limits="bounded"`, forced on the five study arms. The 11 published keys stay `"unbounded"`. Call and attempt recording is additive in every key. Spec 0004's *Fixed limits and policy* sentence becomes: "Generation uses a safety ceiling of 20,480 output tokens per call in every study arm (spec 0013); no Thrift shortening policy is introduced."

**Implementation skills**: `openai-agents-sdk` (`laguagu/claude-code-nextjs-skills`, `.agents/skills/openai-agents-sdk/`), for `ModelSettings.max_tokens` and how function tools handle errors; `httpx` (`CodeAtCode/oss-ai-skills`, `.agents/skills/httpx/`), for the timeout exception types under `APITimeoutError`.

## Rationale

The failure is not slowness, it is accounting. A runaway that times out is charged to the episode window but to no call and no token. A runaway that stops at the cap is charged to its call, at the project's own output token price. The cap turns the first kind into the second. 20,480 sits above every real call seen (18,324 at most), below the one loop that happened to finish (25,433), and ends in about 233 seconds at the slowest decode observed, so a capped call finishes before the 300 second timeout. The worst case cost of a runaway falls from three hidden attempts (about 200 kJ of window energy) to about 20 kJ of counted output. The cap goes on every role, not only the orchestrator: no other role has come near it, so it changes nothing for them, and it keeps the next runaway from appearing in a role nobody watched. A cut tool call is rejected rather than repaired, because a closed up half command or half edit would run with up to 20,000 tokens of loop behind it; rejected, it costs one tool error.

Two retries, because no seed is sent, so each attempt is already a fresh sample, and the 46 attempt call shows Gemma can loop many times in a row on one prompt. Once a capped call can't time out, a timeout means a stalled server, which a couple of retries either rides out or exposes. Adding a seed now would change sampling in only the study arms' retries, for nothing. No backoff sleep: the attempt already waited 300 seconds. Only read timeouts count, read from the cause, because connect and pool timeouts fail fast and point at infrastructure, like the other transient errors, which keep their unlimited retries under the matrix's infrastructure rules. Ending the episode as a scored agent outcome follows spec 0004 ("agent aborts remain unresolved outcomes with recorded energy"). A loop is something the model did, not something the harness did. `BaseException` follows `EpisodeStuckAbort`, the existing escape from the tool error handlers. Without it, a subagent's timeout would come back to the orchestrator as "librarian failed" text and the episode would go on.

The capped turn takes the spec 0012 path because that path already exists for a turn with no tool call, so no prompt text is added in any arm. The context room resend keeps long episodes from ending sooner than they do today: a 400 does no GPU work, and without the resend the cap would turn a prompt above 110,592 tokens into an early end. Dropping `max_tokens` on the resend gives that one call today's behavior, rather than computing the room from a message that only gives a lower bound. The call list lives in the client because it is the only place that sees every call, including those that raise or are cancelled, which the hooks never see. Recording is additive in every key, like `finish_reason` in spec 0012, because logs that show attempts in some keys and not others would be harder to compare than logs that show them everywhere. The orphan question gets a check rather than a fix, because the cap already bounds an orphan, and a server change would mean a new serving freeze.

**RECOMMEND items settled here**:
- **Switch, not a new key**: `boad_librarian_caveman_streak` and the FALCON keys have no scored or published episodes yet, so the limits go onto them before freeze 3. Runner up: new `*_bounded` keys, which would add five keys for nothing that has been published.
- **Constants live in `vllm.py`** (`GENERATION_CAP`, `TIMEOUT_RETRIES`), not in matrix YAML: single `run.py` episodes then match the matrix with no extra flags, since `run.py` defaults already differ from matrix base settings in other places. Runner up: a matrix `base` setting, which a single run could forget.
- **Attempt seconds, not attempt joules**: no `/energy` reads inside the window; the window stays the source of truth for energy. Runner up: an `/energy` snapshot around each failed attempt, which adds requests inside the measured window.
- **The diagnostic call keeps the same cap**: its 240 second budget cuts a runaway first, uncounted. Runner up: a smaller cap for that call alone, which would give one role a different limit from the rest of the arm.

## Feature design

**Data model sketch**:

| Record | Fields | Notes |
|---|---|---|
| Runner switch | `model_call_limits`: `"unbounded"` \| `"bounded"` | Default `"unbounded"`. Set by the registry; forced `"bounded"` for the four FALCON keys and `boad_librarian_caveman_streak` |
| Constants (`vllm.py`) | `GENERATION_CAP = 20480`, `TIMEOUT_RETRIES = 2` | Client timeout stays the existing 300 seconds |
| `ModelCallTimeout(BaseException)` (`runtime/exceptions.py`) | `agent_type`, `attempts` (3) | Exported beside `EpisodeStuckAbort` |
| `_CURRENT_AGENT_TYPE` (`agent_registry.py`) | context variable, `str \| None` | Set and reset with `_CURRENT_AGENT` |
| Call record (per episode list on the model, every key) | `agent_type`, `started_at`, `ended_at`, `ok`, `finish_reason`, `attempts[]` | One per chat call: succeeded, raised, or cancelled |
| Attempt entry | `attempt`, `started_at`, `ended_at`, `seconds`, `ok`, `kind`, `error` (300 chars), `error_cause`, `max_tokens`, `seed` | `kind`: null, `timeout`, `transient`, `parse`, `context_room`, `cancelled`, `error` |
| `llm_stats` (calls that succeeded, every key) | adds `attempts[]`, `failed_attempt_seconds`, `max_tokens` | So `live_calls.jsonl` rows carry them too |
| HTTP call log attempts (every key) | adds `kind`, `error_cause`, `max_tokens`, `seed` | Additive to today's attempt entries |
| `agent_raw_output.model_calls` | `limits`, `generation_cap`, `calls`, `retried_calls`, `failed_attempts`, `timeouts`, `failed_attempt_seconds`, `capped_calls`, `context_room_retries`, `parse_retries`, `cancelled_calls`, `failed_calls[]` | Summed from the call list (AC-112) |
| Episode `error` | `model_call_timeout: <agent_type> after 3 timed out attempts` | New end string; `episode_meta.py` class `model_call_timeout` |

**State transitions** (one model call under `"bounded"`):

| From | Event | To |
|---|---|---|
| sending (attempt n) | response | done; `finish_reason` `length` when it hit the cap, and cut tool call arguments become `_args_unparseable_raw` |
| sending | read timeout, read timeouts so far < 3 | sending (n + 1), same request, no sleep |
| sending | third read timeout | record the call, raise `ModelCallTimeout` |
| sending | other transient error | sleep `min(30, 2^(n-1))`, sending (n + 1), same request (as today) |
| sending | tool call parse error | sending (n + 1), `seed = n` (as today) |
| sending | context length 400, cap sent, no `context_room` yet | sending (n + 1), same request without `max_tokens` |
| sending | context length 400 otherwise | record the call, raise; `safe_run` makes it `ContextWindowExceeded` (as today) |
| sending | `CancelledError` (for example, FALCON's round budget) | record the call with an attempt of kind `cancelled`, raise again |
| sending | any other error | record the call with kind `error`, raise (as today) |

**API surface** (internal):

| Surface | Inputs | Outputs | Errors |
|---|---|---|---|
| `VllmLLM(..., generation_cap=None, timeout_retries=None)` | `None` for both means today's behavior | as today, plus `call_records` | `ModelCallTimeout` when bounded |
| `VllmLLM.call_records` | none | the per episode list of call records | none |
| `init_mas_runtime(runner, label=...)` | `getattr(runner, "model_call_limits", "unbounded")` | builds `_ConfiguredModel` with the constants when `"bounded"` | `ValueError` on an unknown value |
| `_force_bounded(key, kwargs)` in `agents/__init__.py` | builder kwargs | sets `model_call_limits="bounded"` | `ValueError` on `"unbounded"` |
| `AgentRunner.run`, episode runner | `ModelCallTimeout` | `error="model_call_timeout: ..."`, patch saved, window closed | none |
| `FalconMASRunner._run_round` | `ModelCallTimeout` | round ended `cancelled`, reason `model_call_timeout`, raised again | none |
| `AgentRunner._extra_raw_output` | the model's `call_records` | `model_calls` | none |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| request | `max_tokens` | `GENERATION_CAP`, unless the request's own `max_tokens` is set and smaller |
| retry | read timeout | `isinstance(e, httpx.ReadTimeout)` or `isinstance(e.__cause__, httpx.ReadTimeout)` |
| retry | seed | none added; parse retries keep today's `seed = attempt` |
| context room | is a context 400 | `_is_context_overflow_error` (as used by `safe_run`) |
| context room | resend `max_tokens` | omitted, so the server's default (the room left) applies |
| record | `seconds`, `ok`, `error` | the existing attempt timing in `_logged_create` |
| record | `error_cause` | `type(e.__cause__).__name__` |
| record | `kind` | the branch the retry loop took |
| record | `max_tokens`, `seed` per attempt | the kwargs sent on that attempt |
| record | `agent_type` | `_CURRENT_AGENT_TYPE` at the time of the call |
| record | `finish_reason` | `choices[0].finish_reason` of the response |
| `llm_stats.attempts` | the attempt list | carried on `SUCCESS_ATTEMPT_WINDOW` beside `n_attempts`, read in `on_llm_end` |
| `model_calls` | every counter | summed from `call_records` by the rules in AC-112 |
| end string | `agent_type` | the `ModelCallTimeout` raised with `_CURRENT_AGENT_TYPE` |
| switch | value | the registry builder, never a flag |

**Key invariants**:
- `"unbounded"` sends byte for byte today's requests; no published key changes behavior.
- Every study arm runs under the same limits.
- Under `"bounded"`, a call makes at most 3 timed out attempts and at most 1 `context_room` resend.
- No request to the serving URL is added, apart from the retries and resends listed above (each, like every call today, followed by the existing `/tokenize` and `/detokenize` pair when it succeeds).
- Every chat call, succeeded, raised, or cancelled, has exactly one call record.

**Security model**: no change. No new users, secrets, or endpoints.

**Configuration required**: none. The switch is set by the registry, never by hand.

**Critical test scenarios** (`tests/test_model_call_limits.py`, a fake OpenAI client):
- `"unbounded"`: no `max_tokens` is sent, a timeout is resent beyond 3 attempts, cut tool call JSON is still closed, and the published builders make no change; a runner without the attribute reads `"unbounded"`, verifies **AC-105**
- Each study key builds `"bounded"`, and passing `"unbounded"` raises, verifies **AC-105**
- Every role's request carries 20480, a caller's 512 is kept, an omitted value gets 20480, verifies **AC-106**
- A `length` text response is returned and counted, an empty `length` turn is nudged by the streak policy, and a `length` response with cut tool call JSON reaches the tool as `_args_unparseable_raw` and is rejected, verifies **AC-107**
- `APITimeoutError` caused by `ReadTimeout`: two then a success makes 3 attempts with no sleep and no seed; three raise `ModelCallTimeout`. Caused by `ConnectTimeout`: keeps backing off with no limit. 503 errors between read timeouts don't count toward the limit, verifies **AC-108**
- `ModelCallTimeout` from a delegated librarian reaches the runner and ends the episode with the end string naming `librarian` and a saved patch; raised inside a FALCON round, the round ends `cancelled` and the runner's cleanup runs; `episode_meta.py` classes it, verifies **AC-109**
- A FALCON diagnostic call cancelled by its round budget leaves a call record of kind `cancelled`, verifies **AC-109**, **AC-111**
- With the AC-113 fixture: a capped long prompt 400s, the resend has no `max_tokens` and succeeds; a second context 400 ends as `ContextWindowExceeded`, verifies **AC-110**
- Call records exist for a success, a raise, and a cancel, in a published key and a study key; `llm_stats` and `live_calls.jsonl` carry the attempts, verifies **AC-111**
- `model_calls` counters match a recorded mix of calls by the AC-112 rules, failed calls included, verifies **AC-112**
- Live: the debug check, the smoke, and the fresh `s0`, verifies **AC-113**, **AC-114**, **AC-115**

## Build plan

Skateboard: the first step alone makes study episodes stop hanging; the rest make the cost visible and prove it.

1. Add `model_call_limits` (read by `getattr` in `init_mas_runtime`), `_force_bounded` on the five study builders, the cap in `_logged_create`, the read timeout limit, the capped tool call rejection, `_CURRENT_AGENT_TYPE`, `ModelCallTimeout`, its two end handlers, the `_run_round` handler, and the `episode_meta.py` class. Satisfies **AC-105**, **AC-106**, **AC-107**, **AC-108**, **AC-109**.
2. Keep the call list in `_logged_create` (success, raise, cancel), carry attempts into `llm_stats`, add the new HTTP log attempt fields, and write `model_calls` from `AgentRunner._extra_raw_output`. Satisfies **AC-111**, **AC-112**.
3. Hand over the debug check commands; record the orphan result, the 400 message, and the resend result in Follow-up. Satisfies **AC-113**.
4. Add the context room resend without `max_tokens`, with the captured message as the fixture. Satisfies **AC-110**.
5. Write `tests/test_model_call_limits.py` and extend the registry, FALCON round, and episode tests; run `pytest`.
6. Hand over the smoke commands (matrix base settings copied into each `run.py` command); read the report into Follow-up. Satisfies **AC-114**.
7. Take freeze 3 with spec 0012's change and hand over the fresh `s0` command. Satisfies **AC-115**.

The spec 0004 *Fixed limits and policy* sentence was amended when this spec was written; no build step changes it.

## Consequences

**Positive**:
- A runaway costs at most about 20 kJ and shows up as output tokens in its call, instead of hours of window energy nobody can attribute.
- No episode can hang for hours on one call; the worst case is three timed out attempts.
- Every call, failed or not, is in the records of every key, so the window and call joules can be reconciled.
- A cut tool call can no longer run a half command or half edit.

**Negative / tradeoffs**:
- The study arms run with a cap that the published numbers never had. It is a new behavior to state when the study is reported against the published table.
- A real call above 20,480 tokens would be cut. The margin over the longest real call (18,324) is about 10 percent.
- An episode can now end on a server stall that unlimited retries would have ridden out, costing that task in whichever arm it hits.
- A runaway diagnostic call is still cut by FALCON's 240 second round budget before the cap, with its tokens uncounted. It is recorded as `cancelled`, and its energy stays only in the window.
- If vLLM keeps generating after a client timeout or cancel, each one still leaves up to a capped generation running on the worker, which spills into the next window. The cap bounds it, the check reports it, and nothing here removes it.
- Failed attempts are recorded in seconds, not joules. Their energy is still only in the window.
- Calibration restarts under freeze 3, which repeats the `s0` cost.

**Neutral**:
- The published keys keep their exact requests; only their logs gain fields.
- The client timeout stays 300 seconds everywhere.

## Migration plan

**Strategy**: feature flagged (the `model_call_limits` switch; off for every published key).
**Phases**:
1. Build, test, and run the debug check and the smoke under freeze 2 code plus this change.
2. Take freeze 3 (together with spec 0012) and restart calibration.
**Rollback**: revert the commit; published keys never used the switch, and the study has no scored episodes yet.
**Risks**: the smoke still shows a timeout (the cap is too high for a slow window, or the server stalls), which sends this back to `/architect`; the check shows orphans, which opens a serving decision.

## Follow-up

- AC-113 debug check results: orphan behavior on vLLM 0.19.1, the long prompt 400 message word for word, and the resend's `finish_reason` and output tokens. *(pending)*
- AC-114 smoke report. *(pending)*
- **Run seeds never reach the server.** `VllmLLM.get_response` drops `self._seed`, so `--seed` and the seed 0, 1, 2 calibration passes (spec 0010) do not control sampling, and no episode can be replayed. This needs its own decision before freeze 3: send the seed (a sampling change in every arm that adopts it), or state in spec 0010 that seeds label repeats and do not fix samples. Check whether the published 11 key runs had the same behavior.
- In `s0`, the partial sphinx 7350 window (1,544 s from its start) overlaps the next three episodes, which started 272 to 705 s after it. Either that episode's process outlived its matrix slot (two agents on one worker), or orphaned requests kept the GPU busy. Worth a `/debug` look before freeze 3, because either one invalidates windows.
- If orphans are confirmed: a serving decision on aborting requests whose client is gone (new serving freeze).
- Not explored: whether a sampling change (repetition or presence penalty) would prevent Gemma's loops. That would be its own spec, since it changes every call.
