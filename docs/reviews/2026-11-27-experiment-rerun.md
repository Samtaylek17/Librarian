# Review, experiment-rerun, 2026-11-27

**Reviewed by**: Composer (author on grok)
**Scope**: 9 files, feature slice vs main (merge base 3997f72d)
**Verdict**: Changes requested

## Summary

This change adds the `thrift` registry key, a `ThriftModel` wrapper that runs `choose_wake` before each BOAD Librarian subagent model call, and hook support so skipped and shortened wakes land in the call log with `progress_choice`. The pure rule engine in `progress_wake.py` follows spec 0002 rule order, caps, and notes. Tests map closely to the acceptance criteria, though I could not run pytest in this environment because `pytest` is not installed on the host PATH. The largest maintenance risk is a global patch to the Agents SDK turn resolver. A small unrelated tracing disable runs at import time in the agents package.

## Major

### 🟠 Global patch of Agents SDK turn resolution, `src/eval_pipeline/agents/runtime/thrift_model.py:45`
**Problem**: `install_skip_continuation` replaces `agents.run_internal.turn_resolution.execute_final_output` for the whole process the first time any `ThriftModel` is constructed. Skip behavior now depends on this monkey patch staying compatible with the installed `agents` package version.
**Why it matters**: A routine SDK upgrade can break skip wakes without a compile time failure. Episodes could stop early on empty skip output or loop incorrectly.
**Suggested fix**: Prefer a hook or runner level extension point if the SDK exposes one. If the patch must stay, gate it behind a narrow integration test against the pinned SDK version and document the pinned behavior.

## Minor

### 🟡 Import time tracing change is bundled with thrift, `src/eval_pipeline/agents/__init__.py:274`
**Problem**: `_disable_openai_platform_tracing()` runs on every `eval_pipeline.agents` import, with a bare `except Exception`, and is not guarded by the thrift switch.
**Why it matters**: Reviewers cannot tell from the thrift diff alone whether eval wide tracing changed on purpose. Silent failure can hide a broken `set_tracing_disabled` import.
**Suggested fix**: Split into its own commit or call site, log at debug on failure, and narrow the exception type.

### 🟡 Skip counter updates before the turn is logged, `src/eval_pipeline/agents/runtime/thrift_model.py:142`
**Problem**: On a skip, `_thrift_skip_count` increments inside `get_response` before `on_llm_end` appends the turn that carries `progress_choice.action == "skip"`.
**Why it matters**: AC-12 expects the in memory skip count to match logged skips. This holds only if every skip always reaches `on_llm_end` in order. Any hook or SDK path that skips logging would desync memory from the log until process restart.
**Suggested fix**: Increment after the hook records the turn, or reconcile from `count_skips(call_log.turns)` when planning the next wake.

### 🟡 Per wake work runs on every wrapped subagent, `src/eval_pipeline/agents/runtime/thrift_model.py:134`
**Problem**: Each `ThriftModel.get_response` calls `plan_wake`, which may run `collect_signals`, `score_progress`, and a container `git diff`, for issue_analyzer, librarian, and orchestrator separately.
**Why it matters**: Thrift is meant to save joules, but extra shell and scoring work on three models per cycle can add latency and host side cost that the 100 task matrix does not isolate.
**Suggested fix**: Cache the progress reading and flags once per orchestrator step, or score only on the orchestrator wake if the spec allows.

### 🟡 `llm_stats` type allows None but default is still a stats object, `src/eval_pipeline/agents/runtime/turn.py:112`
**Problem**: `llm_stats` is annotated `LLMStats | None` but `default_factory` still builds `LLMStats()`. Only the skip hook path sets `None`.
**Why it matters**: Callers reading the type may assume `None` means no model call, while fresh `Turn()` instances still look like a zero token call.
**Suggested fix**: Use `default=None` for new turns, or document that only post hook turns use `None`.

## Nits

- ⚪ `src/eval_pipeline/agents/runtime/thrift_model.py:104`, `install_skip_continuation()` is invoked from every `ThriftModel` constructor even though the wrapper is idempotent.

- ⚪ `src/eval_pipeline/agents/runtime/progress_wake.py:32`, `ACTIVE_CHOICE` is a module level `ContextVar` name; a short comment on expected asyncio task isolation would help future readers.

- ⚪ `tests/test_progress_wake.py:371`, Skip logging is exercised by calling `hooks.on_llm_end` directly with `ACTIVE_CHOICE` preset, not through a minimal Agents `Runner` loop.

## Strengths

- `tests/test_progress_wake.py` tracks spec 0002 acceptance criteria with clear `# covers: AC-n` comments, including rule order, skip cap, flag derivation, registry isolation for the eleven published names, and matrix file shape.

- Shorten keeps the prompt prefix stable by appending the note at the end and fixing the logged `llm_input` in the hook, which matches the energy motivation in AGENTS.md.

## Test coverage

`tests/test_progress_wake.py` is broad for `choose_wake`, `flags_from_turns`, `ThriftModel` behaviors, hook redaction for skips, `LLMCallLog.total()` with nullable stats, and `thrift_100.yaml` parity with the ablation file. Gaps are SDK level confirmation that skip wakes always hit `on_llm_end`, and concurrent subagent wake ordering if the runtime ever parallelizes model calls. I did not execute the file here.