"""Model wrapper for the thrift method.

Sits outside the real model. A full call passes through. A shorter call
appends the note and sets the token cap. A skip does not call the model.

An empty model reply would otherwise end the agent. The skip path marks
the reply and asks the run loop to take another step without adding a
message, so the next prompt keeps the same prefix.
"""

from __future__ import annotations

from typing import Any

from eval_pipeline.agents.runtime.progress_wake import (
    ACTIVE_CHOICE,
    NOTE,
    SKIP_CAP,
    TOKEN_CAP,
    append_note,
    count_skips,
    plan_wake,
)

SKIP_RESPONSE_ID = "thrift-skip"

# Set only for the empty reply this wrapper just returned.
_SKIP_CONTINUE: Any = None


def _skip_flag():
    global _SKIP_CONTINUE
    if _SKIP_CONTINUE is None:
        from contextvars import ContextVar

        _SKIP_CONTINUE = ContextVar("thrift_skip_continue", default=False)
    return _SKIP_CONTINUE


def install_skip_continuation() -> None:
    """Let a skip reply continue the loop without ending the agent.

    The published agents never set the flag, so their replies are unchanged.
    """
    import agents.run_internal.turn_resolution as turn_resolution

    current = turn_resolution.execute_final_output
    if getattr(current, "_thrift_wrapped", False):
        return
    original = current

    async def wrapped(**kwargs):
        flag = _skip_flag()
        response = kwargs.get("new_response")
        if flag.get():
            flag.set(False)
            if getattr(response, "response_id", None) == SKIP_RESPONSE_ID:
                from agents.run_internal.run_steps import NextStepRunAgain, SingleStepResult

                return SingleStepResult(
                    original_input=kwargs["original_input"],
                    model_response=response,
                    pre_step_items=kwargs["pre_step_items"],
                    new_step_items=[],
                    next_step=NextStepRunAgain(),
                    tool_input_guardrail_results=list(
                        kwargs.get("tool_input_guardrail_results") or []
                    ),
                    tool_output_guardrail_results=list(
                        kwargs.get("tool_output_guardrail_results") or []
                    ),
                    session_step_items=[],
                )
        return await original(**kwargs)

    wrapped._thrift_wrapped = True
    turn_resolution.execute_final_output = wrapped


def _with_max_tokens(settings: Any, cap: int) -> Any:
    if settings is None:
        from agents.model_settings import ModelSettings

        return ModelSettings(max_tokens=cap)
    copy = getattr(settings, "model_copy", None)
    if callable(copy):
        return copy(update={"max_tokens": cap})
    try:
        from copy import copy as shallow

        copied = shallow(settings)
        copied.max_tokens = cap
        return copied
    except Exception:
        settings.max_tokens = cap
        return settings


def _register_with_agents_sdk() -> None:
    try:
        from agents.models.interface import Model as _SdkModel

        _SdkModel.register(ThriftModel)
    except Exception:
        pass


class ThriftModel:
    def __init__(self, inner: Any, *, runner: Any, runtime: Any) -> None:
        self._inner = inner
        self._runner = runner
        self._runtime = runtime
        install_skip_continuation()

    @property
    def model_id(self) -> str:
        return getattr(self._inner, "model_id", "unknown")

    async def get_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        previous_response_id=None,
        conversation_id=None,
        prompt=None,
    ):
        call_log = getattr(self._runner, "call_log", None)
        turns = list(call_log.turns) if call_log is not None else []
        if getattr(self._runner, "_thrift_skip_count", None) is None:
            self._runner._thrift_skip_count = count_skips(turns)
        skip_count = self._runner._thrift_skip_count
        if type(skip_count) is not int or skip_count < 0:
            skip_count = 0
        elif skip_count > SKIP_CAP:
            skip_count = SKIP_CAP
        self._runner._thrift_skip_count = skip_count

        choice = plan_wake(
            turns,
            await self._diff_text(),
            dict(getattr(self._runtime, "consec_stuck", {}) or {}),
            skip_count,
        )
        ACTIVE_CHOICE.set(choice)
        try:
            if choice.action == "skip":
                self._runner._thrift_skip_count = min(SKIP_CAP, skip_count + 1)
                _skip_flag().set(True)
                from agents.items import ModelResponse
                from agents.usage import Usage

                return ModelResponse(
                    output=[], usage=Usage(), response_id=SKIP_RESPONSE_ID,
                )
            request_input = input
            settings = model_settings
            if choice.action == "shorten":
                request_input = append_note(input, choice.note or NOTE)
                settings = _with_max_tokens(model_settings, choice.max_tokens or TOKEN_CAP)
            return await self._inner.get_response(
                system_instructions,
                request_input,
                settings,
                tools,
                output_schema,
                handoffs,
                tracing,
                previous_response_id,
                conversation_id,
                prompt,
            )
        except Exception:
            ACTIVE_CHOICE.set(None)
            _skip_flag().set(False)
            raise

    async def _diff_text(self) -> str:
        docker = getattr(self._runner, "docker", None)
        if docker is None:
            return ""
        work = getattr(self._runner, "_work_dir", "") or "/testbed"
        try:
            diff_r = await docker.exec_shell(f"cd {work} && git diff -U0 HEAD")
            return diff_r.stdout or ""
        except Exception:
            return ""

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


_register_with_agents_sdk()
