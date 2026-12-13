from __future__ import annotations

from eval_pipeline.agents.llm.profiles import (
    get_profile,
    strip_reasoning,
    thinking_extra_body,
)
from eval_pipeline.agents.llm.sampling import pop_sampling_kwargs

GEMMA = "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic"
DEVSTRAL = "mistralai/Devstral-Small-2-24B-Instruct-2512"


def test_gemma4_uses_model_card_sampling():
    assert pop_sampling_kwargs({}, model=GEMMA) == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }


def test_gemma4_thinking_toggles_through_chat_template_kwargs():
    assert thinking_extra_body(GEMMA, on=True) == {
        "chat_template_kwargs": {"enable_thinking": True}
    }
    assert thinking_extra_body(GEMMA, on=False) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_gemma4_strips_a_leaked_thought_channel():
    text = "<|channel>thought\nplan the fix<channel|>Final answer"
    assert strip_reasoning(text, GEMMA) == "Final answer"


def test_devstral_has_low_temperature_and_no_template_kwargs():
    sampling = pop_sampling_kwargs({}, model=DEVSTRAL)
    assert sampling["temperature"] == 0.15
    assert sampling["top_k"] == -1
    # vLLM's Mistral tokenizer path rejects any chat_template_kwargs.
    assert thinking_extra_body(DEVSTRAL, on=True) == {}
    assert thinking_extra_body(DEVSTRAL, on=False) == {}
    assert get_profile(DEVSTRAL).reasoning_block_pattern is None


def test_explicit_sampling_kwargs_still_win():
    assert pop_sampling_kwargs({"temperature": 0.0}, model=DEVSTRAL)["temperature"] == 0.0


# --- Devstral role order fix (mistral_common rejects user after tool) ---

from eval_pipeline.agents.llm.profiles import fold_user_after_tool, normalize_messages


def _tool_turn():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}]},
        {"role": "tool", "tool_call_id": "a", "content": "result"},
    ]


def test_user_after_tool_is_appended_to_the_tool_result():
    msgs = _tool_turn() + [{"role": "user", "content": "new request"}]
    out = normalize_messages(msgs, DEVSTRAL)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert out[-1]["content"] == "result\n\nnew request"
    assert out[-1]["tool_call_id"] == "a"


def test_consecutive_users_after_tool_all_fold_in_order():
    msgs = _tool_turn() + [
        {"role": "user", "content": "one"},
        {"role": "user", "content": "two"},
    ]
    out = fold_user_after_tool(msgs)
    assert out[-1]["content"] == "result\n\none\n\ntwo"
    assert all(m["role"] != "user" for m in out[2:])


def test_list_content_is_flattened_to_text():
    msgs = _tool_turn()
    msgs[-1] = {**msgs[-1], "content": [{"type": "text", "text": "res"}]}
    msgs.append({"role": "user", "content": [{"type": "text", "text": "go"}]})
    assert fold_user_after_tool(msgs)[-1]["content"] == "res\n\ngo"


def test_user_after_assistant_is_left_alone_and_input_not_mutated():
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "q2"},
    ]
    assert fold_user_after_tool(msgs) == msgs
    tool_msgs = _tool_turn() + [{"role": "user", "content": "x"}]
    snapshot = [dict(m) for m in tool_msgs]
    fold_user_after_tool(tool_msgs)
    assert tool_msgs == snapshot


def test_gemma_messages_pass_through_unchanged():
    msgs = _tool_turn() + [{"role": "user", "content": "x"}]
    assert normalize_messages(msgs, GEMMA) is msgs


# --- BOAD orchestrator prompt: Gemma 4 gets native call wording ---

from types import SimpleNamespace

import pytest

from eval_pipeline.agents import create_agent
from eval_pipeline.agents.llm.profiles import render_tool_examples
from eval_pipeline.agents.mas.prompts._boad import _ORCHESTRATOR_SYSTEM


def test_gemma4_orchestrator_prompt_changes_only_the_two_format_lines():
    old, new = _ORCHESTRATOR_SYSTEM.splitlines(), render_tool_examples(_ORCHESTRATOR_SYSTEM, GEMMA).splitlines()
    assert len(old) == len(new)
    assert [b for a, b in zip(old, new) if a != b] == [
        "- Function calls MUST be made with the provided tools, never written out as text",
        "- Your output should contain EXACTLY ONE function call",
    ]


@pytest.mark.parametrize("model", [DEVSTRAL, "Qwen/Qwen3.6-35B-A3B-FP8", "ByteDance-Seed/Seed-OSS-36B-Instruct", None])
def test_other_models_keep_the_verbatim_orchestrator_prompt(model):
    assert render_tool_examples(_ORCHESTRATOR_SYSTEM, model) == _ORCHESTRATOR_SYSTEM


class _Built(Exception):
    pass


async def _built_orchestrator_prompt(runner) -> str:
    """Run the method's setup with stub agents, up to the orchestrator."""
    def build(*, agent_name, system_prompt, **_kw):
        if agent_name == "orchestrator":
            raise _Built(system_prompt)
        return SimpleNamespace(name=agent_name, tools=[]), []

    async def skip(*_a, **_k):
        return None

    runner.base_agent_builder = build
    runner.docker = SimpleNamespace(container_name="unused")
    if hasattr(runner, "_prepare_episode"):
        runner._prepare_episode = skip
    runtime = SimpleNamespace(max_observation_length=1000, bash_timeout=10, run_timeout=10, max_nudges=0)
    with pytest.raises(_Built) as e:
        await runner.run_with_executor("fix it", "/testbed", executor=None, runtime=runtime)
    return str(e.value)


@pytest.mark.parametrize("key", [
    "boad", "boad_caveman", "boad_librarian", "boad_librarian_caveman", "falcon_validation", "falcon_graph",
])
@pytest.mark.parametrize("model,text_format", [(GEMMA, False), (DEVSTRAL, True)])
async def test_built_orchestrator_prompt_follows_the_model(key, model, text_format):
    """The prompt handed to the agent builder, not just the helper."""
    prompt = await _built_orchestrator_prompt(create_agent(key, model=model))
    assert ("<function=" in prompt) is text_format
    assert ("never written out as text" in prompt) is not text_format
