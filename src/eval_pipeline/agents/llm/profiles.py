from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from eval_pipeline.agents.llm.tool_format import (
    ToolCallRenderer,
    gemma4_renderer,
    identity_renderer,
    seed_oss_renderer,
)


@dataclass(frozen=True)
class ModelProfile:

    sampling: dict[str, Any] = field(default_factory=dict)

    reasoning_block_pattern: re.Pattern | None = None

    thinking_extra_body: dict = field(default_factory=dict)

    no_thinking_extra_body: dict = field(default_factory=dict)

    tool_call_renderer: ToolCallRenderer = identity_renderer

    # Rewrites the outgoing chat ``messages`` list for servers with stricter
    # role ordering than the agents produce. ``None`` sends messages as is.
    message_normalizer: Callable[[list], list] | None = None


_QWEN3 = ModelProfile(
    sampling={
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    reasoning_block_pattern=re.compile(r"<think>.*?</think>", re.DOTALL),
    thinking_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    no_thinking_extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)


_SEED_OSS = ModelProfile(
    sampling={
        "temperature": 1.1,
        "top_p": 0.95,
        "top_k": -1,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    reasoning_block_pattern=re.compile(
        r"<seed:think>.*?</seed:think>", re.DOTALL,
    ),
    thinking_extra_body={"chat_template_kwargs": {"thinking_budget": -1}},
    no_thinking_extra_body={"chat_template_kwargs": {"thinking_budget": 0}},
    tool_call_renderer=seed_oss_renderer,
)


# Gemma 4: sampling from the model's generation_config.json. Served with
# ``--reasoning-parser gemma4`` so thoughts normally arrive outside content;
# the pattern strips any thought channel that leaks into content anyway.
_GEMMA4 = ModelProfile(
    sampling={
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    reasoning_block_pattern=re.compile(
        r"<\|channel>thought.*?<channel\|>", re.DOTALL,
    ),
    tool_call_renderer=gemma4_renderer,
    thinking_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    no_thinking_extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)


def _content_text(content: Any) -> str:
    """Flatten chat content (str, list of parts, or None) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content)


def fold_user_after_tool(messages: list) -> list:
    """Append a user message that directly follows a tool result to that result.

    vLLM serves Devstral only through ``mistral_common``, which rejects a
    ``user`` message right after a ``tool`` message. The agents send that
    order (Librarian session replay, recovery prompts, progress notes). The
    model still sees the same words in the same position; no assistant turn
    is invented. Messages that need no change are passed through untouched;
    the input list is never mutated.
    """
    out: list = []
    for msg in messages:
        if (
            isinstance(msg, dict)
            and msg.get("role") == "user"
            and out
            and isinstance(out[-1], dict)
            and out[-1].get("role") == "tool"
        ):
            prev = dict(out[-1])
            prev_text = _content_text(prev.get("content"))
            user_text = _content_text(msg.get("content"))
            prev["content"] = f"{prev_text}\n\n{user_text}" if prev_text else user_text
            out[-1] = prev
            continue
        out.append(msg)
    return out


# Devstral Small 2: temperature 0.15 per the model card; no thinking mode, so
# no chat_template_kwargs (vLLM's Mistral tokenizer path rejects them).
_DEVSTRAL = ModelProfile(
    sampling={
        "temperature": 0.15,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    message_normalizer=fold_user_after_tool,
)


_DEFAULT = ModelProfile()


# Qwen3 and Seed-OSS profiles stay so archived episodes still parse; the
# project no longer serves models from Chinese labs.
_REGISTRY: list[tuple[re.Pattern, ModelProfile]] = [
    (re.compile(r"gemma-?4", re.I), _GEMMA4),
    (re.compile(r"devstral", re.I), _DEVSTRAL),
    (re.compile(r"qwen3", re.I), _QWEN3),
    (re.compile(r"seed-?oss", re.I), _SEED_OSS),
]


def get_profile(model: str | None) -> ModelProfile:
    if not model:
        return _DEFAULT
    for name_re, profile in _REGISTRY:
        if name_re.search(model):
            return profile
    return _DEFAULT


def strip_reasoning(text: str, model: str | None) -> str:
    if not text:
        return text
    profile = get_profile(model)
    if profile.reasoning_block_pattern is None:
        return text.strip()
    return profile.reasoning_block_pattern.sub("", text).strip()


def thinking_extra_body(model: str | None, *, on: bool = True) -> dict:
    profile = get_profile(model)
    src = profile.thinking_extra_body if on else profile.no_thinking_extra_body
    return copy.deepcopy(src)


def strip_subagent_output(result, model: str | None) -> str:
    return strip_reasoning(getattr(result, "final_output", None) or "", model)


def normalize_messages(messages: Any, model: str | None) -> Any:
    """Apply the model's message normalizer to an outgoing ``messages`` list."""
    normalizer = get_profile(model).message_normalizer
    if normalizer is None or not isinstance(messages, list):
        return messages
    return normalizer(messages)


def render_tool_examples(text: str, model: str | None) -> str:
    return get_profile(model).tool_call_renderer(text)
