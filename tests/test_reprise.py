import asyncio
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from analysis.compare_reprise import compare, load_episode
from eval_pipeline.agents import create_agent
from eval_pipeline.agents.observability.call_log import LLMCallLog
from eval_pipeline.agents.observability.hooks import LLMCallLogHooks
from eval_pipeline.agents.runtime.reprise import (
    EpisodeLedger,
    RepriseModel,
    classify,
)
from eval_pipeline.agents.runtime.turn import Turn
from eval_pipeline.agents.stuck_detection import CmdOutputObservation, CmdRunAction
from eval_pipeline.agents.tools._state import REPRISE_TOOL_DECISION, _LAST_TOOL_EVENT_PAIR


def test_registry_isolation():
    reprise = create_agent("reprise")
    assert reprise.execution_ledger and reprise.caveman_level == "full" and not reprise.thrift
    for key in ("boad_librarian", "boad_librarian_caveman", "thrift"):
        assert not create_agent(key).execution_ledger


def test_episode_cli_lists_reprise():
    cli = Path(__file__).resolve().parents[1] / "scripts" / "run.py"
    result = subprocess.run(
        [sys.executable, str(cli), "run", "--help"],
        capture_output=True, text=True, check=True,
    )
    choices = re.search(r"--agent\s+\{([^}]+)\}", result.stdout)
    assert choices is not None
    assert "reprise" in choices[1].split(",")


def test_matrix_cli_filters_to_reprise(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/run_matrix.py"),
         "--spec", str(root / "configs/experiments/reprise_100.yaml"),
         "--only-agent", "reprise", "--urls", "http://localhost:8000/v1",
         "--no-distributed", "--dry-run", "--no-probe",
         "--log-dir", str(tmp_path / "logs"), "--tmp-log-dir", str(tmp_path / "tmp")],
        capture_output=True, text=True, check=True,
    )
    assert re.search(r"runs:\s+100\b", result.stdout)
    assert "'agent': 'reprise'" in result.stdout
    assert "'agent': 'boad_librarian" not in result.stdout


@pytest.mark.parametrize(("command", "kind"), [
    ("cat -n src/mod.py", "read"), ("sed -n '1,8p' mod.py", "read"),
    ("pytest -q tests/test_mod.py::test_one", "test"),
    ("python -m unittest tests.test_mod", "test"),
    ("cat /proc/self/status", None), ("cat ../mod.py", None),
    ("cat mod.py | head", None), ("pytest > results", None),
    ("cat $(echo mod.py)", None), ("echo pytest", None),
    ("cat mod.py\nrm mod.py", None), ("sed -i 's/a/b/' mod.py", None),
])
def test_classifier(command, kind):
    assert classify("bash", {"command": command}, "/testbed", "/testbed") == kind
    assert classify("bash", {"command": command}, None, "/testbed") is None


@pytest.fixture
def ledger():
    log = LLMCallLog()
    runner = SimpleNamespace(docker=SimpleNamespace(_runtime_cwd="/testbed"), call_log=log)
    return EpisodeLedger(runner, "/testbed")


def wrap(ledger, *, status=0, role="orchestrator"):
    async def execute(ctx, raw):
        command = json.loads(raw)["command"]
        _LAST_TOOL_EVENT_PAIR.set((
            CmdRunAction(command=command),
            CmdOutputObservation(command=command, exit_code=status, content="full body"),
        ))
        return "visible body"

    inner = AsyncMock(side_effect=execute)
    tool = SimpleNamespace(name="bash", on_invoke_tool=inner)
    ledger.wrap_tools([tool], role)
    hooks = LLMCallLogHooks(ledger.runner.call_log, role, role)

    async def call(command):
        log = ledger.runner.call_log
        i = len(log.turns)
        ctx = SimpleNamespace(tool_call_id=f"call_{i}")
        turn = log.record_turn(Turn(
            agent_id=role, agent_type=role, turn_index=i,
            parsed_actions=[{"name": "bash", "call_id": ctx.tool_call_id}],
        ))
        hooks._current_turn = turn
        result = await tool.on_invoke_tool(ctx, json.dumps({"command": command}))
        await hooks.on_tool_end(ctx, None, tool, result)
        return result, log.to_dicts()[i]["observations"][0]
    return inner, call


async def test_exact_replay_and_cross_role_invalidation(ledger):
    original, run = wrap(ledger)
    other, run_other = wrap(ledger, role="librarian")
    command = "cat mod.py"
    first, first_obs = await run(command)
    second, second_obs = await run(command)
    assert first == second == "visible body"
    assert first_obs["payload"] == second_obs["payload"] == "full body"
    assert second_obs["exec_stats"]["exit_code"] == 0
    assert second_obs["ledger_decision"]["source_turn"] == 0
    assert second_obs["ledger_decision"]["action"] == "replay"
    original.assert_awaited_once()
    await run(command)
    await run(command)
    assert original.await_count == 3
    await run_other(command)
    other.assert_awaited_once()
    await run_other("touch mod.py")
    await run(command)
    assert original.await_count == 4


async def test_tests_and_prompt_follow_generation(ledger):
    original, run = wrap(ledger)
    test = "pytest -q tests/test_mod.py"
    await run(test)
    _, obs = await run(test)
    assert obs["ledger_decision"]["action"] == "replay"
    original.assert_awaited_once()

    inner = SimpleNamespace(get_response=AsyncMock(return_value="reply"))
    original_prompt = [{"role": "user", "content": "task"}]
    response = await RepriseModel(inner, ledger, "orchestrator").get_response(
        "instructions", original_prompt,
    )
    assert response == "reply"
    sent = inner.get_response.await_args.args[1]
    assert sent[:-1] == original_prompt and len(original_prompt) == 1
    assert "already replayed" in sent[-1]["content"]
    assert len(sent[-1]["content"]) <= 1500
    await run("touch mod.py")
    await run(test)
    assert original.await_count == 3

    failing, run_failed = wrap(ledger, status=1, role="issue_analyzer")
    await run_failed(test)
    await run_failed(test)
    assert failing.await_count == 2


async def test_concurrent_mutation_blocks_replay_and_decisions_stay_local(ledger):
    started, release = asyncio.Event(), asyncio.Event()
    original, run = wrap(ledger)
    await run("cat mod.py")

    async def mutate(ctx, raw):
        started.set()
        await release.wait()
        return "mutated"

    mutation = ledger._wrap("bash", mutate, "issue_analyzer")
    writing = asyncio.create_task(mutation(SimpleNamespace(), '{"command":"touch mod.py"}'))
    await started.wait()
    reading = asyncio.create_task(run("cat mod.py"))
    await asyncio.sleep(0)
    assert not reading.done()
    release.set()
    await writing
    _, obs = await reading
    assert original.await_count == 2
    assert obs["ledger_decision"]["action"] == "execute"
    assert REPRISE_TOOL_DECISION.get().generation == 0


async def test_sdk_runner_records_replay_and_sent_prompt(ledger):
    from agents import Agent, RunConfig, Runner, function_tool
    from agents.items import ModelResponse
    from agents.usage import Usage
    from openai.types.responses import ResponseFunctionToolCall

    execute = AsyncMock(return_value="workspace source")

    @function_tool
    async def bash(command: str) -> str:
        _LAST_TOOL_EVENT_PAIR.set((
            CmdRunAction(command=command),
            CmdOutputObservation(command=command, exit_code=0, content="workspace source"),
        ))
        return await execute(command)

    @function_tool
    async def submit() -> str:
        return "finished"

    ledger.wrap_tools([bash, submit], "orchestrator")

    def reply(call_id, name, arguments):
        item = ResponseFunctionToolCall(
            type="function_call", call_id=call_id, name=name, arguments=arguments,
        )
        return ModelResponse(output=[item], usage=Usage(), response_id=None)

    inner = SimpleNamespace(
        get_retry_advice=lambda request: None,
        get_response=AsyncMock(side_effect=[
            reply("first", "bash", '{"command":"cat mod.py"}'),
            reply("second", "bash", '{"command":"cat mod.py"}'),
            reply("finish", "submit", "{}"),
        ]),
    )
    agent = Agent(
        name="orchestrator",
        model=RepriseModel(inner, ledger, "orchestrator"),
        tools=[bash, submit],
        tool_use_behavior={"stop_at_tool_names": ["submit"]},
    )
    log = ledger.runner.call_log
    hooks = LLMCallLogHooks(log, "orchestrator_0", "orchestrator")
    await Runner.run(agent, "task", hooks=hooks, run_config=RunConfig(tracing_disabled=True))

    execute.assert_awaited_once_with("cat mod.py")
    assert log.turns[1].observations[0].ledger_decision.action == "replay"
    assert log.turns[2].llm_input[-1]["content"].endswith("already replayed")
    assert log.turns[2].observations[0].ledger_decision is None


def test_gate_requires_both_quality_and_energy(tmp_path):
    baseline = [{"passed": True, "joules": 100}]
    assert compare(baseline, [{"passed": True, "joules": 80}], resamples=100)["passes"]
    assert not compare(baseline, [{"passed": False, "joules": 80}], resamples=100)["passes"]
    assert not compare(baseline, [{"passed": True, "joules": 99}], resamples=100)["passes"]
    with pytest.raises(ValueError, match="one final result"):
        load_episode(tmp_path, "task", "reprise", 0)
