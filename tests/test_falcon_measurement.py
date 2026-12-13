"""FALCON measurement and registry boundaries (spec 0004, AC-1, AC-9)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_pipeline.agents import AGENT_REGISTRY, create_agent
from eval_pipeline.agents.mas.boad_librarian import BOADLibrarianMASRunner
from eval_pipeline.agents.mas.falcon import FalconMASRunner
from eval_pipeline.agents.observability.episode_window import (
    evaluate_window,
    parse_request_counts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── full episode window ──────────────────────────────────────────────────
IDENT = {"serving_boot_id": "boot-a", "host_boot_id": "host-1", "gpu_uuids": ["GPU-x"]}


def snap(mj, *, t=0.0, quiescent=True, **ident):
    energy = {**IDENT, **ident, "gpus_mJ": mj}
    return {"t_mono": t, "energy": energy, "requests": {"running": 0.0, "waiting": 0.0},
            "quiescent": quiescent}


def test_valid_window_reports_raw_counter_difference():
    w = evaluate_window(snap([1_000_000], t=10), snap([1_250_000], t=20))
    assert w["valid"] and w["joules"] == 250.0 and w["seconds"] == 10
    assert w["invalid_reasons"] == []


@pytest.mark.parametrize("end,reason", [
    (snap([2_000_000], serving_boot_id="boot-b"), "continuity_identity_changed"),
    (snap([2_000_000], gpu_uuids=["GPU-y"]), "continuity_identity_changed"),
    (snap([2_000_000], host_boot_id=None), "missing_continuity_identity"),
    (snap([500_000]), "counter_decreased"),
    (snap([2_000_000, 1]), "counter_shape_mismatch"),
    (snap([None]), "counter_missing"),
    (snap([float("nan")]), "counter_not_finite"),
    (snap([2_000_000], quiescent=False), "end_not_quiescent"),
    ({"t_mono": 1, "error": "no_energy_url"}, "end_snapshot_error: no_energy_url"),
])
def test_invalid_windows_keep_energy_missing(end, reason):
    w = evaluate_window(snap([1_000_000]), end)
    assert not w["valid"] and w["joules"] is None
    assert reason in w["invalid_reasons"]


def test_window_without_identity_is_invalid_even_with_counters():
    start = {"t_mono": 0, "energy": {"gpus_mJ": [0]}, "quiescent": True}
    end = {"t_mono": 1, "energy": {"gpus_mJ": [5]}, "quiescent": True}
    w = evaluate_window(start, end)
    assert not w["valid"] and "missing_continuity_identity" in w["invalid_reasons"]


def test_cleanup_problems_invalidate_window():
    w = evaluate_window(snap([0]), snap([10]), extra_invalid=["falcon_quarantine"])
    assert not w["valid"] and w["joules"] is None


def test_metrics_parse_sums_labeled_series():
    text = (
        '# HELP vllm:num_requests_running x\n'
        'vllm:num_requests_running{model_name="m",engine="0"} 1.0\n'
        'vllm:num_requests_running{model_name="m",engine="1"} 2.0\n'
        'vllm:num_requests_waiting{model_name="m"} 0.0\n'
    )
    assert parse_request_counts(text) == {"running": 3.0, "waiting": 0.0}


# ── serving identity fields ──────────────────────────────────────────────
def test_energy_snapshot_carries_continuity_identity(monkeypatch, tmp_path):
    mod = _load("vllm_with_energy_identity", REPO_ROOT / "scripts/serving/vllm_with_energy.py")
    boot = tmp_path / "boot_id"
    boot.write_text("1234-host\n")
    monkeypatch.setattr(mod.pynvml, "nvmlDeviceGetUUID", lambda h: f"GPU-{h}".encode())
    monkeypatch.setattr(mod.pynvml, "nvmlDeviceGetTotalEnergyConsumption", lambda h: 42)
    monkeypatch.setattr(mod.pynvml, "nvmlDeviceGetPowerUsage", lambda h: 100_000)
    monkeypatch.setattr(mod, "_read_host_boot_id", lambda path=str(boot): open(path).read().strip())
    ident = mod._init_identity(["a", "b"])
    assert ident["host_boot_id"] == "1234-host"
    assert ident["gpu_uuids"] == ["GPU-a", "GPU-b"]
    assert ident["serving_boot_id"] != mod._init_identity(["a"])["serving_boot_id"]
    monkeypatch.setattr(mod, "_HANDLES", ["a", "b"])
    monkeypatch.setattr(mod, "_IDENTITY", ident)
    s = mod._energy_snapshot()
    assert s["gpus_mJ"] == [42, 42] and s["gpu_uuids"] == ["GPU-a", "GPU-b"]
    assert s["serving_boot_id"] == ident["serving_boot_id"] and s["host_boot_id"] == "1234-host"


# ── registry and control preservation (AC-1) ─────────────────────────────
PUBLISHED_AND_EXISTING = {
    "vanilla", "librarian", "librarian_caveman", "librarian_rag", "hyperagent",
    "hyperagent_caveman", "hyperagent_lastn", "hyperagent_librarian",
    "hyperagent_librarian_caveman", "hyperagent_librarian_rag",
    "hyperagent_librarian_nopersist", "hyperagent_librarian_nopointer",
    "hyperagent_librarian_noscope", "hyperagent_librarian_nofresh",
    "hyperagent_exec_librarian", "boad", "boad_caveman", "boad_lastn", "boad_librarian",
    "thrift", "reprise", "boad_librarian_caveman", "boad_librarian_rag",
    "boad_librarian_nopersist", "boad_librarian_nopointer", "boad_librarian_noscope",
    "boad_librarian_nofresh",
}


def test_existing_keys_unchanged_and_falcon_keys_added():
    assert PUBLISHED_AND_EXISTING <= set(AGENT_REGISTRY)
    assert set(AGENT_REGISTRY) - PUBLISHED_AND_EXISTING == {"falcon_validation", "falcon_graph"}
    control = create_agent("boad_librarian_caveman")
    assert type(control) is BOADLibrarianMASRunner


def test_falcon_validation_forces_switches():
    r = create_agent("falcon_validation", caveman_level=None, thrift=True, execution_ledger=True)
    assert isinstance(r, FalconMASRunner)
    assert (r.caveman_level, r.thrift, r.execution_ledger, r.falcon_mode) == ("full", False, False, "validation")
    with pytest.raises(ValueError):
        create_agent("falcon_validation", falcon_mode="ranked")


def test_falcon_graph_forces_fixed_order():
    r = create_agent("falcon_graph", caveman_level=None, thrift=True)
    assert (r.caveman_level, r.thrift, r.execution_ledger, r.falcon_mode) == ("full", False, False, "fixed")
    with pytest.raises(ValueError):
        create_agent("falcon_graph", falcon_mode="validation")


@pytest.mark.parametrize("mode,exc", [("ranked", NotImplementedError), ("bogus", ValueError)])
def test_unbuilt_modes_refuse(mode, exc):
    with pytest.raises(exc):
        FalconMASRunner(falcon_mode=mode)


def test_control_hooks_are_noops_and_falcon_adds_validation():
    control = create_agent("boad_librarian_caveman")
    runtime = SimpleNamespace(run_timeout=10, bash_timeout=10, max_observation_length=100)
    assert control._orchestrator_system_suffix("/testbed") == ""
    assert control._orchestrator_extra_tools("/testbed", runtime) == []
    assert control._issue_analyzer_system_suffix("/testbed") == ""
    assert control._issue_analyzer_extra_tools("/testbed", runtime) == []
    orch = SimpleNamespace(tool_use_behavior={"stop_at_tool_names": ["submit"]})
    control._configure_orchestrator(orch)
    assert orch.tool_use_behavior == {"stop_at_tool_names": ["submit"]}

    falcon = create_agent("falcon_validation")
    orch_suffix = falcon._orchestrator_system_suffix("/testbed")
    ia_suffix = falcon._issue_analyzer_system_suffix("/testbed")
    for suffix in (orch_suffix, ia_suffix):
        assert "<VALIDATION>" in suffix
        assert "before reporting or submitting" in suffix
        assert "committed with git are still candidate changes" in suffix
    # Only the orchestrator is told about the submit reminder.
    assert "returned to you once with a reminder" in orch_suffix
    assert "reminder" not in ia_suffix
    for role, tools in (("orchestrator", falcon._orchestrator_extra_tools("/testbed", runtime)),
                        ("issue_analyzer", falcon._issue_analyzer_extra_tools("/testbed", runtime))):
        assert [t.name for t in tools] == ["validate_patch"], role
        props = tools[0].params_json_schema["properties"]
        assert set(props) == {"command", "kind", "setup_command", "failure_marker"}
        assert set(tools[0].params_json_schema["required"]) >= {"command", "kind"}


def test_artifact_dir_must_stay_under_episode_log(tmp_path):
    r = create_agent("falcon_validation", falcon_artifact_dir="../escape")
    r._live_log_dir = str(tmp_path)
    with pytest.raises(ValueError):
        r._artifact_dir()
    ok = create_agent("falcon_validation")
    ok._live_log_dir = str(tmp_path)
    assert ok._artifact_dir() == tmp_path / "falcon"


# ── pipeline path (regression: the smoke episode lost these fields) ──────
async def test_pipeline_invoke_records_falcon_output_and_window():
    from eval_pipeline.pipeline.episode import EpisodeRunner

    class FakeAgent:
        _run_started = None
        docker = None
        call_log = None

        def _make_runtime_config(self):
            return SimpleNamespace(run_timeout=60)

        async def run_with_executor(self, instruction, work_dir, *, executor, runtime):
            assert self._run_started is not None

        async def _close_episode_window(self):
            return {"valid": False, "invalid_reasons": ["missing_continuity_identity"]}

        def _extra_raw_output(self):
            return {"falcon": {"quarantine": "late image"}}

    runner = EpisodeRunner.__new__(EpisodeRunner)
    runner.agent = FakeAgent()
    result = await runner._invoke_agent("c", "task", "/testbed")
    assert result.raw_output["falcon"] == {"quarantine": "late image"}
    assert result.raw_output["episode_energy_window"]["invalid_reasons"] == ["missing_continuity_identity"]
