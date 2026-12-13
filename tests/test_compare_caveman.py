import json

import pytest
import yaml

from analysis.compare_caveman import ARMS, build_report, main


@pytest.fixture
def matrix(tmp_path):
    spec = {
        "base": {"benchmark": "swe_bench", "model": "test-model"},
        "matrix": {"task_id": ["task-a", "task-b"], "agent": list(ARMS), "seed": [0]},
    }
    spec_path = tmp_path / "matrix.yaml"
    spec_path.write_text(yaml.safe_dump(spec))
    logs = tmp_path / "logs"
    logs.mkdir()
    manifest = {
        "spec": spec,
        "serving_fingerprint": "test-fingerprint",
        "dispatch_runs": [{"reset_prefix_cache": True, "serving_fingerprint": "test-fingerprint"}],
    }
    (logs / "_manifest.json").write_text(json.dumps(manifest))
    for task in spec["matrix"]["task_id"]:
        for arm, joules in zip(ARMS, (100, 75)):
            folder = logs / task / f"{arm}_seed0"
            folder.mkdir(parents=True)
            (folder / "SWEBenchEvaluator_result.json").write_text(json.dumps({
                "task_id": task, "seed": 0, "passed": True,
                "energy": {"total_joules_clean": joules},
            }))
    return spec_path, logs


def test_complete_pairs_pass_without_reprise(matrix, monkeypatch, capsys):
    spec, logs = matrix
    monkeypatch.setattr("sys.argv", ["compare_caveman", str(spec), str(logs)])
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["task_count"] == 2
    assert report["gate"]["mean_energy_savings"] == 0.25
    assert report["arms"][ARMS[1]]["resolved"] == 2


def test_resolve_regression_fails_gate(matrix, monkeypatch, capsys):
    spec, logs = matrix
    path = logs / "task-a" / f"{ARMS[1]}_seed0" / "SWEBenchEvaluator_result.json"
    data = json.loads(path.read_text())
    data["passed"] = False
    path.write_text(json.dumps(data))
    monkeypatch.setattr("sys.argv", ["compare_caveman", str(spec), str(logs)])
    assert main() == 1
    assert not json.loads(capsys.readouterr().out)["gate"]["passes"]


def test_missing_pair_is_rejected(matrix):
    spec, logs = matrix
    (logs / "task-a" / f"{ARMS[1]}_seed0" / "SWEBenchEvaluator_result.json").unlink()
    with pytest.raises(ValueError, match="expected one final result"):
        build_report(spec, logs)


@pytest.mark.parametrize("change", ["warm_cache", "different_worker", "different_spec"])
def test_invalid_provenance_is_rejected(matrix, change):
    spec, logs = matrix
    path = logs / "_manifest.json"
    manifest = json.loads(path.read_text())
    if change == "warm_cache":
        manifest["dispatch_runs"][0]["reset_prefix_cache"] = False
    elif change == "different_worker":
        manifest["dispatch_runs"][0]["serving_fingerprint"] = "different"
    else:
        manifest["spec"]["matrix"]["task_id"] = ["task-a"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        build_report(spec, logs)
