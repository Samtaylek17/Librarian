"""Clone environment parity without Docker (spec 0005, AC-14 to AC-18).

The preamble script runs under the host's bash with its fixed paths
(``/falcon_exec`` and ``/etc/bash.bashrc``) pointed at a temporary folder,
so every startup file case is deterministic. The runner tests stub the
sandbox. Real image behavior is covered in ``test_falcon_sandbox.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from eval_pipeline.agents.execution.falcon_sandbox import (
    _RUN_SH,
    PREAMBLE_DIGEST,
    PREAMBLE_SH,
    EXEC_DIR,
    IsolatedResult,
    Snapshot,
    StreamCapture,
    environment_record,
    parse_marker_tar,
    preamble_outcome,
)
from eval_pipeline.agents.mas.falcon import (
    ENVIRONMENT_FAILED_TEMPLATE,
    VALIDATION_BLOCK,
)
from eval_pipeline.agents.runtime.falcon import SCHEMA_VERSION, FalconLimits, decide_gate

from test_falcon_gate import make_runner, tar_of


# ── Preamble under host bash ─────────────────────────────────────────────
class Clone:
    """One fake clone: exec dir, system rc, home, and repository root."""

    def __init__(self, root: Path):
        self.exec = root / "exec"
        self.home = root / "home"
        self.repo = root / "repo"
        self.etc_rc = root / "etc_bash.bashrc"
        for d in (self.exec, self.home, self.repo):
            d.mkdir()

    def run(self, *, setup: str = ":", command: str = "true", home: bool = True,
            timeout: float = 20) -> subprocess.CompletedProcess:
        script = _RUN_SH.replace(EXEC_DIR, str(self.exec)).replace("/etc/bash.bashrc", str(self.etc_rc))
        (self.exec / "run.sh").write_text(script)
        (self.exec / "setup.sh").write_text(setup + "\n")
        (self.exec / "command.sh").write_text(command + "\n")
        env = {"PATH": os.environ["PATH"]}
        if home:
            env["HOME"] = str(self.home)
        return subprocess.run(["bash", "--noprofile", "--norc", str(self.exec / "run.sh")],
                              cwd=self.repo, env=env, capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)

    def markers(self) -> dict[str, bytes]:
        out = {p.name: p.read_bytes() for p in self.exec.iterdir()
               if p.name not in ("run.sh", "setup.sh", "command.sh", "preamble.log")}
        log = self.exec / "preamble.log"
        out["preamble.tail"] = log.read_bytes()[-8192:] if log.exists() else b""
        return out

    def env(self) -> dict:
        m = self.markers()
        status, _ = preamble_outcome(m)
        return environment_record(m, status)


@pytest.fixture
def clone(tmp_path):
    return Clone(tmp_path)


def test_environment_startup_files_run_in_order_and_activate(clone):
    (clone.home / "bin").mkdir()
    fake = clone.home / "bin" / "python"
    fake.write_text("#!/bin/sh\necho fake\n")
    fake.chmod(0o755)
    clone.etc_rc.write_text('echo "etc" >> "$HOME/order"\n')
    (clone.home / ".bashrc").write_text(
        f'echo "home" >> "$HOME/order"\nexport PATH="{clone.home}/bin:$PATH"\n'
        "export CONDA_DEFAULT_ENV=testbed\n"
    )
    r = clone.run(command='echo "PY=$(command -v python)"')
    assert (clone.home / "order").read_text().split() == ["etc", "home"]
    assert r.stdout.strip() == f"PY={fake}"
    env = clone.env()
    assert env["preamble_status"] == "ok"
    assert env["python_path"] == str(fake)
    assert env["conda_default_env"] == "testbed"
    assert env["home"] == str(clone.home)
    assert env["uid"] == os.getuid()
    assert isinstance(env["preamble_seconds"], float)
    assert [f["status"] for f in env["startup_files"]] == [0, 0]
    assert all(f["sha256"].startswith("sha256:") for f in env["startup_files"])


def test_environment_ps1_is_set_for_guarded_rc(clone):
    clone.etc_rc.write_text('[ -z "$PS1" ] && return\nexport FROM_ETC=1\n')
    r = clone.run(command='echo "ETC=${FROM_ETC:-unset} PS1=$PS1"')
    assert r.stdout.strip() == "ETC=1 PS1=$"


def test_environment_preamble_output_never_reaches_streams(clone):
    (clone.home / ".bashrc").write_text("echo RC_OUT; echo RC_ERR >&2\n")
    r = clone.run(command="echo CMD_OUT; echo CMD_ERR >&2")
    assert r.stdout == "CMD_OUT\n" and r.stderr == "CMD_ERR\n"
    log = clone.env()["preamble_log"]
    assert "RC_OUT" in log and "RC_ERR" in log


def test_environment_nonzero_source_fails_before_setup(clone):
    (clone.home / ".bashrc").write_text("echo broken >&2\nreturn 3\n")
    r = clone.run(setup="touch SETUP_RAN", command="echo CMD")
    assert r.stdout == "" and not (clone.repo / "SETUP_RAN").exists()
    m = clone.markers()
    assert "setup_status" not in m and "env_fingerprint" not in m
    status, detail = preamble_outcome(m)
    assert status == "startup_file_failed"
    assert detail == f"{clone.home}/.bashrc\t3"
    env = environment_record(m, status)
    assert env["startup_files"][1]["status"] == 3
    assert env["python_path"] is None


def test_environment_failure_stops_at_first_file(clone):
    clone.etc_rc.write_text("false\n")
    (clone.home / ".bashrc").write_text("touch \"$HOME/HOME_RC_RAN\"\n")
    clone.run()
    assert not (clone.home / "HOME_RC_RAN").exists()
    env = clone.env()
    assert env["preamble_status"] == "startup_file_failed"
    assert [f["status"] for f in env["startup_files"]] == [1, "not_reached"]


@pytest.mark.parametrize("ending", ["exit 0", "exec sh"])
def test_environment_rc_that_ends_the_shell_is_exited(clone, ending):
    (clone.home / ".bashrc").write_text(ending + "\n")
    r = clone.run(setup="touch SETUP_RAN", command="echo CMD")
    assert "CMD" not in r.stdout and not (clone.repo / "SETUP_RAN").exists()
    status, path = preamble_outcome(clone.markers())
    assert (status, path) == ("startup_file_exited", f"{clone.home}/.bashrc")
    assert clone.env()["startup_files"][1]["status"] == "started"


def test_environment_options_and_cwd_restored(clone):
    (clone.home / ".bashrc").write_text("set -eu\ncd /\n")
    r = clone.run(command='echo "FLAGS=$- PWD=$PWD"; echo "${UNSET_VAR:-ok}"; false; echo after')
    flags = r.stdout.split()[0]
    assert "e" not in flags.removeprefix("FLAGS=") and "u" not in flags.removeprefix("FLAGS=")
    assert f"PWD={clone.repo}" in r.stdout
    assert r.stdout.rstrip().endswith("after")


def test_environment_rc_aliases_and_functions_cannot_rewrite_preamble(clone):
    (clone.home / ".bashrc").write_text(
        "shopt -s expand_aliases\nalias printf=false\nprintf() { :; }\ncd() { :; }\n"
    )
    r = clone.run(command='echo "ARGS=$#"')
    assert r.stdout.strip() == "ARGS=0"
    env = clone.env()
    assert env["preamble_status"] == "ok" and env["home"] == str(clone.home)


def test_environment_no_home(clone):
    r = clone.run(home=False, command="echo CMD")
    assert r.stdout == "CMD\n"
    env = clone.env()
    assert env["preamble_status"] == "ok"
    assert env["startup_files"][1] == {"path": "$HOME/.bashrc", "sha256": None, "status": "no_home"}
    assert env["home"] is None


def test_environment_no_startup_files_matches_old_behavior(clone):
    r = clone.run(setup="export V=1; cd /tmp", command='echo "V=$V PWD=$PWD"')
    assert r.stdout == "V=1 PWD=/tmp\n"
    env = clone.env()
    assert env["preamble_status"] == "ok"
    assert [f["status"] for f in env["startup_files"]] == ["unreadable", "unreadable"]


def test_environment_fingerprint_escapes_and_caps(clone):
    weird = 'a"b\\c' + "x" * 5000
    (clone.home / ".bashrc").write_text(f"export VIRTUAL_ENV='{weird}'\nexport PATH=\"$PATH:/q\\\"x\"\n")
    clone.run()
    env = clone.env()
    assert env["virtual_env"] == weird
    assert env["path"].endswith('/q"x')
    assert len(env["path"].encode()) <= 4096


def test_environment_preamble_vars_do_not_leak(clone):
    # ``__falcon_setup_rc`` predates the preamble and is set by the setup step.
    r = clone.run(command="declare -p | grep __falcon_ | grep -vc __falcon_setup_rc || true; "
                          "declare -F | grep -c __falcon || true")
    assert r.stdout.split() == ["0", "0"]


def test_environment_marker_tar_roundtrip():
    data = tar_of({"preamble.tail": b"log", "preamble_status": b"ok\n", "preamble_started": b""})
    m = parse_marker_tar(data)
    assert preamble_outcome(m) == ("ok", None)
    assert parse_marker_tar(b"not a tar") is None
    assert preamble_outcome({}) == (None, None)


# ── Runner wiring with a stubbed sandbox ─────────────────────────────────
def _stub_clone(runner, st, result_factory):
    sandbox = st.sandbox
    sandbox.check_capturable = _noop

    async def capture(*, timeout):
        entry = sandbox.ledger.reserve("image", "prevalidation")
        return Snapshot(entry.name, "sha256:img", "sha256:snap", entry.op_id, 0.1)

    async def run_isolated(snapshot, **kw):
        entry = sandbox.ledger.reserve("container", kw["purpose"])
        return result_factory(entry.op_id)

    async def release(entry):
        entry.state = "removed"

    sandbox.capture, sandbox.run_isolated, sandbox.release = capture, run_isolated, release


async def _noop(*_a, **_k):
    return None


FAILED_ENV = {
    "preamble_status": "startup_file_failed",
    "startup_files": [{"path": "/etc/bash.bashrc", "sha256": None, "status": 0},
                      {"path": "/root/.bashrc", "sha256": "sha256:ab", "status": 3}],
    "home": "/root", "uid": 0, "python_path": None, "python3_path": None,
    "preamble_seconds": None, "conda_default_env": None, "virtual_env": None, "path": None,
    "preamble_log": "x" * 5000 + "conda: broken",
}


def _env_failed(op_id):
    out = StreamCapture(1024)
    out.feed(b"SHOULD_NOT_APPEAR")
    return IsolatedResult("environment_failed", None, None, out, StreamCapture(1024), 0.0, op_id,
                          environment=FAILED_ENV, reason="startup_file_failed")


async def test_environment_failed_is_blocked_and_not_validated(tmp_path):
    runner, st = make_runner(tmp_path)
    _stub_clone(runner, st, _env_failed)
    text = await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "", "BUG")
    ev = st.validations[-1]
    assert ev.status == "environment_failed" and ev.error_reason == "startup_file_failed"
    assert ev.output is None and ev.environment == FAILED_ENV
    assert ev.trigger == {"eligible": False, "reason": "operation_environment_failed", "round_number": None}
    assert st.rounds == [] and st.allowance.reserved == []
    expected = ENVIRONMENT_FAILED_TEMPLATE.format(file="/root/.bashrc", reason="startup_file_failed")
    assert f"result: {expected}" in text
    assert "SHOULD_NOT_APPEAR" not in text and "environment: python=" not in text
    assert text.endswith("conda: broken") and "x" * 2100 not in text
    decision, reason, _ = decide_gate(
        already_withheld=False, current_fingerprint=ev.repair_fingerprint, read_failed=False,
        initial_fingerprint=st.initial.repair_fingerprint, validations=st.validations,
        remaining_seconds=900, limits=FalconLimits())
    assert (decision, reason) == ("withheld", "unvalidated_change")
    saved = st.to_dict()
    assert saved["coverage"]["environment_failed"] == 1
    assert saved["coverage"]["validations_by_role_status"] == {"orchestrator:environment_failed": 1}
    assert saved["schema_version"] == SCHEMA_VERSION == 10
    assert saved["validations"][0]["environment"]["preamble_status"] == "startup_file_failed"


async def test_environment_line_ends_every_other_result(tmp_path):
    runner, st = make_runner(tmp_path)
    ok_env = dict(FAILED_ENV, preamble_status="ok", python_path="/opt/miniconda3/envs/testbed/bin/python")

    def setup_failed(op_id):
        return IsolatedResult("setup_failed", None, 1, StreamCapture(1024), StreamCapture(1024),
                              0.0, op_id, environment=ok_env)

    _stub_clone(runner, st, setup_failed)
    text = await runner._validate_patch("c1", "true", "reproduction", "false", "BUG")
    assert text.splitlines()[-1] == "environment: python=/opt/miniconda3/envs/testbed/bin/python"
    rejected = await runner._validate_patch("c2", "", "reproduction", "", "BUG")
    assert rejected.splitlines()[-1] == "environment: python=none"


def test_environment_preamble_digest_in_metadata(tmp_path):
    runner, st = make_runner(tmp_path)
    assert st.to_dict()["environment_preamble_digest"] == PREAMBLE_DIGEST
    assert PREAMBLE_DIGEST.startswith("sha256:") and PREAMBLE_SH in _RUN_SH


def test_environment_instruction_sentence_replaced():
    new = ("- setup_command runs first, in the same shell as the command. That shell starts like a "
           "fresh bash session of yours: your shell startup files run, so the default environment "
           "is already active. It has no network. Files you installed or edited carry over; "
           "exports, cd, or environment activations you typed later in bash do not, so put those "
           "in setup_command.")
    assert new in VALIDATION_BLOCK.splitlines()
    assert "is NOT inherited" not in VALIDATION_BLOCK
