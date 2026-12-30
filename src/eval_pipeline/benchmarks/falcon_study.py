"""FALCON development study setup and freeze (spec 0004, child spec 0010).

Pure helpers shared by ``scripts/make_falcon_matrix.py``,
``scripts/freeze_falcon_study.py``, ``scripts/pin_falcon_verified.py`` and the
``run_matrix.py --freeze`` preflight: the frozen base settings, generated
matrices, record digests, git tree identity, the serving contract, and the
checks a frozen dispatch must pass. Nothing here talks to a model.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

# AC-68: the one study model, for every stage.
MODEL = "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic"

SAMPLING = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0,
    "presence_penalty": 0.0, "repetition_penalty": 1.0,
}
# AC-69: the caveman_500 base with every default written out. The generator
# adds ``benchmark_dataset`` (the pinned snapshot file).
BASE: dict[str, Any] = {
    "benchmark": "swe_bench",
    "model": MODEL,
    "max_observation_length": 30000,
    "max_iterations": 1000,
    "run_timeout": 36000,
    "bash_timeout": 1800,
    "eval_timeout": 1800,
    "limit_cpus": 4.0,
    "limit_memory": "16g",
    "limit_memory_swap": "16g",
    **SAMPLING,
}

ORDER_SEED = 20261202
DISPATCH = {"group_by": "task_id", "order_seed": ORDER_SEED}
CALIBRATION_AGENT = "falcon_graph"
CALIBRATION_SEEDS = (0, 1, 2)
# Spec 0012, AC-100: the control runs the same orchestrator loop as FALCON.
SCORED_ARMS = ("boad_librarian_caveman_streak", "falcon_validation", "falcon_prose",
               "falcon_graph", "falcon")
SCORED_SEED = 0
RANKED_ARM = "falcon"
SETS = ("calibration", "scored")

# AC-76: the calibration stopping rule (families come from ``families()``,
# imported lazily so the dispatcher does not load the agents package).
MIN_EXECUTIONS = 5
MAX_PASSES = 3

# AC-74: the code a freeze pins, by git object.
FROZEN_TREES = ("src", "scripts", "analysis", "third_party")
FROZEN_BLOB = "pyproject.toml"
FROZEN_PATHS = (*FROZEN_TREES, FROZEN_BLOB)

# The fingerprinted ``/experiment-info`` fields (``_build_experiment_info`` in
# scripts/serving/vllm_with_energy.py) except the two repository ones, which
# the ``scripts`` tree check replaces.
CONTRACT_FIELDS = (
    "reproduction_status", "image_digest", "cuda_compatibility_enabled",
    "model", "model_revision", "tokenizer_revision", "tool_call_parser",
    "software", "driver_version", "gpu_contract", "launch_argv",
)

DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
CODE_RECORD = "falcon_freeze_code"
STUDY_RECORD = "falcon_freeze_study"
PINS_RECORD = "falcon_verified_pins"
SCHEMA_VERSION = 1
FALCON_CONFIG_DIR = Path("configs/experiments/falcon")
SCORED_MATRIX = "falcon_dev_scored.yaml"


def families() -> tuple[str, ...]:
    from eval_pipeline.agents.runtime.falcon_graph import COST_FAMILIES

    return tuple(COST_FAMILIES)


class StudyError(Exception):
    """A refusal: the message says what is wrong and what to do."""


# --- records -----------------------------------------------------------------

def record_digest(record: dict[str, Any]) -> str:
    """The ``dev_tasks.json`` convention: sha256 of the record without
    ``created_at`` and ``digest``, keys sorted, compact separators."""
    body = {k: v for k, v in record.items() if k not in ("created_at", "digest")}
    data = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def write_once(path: Path, record: dict[str, Any]) -> Path:
    """Write a JSON record that is never rewritten."""
    path = Path(path)
    if path.exists():
        raise StudyError(f"{path} exists; records are never overwritten. A change makes a new version.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def next_version(directory: Path, stem: str) -> tuple[int, Path]:
    """The next unused ``<stem><n>.json`` (``n`` from 1)."""
    pat = re.compile(re.escape(stem) + r"(\d+)\.json$")
    used = [int(m.group(1)) for p in Path(directory).glob(f"{stem}*.json") if (m := pat.match(p.name))]
    n = max(used, default=0) + 1
    return n, Path(directory) / f"{stem}{n}.json"


def load_record(path: Path, record: str | None = None) -> dict[str, Any]:
    """Load a record and check its own digest."""
    data = json.loads(Path(path).read_text())
    if record is not None and data.get("record") != record:
        raise StudyError(f"{path} is a {data.get('record')!r} record, expected {record!r}")
    if data.get("digest") != record_digest(data):
        raise StudyError(f"{path}: its digest field {data.get('digest')} does not match its "
                         f"content {record_digest(data)}; the record was edited")
    return data


def resolve(repo: Path, path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(repo) / p


def rel(repo: Path, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(repo).resolve()))
    except ValueError:
        return str(Path(path).resolve())


# --- base settings and generated matrices (AC-69, AC-72, AC-73) ---------------

def profile_mismatches() -> list[str]:
    """AC-69: the Gemma profile's sampling must equal the frozen base."""
    from eval_pipeline.agents.llm.profiles import get_profile

    sampling = get_profile(MODEL).sampling
    return [f"llm/profiles.py Gemma {k} is {sampling.get(k)!r}, the study base has {v!r}"
            for k, v in SAMPLING.items() if sampling.get(k) != v]


def calibration_matrix_name(seed: int) -> str:
    return f"falcon_dev_calibration_s{seed}.yaml"


def _task_digests(manifest: dict[str, Any], set_name: str) -> dict[str, str]:
    by_id = {c["id"]: c for cands in manifest.get("candidates", {}).values() for c in cands}
    images: dict[str, str] = {}
    for entry in manifest.get(set_name) or []:
        iid = entry["id"]
        cand = by_id.get(iid)
        if cand is None or cand.get("outcome") != "passed":
            outcome = cand.get("outcome") if cand else "no candidate entry"
            raise StudyError(f"{iid}: manifest outcome is {outcome!r}, not 'passed'")
        digest = cand.get("image_digest")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise StudyError(f"{iid}: manifest image digest {digest!r} is not sha256:<64 hex>")
        images[iid] = digest
    if not images:
        raise StudyError(f"the manifest has no {set_name} tasks")
    return images


def make_matrix(manifest: dict[str, Any], *, manifest_path: str, set_name: str,
                seed: int | None = None, table_path: str | None = None) -> dict[str, Any]:
    """One generated development matrix (AC-72), as a dict ready to dump."""
    if set_name not in SETS:
        raise StudyError(f"--set must be one of {SETS}, not {set_name!r}")
    if manifest.get("record") != "falcon_dev_tasks":
        raise StudyError(f"{manifest_path} is not a falcon_dev_tasks manifest")
    if manifest.get("digest") != record_digest(manifest):
        raise StudyError(f"{manifest_path}: digest does not match its content; the manifest was edited")
    problems = profile_mismatches()
    if problems:
        raise StudyError("the model profile differs from the AC-69 base:\n  " + "\n  ".join(problems))
    images = _task_digests(manifest, set_name)
    base = {**BASE, "benchmark_dataset": manifest["development_dataset"]["snapshot_file"]}
    source = {"manifest": manifest_path, "manifest_digest": manifest["digest"], "set": set_name}
    task_ids = sorted(images)
    if set_name == "calibration":
        if seed not in CALIBRATION_SEEDS:
            raise StudyError(f"a calibration matrix needs --seed in {CALIBRATION_SEEDS}, not {seed!r}")
        if table_path is not None:
            raise StudyError("--table applies only to the scored matrix")
        title = Path(calibration_matrix_name(seed)).stem
        matrix = {"task_id": task_ids, "seed": [seed], "agent": [CALIBRATION_AGENT]}
        description = (f"FALCON development calibration pass s{seed} (spec 0010, AC-72, AC-76): "
                       f"{len(task_ids)} calibration tasks, {CALIBRATION_AGENT}, seed {seed}.")
        extra: dict[str, Any] = {}
    else:
        if seed not in (None, SCORED_SEED):
            raise StudyError(f"the scored matrix uses seed {SCORED_SEED}")
        if not table_path:
            raise StudyError("the scored matrix needs --table, the frozen cost table")
        title = Path(SCORED_MATRIX).stem
        matrix = {"task_id": task_ids, "seed": [SCORED_SEED], "agent": list(SCORED_ARMS)}
        description = (f"FALCON development scored study (spec 0010, AC-72): {len(task_ids)} "
                       f"scored tasks, five arms, seed {SCORED_SEED}.")
        extra = {"agent_fields": {RANKED_ARM: {"falcon_calibration_path": table_path}}}
    return {"title": title, "description": description, "source": source, "base": base,
            "matrix": matrix, "images": images, **extra, "dispatch": dict(DISPATCH)}


def dump_matrix(matrix: dict[str, Any]) -> str:
    return yaml.safe_dump(matrix, sort_keys=False, default_flow_style=False, width=200)


def write_matrix(path: Path, matrix: dict[str, Any], *, allow_identical: bool = False) -> Path:
    """Never overwrite. ``allow_identical`` accepts an existing byte equal file
    (a study freeze retried after a refusal regenerates the same matrix)."""
    text = dump_matrix(matrix)
    path = Path(path)
    if path.exists():
        if allow_identical and path.read_text() == text:
            return path
        raise StudyError(f"{path} exists; generated matrices are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(text)
    return path


def group_key(order_seed: int, task_id: str) -> str:
    return hashlib.sha256(f"{order_seed}:{task_id}".encode()).hexdigest()


def run_key(order_seed: int, task_id: str, agent: str, seed: int) -> str:
    return hashlib.sha256(f"{order_seed}:{task_id}:{agent}:{seed}".encode()).hexdigest()


def grouped_order(runs: list[dict[str, Any]], order_seed: int) -> list[dict[str, Any]]:
    """AC-73: groups by task ascending by seeded hash, runs inside a group by
    their own seeded hash."""
    return sorted(runs, key=lambda r: (group_key(order_seed, r["task_id"]),
                                       run_key(order_seed, r["task_id"], r["agent"], r.get("seed", 0))))


def task_ids_digest(task_ids: list[str]) -> str:
    data = json.dumps(sorted(task_ids), separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


# --- code identity (AC-74, AC-78) ---------------------------------------------

def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def code_identity(repo: Path, rev: str = "HEAD") -> dict[str, Any]:
    return {"trees": {p: git(repo, "rev-parse", f"{rev}:{p}") for p in FROZEN_TREES},
            "pyproject_blob": git(repo, "rev-parse", f"{rev}:{FROZEN_BLOB}")}


def dirty_frozen_paths(repo: Path) -> list[str]:
    """Uncommitted or untracked changes under the frozen paths."""
    out = git(repo, "status", "--porcelain", "--untracked-files=all", "--", *FROZEN_PATHS)
    return [ln for ln in out.splitlines() if ln.strip()]


def scripts_tree_at(repo: Path, commit: str | None) -> str | None:
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        return None
    try:
        return git(repo, "rev-parse", f"{commit}:scripts")
    except subprocess.CalledProcessError:
        return None


def harness_version() -> str:
    return importlib.metadata.version("swebench")


# --- serving contract ---------------------------------------------------------

def serving_contract(info: dict[str, Any]) -> dict[str, Any]:
    return {f: info.get(f) for f in CONTRACT_FIELDS}


def contract_hash(contract: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def lock_mismatches(info: dict[str, Any], lock: dict[str, Any], model: str = MODEL) -> list[str]:
    """A worker's ``/experiment-info`` against the lock entry for ``model``."""
    entry = (lock.get("models") or {}).get(model)
    if entry is None:
        return [f"{model} is absent from reproduction_lock.json"]
    want = {
        "model": model,
        "model_revision": entry.get("revision"),
        "tokenizer_revision": entry.get("revision"),
        "tool_call_parser": entry.get("tool_call_parser"),
        "reproduction_status": lock.get("reproduction_status"),
    }
    problems = [f"{k}: worker has {info.get(k)!r}, lock has {v!r}"
                for k, v in want.items() if info.get(k) != v]
    vllm = (info.get("software") or {}).get("vllm")
    if vllm != lock.get("vllm_version"):
        problems.append(f"software.vllm: worker has {vllm!r}, lock has {lock.get('vllm_version')!r}")
    argv = info.get("launch_argv") or []
    for flag, key in (("--reasoning-parser", "reasoning_parser"), ("--chat-template", "chat_template")):
        value = entry.get(key)
        got = argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None
        if got != value:
            problems.append(f"{flag}: worker launched with {got!r}, lock has {value!r}")
    return problems


# --- the frozen dispatch preflight (AC-78, AC-80, AC-81) ----------------------

def study_freeze_arg(freeze: dict[str, Any], matrix_sha256: str) -> str:
    """The one JSON argument ``run.py --study-freeze`` takes."""
    return json.dumps({"record": freeze["record"], "version": freeze["version"],
                       "digest": freeze["digest"], "matrix_sha256": matrix_sha256},
                      sort_keys=True, separators=(",", ":"))


def parse_study_freeze(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except ValueError as e:
        raise StudyError(f"--study-freeze is not valid JSON: {e}") from e
    keys = {"record", "version", "digest", "matrix_sha256"}
    if not isinstance(data, dict) or set(data) != keys:
        raise StudyError(f"--study-freeze needs exactly the keys {sorted(keys)}")
    if data["record"] not in (CODE_RECORD, STUDY_RECORD):
        raise StudyError(f"--study-freeze record {data['record']!r} is not a freeze record")
    if not isinstance(data["version"], int) or isinstance(data["version"], bool):
        raise StudyError("--study-freeze version must be an integer")
    for k in ("digest", "matrix_sha256"):
        if not isinstance(data[k], str) or not DIGEST_RE.fullmatch(data[k]):
            raise StudyError(f"--study-freeze {k} must be sha256:<64 hex>")
    return data


class FrozenStudy:
    """A freeze record loaded for dispatch, with its code freeze."""

    def __init__(self, repo: Path, path: Path):
        self.repo = Path(repo)
        self.path = Path(path)
        self.problems: list[str] = []
        try:
            self.record = load_record(self.path)
        except (StudyError, OSError, ValueError) as e:
            raise StudyError(f"freeze file {path}: {e}") from e
        kind = self.record.get("record")
        if kind == CODE_RECORD:
            self.code = self.record
        elif kind == STUDY_RECORD:
            emb = self.record.get("code_freeze") or {}
            try:
                self.code = load_record(resolve(self.repo, emb.get("path", "")), CODE_RECORD)
            except (StudyError, OSError, ValueError) as e:
                raise StudyError(f"code freeze embedded in {path}: {e}") from e
            if self.code["digest"] != emb.get("digest"):
                self.problems.append(f"code freeze digest: frozen {emb.get('digest')}, "
                                     f"current {self.code['digest']}")
        else:
            raise StudyError(f"{path} is a {kind!r} record, not a freeze")

    @property
    def is_study(self) -> bool:
        return self.record["record"] == STUDY_RECORD

    @property
    def digest(self) -> str:
        return self.record["digest"]

    def stage_matrices(self) -> set[str]:
        if self.is_study:
            return {self.record["scored"]["matrix"]["sha256"]}
        return {m["sha256"] for m in self.code["matrices"]}

    @property
    def contract_hash(self) -> str:
        return contract_hash(self.code["serving_contract"]["fields"])

    def check_dispatch(self, *, spec: dict[str, Any], spec_path: Path, reset_prefix_cache: bool,
                       current_identity: dict[str, Any] | None = None,
                       dirty: list[str] | None = None,
                       installed_harness: str | None = None) -> list[str]:
        """Every AC-78 check that needs no worker. Each problem names the
        frozen and the current value."""
        problems = list(self.problems)
        code = self.code
        ident = current_identity if current_identity is not None else code_identity(self.repo)
        for p in FROZEN_TREES:
            if code["trees"][p] != ident["trees"][p]:
                problems.append(f"tree {p}: frozen {code['trees'][p]}, current {ident['trees'][p]}")
        if code["pyproject_blob"] != ident["pyproject_blob"]:
            problems.append(f"blob {FROZEN_BLOB}: frozen {code['pyproject_blob']}, "
                            f"current {ident['pyproject_blob']}")
        for line in (dirty if dirty is not None else dirty_frozen_paths(self.repo)):
            problems.append(f"uncommitted change under a frozen path: frozen clean, current {line!r}")
        msha = sha256_file(spec_path)
        stage = "the scored matrix of this study freeze" if self.is_study else \
            "a calibration matrix of this code freeze"
        if msha not in self.stage_matrices():
            problems.append(f"matrix {spec_path}: frozen {stage} {sorted(self.stage_matrices())}, "
                            f"current {msha}")
        base = spec.get("base") or {}
        if base != code["base"]:
            keys = sorted(set(base) | set(code["base"]))
            for k in keys:
                if base.get(k) != code["base"].get(k):
                    problems.append(f"base {k}: frozen {code['base'].get(k)!r}, current {base.get(k)!r}")
        for where in ("matrix",):
            if "model" in (spec.get(where) or {}):
                problems.append(f"model in {where}: frozen only in base, current {spec[where]['model']!r}")
        for i, run in enumerate(spec.get("runs") or []):
            if "model" in run:
                problems.append(f"model in runs[{i}]: frozen only in base, current {run['model']!r}")
        for agent, fields in (spec.get("agent_fields") or {}).items():
            if "model" in (fields or {}):
                problems.append(f"model in agent_fields.{agent}: frozen only in base, current {fields['model']!r}")
        snap = code["snapshot"]
        try:
            cur = sha256_file(resolve(self.repo, snap["path"]))
        except OSError:
            cur = "missing"
        if cur != snap["sha256"]:
            problems.append(f"snapshot {snap['path']}: frozen {snap['sha256']}, current {cur}")
        if self.is_study:
            table = self.record["table"]
            try:
                cur = sha256_file(resolve(self.repo, table["path"]))
            except OSError:
                cur = "missing"
            if cur != table["sha256"]:
                problems.append(f"cost table {table['path']}: frozen {table['sha256']}, current {cur}")
            fields = (spec.get("agent_fields") or {}).get(RANKED_ARM) or {}
            if fields.get("falcon_calibration_path") != table["path"]:
                problems.append(f"agent_fields.{RANKED_ARM}.falcon_calibration_path: frozen "
                                f"{table['path']!r}, current {fields.get('falcon_calibration_path')!r}")
        harness = installed_harness if installed_harness is not None else harness_version()
        if harness != code["harness_version"]:
            problems.append(f"swebench version: frozen {code['harness_version']}, current {harness}")
        if not reset_prefix_cache:
            problems.append("--reset-prefix-cache: frozen true, current not passed")
        return problems

    def check_worker(self, url: str, info: dict[str, Any]) -> list[str]:
        """AC-78 serving checks for one worker: the frozen contract fields one
        by one, and the frozen ``scripts`` tree at the worker's commit."""
        problems = []
        frozen = self.code["serving_contract"]["fields"]
        current = serving_contract(info)
        for k in CONTRACT_FIELDS:
            if frozen.get(k) != current.get(k):
                problems.append(f"{url} serving {k}: frozen {frozen.get(k)!r}, current {current.get(k)!r}")
        tree = scripts_tree_at(self.repo, info.get("repository_commit"))
        want = self.code["trees"]["scripts"]
        if tree != want:
            problems.append(f"{url} scripts tree at worker commit {info.get('repository_commit')}: "
                            f"frozen {want}, current {tree}; restart the worker from a commit "
                            "with the frozen scripts tree")
        return problems
