"""Run Coach rollouts in an optionally selected checkout and Python environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tabx_medium_cli import REPOSITORY, repo_path
from tabx_scheduler import process_identity


def add_training_runtime_options(parser):
    parser.add_argument("--training-checkout", type=repo_path, help="Alternate EPyMARL checkout for Coach rollouts")
    parser.add_argument("--training-python", help="Alternate Python executable for Coach rollouts")


def training_runtime(args):
    if not args.training_checkout and not args.training_python:
        return None
    checkout = Path(args.training_checkout or REPOSITORY)
    if not (checkout / "src" / "tabx_pipeline.py").is_file():
        raise ValueError(f"Invalid EPyMARL checkout: {checkout}")
    executable = shutil.which(os.path.expanduser(args.training_python or sys.executable))
    if executable is None:
        raise ValueError(f"Training Python executable not found: {args.training_python}")
    return checkout, os.path.abspath(executable)


def worker_environment(checkout):
    return dict(os.environ, PYTHONPATH=str(checkout / "src"), CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
                PYTHONUNBUFFERED="1")


def worker_args(args):
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def spawn_training_eval_workers(runtime, args, output, scope, log_name):
    checkout, executable = runtime
    command = [executable, str(checkout / "src/tabx_pipeline.py"), "eval-worker", "--bank", args.bank,
               "--root", args.root, "--rule", args.rule, "--batch-id", scope, "--workers", str(args.eval_workers),
               "--poll-seconds", str(args.poll_seconds), "--external-dispatch",
               "--scheduler-pid", str(os.getpid()), "--scheduler-start", process_identity(os.getpid())]
    with (output / log_name).open("a", encoding="utf-8") as log:
        return subprocess.Popen(command, cwd=checkout, env=worker_environment(checkout), stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


COLLECTION_RUNNER = """
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from tabx_coach_collection import run_collection_job

payload = json.load(sys.stdin)
run_collection_job(SimpleNamespace(**payload["args"]), Path(payload["target"]), payload["job"])
"""


MAICC_COLLECTION_PROBE = """
import json
import sys
from types import SimpleNamespace
from tabx_dataset import MAICC_EXTENSION
from tabx_pipeline import configure_cpu, maicc_collection_settings
from tabx_maicc_replay import collection_provenance

payload = json.load(sys.stdin)
expected = payload["maicc_capability"]
if MAICC_EXTENSION != expected["version"]:
    raise ValueError(f"Expected MAICC extension {expected['version']}, found {MAICC_EXTENSION}")
args = SimpleNamespace(**payload["args"])
configure_cpu(args.threads, args.cpu_affinity)
settings = maicc_collection_settings(args)
if settings is None or settings[2] != expected["hard"]:
    raise ValueError(f"Unsupported MAICC hard-label mode {expected['hard']}")
print(json.dumps(collection_provenance(settings, payload["job"]["metadata"]), allow_nan=False))
"""


def _check_collection_runtime(executable, checkout, payload, settings):
    from tabx_dataset import MAICC_EXTENSION
    from tabx_storage import file_sha256

    reward, snapshot, hard = settings
    payload["args"].update(maicc_reward_module=str(reward), maicc_reference_snapshot=str(snapshot),
                           maicc_reference_hard=hard)
    payload["maicc_capability"] = dict(version=MAICC_EXTENSION, hard=hard)
    probe = subprocess.run([executable, "-c", MAICC_COLLECTION_PROBE], cwd=checkout,
                           env=worker_environment(checkout), input=json.dumps(payload),
                           text=True, capture_output=True)
    if probe.returncode:
        detail = probe.stderr.strip() or probe.stdout.strip()
        raise RuntimeError(f"Training checkout MAICC preflight failed for {checkout}: {detail}")
    try:
        marker = json.loads(probe.stdout.splitlines()[-1])
        reference = marker["reference"]
        individual = marker["individual_reward"]
        valid = (marker["version"] == MAICC_EXTENSION and reference["hard"] == hard
                 and reference["checkpoint_hash"] == file_sha256(snapshot / "agent.th")
                 and reference["config_hash"] == file_sha256(snapshot / "config.json")
                 and individual["source_sha256"] == file_sha256(reward) and isinstance(individual["config"], dict))
    except (IndexError, KeyError, ValueError, TypeError) as error:
        raise RuntimeError(f"Training checkout returned invalid MAICC preflight metadata: {checkout}") from error
    if not valid:
        raise RuntimeError(f"Training checkout MAICC preflight differs from the requested inputs: {checkout}")
    return marker


def run_training_collection(runtime, args, target, job):
    from tabx_pipeline import collection_lock, maicc_collection_settings, verify_collection_tier
    from tabx_storage import read_json

    checkout, executable = runtime
    target = Path(target).resolve()
    payload = dict(args=worker_args(args), target=str(target), job=dict(job, snapshot=str(job["snapshot"])))
    settings = maicc_collection_settings(args)
    marker = _check_collection_runtime(executable, checkout, payload, settings) if settings else None
    result = subprocess.run([executable, "-c", COLLECTION_RUNNER], cwd=checkout, env=worker_environment(checkout),
                            input=json.dumps(payload), text=True)
    if result.returncode:
        raise RuntimeError(f"Training checkout collection exited with code {result.returncode}")
    if marker is None:
        return read_json(target / "manifest.json")

    from tabx_coach_selection import phase_seeds

    metadata = job["metadata"]

    def desired(count):
        return phase_seeds(metadata["task_hash"], metadata["collection_phase"], count,
                           master_seed=job["master_seed"], exclude=job["excluded_seeds"])

    with collection_lock(target):
        manifest = read_json(target / "manifest.json")
        if manifest["metadata"].get("maicc") != marker:
            raise ValueError(f"Collected MAICC provenance differs from the requested inputs: {target}")
        if manifest["requested_episodes"] != args.episodes_per_tier:
            raise ValueError(f"Collected MAICC episode request count differs: {target}")
        verify_collection_tier(target, dict(metadata, maicc=marker), desired, outcome_metrics=True,
                               verify_batches=False)
    return manifest


REVIEW_RUNNER = """
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from tabx_pipeline import build_evaluation, configure_collection
from tabx_storage import atomic_json

payload = json.load(sys.stdin)
args = SimpleNamespace(**payload["args"])
request = payload["request"]
configure_collection(args, Path(args.data_root))
evaluate, _, _, close = build_evaluation(request, args.root, args.bank, args.tabx_root)
try:
    rows = [evaluate(seed) for seed in request["seeds"]]
finally:
    close()
atomic_json(Path(payload["output"]), dict(request=request, episodes=rows))
"""


def run_training_review(runtime, args, request, output):
    checkout, executable = runtime
    payload = dict(args=worker_args(args), request=request, output=str(output))
    result = subprocess.run([executable, "-c", REVIEW_RUNNER], cwd=checkout, env=worker_environment(checkout),
                            input=json.dumps(payload), text=True)
    if result.returncode:
        raise RuntimeError(f"Training checkout review exited with code {result.returncode}")
