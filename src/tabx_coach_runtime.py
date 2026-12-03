"""Run rollout-dependent work in the checkout that produced its checkpoints."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tabx_medium_cli import REPOSITORY, repo_path
from tabx_scheduler import process_identity
from tabx_storage import code_hash


def add_training_runtime_options(parser):
    parser.add_argument("--training-checkout", type=repo_path, help="EPyMARL checkout used to train the checkpoint")
    parser.add_argument("--training-python", help="Python executable for the training checkout")


def training_runtime(args, batch):
    expected = batch["source_hash"]
    if not args.training_checkout and not args.training_python and code_hash(REPOSITORY) == expected:
        return None
    checkout = Path(args.training_checkout or REPOSITORY)
    if code_hash(checkout) != expected:
        raise ValueError("Pass --training-checkout pointing to the EPyMARL source version used for training")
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


def run_training_collection(runtime, args, target, job):
    from tabx_storage import read_json

    checkout, executable = runtime
    payload = dict(args=worker_args(args), target=str(target), job=dict(job, snapshot=str(job["snapshot"])))
    result = subprocess.run([executable, "-c", COLLECTION_RUNNER], cwd=checkout, env=worker_environment(checkout),
                            input=json.dumps(payload), text=True)
    if result.returncode:
        raise RuntimeError(f"Training checkout collection exited with code {result.returncode}")
    return read_json(target / "manifest.json")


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
