"""Reselect coaches from saved confirmation episodes and sealed training checkpoints."""
import argparse
from pathlib import Path
import signal
import sys

from tabx_coach_collection import read_coach_selection
from tabx_coach_runtime import add_training_runtime_options, spawn_training_eval_workers, training_runtime
from tabx_coach_selection import (LEGACY_SCREEN_Q_BASIS, REPORT_ERRORS, SCHEMA_V3, CoachEvaluation, coach_eval_request,
                                 coach_eval_scope, finalize_selection, screen_candidates, screen_snapshots, selection_path,
                                 write_coach_reports)
from tabx_medium_cli import REPOSITORY, positive_float, positive_int, repo_path
from tabx_reporting import evaluation_summary
from tabx_scheduler import batch_lock, task_selection
from tabx_storage import (EvalQueue, atomic_json, read_json, read_training_completion, resolve_under,
                          safe_component, sealed_snapshot_path, simulator_identity)

OUTPUT_DIR = "reselection-v3"


def read_screen_inventories(root, directory, batch):
    jobs = read_json(directory / "state.json")["jobs"]
    specs = batch["identity"]["jobs"]
    keys = ("task_id", "train_seed", "group")
    if [tuple(job[key] for key in keys) for job in jobs] != [tuple(spec[key] for key in keys) for spec in specs]:
        raise ValueError("Saved jobs differ from the frozen training batch")
    inventories = {}
    for job in jobs:
        if not job["attempts"]:
            continue
        attempt = job["attempts"][-1]
        if not attempt.get("inventory_verified"):
            continue
        run_dir = resolve_under(root, attempt["run"])
        inventory = read_training_completion(run_dir)
        if inventory is None:
            continue
        complete, digest, run = inventory
        identity = dict(task_id=job["task_id"], train_seed=job["train_seed"], group=job["group"],
                        task_hash=batch["task_hashes"][job["task_id"]], bank_hash=batch["bank_hash"],
                        timeout_rule=batch["rule"], batch_id=batch["batch_id"], run_id=attempt["run_id"])
        if any(run.get(key) != expected for key, expected in identity.items()):
            raise ValueError(f"Run identity differs from the batch: {run_dir}")
        inventories[run["run_id"]] = complete, digest, [sealed_snapshot_path(run_dir, entry) for entry in complete["checkpoints"]]
    return jobs, inventories


def expand_candidates(selection, root, jobs, inventories):
    screens, groups = screen_snapshots(root, jobs, selection["pure_ppo_start"], inventories)
    old_screen = selection["screen_reference"]
    candidates, reference = screen_candidates(screens, groups, old_screen["random"])
    existing = {(item["group"], item["checkpoint_hash"]): item for item in selection["candidates"]}
    for item in candidates:
        key = item["group"], item["checkpoint_hash"]
        if key in existing:
            existing[key].update(role=item["role"], q_screen=item["q_screen"], q_screen_basis=item["q_screen_basis"])
        else:
            existing[key] = item
    selection.update(groups=groups, candidates=list(existing.values()),
                     screen_reference=dict(reference, random_request_id=old_screen.get("random_request_id")))
    return {(item["group"], item["checkpoint_hash"]) for item in candidates}


def confirmation_requests(queue, selection, scope, nominations):
    reports, pending, errors = {}, {}, {}
    original_scope = coach_eval_scope(selection["batch_id"])
    previous_scope = coach_eval_scope(selection["batch_id"], ".coach-reselect-v2-")

    def find(policy, existing_key, candidate=None, *, evaluate_missing, optional=False):
        request = coach_eval_request(selection, original_scope, "coach_confirm", policy, candidate)
        key = queue.request_id(request)
        error = None
        if existing_key is not None and existing_key != key:
            error = f"Saved confirmation request does not match the original protocol: {existing_key}"
            if not optional:
                raise ValueError(error)
        for cached_scope in (original_scope, scope, previous_scope):
            cached = dict(request, batch_id=cached_scope)
            cached_key = queue.request_id(cached)
            try:
                report = queue.completed_result(cached_key)
                if report is not None and optional and candidate is not None:
                    evaluation_summary(cached_key, report, candidate["t_env"])
            except REPORT_ERRORS as invalid:
                if not optional:
                    raise
                error = f"{type(invalid).__name__}: {invalid}"
                continue
            if report is not None:
                reports[cached_key] = report
                return cached_key
        if evaluate_missing:
            request["batch_id"] = scope
            key = queue.request_id(request)
            pending[key] = request
        else:
            errors[key] = error or "Saved confirmation result is missing"
        return key

    for policy in ("medium", "uniform_legal"):
        field = f"confirm_{policy}_request_id"
        selection[field] = find(policy, selection.get(field),
                                evaluate_missing=policy == "medium" and nominations is not None,
                                optional=policy == "uniform_legal")
    for item in selection["candidates"]:
        nominated = nominations is not None and (item["group"], item["checkpoint_hash"]) in nominations
        item["confirm_request_id"] = find("coach_checkpoint", item.get("confirm_request_id"), item,
                                          evaluate_missing=nominated, optional=item.get("role") == "half_review")
    return reports, pending, errors


def reselect(args, root, directory, batch, tasks):
    output = directory / (f"{OUTPUT_DIR}-cached" if args.cached_only else OUTPUT_DIR)
    official = simulator_identity()
    queue = EvalQueue(root)
    scope = coach_eval_scope(args.batch_id, ".coach-reselect-v3-")

    def spawn(scope, log_name):
        runtime = training_runtime(args) or (REPOSITORY, sys.executable)
        return spawn_training_eval_workers(runtime, args, output, scope, log_name)

    evaluation = CoachEvaluation(queue, args.rule, scope, output, spawn,
                                 retry_failed=True, poll_seconds=args.poll_seconds)

    def stop(signum, frame):
        evaluation.stopping = True

    with batch_lock(output):
        handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            if not args.cached_only:
                jobs, inventories = read_screen_inventories(root, directory, batch)
            selections, reports, pending, errors = {}, {}, {}, {}
            for task in tasks:
                if evaluation.stopping:
                    return 130
                path, digest, selection = read_coach_selection(directory, batch, task, official)
                screen_basis = selection["screen_reference"].setdefault("q_basis", LEGACY_SCREEN_Q_BASIS)
                for item in selection["candidates"]:
                    item.setdefault("q_screen_basis", screen_basis)
                selection.pop("half_review", None)
                selection.update(schema_version=SCHEMA_V3, source_selection=str(path.relative_to(root)),
                                 source_selection_sha256=digest)
                nominations = None
                if not args.cached_only:
                    task_jobs = [job for job in jobs if job["task_id"] == task]
                    nominations = expand_candidates(selection, root, task_jobs, inventories)
                cached, missing, unavailable = confirmation_requests(queue, selection, scope, nominations)
                reports.update(cached)
                pending.update(missing)
                errors.update(unavailable)
                selections[task] = selection
            print(f"[COACH] Reusing {len(reports)} saved confirmations, checking {len(pending)} supplemental requests", flush=True)
            if pending:
                evaluation.prepare()
                confirmed, eval_errors = evaluation.evaluate(pending.values())
                reports.update(confirmed)
                errors.update(eval_errors)
            if evaluation.stopping:
                return 130
            optional_keys = {selection["confirm_uniform_legal_request_id"] for selection in selections.values()}
            optional_keys.update(item["confirm_request_id"] for selection in selections.values()
                                 for item in selection["candidates"] if item.get("role") == "half_review")
            failed = not args.cached_only and bool(errors.keys() - optional_keys)
            for task, selection in selections.items():
                target = selection_path(output, task)
                candidates = [item for item in selection["candidates"] if item.get("role") != "half_review"]
                reason = None
                if reports.get(selection["confirm_medium_request_id"]) is None:
                    reason = "missing_medium_confirmation"
                elif candidates and not any(reports.get(item["confirm_request_id"]) is not None for item in candidates):
                    reason = "confirm_evaluation_incomplete"
                if reason is not None:
                    previous = "kept" if target.is_file() else "absent"
                    print(f"[COACH-RESELECT-FAILED] task={task} reason={reason} previous_selection={previous}",
                          file=sys.stderr, flush=True)
                    failed = True
                    continue
                finalize_selection(selection, reports, errors)
                atomic_json(target, selection)
            published_tasks = [task for task in batch["tasks"] if selection_path(output, task).is_file()]
            if published_tasks:
                write_coach_reports(output, published_tasks)
                print(f"[COACH] Selection directory: {output}", flush=True)
            return int(failed)
        finally:
            try:
                evaluation.close()
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", type=repo_path, default="results/tabx-mappo-medium-coach", help="Training results root")
    parser.add_argument("--batch-id", required=True, help="Existing training batch")
    parser.add_argument("--bank", required=True, help="Original TABX task bank JSON")
    parser.add_argument("--bank-sha256", help="Expected task bank SHA-256")
    parser.add_argument("--rule", choices=("hp", "loss"), default="hp", help="Timeout rule")
    parser.add_argument("--tasks", help="Comma-separated subset of the batch; defaults to all tasks")
    parser.add_argument("--cached-only", action="store_true", help="Reselect using the original raw confirmation reports")
    parser.add_argument("--eval-workers", type=positive_int, default=4, help="Concurrent CPU evaluation workers")
    parser.add_argument("--poll-seconds", type=positive_float, default=1.0, help="Evaluation polling interval")
    add_training_runtime_options(parser)
    args = parser.parse_args(argv)

    root = Path(args.root)
    directory = root / "_batches" / args.rule / safe_component(args.batch_id)
    batch = read_json(directory / "batch.json")
    args.tasks = args.tasks if args.tasks is not None else ",".join(batch["tasks"])
    bank, tasks, bank_hash, hashes = task_selection(args)
    args.bank = str(bank)
    if (batch["batch_id"], batch["rule"], batch["bank_hash"]) != (args.batch_id, args.rule, bank_hash):
        raise ValueError("Training batch ID, rule or task bank differs")
    if any(hashes[task] != batch["task_hashes"].get(task) for task in tasks):
        raise ValueError("Requested tasks differ from the training batch")
    return reselect(args, root, directory, batch, tasks)
