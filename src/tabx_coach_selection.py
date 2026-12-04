"""Compare B/C/D on paired held-out seeds and publish collection manifests."""
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import signal
import tempfile
import time

from tabx_coach_scheduler import GROUPS
from tabx_reporting import evaluation_summary, write_csv
from tabx_scheduler import process_alive, process_identity, stop_process
from tabx_storage import SEED_PROTOCOL, atomic_json, read_json, sealed_snapshot_manifest, simulator_identity, stable_seed

SCHEMA_V1 = "tabx-coach-selection-1"
SCHEMA_V2 = "tabx-coach-selection-2"
SCHEMA_V3 = "tabx-coach-selection-3"
SCHEMA = "tabx-coach-selection-4"
SUPPORTED_SCHEMAS = (SCHEMA_V1, SCHEMA_V2, SCHEMA_V3, SCHEMA)
QUALITY_RANGE = (0.4, 0.6)
SCREEN_Q_BASIS = "screen_min_to_max"
LEGACY_SCREEN_Q_BASIS = "legacy_random_to_screen_max"
CONFIRM_Q_BASIS = "lowest_eligible_return_to_selected_high"
MEDIUM_PARAMETERS = "src/tabx/heuristic_policy/parameters/medium.json"
EVAL_FIELDS = ("task_id", "task_hash", "bank_hash", "rule", "episode_limit", "official_tabx", "seed_protocol")
CHECKPOINT_FIELDS = ("run_id", "snapshot", "checkpoint_hash", "snapshot_manifest_sha256")
REPORT_ERRORS = (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError)
CANDIDATE_FIELDS = ("task_id", "group", "role", "train_seed", "run_id", "t_env", "snapshot",
                    "checkpoint_hash", "critic_sha256", "snapshot_manifest_sha256", "training_complete_sha256",
                    "screen_request_id", "confirm_request_id", "screen_mean", "confirm_mean", "q_screen", "q_screen_basis",
                    "q_confirm", "q_confirm_basis", "half_low_mean_return", "half_high_mean_return", "half_target_mean_return",
                    "half_in_range", "wins", "win_rate_pct", "medium_wins", "episodes", "win_rate_diff_pp", "medium_comparison",
                    "collectable", "selected_tier", "screen_half_reason", "confirmation_error")


def selection_path(directory, task):
    return directory / "coaches" / task / "coach_selection.json"


def coach_eval_scope(batch_id, prefix=".coach-eval-"):
    return prefix + hashlib.sha256(batch_id.encode()).hexdigest()


def coach_eval_request(selection, scope, phase, policy, candidate=None):
    request = {key: selection[key] for key in EVAL_FIELDS}
    request.update(schema_version="tabx-coach-eval-1", batch_id=scope, request_type=policy, phase=phase,
                   action_selection="greedy" if candidate is not None else policy,
                   random_policy=policy == "uniform_legal",
                   seeds=selection["screen_seeds" if phase == "coach_screen" else "confirm_seeds"])
    if candidate is not None:
        request.update({key: candidate[key] for key in CHECKPOINT_FIELDS})
    return request


def pure_ppo_start(configs):
    return max((step for config in configs for step in (
        config["tabx_mix_decay_steps"] if config["tabx_mix_start"] > 0 else 0,
        config["tabx_mappo_temp_end_step"] if config["tabx_mappo_temp_peak"] > 1 else 0)), default=0)


def eligible_snapshot(manifest, cutoff):
    start = manifest.get("batch_start_t_env")
    return (manifest.get("policy_stage") == "online_ppo" and manifest["learner_updates"] > 0
            and type(start) is int and cutoff <= start < manifest["t_env"]
            and manifest.get("teacher_probability") == 0 and manifest.get("policy_temperature") == 1.0)


def phase_seeds(task_hash, phase, count, *, master_seed=0, exclude=()):
    used, selected = set(exclude), []
    index = 0
    while len(selected) < count:
        seed = stable_seed(task_hash, master_seed, phase, index)
        index += 1
        if seed not in used:
            selected.append(seed)
            used.add(seed)
    return selected


def by_return(candidate, phase):
    stats = candidate[phase]
    return (-stats["mean_return"], -stats["wins"], candidate["t_env"], candidate["train_seed"], candidate["run_id"])


def by_wins(candidate, phase):
    return (-candidate[phase]["wins"], candidate["t_env"], candidate["train_seed"], candidate["run_id"])


def by_half(candidate, phase):
    return (abs(candidate[f"q_{phase}"] - 0.5), *by_return(candidate, phase)[1:])


def in_half_range(q):
    return q is not None and QUALITY_RANGE[0] <= q <= QUALITY_RANGE[1]


def screen_candidates(screens, groups, random_stats=None):
    means = [item["screen"]["mean_return"] for item in screens]
    low, top = (min(means), max(means)) if means else (None, None)
    gap = top - low if means else None
    reference = dict(random=random_stats, low_mean_return=low, top_mean_return=top, gap=gap, q_basis=SCREEN_Q_BASIS)
    candidates = []
    for group, info in groups.items():
        items = [dict(item, q_screen=(item["screen"]["mean_return"] - low) / gap if gap else None,
                      q_screen_basis=SCREEN_Q_BASIS) for item in screens if item["group"] == group]
        info["screened_distinct_weights"] = len({item["checkpoint_hash"] for item in items})
        if not items:
            info["missing_best_reason"] = "no_screened_pure_ppo_weights"
            continue
        wins = min(items, key=lambda item: by_wins(item, "screen"))
        return_best = min(items, key=lambda item: by_return(item, "screen"))
        nominated = [("wins", wins), ("return", return_best)]
        used = {item["checkpoint_hash"] for _, item in nominated}
        unused = [item for item in items if item["checkpoint_hash"] not in used]
        if gap:
            nominated.append(("half", min(unused or items, key=lambda item: by_half(item, "screen"))))
        elif unused:
            nominated.append(("half", min(unused, key=lambda item: by_wins(item, "screen"))))
        else:
            info["missing_half_reason"] = "no_unused_screen_weight"
        unique = {}
        for role, item in nominated:
            candidate = unique.setdefault(item["checkpoint_hash"], dict(item, role=""))
            candidate["role"] = "+".join(filter(None, (candidate["role"], role)))
        candidates.extend(unique.values())
    return candidates, reference


def nominate_half_reviews(selection, screens, per_run):
    seen = {item["checkpoint_hash"] for item in selection["candidates"]}
    seen.add(selection["selected"]["high"]["checkpoint_hash"])
    counts = defaultdict(int)
    reference = selection["screen_reference"]
    gap = reference["gap"]
    for item in sorted(screens, key=lambda item: (item["screen"]["mean_return"], *by_wins(item, "screen"))):
        weight, run = item["checkpoint_hash"], item["run_id"]
        if weight in seen or counts[run] >= per_run:
            continue
        seen.add(weight)
        counts[run] += 1
        q = (item["screen"]["mean_return"] - reference["low_mean_return"]) / gap if gap else None
        yield dict(item, role="half_review", q_screen=q, q_screen_basis=SCREEN_Q_BASIS)


def choose_half(measured, high):
    high_return = high["confirm"]["mean_return"]
    eligible = [item for item in measured if item["checkpoint_hash"] != high["checkpoint_hash"]
                and item["confirm"]["mean_return"] < high_return]
    if not eligible:
        return None, None
    low_return = min(item["confirm"]["mean_return"] for item in eligible)
    target = low_return + 0.5 * (high_return - low_return)
    half = min(eligible, key=lambda item: (abs(item["confirm"]["mean_return"] - target), *by_wins(item, "confirm")))
    return half, dict(low_mean_return=low_return, high_mean_return=high_return, target_mean_return=target)


def half_quality(candidate, reference):
    low, high = reference["low_mean_return"], reference["high_mean_return"]
    return (candidate["confirm"]["mean_return"] - low) / (high - low)


def medium_fallback(selection, medium):
    return dict(policy_type="medium", half_source="medium_fallback", selected_tier="half", collectable=True,
                confirm_request_id=selection["confirm_medium_request_id"], confirm=medium, q_confirm=None,
                half_in_range=None)


def confirm_selection(candidates, medium, random_stats, *, training_incomplete=False):
    measured = [item for item in candidates if item.get("confirm") and (
        medium is None or item["confirm"]["episodes"] == medium["episodes"])]
    top = max((item["confirm"]["mean_return"] for item in measured), default=None)
    for item in candidates:
        item.update(q_confirm=None, half_in_range=None, medium_comparison=None, win_rate_diff_pp=None,
                    collectable=False, selected_tier=None)
    for item in measured:
        stats = item["confirm"]
        if medium is not None:
            difference = stats["wins"] - medium["wins"]
            comparison = "above_medium" if difference > 0 else "tied_medium" if difference == 0 else "below_medium"
            item.update(medium_comparison=comparison, win_rate_diff_pp=100 * difference / medium["episodes"])
    eligible = [item for item in measured if item["medium_comparison"] == "above_medium"
                and item.get("role") != "half_review"]
    selected = dict(high=None, half=None)
    if training_incomplete:
        reason = "training_incomplete"
    elif not candidates:
        reason = "no_screened_pure_ppo_candidates"
    elif not measured:
        reason = "confirm_evaluation_incomplete"
    elif medium is None:
        reason = "missing_medium_confirmation"
    elif not eligible:
        reason = "no_candidate_above_medium"
    else:
        reason = None
    reasons = dict(high=reason, half="training_incomplete" if training_incomplete else "missing_high")
    half_reference = None
    if reason is None:
        high = min(eligible, key=lambda item: by_wins(item, "confirm"))
        half, half_reference = choose_half(measured, high)
        selected.update(high=high, half=half)
        reasons["half"] = None if half is not None else "no_distinct_candidate_with_lower_return"
        if half_reference is not None:
            for item in measured:
                item["q_confirm"] = half_quality(item, half_reference)
                item["half_in_range"] = in_half_range(item["q_confirm"])
        for tier, item in selected.items():
            if item is not None:
                item.update(collectable=True, selected_tier=tier)
    return selected, reasons, dict(medium=medium, random=random_stats, top_mean_return=top, half=half_reference)


def screen_snapshots(root, jobs, cutoff, inventories):
    screens = []
    groups = {group: dict(eligible_snapshots=0, distinct_eligible_weights=0, failed_screens=0, incomplete_runs=[])
              for group in GROUPS}
    weights = defaultdict(set)
    for job in jobs:
        group, seed = job["group"], job["train_seed"]
        info = groups[group]
        attempt = job["attempts"][-1] if job["attempts"] else {}
        run_id = attempt.get("run_id")
        if run_id not in inventories:
            info["incomplete_runs"].append(dict(train_seed=seed, run_id=run_id, status=job["status"],
                                                error=job.get("dependency_error") or attempt.get("error")))
            continue
        complete, completion_hash, snapshots = inventories[run_id]
        for entry, snapshot in zip(complete["checkpoints"], snapshots):
            manifest = sealed_snapshot_manifest(snapshot, entry, complete)
            if not eligible_snapshot(manifest, cutoff):
                continue
            info["eligible_snapshots"] += 1
            checkpoint_hash = manifest["agent_sha256"]
            weights[group].add(checkpoint_hash)
            key = attempt.get("screen_requests", {}).get(snapshot.name)
            evaluation = attempt.get("evaluations", {}).get(key, {})
            if not evaluation.get("valid") or evaluation.get("status") != "complete":
                info["failed_screens"] += 1
                continue
            screens.append(dict(task_id=job["task_id"], group=group, train_seed=seed, run_id=run_id,
                                t_env=manifest["t_env"], learner_updates=manifest["learner_updates"],
                                batch_start_t_env=manifest["batch_start_t_env"],
                                teacher_probability=manifest["teacher_probability"],
                                policy_temperature=manifest["policy_temperature"],
                                snapshot=str(snapshot.relative_to(root)), run=attempt["run"],
                                checkpoint_hash=checkpoint_hash, critic_sha256=manifest["critic_sha256"],
                                snapshot_manifest_sha256=entry["manifest_sha256"],
                                training_complete_sha256=completion_hash, screen=evaluation["summary"],
                                screen_request_id=key))
    for group, info in groups.items():
        info["distinct_eligible_weights"] = len(weights[group])
    return screens, groups


class CoachEvaluation:
    def __init__(self, queue, rule, scope, directory, spawn_workers, *, retry_failed, poll_seconds):
        self.queue = queue
        self.rule = rule
        self.scope = scope
        self.runtime = directory / "coach_evaluation_runtime.json"
        self.spawn_workers = spawn_workers
        self.retry_failed = retry_failed
        self.poll_seconds = poll_seconds
        self.worker = None
        self.stopping = False

    def evaluate(self, requests, *, allow_request_errors=False):
        pending, results, errors = {}, {}, {}
        retry = set()
        request_ids = set()
        failed_acks = set()
        for request in requests:
            key = self.queue.request_id(request)
            request_ids.add(key)
            try:
                recovered = self.queue.recover(request, retry_failed=self.retry_failed)
            except REPORT_ERRORS as error:
                if not allow_request_errors:
                    raise
                errors[key] = f"{type(error).__name__}: {error}"
                continue
            if recovered["report"] is None:
                pending[key] = request
            else:
                results[key] = recovered["report"]
        if pending and self.worker is None:
            try:
                self.worker = self.spawn_workers(self.scope, "coach-eval-workers.log")
                atomic_json(self.runtime, dict(pid=self.worker.pid, process_start=process_identity(self.worker.pid)))
            except (*REPORT_ERRORS, RuntimeError) as error:
                if not allow_request_errors:
                    raise
                errors.update(dict.fromkeys(pending, f"Coach worker startup failed ({type(error).__name__}): {error}"))
                return results, errors
        while pending and not self.stopping:
            try:
                notices = self.queue.notifications(self.rule, self.scope)
            except (*REPORT_ERRORS, RuntimeError) as error:
                if not allow_request_errors:
                    raise
                errors.update(dict.fromkeys(pending, f"Cannot read coach evaluation notifications ({type(error).__name__}): {error}"))
                break
            for notice in notices:
                key = notice["request_id"]
                if key not in request_ids:
                    continue
                notice_id = (key, notice.get("version"))
                if notice_id in failed_acks:
                    continue
                if key in pending:
                    try:
                        if notice["status"] == "complete":
                            results[key] = self.queue.completed_result(key)
                        elif key not in retry:
                            retry.add(key)
                            self.queue.recover(pending[key], retry_failed=True)
                            continue
                        else:
                            errors[key] = notice["error"]
                    except REPORT_ERRORS as error:
                        if not allow_request_errors:
                            raise
                        errors[key] = f"{type(error).__name__}: {error}"
                    del pending[key]
                try:
                    self.queue.acknowledge(notice)
                except REPORT_ERRORS as error:
                    if not allow_request_errors:
                        raise
                    failed_acks.add(notice_id)
                    errors.setdefault(key, f"Notification archive failed ({type(error).__name__}): {error}")
            if not pending:
                break
            if self.worker.poll() is not None:
                errors.update((key, "Coach evaluation worker exited; see coach-eval-workers.log") for key in pending)
                break
            time.sleep(self.poll_seconds)
        return results, errors

    def prepare(self):
        old = read_json(self.runtime) if self.runtime.exists() else {}
        while process_alive(old) and not self.stopping:
            time.sleep(self.poll_seconds)
        if not self.stopping:
            self.queue.release_batch(self.rule, self.scope)

    def close(self):
        if self.worker is not None:
            stop_process(self.worker)
            self.queue.release_batch(self.rule, self.scope)
            atomic_json(self.runtime, {})


def select_coaches(scheduler):
    queue, manifest = scheduler.queue, scheduler.manifest
    evaluation = CoachEvaluation(queue, manifest["rule"], coach_eval_scope(manifest["batch_id"]),
                                 scheduler.directory, scheduler.spawn_eval_workers,
                                 retry_failed=scheduler.args.resume, poll_seconds=scheduler.args.poll_seconds)
    episode_limit = scheduler.config["env_args"]["max_episode_steps"]
    screen_count = scheduler.config["tabx_screen_episodes"]
    confirm_count = manifest["identity"]["confirm_episodes"]
    half_review_per_run = manifest["identity"]["half_review_per_run"]
    master_seed = scheduler.config["tabx_master_seed"]
    official = simulator_identity()
    cutoff = pure_ppo_start(scheduler.training_parameters(job)[0] for job in scheduler.jobs)

    def stop(signum, frame):
        evaluation.stopping = True

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        evaluation.prepare()
        selections, screens_by_task, confirm_requests, random_requests = {}, {}, {}, {}
        for task in manifest["tasks"]:
            task_hash = manifest["task_hashes"][task]
            screen_seeds = [stable_seed(task_hash, master_seed, "screen", i) for i in range(screen_count)]
            confirm_seeds = phase_seeds(task_hash, "coach_confirm", confirm_count, master_seed=master_seed,
                                       exclude=screen_seeds)
            protocol = dict(task_id=task, task_hash=task_hash, bank_hash=manifest["bank_hash"],
                            rule=manifest["rule"], episode_limit=episode_limit, official_tabx=official,
                            seed_protocol=SEED_PROTOCOL)
            jobs = [job for job in scheduler.jobs if job["task_id"] == task]
            screens, groups = screen_snapshots(scheduler.root, jobs, cutoff, scheduler.inventories)
            screens_by_task[task] = screens
            candidates, reference = screen_candidates(screens, groups)
            selection = dict(schema_version=SCHEMA, batch_id=manifest["batch_id"],
                             **protocol, medium_parameter_sha256=official["parameter_json_sha256"][MEDIUM_PARAMETERS],
                             layout_version=official["layout_version"], simulator_contract=official["simulator_contract"],
                             master_seed=master_seed, action_selection="greedy", evaluation_epsilon=0.0,
                             pure_ppo_start=cutoff, half_range=list(QUALITY_RANGE), groups=groups,
                             screen_seeds=screen_seeds, confirm_seeds=confirm_seeds, candidates=candidates,
                             screen_reference=reference)
            selections[task] = selection
            payload = coach_eval_request(selection, evaluation.scope, "coach_confirm", "medium")
            key = queue.request_id(payload)
            confirm_requests[key] = payload
            selection["confirm_medium_request_id"] = key
            for phase in ("coach_screen", "coach_confirm"):
                payload = coach_eval_request(selection, evaluation.scope, phase, "uniform_legal")
                key = queue.request_id(payload)
                random_requests[key] = payload
                if phase == "coach_screen":
                    reference["random_request_id"] = key
                else:
                    selection["confirm_uniform_legal_request_id"] = key
            for item in candidates:
                payload = coach_eval_request(selection, evaluation.scope, "coach_confirm", "coach_checkpoint", item)
                key = queue.request_id(payload)
                confirm_requests[key] = payload
                item["confirm_request_id"] = key
        print(f"[COACH] Evaluating {len(confirm_requests)} paired candidate and Medium requests", flush=True)
        reports, errors = evaluation.evaluate(confirm_requests.values())
        failed = bool(errors) or any(reports.get(key) is None for key in confirm_requests)
        if evaluation.stopping:
            return 130
        half_requests = {}
        for task, selection in selections.items():
            finalize_selection(selection, reports, errors, allow_medium_fallback=False)
            if selection["selected"]["high"] is None or selection["selected"]["half"] is not None:
                continue
            for item in nominate_half_reviews(selection, screens_by_task[task], half_review_per_run):
                payload = coach_eval_request(selection, evaluation.scope, "coach_confirm", "coach_checkpoint", item)
                key = queue.request_id(payload)
                half_requests[key] = payload
                item["confirm_request_id"] = key
                selection["candidates"].append(item)
        if half_requests:
            print(f"[COACH] Evaluating {len(half_requests)} supplemental Half requests", flush=True)
            half_results, half_errors = evaluation.evaluate(half_requests.values(), allow_request_errors=True)
            reports.update(half_results)
            errors.update(half_errors)
            for key in half_requests:
                if reports.get(key) is None:
                    errors.setdefault(key, "Half review result is missing")
        if evaluation.stopping:
            return 130
        print(f"[COACH] Evaluating {len(random_requests)} random policy comparisons", flush=True)
        try:
            random_results, random_errors = evaluation.evaluate(random_requests.values())
        except (*REPORT_ERRORS, RuntimeError) as error:
            random_results, random_errors = {}, dict.fromkeys(random_requests, str(error))
        reports.update(random_results)
        errors.update(random_errors)
        if evaluation.stopping:
            return 130
        for task, selection in selections.items():
            finalize_selection(selection, reports, errors, allow_medium_fallback=True)
            atomic_json(selection_path(scheduler.directory, task), selection)
        write_coach_reports(scheduler.directory, manifest["tasks"])
        print(f"[COACH] Report: {scheduler.directory / 'COACH_REPORT.md'}", flush=True)
        return int(failed)
    finally:
        try:
            evaluation.close()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def summary(key, reports, step=0):
    report = reports.get(key)
    return evaluation_summary(key, report, step) if report is not None else None


def random_summary(key, reports, errors):
    if key is None:
        return None
    try:
        return summary(key, reports)
    except REPORT_ERRORS as error:
        errors[key] = f"Invalid random report ({type(error).__name__}): {error}"
        return None


def finalize_selection(selection, reports, errors, *, allow_medium_fallback=False):
    medium_key = selection["confirm_medium_request_id"]
    random_key = selection["confirm_uniform_legal_request_id"]
    screen = selection["screen_reference"]
    screen_key = screen.get("random_request_id")
    screen_random = random_summary(screen_key, reports, errors)
    if screen_random is not None:
        screen["random"] = screen_random
    task_keys = [screen_key, medium_key, random_key]
    for item in selection["candidates"]:
        key = item["confirm_request_id"]
        task_keys.append(key)
        try:
            confirm = summary(key, reports, item["t_env"])
        except REPORT_ERRORS as error:
            if item.get("role") != "half_review":
                raise
            errors[key] = f"Invalid Half review report ({type(error).__name__}): {error}"
            confirm = None
        item.update(confirm=confirm, confirmation_error=errors.get(key))
    groups = selection["groups"].values()
    random_stats = random_summary(random_key, reports, errors)
    selected, reasons, reference = confirm_selection(selection["candidates"], summary(medium_key, reports), random_stats,
                                                     training_incomplete=any(info["incomplete_runs"] for info in groups))
    if allow_medium_fallback:
        reviews = [item for item in selection["candidates"] if item["role"] == "half_review"]
        completed = sum(item["confirm"] is not None for item in reviews)
        fallback_reason = None
        if selected["high"] is not None and selected["half"] is None:
            fallback_reason = "half_review_incomplete" if completed < len(reviews) else reasons["half"]
            selected["half"] = medium_fallback(selection, reference["medium"])
            reasons["half"] = None
        selection["half_review"] = dict(submitted=len(reviews), completed=completed, fallback_reason=fallback_reason)
    diagnostics = []
    if screen["random"] is None:
        diagnostics.append("missing_screen_random")
    if screen["gap"] is not None and screen["gap"] <= 0:
        diagnostics.append("flat_screen_returns" if screen.get("q_basis") == SCREEN_Q_BASIS else "missing_positive_legacy_screen_gap")
    if any(info["failed_screens"] for info in groups):
        diagnostics.append("screen_evaluation_incomplete")
    selection.update(selected=selected, missing_reasons=reasons, confirm_reference=reference,
                     screen_diagnostics=diagnostics, confirm_diagnostics=["missing_confirm_random"] if random_stats is None else [],
                     evaluation_errors={key: errors[key] for key in task_keys if key in errors})


def write_coach_reports(directory, tasks):
    rows, lines = [], ["# MAPPO Medium coach selection", ""]
    for task in tasks:
        selection = read_json(selection_path(directory, task))
        lines.extend([f"## Task {task}", "",
                      f"Pure PPO batches start at step {selection['pure_ppo_start']:,} or later.", ""])
        reference = selection["confirm_reference"]
        medium, random_stats, half = (reference[key] for key in ("medium", "random", "half"))
        if medium:
            lines.extend([f"Medium vs Medium won {medium['wins']}/{medium['episodes']} held-out episodes.", ""])
        review = selection.get("half_review")
        if review and (review["submitted"] or review["fallback_reason"]):
            lines.extend([f"Half reviews completed {review['completed']}/{review['submitted']} requests.", ""])
        if review and review["fallback_reason"] is not None:
            lines.extend([f"Half uses `medium_fallback` ({review['fallback_reason']}).", ""])
        if random_stats:
            lines.extend([f"Random policy mean confirmation return was {random_stats['mean_return']:.6g}.", ""])
        if half is not None:
            lines.extend([f"Confirmation q = (mean return − {half['low_mean_return']:.6g}) / "
                          f"({half['high_mean_return']:.6g} − {half['low_mean_return']:.6g}). "
                          f"The Half target is {half['target_mean_return']:.6g}.", ""])
        screen = selection["screen_reference"]
        if screen.get("q_basis") == SCREEN_Q_BASIS and screen["gap"]:
            lines.extend([f"Screen q uses task returns from {screen['low_mean_return']:.6g} to "
                          f"{screen['top_mean_return']:.6g}.", ""])
        if any(item.get("q_screen_basis") == LEGACY_SCREEN_Q_BASIS for item in selection["candidates"]):
            lines.extend(["Legacy screen q uses the original random-to-maximum normalization.", ""])
        for reason in selection.get("screen_diagnostics", []):
            lines.append(f"- Screen diagnostic ({reason.replace('_', ' ')}).")
        for reason in selection.get("confirm_diagnostics", []):
            lines.append(f"- Confirmation diagnostic ({reason.replace('_', ' ')}).")
        for group, info in selection["groups"].items():
            lines.append(f"- Group {group} had {info['distinct_eligible_weights']} distinct eligible weights and "
                         f"{info['screened_distinct_weights']} with screen results.")
            for key in ("missing_best_reason", "missing_half_reason"):
                if info.get(key):
                    lines.append(f"  - {key.removesuffix('_reason').replace('_', ' ')} "
                                 f"({info[key].replace('_', ' ')})")
            for run in info["incomplete_runs"]:
                error = f" ({run['error']})" if run["error"] else ""
                lines.append(f"  - Seed {run['train_seed']} ended with {run['status']}{error}.")
        lines.extend(["", "| Group | Candidate | Step | Screen q | Confirm q | Wins | Win rate | Δ vs Medium (pp) | Half range | Result |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---|---|"])
        for item in selection["candidates"]:
            confirm = item.get("confirm") or {}
            rows.append(dict(item, screen_mean=item["screen"]["mean_return"], confirm_mean=confirm.get("mean_return"),
                             wins=confirm.get("wins"), episodes=confirm.get("episodes"), win_rate_pct=confirm.get("win_rate_pct"),
                             medium_wins=medium["wins"] if medium else None,
                             q_confirm_basis=CONFIRM_Q_BASIS if half is not None else None,
                             **{f"half_{key}": value for key, value in (half or {}).items()}))
            wins = f"{confirm['wins']}/{confirm['episodes']}" if confirm else "—"
            win_rate = f"{confirm['win_rate_pct']:.2f}%" if confirm else "—"
            in_range = item["half_in_range"]
            half_range = "—" if in_range is None else "in range" if in_range else "outside range"
            screen_q, confirm_q, diff = (f"{item[key]:.3f}" if item[key] is not None else "—"
                                         for key in ("q_screen", "q_confirm", "win_rate_diff_pp"))
            if item["q_screen"] is not None and item.get("q_screen_basis") == LEGACY_SCREEN_Q_BASIS:
                screen_q += " (legacy)"
            result = item["selected_tier"] or (item["medium_comparison"] or "evaluation unavailable").replace("_", " ")
            lines.append(f"| {item['group']} | {item['role']} | {item['t_env']} | {screen_q} | {confirm_q} | "
                         f"{wins} | {win_rate} | {diff} | {half_range} | {result} |")
        lines.append("")
        for tier, reason in selection["missing_reasons"].items():
            if reason:
                lines.append(f"- {tier.capitalize()} unavailable ({reason.replace('_', ' ')}).")
        lines.append("")
    write_csv(directory / "coach_candidates.csv", CANDIDATE_FIELDS, rows)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
        try:
            stream.write("\n".join(lines) + "\n")
            stream.flush()
            os.replace(stream.name, directory / "COACH_REPORT.md")
        finally:
            Path(stream.name).unlink(missing_ok=True)
