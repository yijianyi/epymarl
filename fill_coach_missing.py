#!/usr/bin/env python3
"""Preview or collect the missing Coach tiers from a completed HP training batch."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

REPOSITORY = Path(__file__).resolve().parent
sys.path.insert(0, str(REPOSITORY / "src"))

from tabx_coach_collection import run_collection_job
from tabx_coach_selection import MEDIUM_PARAMETERS, SCHEMA, by_half, eligible_snapshot, selection_path
from tabx_medium_cli import positive_int
from tabx_pipeline import build_evaluation, collection_lock, configure_collection
from tabx_reporting import evaluation_summary, read_csv
from tabx_storage import (
    SEED_PROTOCOL, EvalQueue, atomic_json, code_hash, completed_checkpoints, ensure_output_contract,
    file_sha256, read_json, resolve_under, safe_component, validate_snapshot,
)

SKIP_TASKS = {"647", "275"}
REVIEW_TASKS = {"651", "657"}
IDENTITY = ("task_id", "task_hash", "bank_hash")
EVAL_PROTOCOL = (*IDENTITY, "rule", "episode_limit", "official_tabx", "seed_protocol")
CHECKPOINT = ("run_id", "snapshot", "checkpoint_hash", "snapshot_manifest_sha256")


def load_selection(path, batch, task, official):
    data = path.read_bytes()
    selection = json.loads(data)
    if selection.get("schema_version") not in ("tabx-coach-selection-1", SCHEMA):
        raise ValueError(f"Unsupported coach selection schema: {path}")
    expected = dict(batch_id=batch["batch_id"], task_id=task, rule=batch["rule"],
                    task_hash=batch["task_hashes"][task], bank_hash=batch["bank_hash"],
                    episode_limit=batch["training_config"]["env_args"]["max_episode_steps"],
                    seed_protocol=SEED_PROTOCOL, action_selection="greedy", evaluation_epsilon=0.0)
    if official is not None:
        expected.update(official_tabx=official, layout_version=official["layout_version"],
                        simulator_contract=official["simulator_contract"],
                        medium_parameter_sha256=official["parameter_json_sha256"][MEDIUM_PARAMETERS])
    for key, value in expected.items():
        if selection.get(key) != value:
            raise ValueError(f"Selection {key} differs from the batch or runtime: {path}")
    if any(group["incomplete_runs"] for group in selection["groups"].values()):
        raise ValueError(f"Training is incomplete for task {task}")
    seeds = selection["confirm_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"Missing or duplicate confirmation seeds: {path}")
    return selection, hashlib.sha256(data).hexdigest()


def review_checkpoint(args, selection, candidate=None):
    request = {key: selection[key] for key in EVAL_PROTOCOL}
    policy = "uniform_legal" if candidate is None else "coach_checkpoint"
    request.update(schema_version="tabx-coach-eval-1", phase="coach_confirm",
                   batch_id=f"{args.batch}-supplement", seeds=selection["confirm_seeds"], request_type=policy,
                   random_policy=candidate is None, action_selection="uniform_legal" if candidate is None else "greedy")
    if candidate is not None:
        request.update({key: candidate[key] for key in CHECKPOINT})
    request_id = EvalQueue.request_id(request)
    cache = args.data_root / "_review"
    path = cache / f"{request_id}.json"
    if not path.exists():
        with collection_lock(cache / request_id):
            if not path.exists():
                evaluate, _, _, close = build_evaluation(request, args.root, args.bank, None)
                try:
                    rows = [evaluate(seed) for seed in request["seeds"]]
                    atomic_json(path, dict(request=request, episodes=rows))
                finally:
                    close()
                print(f"CPU review complete: {selection['task_id']} {request.get('snapshot', policy)}", flush=True)
    report = read_json(path)
    if report["request"] != request:
        raise ValueError(f"Cached review does not match its request: {path}")
    return evaluation_summary(request_id, report, 0 if candidate is None else candidate["t_env"])


def add_reviews(args, selection, candidates):
    seen = {item["checkpoint_hash"] for item in candidates}
    for relative in sorted({item["run"] for item in selection["candidates"]}):
        run_dir = resolve_under(args.root, relative)
        run = read_json(run_dir / "manifest.json")
        inventory = completed_checkpoints(run_dir)
        if inventory is None:
            raise ValueError(f"Missing training completion manifest: {run_dir}")
        _, completion_hash, checkpoints = inventory
        by_step = {int(path.name): path for path in checkpoints}
        rows = [row for row in read_csv(run_dir / "eval_summary.csv") if row["phase"] == "screen"]
        rows.sort(key=lambda row: (-float(row["mean_return"]), int(row["checkpoint_step"])))
        added = 0
        for row in rows:
            step = int(row["checkpoint_step"])
            snapshot = by_step.get(step)
            if snapshot is None:
                continue
            manifest_path = snapshot / "manifest.json"
            manifest = read_json(manifest_path)
            actor_hash = manifest["agent_sha256"]
            if actor_hash in seen or not eligible_snapshot(manifest, selection["pure_ppo_start"]):
                continue
            item = dict(run=relative, snapshot=str(snapshot.relative_to(args.root)), t_env=step,
                        run_id=run["run_id"], group=run["group"], train_seed=run["train_seed"],
                        checkpoint_hash=actor_hash, critic_sha256=manifest["critic_sha256"],
                        snapshot_manifest_sha256=file_sha256(manifest_path), training_complete_sha256=completion_hash)
            item["confirm"] = review_checkpoint(args, selection, item)
            candidates.append(item)
            seen.add(actor_hash)
            added += 1
            if added == args.extra_per_run:
                break


def supplement(args, selection):
    selected = selection["selected"]
    missing_high = selected["high"] is None and args.mode != "review"
    missing_half = selected["half"] is None
    if not (missing_high or missing_half):
        return
    candidates = [item for item in selection["candidates"] if item.get("confirm")]
    medium = selection["confirm_reference"]["medium"]
    random_stats = selection["confirm_reference"]["random"]
    if not candidates or medium is None:
        for tier, missing in (("high", missing_high), ("half", missing_half)):
            if missing:
                yield tier, None, "confirmation results are missing"
        return

    episodes = len(selection["confirm_seeds"])
    stats = [item["confirm"] for item in candidates] + [medium]
    if random_stats is not None:
        stats.append(random_stats)
    if any(item["episodes"] != episodes or not math.isfinite(item["mean_return"]) for item in stats):
        raise ValueError(f"Incompatible confirmation results for task {selection['task_id']}")

    high = selected["high"]
    if high is None:
        winners = [item for item in candidates if item["confirm"]["wins"] > medium["wins"]]
        if not winners:
            if missing_high:
                yield "high", None, "no confirmed candidate beats Medium"
            if missing_half:
                yield "half", None, "no High reference"
            return
        high = min(winners, key=lambda item: (-item["confirm"]["wins"], item["t_env"], item["run_id"]))
        if missing_high:
            yield "high", high, dict(rule="confirmed wins", medium=medium)

    if not missing_half:
        return
    if args.mode == "review":
        if random_stats is None:
            random_stats = review_checkpoint(args, selection)
        add_reviews(args, selection, candidates)
    top = max(item["confirm"]["mean_return"] for item in candidates)
    if random_stats is None or top <= random_stats["mean_return"]:
        random_mean = None if random_stats is None else random_stats["mean_return"]
        yield "half", None, f"q is undefined (random={random_mean}, top={top})"
        return
    gap = top - random_stats["mean_return"]
    halves = [dict(item, q_confirm=(item["confirm"]["mean_return"] - random_stats["mean_return"]) / gap)
              for item in candidates if item["checkpoint_hash"] != high["checkpoint_hash"]
              and item["confirm"]["mean_return"] < high["confirm"]["mean_return"]]
    if not halves:
        yield "half", None, "no distinct checkpoint below High in mean return"
        return
    yield "half", min(halves, key=lambda item: by_half(item, "confirm")), dict(
        rule="nearest q to 0.5", random=random_stats, top=top)


def collect(args, selection, path, selection_hash, tier, item, reference):
    snapshot = resolve_under(args.root, item["snapshot"])
    run_dir = resolve_under(args.root, item["run"])
    complete_path = run_dir / "training_complete.json"
    manifest_path = snapshot / "manifest.json"
    if (file_sha256(manifest_path) != item["snapshot_manifest_sha256"]
            or file_sha256(complete_path) != item["training_complete_sha256"]):
        raise ValueError(f"Checkpoint or completion manifest changed: {snapshot}")
    run = read_json(run_dir / "manifest.json")
    identity = {key: selection[key] for key in IDENTITY}
    expected_run = dict(identity, timeout_rule=args.rule, batch_id=args.batch,
                        run_id=item["run_id"], group=item["group"], train_seed=item["train_seed"])
    if any(run.get(key) != value for key, value in expected_run.items()):
        raise ValueError(f"Run identity differs from selection: {run_dir}")
    manifest = validate_snapshot(snapshot, identity, args.rule, check_runtime=False)
    expected_entry = dict(path=f"checkpoints/{item['t_env']}", t_env=item["t_env"],
                          agent_sha256=item["checkpoint_hash"], config_sha256=manifest["config_sha256"],
                          manifest_sha256=item["snapshot_manifest_sha256"])
    complete = read_json(complete_path)
    if (complete["status"] != "complete" or expected_entry not in complete["checkpoints"]
            or snapshot != run_dir / expected_entry["path"] or manifest["run_id"] != run["run_id"]
            or manifest["critic_sha256"] != item["critic_sha256"]
            or not eligible_snapshot(manifest, selection["pure_ppo_start"])):
        raise ValueError(f"Checkpoint is not an eligible member of the completed run: {snapshot}")
    if read_json(snapshot / "config.json")["env_args"]["max_episode_steps"] != selection["episode_limit"]:
        raise ValueError(f"Checkpoint episode limit differs from selection: {snapshot}")

    record = dict(batch_id=args.batch, task_id=selection["task_id"], tier=tier, checkpoint=item, reference=reference,
                  source_selection=str(path.relative_to(args.root)), source_selection_sha256=selection_hash)
    encoded = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    digest = hashlib.sha256(encoded).hexdigest()
    directory = args.data_root / args.rule / args.batch / selection["task_id"] / digest[:16]
    atomic_json(directory / "selection.json", record)

    fields = (*IDENTITY, "episode_limit", "seed_protocol", "layout_version", "simulator_contract", "official_tabx")
    metadata = {key: selection[key] for key in fields}
    metadata.update(tier=tier, timeout_rule=args.rule, run_id=item["run_id"], group=item["group"],
                    train_seed=item["train_seed"], checkpoint_hash=item["checkpoint_hash"], tiers_hash=digest,
                    snapshot_manifest_sha256=item["snapshot_manifest_sha256"],
                    training_complete_sha256=item["training_complete_sha256"], action_selection="greedy",
                    evaluation_epsilon=0.0, collection_phase="coach_collect", provenance=run["provenance"],
                    native_shape=run["native_shape"], tier_metrics=item, medium_reference=selection["confirm_reference"]["medium"])
    job = dict(snapshot=snapshot, metadata=metadata, master_seed=selection["master_seed"],
               excluded_seeds=selection["screen_seeds"] + selection["confirm_seeds"])
    run_collection_job(args, directory / tier, job)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("mode", choices=("plan", "collect", "review"),
                        help="Preview without writing, collect from existing confirmations, or review Half for 651/657")
    parser.add_argument("root", type=Path, help="Coach training results root, typically COACH_ROOT/runs")
    parser.add_argument("batch", help="Existing training batch ID")
    parser.add_argument("bank", type=Path, help="Original task bank JSON")
    parser.add_argument("data_root", type=Path, help="Separate output root for supplemental data and review cache")
    parser.add_argument("--extra-per-run", type=positive_int, default=5, help="Additional checkpoints per run in review mode")
    parser.add_argument("--episodes-per-tier", type=positive_int, default=500, help="Episodes per supplemental tier")
    args = parser.parse_args(argv)
    args.rule = "hp"
    args.threads, args.shard_episodes, args.verify = 1, 8, False
    args.cpu_affinity = args.tabx_root = None

    try:
        args.root = args.root.expanduser().resolve(strict=True)
        args.bank = str(args.bank.expanduser().resolve(strict=True))
        args.data_root = args.data_root.expanduser().resolve()
        args.batch = safe_component(args.batch)
        batch_dir = args.root / "_batches" / args.rule / args.batch
        batch = read_json(batch_dir / "batch.json")
        if (batch["batch_id"], batch["rule"], batch["bank_hash"]) != (args.batch, args.rule, file_sha256(args.bank)):
            raise ValueError("Training batch ID, rule or task bank differs")
        official = None
        if args.mode != "plan":
            if batch["source_hash"] != code_hash(REPOSITORY):
                raise ValueError("Run collect and review with the EPyMARL source version used for training")
            official = ensure_output_contract(args.data_root)
        if args.mode == "review":
            configure_collection(args, args.data_root)

        ready, pending = dict(high=0, half=0), dict(high=0, half=0)
        for task in batch["tasks"]:
            task = safe_component(task)
            if task in SKIP_TASKS or (args.mode == "review" and task not in REVIEW_TASKS):
                continue
            path = selection_path(batch_dir, task)
            selection, selection_hash = load_selection(path, batch, task, official)
            for tier, item, reference in supplement(args, selection):
                if item is None:
                    pending[tier] += 1
                    print(f"{task} {tier.capitalize()} pending: {reference}", flush=True)
                    continue
                q = item.get("q_confirm")
                q_text = "—" if q is None else f"{q:.6f}"
                print(f"{task} {tier.capitalize()}: {item['group']} / {item['t_env']}  q={q_text}", flush=True)
                if args.mode != "plan":
                    collect(args, selection, path, selection_hash, tier, item, reference)
                ready[tier] += 1
        print(f"{args.mode}: High={ready['high']}, Half={ready['half']}, "
              f"pending High={pending['high']}, pending Half={pending['half']}", flush=True)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
