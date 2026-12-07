"""Collect and verify greedy HDF5 trajectories from the selected coach tiers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

from tabx_coach_runtime import add_training_runtime_options, run_training_collection, training_runtime
from tabx_coach_selection import MEDIUM_PARAMETERS, SUPPORTED_SCHEMAS, phase_seeds, selection_path
from tabx_medium_cli import positive_int, repo_path
from tabx_pipeline import add_maicc_collection_options, collect_tier, collection_lock, configure_collection, verify_collection_tier
from tabx_scheduler import task_selection
from tabx_storage import (SEED_PROTOCOL, atomic_json, ensure_output_contract, file_sha256, read_json,
                          read_training_completion, resolve_under, safe_component, sealed_snapshot_manifest,
                          sealed_snapshot_path)


def read_coach_selection(directory, batch, task, official):
    path = selection_path(directory, task)
    data = path.read_bytes()
    selection = json.loads(data)
    if selection.get("schema_version") not in SUPPORTED_SCHEMAS:
        raise ValueError(f"Unsupported coach selection schema: {path}")
    expected = dict(batch_id=batch["batch_id"], task_id=task,
                    task_hash=batch["task_hashes"][task], bank_hash=batch["bank_hash"], rule=batch["rule"],
                    episode_limit=batch["training_config"]["env_args"]["max_episode_steps"],
                    medium_parameter_sha256=official["parameter_json_sha256"][MEDIUM_PARAMETERS],
                    official_tabx=official, layout_version=official["layout_version"],
                    simulator_contract=official["simulator_contract"], seed_protocol=SEED_PROTOCOL,
                    action_selection="greedy", evaluation_epsilon=0.0)
    for key, value in expected.items():
        if selection.get(key) != value:
            raise ValueError(f"Coach selection {key} mismatch: {path}")
    return path, hashlib.sha256(data).hexdigest(), selection


def resolve_coach_snapshot(root, item, selection, tier):
    """Resolve a selected checkpoint against its sealed training inventory."""
    task_identity = {key: selection[key] for key in ("task_id", "task_hash", "bank_hash")}
    run_dir = resolve_under(root, item["run"])
    snapshot = resolve_under(root, item["snapshot"])
    inventory = read_training_completion(run_dir)
    if inventory is None:
        raise FileNotFoundError(f"{tier} coach has no training completion manifest: {run_dir / 'training_complete.json'}")
    if inventory[1] != item["training_complete_sha256"]:
        raise ValueError(f"{tier} coach training completion fingerprint mismatch: {run_dir}")
    complete, _, run = inventory
    for key, value in dict(task_identity, timeout_rule=selection["rule"], batch_id=selection["batch_id"],
                           run_id=item["run_id"], train_seed=item["train_seed"], group=item["group"]).items():
        if run.get(key) != value:
            raise ValueError(f"{tier} coach run identity mismatch for {key}: {run_dir}")
    entry = next((entry for entry in complete["checkpoints"] if entry["t_env"] == item["t_env"]), None)
    if (entry is None or snapshot != sealed_snapshot_path(run_dir, entry)
            or entry["manifest_sha256"] != item["snapshot_manifest_sha256"]
            or entry["agent_sha256"] != item["checkpoint_hash"]):
        raise ValueError(f"{tier} coach does not match its sealed checkpoint: {snapshot}")
    saved = sealed_snapshot_manifest(snapshot, entry, complete)
    if (saved.get("critic_sha256") != item["critic_sha256"]
            or saved.get("layout_version") != selection["layout_version"]
            or saved.get("simulator_contract") != selection["simulator_contract"]):
        raise ValueError(f"{tier} coach snapshot metadata differs from its selection: {snapshot}")
    config_path = snapshot / "config.json"
    if file_sha256(config_path) != saved["config_sha256"]:
        raise ValueError(f"{tier} coach snapshot config checksum mismatch: {snapshot}")
    limits = read_json(config_path)["env_args"]
    if (limits["max_episode_steps"], limits["timeout_rule"]) != (selection["episode_limit"], selection["rule"]):
        raise ValueError(f"{tier} coach snapshot rules differ from its selection: {snapshot}")
    return snapshot, run


def load_coach_tiers(root, directory, batch, task, official):
    path, digest, selection = read_coach_selection(directory, batch, task, official)
    selected = selection["selected"]
    if set(selected) != {"high", "half"}:
        raise ValueError(f"Invalid coach tier set: {path}")
    task_identity = {key: selection[key] for key in ("task_id", "task_hash", "bank_hash")}
    source_path = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    jobs = []
    for tier, item in selected.items():
        if item is None:
            continue
        snapshot, run = resolve_coach_snapshot(root, item, selection, tier)
        metadata = dict(task_identity, timeout_rule=batch["rule"], tier=tier, run_id=item["run_id"],
                        group=item["group"], train_seed=item["train_seed"], checkpoint_hash=item["checkpoint_hash"],
                        tiers_hash=digest, coach_selection_sha256=digest, coach_selection=source_path,
                        training_complete_sha256=item["training_complete_sha256"],
                        snapshot_manifest_sha256=item["snapshot_manifest_sha256"],
                        episode_limit=selection["episode_limit"], action_selection="greedy",
                        evaluation_epsilon=0.0, seed_protocol=SEED_PROTOCOL, collection_phase="coach_collect",
                        provenance=run["provenance"], native_shape=run["native_shape"], official_tabx=official,
                        layout_version=selection["layout_version"], simulator_contract=selection["simulator_contract"],
                        tier_metrics=item, medium_reference=selection["confirm_reference"]["medium"])
        jobs.append(dict(snapshot=snapshot, metadata=metadata, master_seed=selection["master_seed"],
                         excluded_seeds=selection["screen_seeds"] + selection["confirm_seeds"]))
    return path, digest, jobs, selection["missing_reasons"]


def run_collection_job(args, target, job):
    configure_collection(args, Path(args.data_root))
    metadata = job["metadata"]

    def desired(count):
        return phase_seeds(metadata["task_hash"], metadata["collection_phase"], count,
                           master_seed=job["master_seed"], exclude=job["excluded_seeds"])

    if args.verify:
        fields = ("task_id", "task_hash", "bank_hash", "timeout_rule", "tier", "run_id", "episode_limit",
                  "checkpoint_hash", "tiers_hash", "training_complete_sha256", "snapshot_manifest_sha256",
                  "coach_selection_sha256", "group", "train_seed", "action_selection", "seed_protocol",
                  "layout_version", "simulator_contract", "official_tabx")
        with collection_lock(target):
            report = verify_collection_tier(target, {key: metadata[key] for key in fields}, desired,
                                            expected_episodes=args.episodes_per_tier, outcome_metrics=True)
            atomic_json(target / "verification.json", report)
        return report
    return collect_tier(args, target, metadata, job["snapshot"], desired(args.episodes_per_tier), outcome_metrics=True,
                        check_epymarl_source=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bank", required=True, help="TABX task bank JSON")
    parser.add_argument("--bank-sha256", help="Expected task bank SHA-256")
    parser.add_argument("--tasks", required=True, help="Comma-separated task IDs")
    parser.add_argument("--rule", choices=("hp", "loss"), default="hp", help="Timeout rule")
    parser.add_argument("--root", type=repo_path, default="results/tabx-mappo-medium-coach", help="Training and selection root")
    parser.add_argument("--data-root", type=repo_path, required=True, help="Formal trajectory output directory")
    parser.add_argument("--batch-id", default="coach-medium-v1", help="Training batch ID")
    parser.add_argument("--selection-dir", type=repo_path, help="Directory containing the coaches/ selection tree")
    add_training_runtime_options(parser)
    parser.add_argument("--episodes-per-tier", type=positive_int, default=500, help="Episodes per selected tier")
    parser.add_argument("--workers", type=positive_int, default=4, help="Concurrent CPU collection jobs")
    parser.add_argument("--threads", type=positive_int, default=1, help="CPU threads per worker")
    parser.add_argument("--shard-episodes", type=positive_int, default=8, help="Maximum new episodes per HDF5 shard")
    add_maicc_collection_options(parser)
    parser.add_argument("--verify", action="store_true", help="Verify existing HDF5 shards and read them as EpisodeBatch")
    args = parser.parse_args(argv)
    args.tabx_root = args.cpu_affinity = None
    bank, tasks, bank_hash, hashes = task_selection(args)
    args.bank = str(bank)
    root = Path(args.root)
    directory = root / "_batches" / args.rule / safe_component(args.batch_id)
    batch = read_json(directory / "batch.json")
    if (batch.get("batch_id"), batch.get("rule"), batch.get("bank_hash")) != (args.batch_id, args.rule, bank_hash):
        raise ValueError("Training batch ID, rule or task bank differs")
    if any(hashes[task] != batch["task_hashes"].get(task) for task in tasks):
        raise ValueError("Requested tasks differ from the training batch")
    official = ensure_output_contract(args.data_root)
    selections = Path(args.selection_dir) if args.selection_dir else directory
    pending = []
    for task in tasks:
        path, digest, jobs, reasons = load_coach_tiers(root, selections, batch, task, official)
        print(json.dumps(dict(task_id=task, selection=str(path), tiers=[job["metadata"]["tier"] for job in jobs],
                              missing_reasons=reasons)), flush=True)
        for job in jobs:
            target = Path(args.data_root) / args.rule / args.batch_id / task / digest[:16] / job["metadata"]["tier"]
            pending.append((target, job))
    failed = False
    if pending:
        runtime = None if args.verify else training_runtime(args)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending)), mp_context=get_context("spawn")) as pool:
            if runtime is None:
                futures = {pool.submit(run_collection_job, args, target, job): target for target, job in pending}
            else:
                futures = {pool.submit(run_training_collection, runtime, args, target, job): target
                           for target, job in pending}
            for future in as_completed(futures):
                target = futures[future]
                try:
                    report = future.result()
                    print(json.dumps(dict(directory=str(target), outcomes=report["outcomes"])), flush=True)
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    failed = True
                    print(f"[COLLECTION-FAILED] {target}: {error}", flush=True)
    return int(failed)
