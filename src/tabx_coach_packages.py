"""Preflight and publish task packages for selected MAPPO coach checkpoints."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import errno
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from envs.tabx_tasks import index_bank, load_task
from tabx_coach_collection import read_coach_selection, resolve_coach_snapshot
from tabx_maicc_batch import discover_jobs
from tabx_medium_cli import repo_path
from tabx_pipeline import collection_lock
from tabx_scheduler import task_selection
from tabx_storage import atomic_json, file_sha256, read_json, safe_component, simulator_identity, validate_snapshot


TIERS = ("high", "half")
TASK_IDENTITY = ("task_id", "task_hash", "bank_hash")
SNAPSHOT_FIELDS = ("episode_limit", "layout_version", "simulator_contract")
SEALED_SNAPSHOT_FIELDS = ("run_id", "t_env", "snapshot_manifest_sha256")
ORACLE_FILES = ("agent.th", "critic.th", "config.json", "manifest.json")
PREFLIGHT_ERRORS = (OSError, KeyError, TypeError, ValueError)


@dataclass(frozen=True)
class Source:
    item: dict
    context: dict
    provenance: dict

    @property
    def weights(self):
        return self.item["checkpoint_hash"], self.item["critic_sha256"]

    def report(self, root):
        return dict(self.provenance, snapshot=str(root / self.item["snapshot"]),
                    run_id=self.item["run_id"], t_env=self.item["t_env"],
                    checkpoint_hash=self.item["checkpoint_hash"], critic_sha256=self.item["critic_sha256"])


@dataclass(frozen=True)
class Package:
    target: Path
    snapshot: Path
    task_bank: dict
    meta: dict
    verified_snapshots: frozenset[tuple[str, int, str]]


def collection_sources(args, tasks, bank_hash, task_hashes):
    sources = defaultdict(list)
    errors = defaultdict(list)
    wanted = set(tasks)
    jobs = []
    for data_root in dict.fromkeys(args.data_root):
        jobs.extend(discover_jobs(data_root, allow_empty=True))
    for job in jobs:
        if (job.rule, job.batch) != (args.rule, args.batch_id) or job.task_id not in wanted:
            continue
        key = (job.task_id, job.tier)
        manifest = job.source / "manifest.json"
        try:
            if job.error:
                raise ValueError(job.error)
            metadata = job.metadata
            item = metadata["tier_metrics"]
            task_identity = dict(task_id=job.task_id, task_hash=task_hashes[job.task_id], bank_hash=bank_hash)
            for field in ("task_hash", "bank_hash"):
                if metadata[field] != task_identity[field]:
                    raise ValueError(f"Collection {field} differs from the specified task bank")
            for field in ("checkpoint_hash", "run_id", "train_seed", "group",
                          "snapshot_manifest_sha256", "training_complete_sha256"):
                if metadata[field] != item[field]:
                    raise ValueError(f"Collection {field} differs from tier_metrics")
            context = dict(task_identity, rule=job.rule, batch_id=job.batch,
                           **{field: metadata[field] for field in SNAPSHOT_FIELDS})
            provenance = dict(manifest=str(manifest), manifest_sha256=file_sha256(manifest),
                              selection=job.selection_path, selection_sha256=job.selection_hash)
            sources[key].append(Source(item, context, provenance))
        except PREFLIGHT_ERRORS as exc:
            errors[key].append(f"{manifest}: {exc}")
    return sources, errors


def selection_sources(args, root, tasks, bank_hash, task_hashes):
    directory = root / "_batches" / args.rule / args.batch_id
    batch = read_json(directory / "batch.json")
    if (batch.get("batch_id"), batch.get("rule"), batch.get("bank_hash")) != (args.batch_id, args.rule, bank_hash):
        raise ValueError(f"Training batch ID, rule or task bank differs: {directory}")
    if any(batch["task_hashes"].get(task) != task_hashes[task] for task in tasks):
        raise ValueError(f"Requested tasks differ from the training batch: {directory}")

    marker = root / "tabx_semantics.json"
    official = read_json(marker) if marker.is_file() else simulator_identity()
    sources = defaultdict(list)
    missing = {}
    for task in tasks:
        path, digest, selection = read_coach_selection(directory, batch, task, official)
        selected = selection["selected"]
        if set(selected) != set(TIERS):
            raise ValueError(f"Invalid coach tier set: {path}")
        for tier in TIERS:
            key = (task, tier)
            item = selected[tier]
            if item is None:
                missing[key] = selection["missing_reasons"][tier]
            else:
                sources[key].append(Source(item, selection, dict(manifest=str(path), manifest_sha256=digest)))
    return sources, missing


def validate_oracle(directory, meta):
    manifest = directory / "manifest.json"
    if file_sha256(manifest) != meta["snapshot_manifest_sha256"]:
        raise ValueError(f"Snapshot manifest SHA-256 mismatch: {manifest}")
    saved = validate_snapshot(directory, meta, meta["timeout_rule"], check_runtime=False)
    for field, expected in (("agent_sha256", meta["checkpoint_hash"]), ("critic_sha256", meta["critic_sha256"])):
        if saved.get(field) != expected or expected is None:
            raise ValueError(f"Snapshot {field} differs from the selected weights: {directory}")


def validate_package(directory, task_bank, meta, *, verified_snapshots=None):
    try:
        if directory.is_symlink() or read_json(directory / "task.json") != task_bank:
            raise ValueError("Task differs from the specified task bank")
        existing = read_json(directory / "meta.json")
        if not isinstance(existing, dict):
            raise ValueError("Expected a JSON object in meta.json")
        if verified_snapshots is not None:
            archived = tuple(existing[key] for key in SEALED_SNAPSHOT_FIELDS)
            if archived not in verified_snapshots:
                raise ValueError("Archived snapshot is absent from the verified sources")
            meta = dict(meta, **dict(zip(SEALED_SNAPSHOT_FIELDS, archived)))
        for key, value in meta.items():
            if key != "sources" and existing.get(key) != value:
                raise ValueError(f"Package {key} differs (existing={existing.get(key)!r}, expected={value!r})")
        if not existing.get("sources"):
            raise ValueError("Package is missing checkpoint sources")
        validate_oracle(directory / "oracle", meta)
    except PREFLIGHT_ERRORS as exc:
        raise ValueError(f"Package conflict at {directory}: {exc}") from exc
    return existing


def merge_sources(existing, incoming):
    by_manifest = {}
    for source in (*existing, *incoming):
        key = source["manifest"], source["manifest_sha256"]
        by_manifest.setdefault(key, source)
    return list(by_manifest.values())


def plan_package(root, target, task_bank, task_index, tier, sources, reports):
    if len({source.weights for source in sources}) != 1:
        raise ValueError(f"Different weights selected for the same task and tier: {target}")
    primary = sources[0]
    item = primary.item
    identity = {field: primary.context[field] for field in TASK_IDENTITY}
    meta = dict(identity, schema_version="tabx-coach-package-1", tier=tier, task_index=task_index,
                batch_id=primary.context["batch_id"], timeout_rule=primary.context["rule"],
                run_id=item["run_id"], t_env=item["t_env"], checkpoint_hash=item["checkpoint_hash"],
                critic_sha256=item["critic_sha256"], snapshot_manifest_sha256=item["snapshot_manifest_sha256"],
                sources=reports)
    snapshot, _ = resolve_coach_snapshot(root, item, primary.context, tier)
    validate_oracle(snapshot, meta)
    # Verify each distinct sealed snapshot and retain every collection source.
    verified_paths = {snapshot}
    for source in sources[1:]:
        other, _ = resolve_coach_snapshot(root, source.item, source.context, tier)
        if other not in verified_paths:
            expected = dict(meta, **{field: source.item[field] for field in SEALED_SNAPSHOT_FIELDS})
            validate_oracle(other, expected)
            verified_paths.add(other)
    verified_snapshots = frozenset(tuple(source.item[field] for field in SEALED_SNAPSHOT_FIELDS) for source in sources)
    package = Package(target, snapshot, task_bank, meta, verified_snapshots)

    if target.exists() or target.is_symlink():
        existing = validate_package(target, task_bank, meta, verified_snapshots=verified_snapshots)
        status = "reuse" if merge_sources(existing["sources"], meta["sources"]) == existing["sources"] else "update_sources"
        return package, status
    return package, "ready"


def reuse_package(package):
    target = package.target
    with collection_lock(target.parent):
        existing = validate_package(target, package.task_bank, package.meta,
                                    verified_snapshots=package.verified_snapshots)
        sources = merge_sources(existing["sources"], package.meta["sources"])
        if sources == existing["sources"]:
            return "reuse"
        atomic_json(target / "meta.json", dict(existing, sources=sources))
        return "sources_updated"


def publish(package):
    target = package.target
    if target.exists() or target.is_symlink():
        return reuse_package(package)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publish-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        oracle = staged / "oracle"
        oracle.mkdir(parents=True)
        for name in ORACLE_FILES:
            copyfile(package.snapshot / name, oracle / name)
        atomic_json(staged / "meta.json", package.meta)
        atomic_json(staged / "task.json", package.task_bank)
        validate_package(staged, package.task_bank, package.meta)
        try:
            staged.rename(target)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return reuse_package(package)
    return "published"


def export(args):
    bank, tasks, bank_hash, task_hashes = task_selection(args)
    bank_manifest, index, _ = index_bank(bank)
    task_indices = {task: position for position, task in enumerate(index)}
    root, output = Path(args.root), Path(args.output_root)
    if args.data_root is None:
        sources, missing = selection_sources(args, root, tasks, bank_hash, task_hashes)
        errors = {}
    else:
        sources, errors = collection_sources(args, tasks, bank_hash, task_hashes)
        if not sources and not errors:
            roots = ", ".join(map(str, dict.fromkeys(args.data_root)))
            raise ValueError(f"No matching collection manifests for {args.rule}/{args.batch_id} under {roots}")
        missing = {}

    pending = []
    failed = False
    for task in tasks:
        record, _ = load_task(bank, task, task_hashes[task], bank_hash)
        record.setdefault("task_id", task)
        task_bank = dict(schema_version="1.0", manifest=dict(bank_manifest, n_tasks=1), tasks=[record])
        task_index = task_indices[task]
        for tier in TIERS:
            key = (task, tier)
            target = output / tier / f"task_{task_index:05d}_{task}"
            report = dict(task_id=task, tier=tier, target=str(target), sources=[])
            try:
                report["sources"] = [source.report(root) for source in sources.get(key, ())]
                if errors.get(key):
                    raise ValueError("; ".join(errors[key]))
                if key not in sources:
                    report.update(status="missing", missing_reason=missing.get(key, "no_published_collection_manifest"))
                else:
                    package, status = plan_package(root, target, task_bank, task_index, tier,
                                                   sources[key], report["sources"])
                    report.update(status=status)
                    if status in ("ready", "update_sources"):
                        pending.append(package)
            except PREFLIGHT_ERRORS as exc:
                report.update(status="error", error=str(exc))
                failed = True
            print(json.dumps(report), flush=True)

    if failed:
        return 1
    if not args.dry_run:
        for package in pending:
            try:
                print(json.dumps(dict(target=str(package.target), status=publish(package))), flush=True)
            except (*PREFLIGHT_ERRORS, RuntimeError) as exc:
                print(json.dumps(dict(target=str(package.target), status="error", error=str(exc))), flush=True)
                return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bank", required=True, help="TABX task bank JSON")
    parser.add_argument("--bank-sha256", help="Expected task bank SHA-256")
    parser.add_argument("--tasks", required=True, help="Comma-separated task IDs")
    parser.add_argument("--rule", choices=("hp", "loss"), default="hp", help="Training timeout rule")
    parser.add_argument("--batch-id", type=safe_component, default="coach-medium-v1", help="Training batch ID")
    parser.add_argument("--root", type=repo_path, default="results/tabx-mappo-medium-coach", help="Training root")
    parser.add_argument("--data-root", type=repo_path, action="append",
                        help="Coach collection root. Repeat for supplemental collections.")
    parser.add_argument("--output-root", type=repo_path, required=True, help="Task package output directory")
    parser.add_argument("--dry-run", action="store_true", help="Verify sources and existing packages without writing")
    args = parser.parse_args(argv)
    try:
        return export(args)
    except (*PREFLIGHT_ERRORS, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
