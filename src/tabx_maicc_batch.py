"""Discover Coach collections, pair references, and export independent MAICC jobs."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import re

from tabx_maicc_export import export_source, inspect_source
from tabx_pipeline import collection_lock, configure_cpu
from tabx_storage import atomic_json, file_sha256, read_json, resolve_under, safe_component


@dataclass(frozen=True)
class Job:
    source: Path
    rule: str
    batch: str
    task_id: str
    version: str
    tier: str
    metadata: dict
    selection_hash: str | None
    selection_path: str | None
    shard_hashes: tuple[str, ...]
    error: str | None = None

    @property
    def pair_key(self):
        return (self.rule, self.batch, self.task_id, self.metadata["task_hash"],
                self.metadata["bank_hash"], self.selection_hash)

    @property
    def output_key(self):
        return (self.rule, self.batch, self.task_id, self.tier)

    @property
    def route_key(self):
        return (*self.output_key, self.version)

    @property
    def source_identity(self):
        return (self.task_id, self.tier, self.metadata.get("checkpoint_hash"))


def _shard_hashes(entries, field="sha256"):
    hashes = tuple(entry[field] for entry in entries)
    if not hashes or any(not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                         for digest in hashes):
        raise ValueError("Missing or invalid source shard SHA-256")
    return hashes


def _verified_selection(path, expected_hash):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"Selection SHA-256 mismatch: {path}")
    selection = json.loads(content)
    if not isinstance(selection, dict):
        raise ValueError(f"Selection must be a JSON object: {path}")
    return selection


def discover_jobs(input_root, *, allow_empty=False):
    """Read Coach manifests at the published directory depth, in a stable order."""
    root = Path(input_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Coach collection root is not a directory: {root}")
    jobs = []
    for manifest in sorted(root.glob("*/*/*/*/*/manifest.json")):
        rule, batch, task_id, version, tier = manifest.parent.relative_to(root).parts
        if tier not in ("high", "half"):
            continue
        metadata, selection_hash, selection_path, hashes, error = {}, None, None, (), None
        try:
            for component in (rule, batch, task_id, version):
                safe_component(component)
            collection = read_json(manifest)
            metadata = collection["metadata"]
            hashes = _shard_hashes(collection["shards"])
            if (str(metadata["task_id"]), metadata["timeout_rule"], metadata["tier"]) != (task_id, rule, tier):
                raise ValueError("Manifest task, timeout rule or tier disagrees with its directory")
            if metadata.get("batch_id", batch) != batch:
                raise ValueError("Manifest batch disagrees with its directory")
            for key in ("task_hash", "bank_hash", "tiers_hash", "checkpoint_hash"):
                if not isinstance(metadata[key], str) or not metadata[key]:
                    raise ValueError(f"Invalid manifest {key}")
            sidecar = manifest.parent.parent / "selection.json"
            selection = _verified_selection(sidecar, metadata["tiers_hash"]) if sidecar.exists() else {}
            for key, value in (("batch_id", batch), ("task_id", task_id)):
                if str(selection.get(key, value)) != value:
                    raise ValueError(f"Selection {key} disagrees with its source directory")
            selection_hash = (selection.get("source_selection_sha256")
                              or metadata.get("coach_selection_sha256") or metadata["tiers_hash"])
            if not isinstance(selection_hash, str):
                raise ValueError("Invalid original selection SHA-256")
            selection_path = selection.get("source_selection") or metadata.get("coach_selection")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            error = str(exc)
        jobs.append(Job(manifest.parent, rule, batch, task_id, version, tier, metadata, selection_hash,
                        selection_path, hashes, error))
    if not jobs and not allow_empty:
        raise ValueError(f"No High/Half manifests found under {root}")
    return jobs


def _high_snapshot(high):
    metrics = high.metadata["tier_metrics"]
    checkpoint = high.metadata["checkpoint_hash"]
    if metrics.get("checkpoint_hash", checkpoint) != checkpoint:
        raise ValueError(f"High tier metrics checkpoint differs from its manifest: {high.source}")
    return metrics["snapshot"], checkpoint


def resolve_reference(job, highs, coach_run_root):
    """Resolve the job's own or paired High snapshot and its expected checkpoint hash."""
    if job.tier == "high":
        snapshot, checkpoint = _high_snapshot(job)
        origin = str(job.source / "manifest.json")
    elif highs:
        references = {_high_snapshot(high) for high in highs}
        if len(references) != 1:
            raise ValueError(f"Ambiguous High snapshots for selection {job.selection_hash}: {sorted(references)}")
        (snapshot, checkpoint), = references
        origin = str(highs[0].source / "manifest.json")
    else:
        selection_path = job.selection_path or f"_batches/{job.rule}/{job.batch}/coaches/{job.task_id}/coach_selection.json"
        if coach_run_root is None:
            raise ValueError(f"No paired High trajectories; --coach-run-root is needed to read {selection_path}")
        original = resolve_under(coach_run_root, selection_path)
        selection = _verified_selection(original, job.selection_hash)
        expected = dict(rule=job.rule, batch_id=job.batch, task_id=job.task_id,
                        task_hash=job.metadata["task_hash"], bank_hash=job.metadata["bank_hash"])
        for key, value in expected.items():
            if str(selection.get(key)) != value:
                raise ValueError(f"Original selection {key} disagrees with Half manifest: {original}")
        high = selection["selected"].get("high")
        if not high:
            raise ValueError(f"Original selection has no selected High: {original}")
        snapshot, checkpoint = high["snapshot"], high["checkpoint_hash"]
        origin = str(original)
    if not isinstance(snapshot, str) or not snapshot or not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError(f"Missing High snapshot path or checkpoint SHA-256 in {origin}")
    path = resolve_under(coach_run_root, snapshot) if coach_run_root is not None else None
    return dict(snapshot=str(path) if path is not None else None, snapshot_from_manifest=snapshot,
                checkpoint_hash=checkpoint, source=origin)


def _task_index(job, mapping):
    if job.task_id in mapping:
        value = mapping[job.task_id]
    elif job.task_id.isascii() and job.task_id.isdecimal():
        value = int(job.task_id)
    else:
        raise ValueError(f"Provide --task-index-map for non-numeric task ID {job.task_id}")
    if type(value) is not int or value < 0:
        raise ValueError(f"Task index for {job.task_id} must be a nonnegative integer")
    return value


def _base_result(job):
    return dict(rule=job.rule, batch=job.batch, task_id=job.task_id, tier=job.tier, source_version=job.version,
                input=str(job.source), selection_hash=job.selection_hash, status="pending", error=None,
                task_index=None, output=None, reference=None, source_timesteps=None,
                records=0, written_timesteps=0, dropped_episode_tail_timesteps=0, unprocessed_timesteps=None)


def _group_dirs(output, key):
    rule, batch, task_id, tier = key
    parent = output / rule / batch / tier
    for path in sorted((*parent.glob("task_*"), *parent.glob("*/task_*"))):
        parts = path.name.split("_", 2)
        if path.is_dir() and len(parts) == 3 and parts[1].isdecimal() and parts[2] == task_id:
            yield resolve_under(output, path)


@dataclass(frozen=True)
class RecordSources:
    paths: set[Path]
    identity: tuple[str | None, str | None, str | None]
    covered: tuple[str, ...]
    complete: tuple[str, ...]
    has_records: bool
    invalid: bool


def _ordered_subset(covered, shards):
    remaining = iter(shards)
    return all(digest in remaining for digest in covered)


def _record_sources(directory):
    """Collect provenance from the published input list and visible record segments."""
    paths, covered = set(), {}
    tasks, tiers, checkpoints = set(), set(), set()
    invalid = False
    records = sorted(directory.glob("record-*"))

    def add_identity(meta, policies):
        if meta.get("task_id") is not None:
            tasks.add(str(meta["task_id"]))
        for policy in policies:
            if policy.get("tier") is not None:
                tiers.add(policy["tier"])
            if policy.get("checkpoint_hash") is not None:
                checkpoints.add(policy["checkpoint_hash"])

    complete = ()
    try:
        report = read_json(directory / "export_report.json")
        inputs = report["input_checksums"]
        complete = _shard_hashes(inputs["shards"])
        add_identity(report, [inputs["behavior"]])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # Older and interrupted exports may only have per-record provenance.
        pass

    for record in records:
        try:
            meta = read_json(record / "meta.json")
            add_identity(meta, (*meta.get("policy_id_mapping", ()), *meta.get("behavior_mix", ())))
            segments = meta["segments"]
            if not segments:
                raise ValueError("Missing source segments")
            for segment in segments:
                source = Path(segment["source_shard"])
                if source.is_absolute():
                    paths.add(source.parent.resolve())
            covered.update(dict.fromkeys(_shard_hashes(segments, "source_sha256")))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            invalid = True
    identity = tuple(next(iter(values)) if len(values) == 1 else None for values in (tasks, tiers, checkpoints))
    invalid |= any(len(values) > 1 for values in (tasks, tiers, checkpoints))
    invalid |= bool(complete and not _ordered_subset(covered, complete))
    return RecordSources(paths, identity, tuple(covered), complete, bool(records), invalid)


def _identity_matches(found, job):
    return all(value is None or value == expected for value, expected in zip(found.identity, job.source_identity))


def _content_matches(found, job):
    if not found.has_records or found.invalid or not _identity_matches(found, job):
        return False
    if found.complete:
        return found.complete == job.shard_hashes
    if found.covered == job.shard_hashes and found.covered:
        return True
    return (bool(found.covered) and found.identity[0] == job.task_id and found.identity[2] == job.source_identity[2]
            and _ordered_subset(found.covered, job.shard_hashes))


def _expected_source_path(path, job):
    return path.parts[-5:] == (job.rule, job.batch, job.task_id, job.version, job.tier)


def _possible_source(found, job, aliases):
    if not found.has_records:
        return False
    if found.paths & aliases or any(_expected_source_path(path, job) for path in found.paths):
        return True
    if not _identity_matches(found, job) or (found.complete and not found.invalid):
        return False
    if set(found.covered).intersection(job.shard_hashes):
        return True
    # A different, identifiable input version can be excluded even if its report is incomplete.
    return not any(path.parts[-5:-2] == (job.rule, job.batch, job.task_id) and path.name == job.tier
                   for path in found.paths)


def _plan_routes(output, jobs, task_indices, previous):
    """Reserve stable routes and recover already published paths from older reports."""
    routes = {}
    for key, value in previous.get("routes", {}).items():
        parts = tuple(safe_component(part) for part in key.split("/"))
        if len(parts) != 5:
            raise ValueError(f"Invalid MAICC route identity: {key}")
        routes[parts] = resolve_under(output, value)

    sources = defaultdict(set)
    for row in previous.get("jobs", ()):
        if row.get("output") and row.get("input"):
            try:
                fields = ("rule", "batch", "task_id", "tier", "source_version")
                key = tuple(safe_component(row[name]) for name in fields)
                sources[key].add(Path(row["input"]).resolve())
            except (KeyError, ValueError):
                continue
    for job in jobs:
        sources[job.route_key].add(job.source.resolve())

    inventory = {}
    for key in {key[:4] for key in sources}:
        try:
            for part in key:
                safe_component(part)
        except ValueError:
            continue
        inventory[key] = {path: _record_sources(path) for path in _group_dirs(output, key)}

    groups = defaultdict(list)
    for job in jobs:
        if job.error is None:
            groups[job.output_key].append(job)
    errors = {}
    for key, candidates in inventory.items():
        record_dirs = {path: found for path, found in candidates.items() if found.has_records}
        matched, uncertain = defaultdict(set), defaultdict(set)
        for path, found in record_dirs.items():
            owners = [job for job in groups[key] if _content_matches(found, job)]
            registered = [job for job in owners if routes.get(job.route_key) == path]
            if len(owners) == 1:
                matched[owners[0].route_key].add(path)
            elif owners:
                for job in owners:
                    (matched if registered == [job] else uncertain)[job.route_key].add(path)
            else:
                for job in groups[key]:
                    route = job.route_key
                    if routes.get(route) == path:
                        if not found.invalid and _identity_matches(found, job):
                            # Keep the registered route. The record comparison detects changed inputs.
                            matched[route].add(path)
                        else:
                            uncertain[route].add(path)
                    elif _possible_source(found, job, sources[route]):
                        uncertain[route].add(path)
        for job in groups[key]:
            route = job.route_key
            paths = matched[route]
            registered_path = routes.get(route)
            if registered_path in record_dirs:
                paths.add(registered_path)
            if len(paths) > 1 or uncertain[route]:
                conflicts = ", ".join(map(str, sorted(paths | uncertain[route])))
                errors[route] = f"Conflicting or unverifiable MAICC outputs for source {job.source}: {conflicts}"
            elif paths:
                (routes[route],) = paths
        # Import historical routes from a legacy batch report for inputs absent this run.
        current = {job.route_key for job in groups[key]}
        for route, aliases in sources.items():
            if route[:4] != key or route in routes or route in current:
                continue
            old_paths = [path for path, found in candidates.items() if found.paths and found.paths <= aliases]
            if len(old_paths) == 1 and old_paths[0] not in routes.values():
                routes[route] = old_paths[0]

    planned = []
    for job in jobs:
        key = job.route_key
        index, path, error = None, routes.get(key), errors.get(key)
        try:
            if error is not None:
                raise ValueError(error)
            for part in key:
                safe_component(part)
            index = _task_index(job, task_indices)
            name = f"task_{index:05d}_{job.task_id}"
            parent = output / job.rule / job.batch / job.tier
            candidates = inventory.get(job.output_key, {})
            if path is None:
                occupied = bool(candidates) or any(other[:4] == job.output_key for other in routes)
                path = resolve_under(output, (parent / job.version if occupied else parent) / name)
                if path.exists() or path in routes.values():
                    raise ValueError(f"MAICC output path already belongs to another source: {path}")
                routes[key] = path
            if path.name != name:
                raise ValueError(f"Assigned MAICC route {path} disagrees with task index {index}")
            if parent not in (path.parent, path.parent.parent):
                raise ValueError(f"Invalid assigned MAICC route: {path}")
            if any(other != key and assigned == path for other, assigned in routes.items()):
                raise ValueError(f"MAICC output path already belongs to another source: {path}")
        except (OSError, ValueError) as exc:
            error = str(exc)
        planned.append((index, path, error))
    return {"/".join(key): str(path.relative_to(output)) for key, path in routes.items()}, planned


def _run_job(job, highs, plan, coach_run_root, options):
    result = _base_result(job)
    task_index, destination, route_error = plan
    result.update(task_index=task_index, output=str(destination) if destination is not None else None)
    try:
        if route_error is not None:
            raise ValueError(route_error)
        inspected = inspect_source(job.source)
        shards, metadata, _ = inspected
        result.update(shards=len(shards), source_timesteps=sum(shard.summary["steps"] for shard in shards))
        if job.error is not None:
            raise ValueError(job.error)
        if tuple(shard.digest for shard in shards) != job.shard_hashes:
            raise ValueError("Manifest shard checksums or order changed after batch discovery")
        if any(metadata.get(key) != job.metadata.get(key) for key in
               ("task_id", "task_hash", "bank_hash", "timeout_rule", "tier", "tiers_hash", "checkpoint_hash", "maicc",
                "coach_selection", "coach_selection_sha256", "tier_metrics")):
            raise ValueError("Manifest changed after batch discovery")
        source_options = dict(options)
        reference_snapshot = None
        expected_checkpoint = None
        if metadata.get("maicc"):
            reference = metadata["maicc"]["reference"]
            result["reference"] = dict(source="h5", checkpoint_hash=reference.get("checkpoint_hash"))
            source_options["reward_module"] = None
        else:
            reference = resolve_reference(job, highs, coach_run_root)
            result["reference"] = reference
            reference_snapshot = reference["snapshot"]
            expected_checkpoint = reference["checkpoint_hash"]
            if reference_snapshot is None:
                raise ValueError(f"--coach-run-root is required for High snapshot {reference['snapshot_from_manifest']}")
        policy_map = {metadata["checkpoint_hash"]: dict(name=f"mappo_{job.tier}",
                                                       policy_id=7 if job.tier == "high" else 9)}
        exported = export_source(job.source, output_root=destination.parent, task_index=task_index,
                                 policy_map=policy_map, reference_snapshot=reference_snapshot,
                                 expected_checkpoint=expected_checkpoint, check_dry_run=True,
                                 inspected=inspected, progress=result, **source_options)
        if options["dry_run"]:
            result.update(status="ready", coverage=exported)
        else:
            if (options["packing"] == "whole-episodes" and options["max_records"] is None
                    and exported["written_timesteps"] != exported["source_timesteps"]):
                raise ValueError("Whole-episode export did not preserve all source timesteps")
            result.update(exported, status="partial" if exported["unprocessed_timesteps"] else "complete")
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    if result["source_timesteps"] is not None:
        result["unprocessed_timesteps"] = (result["source_timesteps"] - result["written_timesteps"]
                                           - result["dropped_episode_tail_timesteps"])
    return result


def _conversion_report(root, output, options, results, routes):
    references = {}
    for row in results:
        reference = row["reference"]
        if reference and "snapshot_from_manifest" in reference:
            key = (reference["snapshot_from_manifest"], reference["checkpoint_hash"])
            references[key] = {name: reference[name] for name in ("snapshot", "snapshot_from_manifest", "checkpoint_hash")}
    return dict(input_root=str(root), output_root=str(output), dry_run=options["dry_run"], packing=options["packing"],
                record_steps=options["record_steps"], tasks=len({(r["rule"], r["batch"], r["task_id"]) for r in results}),
                job_count=len(results), statuses=dict(Counter(row["status"] for row in results)),
                high_checkpoints=list(references.values()), jobs=results, routes=routes)


def run_batch(input_root, output_root, *, coach_run_root=None, task_indices=None, workers=1, dry_run=False,
              bank=None, reward_module=None, reference_hard=None, record_steps=3000, packing="prefix", max_records=None):
    """Run isolated source exports and persist a summary even when some jobs fail."""
    root = Path(input_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    coach_run_root = Path(coach_run_root).expanduser().resolve() if coach_run_root is not None else None
    task_indices = {} if task_indices is None else task_indices
    if not isinstance(task_indices, dict) or workers < 1:
        raise ValueError("Use a JSON task-index object and a positive worker count")
    jobs = discover_jobs(root)
    highs = defaultdict(list)
    for job in jobs:
        if job.tier == "high" and job.error is None:
            highs[job.pair_key].append(job)
    options = dict(dry_run=dry_run, bank=bank, reward_module=reward_module, reference_hard=reference_hard,
                   record_steps=record_steps, packing=packing, max_records=max_records)
    results = [_base_result(job) for job in jobs]
    report_path = output / "conversion_report.json"

    with nullcontext() if dry_run else collection_lock(output):
        previous = read_json(report_path) if report_path.exists() else {}
        routes, planned = _plan_routes(output, jobs, task_indices, previous)
        work = [(job, highs[job.pair_key] if job.error is None else (), plan, coach_run_root, options)
                for job, plan in zip(jobs, planned)]
        for result, (index, path, _) in zip(results, planned):
            result.update(task_index=index, output=str(path) if path is not None else None)

        def save_report():
            if not dry_run:
                atomic_json(report_path, _conversion_report(root, output, options, results, routes))

        save_report()
        if workers == 1 or len(work) == 1:
            for index, args in enumerate(work):
                results[index] = _run_job(*args)
                save_report()
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(work)), mp_context=get_context("spawn"),
                                     initializer=configure_cpu) as pool:
                futures = {pool.submit(_run_job, *args): index for index, args in enumerate(work)}
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = dict(results[index], status="failed", error=f"{type(exc).__name__}: {exc}")
                    results[index] = result
                    save_report()
    return _conversion_report(root, output, options, results, routes)
