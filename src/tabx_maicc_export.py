"""Export validated TABX H5 episodes as MAICC env-centric records."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tabx_dataset import (MAICC_FRAME_FIELDS, MAICC_REFERENCE_HARD_MODES, MAICC_STEP_FIELDS, read_episode,
                          shard_layout, trajectory_hash, validate_episode, validate_reference_labels, verify_shard)
from tabx_pipeline import collection_lock
from tabx_storage import atomic_json, file_sha256, read_json, safe_component


SCHEMA = "env_centric_v1_comm"
ORACLE_POLICY_TAG, MASK_POLICY_TAG = 7, 8
FIELDS = {
    "obs_flat": (np.float32, (10, 378)), "actions_behavior": (np.int32, (10,)),
    "reward_team": (np.float32, (10,)),
    "done": (np.uint8, ()), "reset": (np.uint8, ()), "truncation": (np.uint8, ()),
    "is_win": (np.uint8, ()), "episode_id": (np.int32, ()),
    "unit_position": (np.float32, (20, 2)), "unit_health": (np.float32, (20,)),
    "unit_rotation": (np.float32, (20,)), "unit_team": (np.int32, (20,)),
    "behavior_policy_id": (np.int32, (10,)), "policy_tag": (np.int32, (10,)),
    **MAICC_FRAME_FIELDS, **MAICC_STEP_FIELDS,
}


@dataclass(frozen=True)
class Shard:
    path: Path
    digest: str
    summary: dict


def inspect_source(source):
    """Read only manifest/headers and verify published SHA-256 checksums."""
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        manifest = read_json(source / "manifest.json")
        entries = manifest["shards"]
        paths = [source / safe_component(item["path"]) for item in entries]
        if len(set(paths)) != len(paths) or any(path.suffix != ".h5" for path in paths):
            raise ValueError("Collection manifest must list unique H5 shard filenames")
    else:
        manifest, entries, paths = None, [{}], [source]
    shards, seeds = [], set()
    for path, entry in zip(paths, entries):
        digest = file_sha256(path)
        if manifest and digest != entry["sha256"]:
            raise ValueError(f"Published shard checksum mismatch: {path}")
        summary = verify_shard(path, expected=manifest["metadata"] if manifest else None, verify_trajectories=False)
        if seeds.intersection(summary["seeds"]):
            raise ValueError(f"Duplicate episode seeds: {path}")
        seeds.update(summary["seeds"])
        shards.append(Shard(path, digest, summary))
    if not seeds:
        raise ValueError("Source has no episodes")
    metadata = shards[0].summary["metadata"]
    safe_component(str(metadata["task_id"]))
    layout = shard_layout(metadata)
    for shard in shards:
        item = shard.summary["metadata"]
        for key in ("task_id", "task_hash", "bank_hash", "native_shape", "checkpoint_hash", "episode_limit",
                    "timeout_rule", "official_tabx", "tier", "action_selection", "evaluation_epsilon", "maicc"):
            if metadata.get(key) != item.get(key):
                raise ValueError(f"Source shards disagree on {key}: {shard.path}")
        if item.get("unit_slots", layout.unit_slots.tolist()) != layout.unit_slots.tolist():
            raise ValueError(f"Invalid native-to-fixed unit mapping: {shard.path}")
    return shards, metadata, layout


def iter_episodes(shards, layout):
    """Yield one validated episode and its H5 coordinates at a time."""
    for shard in shards:
        frame_offset = step_offset = 0
        metadata = shard.summary["metadata"]
        hard = metadata.get("maicc", {}).get("reference", {}).get("hard")
        for index, digest in enumerate(shard.summary["trajectory_hashes"]):
            episode = read_episode(shard.path, index)
            length = validate_episode(episode, metadata.get("episode_limit", 512), reference_hard=hard)
            if trajectory_hash(episode) != digest:
                raise ValueError(f"Trajectory checksum mismatch: {shard.path} episode={index}")
            if not np.all(episode["frames"]["present"] == layout.present[:10]):
                raise ValueError(f"Present masks differ from the native roster: {shard.path} episode={index}")
            yield episode, dict(source_shard=str(shard.path), source_sha256=shard.digest, source_episode=index,
                                episode_seed=episode["episode"]["seed"], frame_offset=frame_offset,
                                step_offset=step_offset, source_length=length)
            frame_offset += length + 1
            step_offset += length


def behavior_mapping(path, metadata):
    checkpoint = metadata.get("checkpoint_hash")
    if not checkpoint:
        raise ValueError("H5 metadata lacks the actual behavior checkpoint_hash")
    entry = read_json(path).get(checkpoint)
    if not isinstance(entry, dict):
        raise ValueError(f"Policy mapping lacks behavior checkpoint {checkpoint}")
    policy_id = entry.get("policy_id")
    if type(policy_id) is not int or not 0 <= policy_id <= np.iinfo(np.int32).max:
        raise ValueError("Behavior policy_id must be a nonnegative int32")
    if not isinstance(entry.get("name"), str) or not entry["name"]:
        raise ValueError("Behavior policy mapping requires a name")
    if metadata.get("action_selection", "greedy") != "greedy" or metadata.get("evaluation_epsilon", 0.0) != 0:
        raise ValueError("MAICC behavior mapping requires a greedy checkpoint with zero exploration")
    tag = entry.get("policy_tag", ORACLE_POLICY_TAG)
    if type(tag) is not int or tag != ORACLE_POLICY_TAG:
        raise ValueError("Greedy checkpoints require AnyTABX policy_tag=7; tag=8 is reserved for masking")
    behavior = dict(policy_id=policy_id, name=entry["name"], policy_tag=tag, checkpoint_hash=checkpoint)
    if metadata.get("tier") is not None:
        behavior["tier"] = metadata["tier"]
    return behavior


def coverage(shards, metadata, behavior=None, *, reference_hard=None):
    stored = bool(metadata.get("maicc"))
    hard = metadata["maicc"]["reference"]["hard"] if stored else reference_hard or "argmax"
    sources = dict.fromkeys(FIELDS, "derived")
    for name in ("obs_flat", "actions_behavior", "done"):
        sources[name] = "h5"
    for name in (*MAICC_FRAME_FIELDS, *MAICC_STEP_FIELDS):
        sources[name] = "h5" if stored else "reference_policy" if name.startswith("actions_reference") else "replay"
    if not stored and hard == "heuristic_advanced":
        sources["actions_reference"] = hard
    for name in ("behavior_policy_id", "policy_tag"):
        sources[name] = "checkpoint_mapping" if behavior else "missing_checkpoint_mapping"
    return dict(task_id=metadata["task_id"], tier=metadata.get("tier"), checkpoint_hash=metadata.get("checkpoint_hash"),
                reference_hard=hard,
                schemas=sorted({s.summary["schema_version"] for s in shards}),
                shards=len(shards), episodes=sum(s.summary["episodes"] for s in shards),
                source_timesteps=sum(s.summary["steps"] for s in shards), fields=sources,
                missing_from_h5=[name for name, source in sources.items() if source not in ("h5", "derived")])


def convert_episode(episode, layout, behavior, *, env=None, reward=None, reference=None):
    frames, steps, stats = episode["frames"], episode["transitions"], episode["episode"]
    length = stats["length"]
    if "visible_matrix" not in frames:
        missing = []
        if env is None or reward is None:
            missing.extend((*MAICC_FRAME_FIELDS, "reward_individual"))
        if reference is None:
            missing.extend(("actions_reference", "actions_reference_distribution"))
        if missing:
            raise ValueError(f"Missing MAICC fields: {', '.join(missing)}")
        from tabx_maicc_replay import replay_episode
        extra_frames, extra_steps = replay_episode(env, episode, reward)
        frames = dict(frames, **extra_frames)
        steps = dict(steps, **extra_steps, **reference(episode))

    units = frames["state"][:-1, :280].reshape(length, 20, 14)
    flags = {name: np.zeros(length, dtype=np.uint8) for name in ("reset", "truncation", "is_win")}
    flags["reset"][0] = 1
    flags["truncation"][-1] = stats["end_reason"] == 2
    flags["is_win"][-1] = stats["is_win"]
    arrays = dict(
        obs_flat=frames["obs"][:-1], actions_behavior=steps["actions"][..., 0].astype(np.int32),
        reward_team=np.broadcast_to(steps["reward"], (length, 10)), done=steps["terminated"][:, 0],
        episode_id=np.zeros(length, dtype=np.int32),
        unit_position=units[..., 2:4], unit_health=units[..., 0],
        unit_rotation=units[..., 4] * np.float32(2 * np.pi),
        unit_team=np.broadcast_to(np.repeat(np.arange(2, dtype=np.int32), 10), (length, 20)),
        behavior_policy_id=np.full((length, 10), behavior["policy_id"], dtype=np.int32),
        policy_tag=np.full((length, 10), behavior["policy_tag"], dtype=np.int32),
        **flags, **{name: frames[name][:-1] for name in MAICC_FRAME_FIELDS},
        **{name: steps[name] for name in MAICC_STEP_FIELDS},
    )
    validate_reference_labels(arrays["actions_reference"], arrays["actions_reference_distribution"],
                              legal=frames["avail_actions"][:-1].astype(bool))
    if not np.array_equal(arrays["unit_is_alive"][:, :10], frames["alive"][:-1]):
        raise ValueError("MAICC ally alive masks differ from the source H5")
    return arrays


def validate_record(arrays, meta):
    count = meta["total_timesteps"]
    if count < 1 or arrays.keys() != FIELDS.keys():
        raise ValueError(f"Wrong MAICC fields: {sorted(arrays.keys() ^ FIELDS.keys())}")
    for name, (dtype, shape) in FIELDS.items():
        value = arrays[name]
        if value.shape != (count, *shape) or value.dtype != np.dtype(dtype) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name}: {value.shape}/{value.dtype}, expected {(count, *shape)}/{np.dtype(dtype)}")
        if dtype == np.uint8 and np.any(value > 1):
            raise ValueError(f"{name} must be binary")

    actions = arrays["actions_behavior"]
    if np.any((actions < 0) | (actions >= 8)):
        raise ValueError("actions_behavior outside the TABX action space")
    hard = meta["reference_hard"]
    if hard not in MAICC_REFERENCE_HARD_MODES:
        raise ValueError(f"Unknown MAICC reference hard-label mode: {hard}")
    validate_reference_labels(arrays["actions_reference"], arrays["actions_reference_distribution"], hard=hard)

    slots = meta["unit_slots"]
    absent = np.ones(20, dtype=bool)
    absent[slots] = False
    targets, visible = arrays["attack_target"], arrays["visible_matrix"]
    if (not np.isin(targets[:, slots], slots).all() or np.any(targets[:, absent] != -1)
            or visible[:, absent, :].any() or visible[:, :, absent].any()):
        raise ValueError("Invalid fixed-slot visibility or attack target")
    if any(arrays[name][:, absent].any() for name in
           ("unit_health", "unit_max_health", "unit_position", "unit_rotation", "unit_is_alive")):
        raise ValueError("Invalid placeholder unit data")

    segments = meta["segments"]
    starts = np.flatnonzero(arrays["reset"])
    stops = np.r_[starts[1:], count]
    if (not len(starts) or starts[0] != 0 or len(starts) != len(segments) or len(starts) != meta["n_episodes_seen"]
            or not np.array_equal(starts, [segment["record_start"] for segment in segments])):
        raise ValueError("Invalid MAICC episode resets")
    for episode_id, (start, stop, segment) in enumerate(zip(starts, stops, segments)):
        size = stop - start
        complete = size == segment["source_length"]
        if (segment["length"] != size or size > segment["source_length"]
                or not np.all(arrays["episode_id"][start:stop] == episode_id)
                or bool(arrays["done"][stop - 1]) != complete
                or (not complete and stop != count)
                or arrays["done"][start:stop - 1].any()):
            raise ValueError(f"Invalid MAICC episode boundary for episode {episode_id}")
    if np.any((arrays["is_win"] | arrays["truncation"]) > arrays["done"]):
        raise ValueError("MAICC outcome flags must be on terminal steps")


def write_record(task_dir, arrays, meta):
    """Validate, stage and atomically publish a record, including safe retries."""
    validate_record(arrays, meta)
    destination = task_dir / f"record-{meta['record_id']:06d}"
    if destination.exists():
        if (read_json(destination / "meta.json") != meta
                or {p.name for p in destination.iterdir()} != {f"{name}.npy" for name in FIELDS} | {"meta.json"}):
            raise FileExistsError(f"Existing MAICC record differs: {destination}")
        for name, expected in arrays.items():
            existing = np.load(destination / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if existing.dtype != expected.dtype or not np.array_equal(existing, expected):
                raise FileExistsError(f"Existing MAICC record differs: {destination}/{name}.npy")
        return
    with TemporaryDirectory(prefix=".maicc-", dir=task_dir) as temporary:
        staged = Path(temporary) / "record"
        staged.mkdir()
        # Keep the loader's discovery filename out of the staging tree while writing.
        staged_files = {}
        for name, array in arrays.items():
            filename = "obs_flat.pending.npy" if name == "obs_flat" else f"{name}.npy"
            staged_files[name] = staged / filename
            np.save(staged_files[name], array, allow_pickle=False)
        meta_path = staged / "meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        validate_record({name: np.load(path, mmap_mode="r", allow_pickle=False)
                         for name, path in staged_files.items()}, read_json(meta_path))
        (staged / "obs_flat.pending.npy").rename(staged / "obs_flat.npy")
        staged.rename(destination)


def export_records(shards, metadata, layout, behavior, output_root, task_index, *,
                   record_steps=3000, packing="prefix", max_records=None,
                   env=None, reward=None, reference=None, provenance=None):
    if record_steps < 1 or (max_records is not None and max_records < 1) or task_index < 0:
        raise ValueError("Check record step count, record limit and task index")
    if packing not in ("prefix", "whole-episodes"):
        raise ValueError("Invalid MAICC packing")
    task_id = safe_component(str(metadata["task_id"]))
    task_dir = Path(output_root) / f"task_{task_index:05d}_{task_id}"
    unit_keys = [f"unit_{i:02d}" for i in range(20)]
    provenance = provenance if provenance is not None else metadata["maicc"]
    mix = dict(behavior, kind="oracle", epsilon=0.0, weight=1.0, heuristic=None, action_mode="argmax")
    mask_policy = dict(policy_id=None, name="mask", policy_tag=MASK_POLICY_TAG)
    record_id = written = dropped = size = 0
    chunks, segments = [], []

    def flush():
        nonlocal record_id, written, size
        arrays = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in FIELDS}
        meta = dict(schema=SCHEMA, task_id=task_id, task_index=task_index, record_id=record_id,
                    total_timesteps=size, n_episodes_seen=len(segments), seed=segments[0]["episode_seed"],
                    n_ally=10, n_units=20, action_dim=8, obs_dim=378, max_n_zone=10, physics="default",
                    ally_keys=unit_keys[:10], unit_keys=unit_keys, unit_slots=layout.unit_slots.tolist(),
                    native_shape=list(metadata["native_shape"]), timeout_rule=metadata["timeout_rule"],
                    episode_limit=metadata["episode_limit"], has_attack_target=True,
                    has_reference_kl_distribution=True, has_reference_rl_pair=False,
                    reference_hard=provenance["reference"]["hard"], behavior_mix=[mix],
                    policy_id_mapping=[behavior, mask_policy],
                    policy_tag_legend={str(ORACLE_POLICY_TAG): "oracle_pure", str(MASK_POLICY_TAG): "mask"},
                    padding=dict(visible_matrix=0, attack_target=-1, reward_individual=0, inactive_action=7),
                    individual_reward_config=provenance["individual_reward"]["config"],
                    reference_policy=provenance["reference"], individual_reward_source=provenance["individual_reward"],
                    segments=segments)
        write_record(task_dir, arrays, meta)
        record_id += 1
        written += size
        size = 0
        chunks.clear()
        segments.clear()

    with collection_lock(task_dir):
        for episode, segment in iter_episodes(shards, layout):
            length = segment["source_length"]
            if packing == "whole-episodes":
                if length > record_steps:
                    raise ValueError(f"Episode seed={segment['episode_seed']} has {length} steps, exceeding {record_steps}")
                if size + length > record_steps:
                    flush()
                    if record_id == max_records:
                        break
            arrays = convert_episode(episode, layout, behavior, env=env, reward=reward, reference=reference)
            used = min(length, record_steps - size)
            arrays["episode_id"][:] = len(segments)
            chunks.append({name: array[:used] for name, array in arrays.items()})
            segments.append(dict(segment, record_start=size, length=used))
            dropped += length - used
            size += used
            if size == record_steps:
                flush()
                if record_id == max_records:
                    break
        if size:
            flush()
        total = sum(shard.summary["steps"] for shard in shards)
        report = dict(schema=SCHEMA, task_id=task_id, task_index=task_index, packing=packing,
                      record_steps=record_steps, records=record_id, source_timesteps=total,
                      written_timesteps=written, dropped_episode_tail_timesteps=dropped,
                      unprocessed_timesteps=total - written - dropped)
        atomic_json(task_dir / "export_report.json", report)
    return report
