"""TABX HDF5 v2/v3: independent frame/transition offsets and EpisodeBatch readback."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from envs.tabx_outcome import END_REASONS
from envs.tabx_layout import TABXLayout, LAYOUT_VERSION, SIMULATOR_CONTRACT

SCHEMA_VERSION = "tabx-hdf5-3"
LEGACY_SCHEMA_VERSION = "tabx-hdf5-2"
FRAME_FIELDS = {"obs": (np.float32, (10, 378)), "state": (np.float32, (340,)),
                "avail_actions": (np.uint8, (10, 8)), "present": (np.uint8, (10,)),
                "alive": (np.uint8, (10,))}
STEP_FIELDS = {"actions": (np.int64, (10, 1)), "reward": (np.float32, (1,)),
               "terminated": (np.uint8, (1,))}
LABEL_FIELDS = {"teacher_actions": (np.int64, (10, 1)), "teacher_mask": (np.uint8, (10, 1))}
MAICC_FRAME_FIELDS = {"visible_matrix": (np.uint8, (20, 20)), "attack_target": (np.int32, (20,)),
                      "unit_max_health": (np.float32, (20,)), "unit_is_alive": (np.uint8, (20,))}
MAICC_STEP_FIELDS = {"reward_individual": (np.float32, (10,)), "actions_reference": (np.int32, (10,)),
                     "actions_reference_distribution": (np.float32, (10, 8))}
MAICC_EXTENSION = "tabx-maicc-fields-1"
MAICC_REFERENCE_HARD_MODES = ("argmax", "heuristic_advanced")


def transition_fields(steps):
    labels = set(LABEL_FIELDS).intersection(steps)
    if labels and labels != set(LABEL_FIELDS):
        raise ValueError("teacher_actions and teacher_mask must be provided together")
    return dict(STEP_FIELDS, **LABEL_FIELDS) if labels else STEP_FIELDS


EPISODE_FIELDS = {"seed": np.int64, "length": np.int64, "return": np.float64,
                  "is_win": np.uint8, "winner": np.int8, "end_reason": np.uint8,
                  "hit_time_limit": np.uint8, "ally_hp_ratio": np.float32, "enemy_hp_ratio": np.float32}


class EpisodeRecorder:
    def __init__(self, *, maicc_capture=None, maicc_reference=None):
        if (maicc_capture is None) != (maicc_reference is None):
            raise ValueError("MAICC capture and reference policy must be configured together")
        self.maicc_capture = maicc_capture
        self.maicc_reference = maicc_reference

    def start(self, frame, seed):
        self.seed = int(seed)
        self.frames = {name: [np.asarray(frame[name]).copy()] for name in FRAME_FIELDS}
        self.transitions = {name: [] for name in STEP_FIELDS}
        self.episode = None
        if self.maicc_capture is not None:
            self.maicc_frames = {name: [value] for name, value in self.maicc_capture.start().items()}
            self.maicc_rewards = []

    def step(self, actions, reward, terminated, next_frame, info, *, teacher_actions=None, teacher_mask=None):
        if hasattr(actions, "detach"):
            actions = actions.detach().cpu().numpy()
        if teacher_actions is not None:
            if "teacher_actions" not in self.transitions:
                if self.transitions["actions"]:
                    raise ValueError("Cannot introduce teacher labels halfway through an episode")
                self.transitions.update(teacher_actions=[], teacher_mask=[])
            if teacher_mask is None:
                teacher_mask = self.frames["present"][-1] & self.frames["alive"][-1]
            self.transitions["teacher_actions"].append(np.asarray(teacher_actions, dtype=np.int64).reshape(10, 1))
            self.transitions["teacher_mask"].append(np.asarray(teacher_mask, dtype=np.uint8).reshape(10, 1))
        elif "teacher_actions" in self.transitions or teacher_mask is not None:
            raise ValueError("Teacher labels are required on every transition of a labeled episode")
        self.transitions["actions"].append(np.asarray(actions, dtype=np.int64).reshape(10, 1))
        self.transitions["reward"].append([reward])
        self.transitions["terminated"].append([terminated])
        for name in FRAME_FIELDS:
            self.frames[name].append(np.asarray(next_frame[name]).copy())
        if self.maicc_capture is not None:
            supplemental_frame, shaped = self.maicc_capture.step(reward)
            for name, value in supplemental_frame.items():
                self.maicc_frames[name].append(value)
            self.maicc_rewards.append(shaped)

    def finish(self, info):
        length = len(self.transitions["actions"])
        reason = int(info["end_reason"])
        self.episode = {
            "frames": {name: np.asarray(values, dtype=FRAME_FIELDS[name][0]) for name, values in self.frames.items()},
            "transitions": {name: np.asarray(values, dtype=transition_fields(self.transitions)[name][0]) for name, values in self.transitions.items()},
            "episode": dict(seed=self.seed, length=length, **{"return": info["return_value"]},
                            is_win=int(info["is_win"]), winner=0 if info["is_win"] else (-1 if reason == 3 else 1),
                            end_reason=reason, hit_time_limit=int(info["hit_time_limit"]),
                            ally_hp_ratio=info["ally_hp_ratio"], enemy_hp_ratio=info["enemy_hp_ratio"]),
        }
        if self.maicc_capture is not None:
            self.episode["frames"].update({name: np.stack(values) for name, values in self.maicc_frames.items()})
            self.episode["transitions"].update(self.maicc_reference(self.episode),
                                               reward_individual=np.stack(self.maicc_rewards))
        validate_episode(self.episode)


def _maicc_fields(frames, steps):
    frame_names = set(MAICC_FRAME_FIELDS).intersection(frames)
    step_names = set(MAICC_STEP_FIELDS).intersection(steps)
    if not frame_names and not step_names:
        return {}, {}
    if frame_names != set(MAICC_FRAME_FIELDS) or step_names != set(MAICC_STEP_FIELDS):
        missing = (set(MAICC_FRAME_FIELDS) - frame_names) | (set(MAICC_STEP_FIELDS) - step_names)
        raise ValueError(f"Incomplete H5 MAICC extension: {', '.join(sorted(missing))}")
    return MAICC_FRAME_FIELDS, MAICC_STEP_FIELDS


def _validate_maicc_marker(metadata, enabled):
    marker = metadata.get("maicc")
    if enabled:
        if not isinstance(marker, dict) or marker.get("version") != MAICC_EXTENSION:
            raise ValueError("H5 MAICC fields require versioned metadata")
        if not marker.get("reference") or not marker.get("individual_reward"):
            raise ValueError("H5 MAICC fields require reference and individual reward provenance")
        if marker["reference"].get("hard") not in MAICC_REFERENCE_HARD_MODES:
            raise ValueError("Unknown H5 MAICC reference hard-label mode")
    elif marker is not None:
        raise ValueError("H5 has MAICC metadata but no MAICC fields")


def validate_reference_labels(actions, probabilities, *, hard=None, legal=None):
    if np.any((actions < 0) | (actions >= 8)):
        raise ValueError("actions_reference outside the TABX action space")
    if (not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities.sum(-1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Invalid reference probabilities")
    if hard == "argmax" and not np.array_equal(probabilities.argmax(-1), actions):
        raise ValueError("Reference hard actions differ from the probability argmax")
    if legal is not None:
        if np.any(probabilities[~legal] != 0):
            raise ValueError("Reference policy assigned probability to unavailable actions")
        if not np.take_along_axis(legal, actions[..., None], axis=-1).all():
            raise ValueError("Reference hard action is unavailable")


def validate_episode(episode, limit=512, *, reference_hard=None):
    frames, steps, stats = episode["frames"], episode["transitions"], episode["episode"]
    length = int(stats["length"])
    if not 1 <= length <= limit:
        raise ValueError(f"Invalid episode length {length}")
    extra_frames, extra_steps = _maicc_fields(frames, steps)
    for fields, specification, count in ((frames, dict(FRAME_FIELDS, **extra_frames), length + 1),
                                          (steps, dict(transition_fields(steps), **extra_steps), length)):
        for name, (dtype, shape) in specification.items():
            value = fields[name]
            if value.shape != (count, *shape) or value.dtype != np.dtype(dtype):
                raise ValueError(f"Invalid {name}: {value.shape}/{value.dtype}")
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite {name}")
    for name in ("avail_actions", "present", "alive"):
        if not np.isin(frames[name], [0, 1]).all():
            raise ValueError(f"Nonbinary {name}")
    if np.any(frames["alive"] > frames["present"]):
        raise ValueError("A placeholder cannot be alive")
    if not np.all(frames["avail_actions"].sum(axis=-1) > 0):
        raise ValueError("Empty legal action set")
    inactive = ~frames["alive"].astype(bool)
    inactive_actions = frames["avail_actions"][inactive]
    if not np.all(inactive_actions[:, 7] == 1) or not np.all(inactive_actions.sum(axis=-1) == 1):
        raise ValueError("Inactive slots must allow only IDLE")
    actions = steps["actions"][..., 0]
    if np.any((actions < 0) | (actions >= 8)):
        raise ValueError("Action out of range")
    if not np.take_along_axis(frames["avail_actions"][:-1], actions[..., None], axis=-1).all():
        raise ValueError("Illegal recorded action")
    if extra_steps:
        validate_reference_labels(steps["actions_reference"], steps["actions_reference_distribution"],
                                  hard=reference_hard, legal=frames["avail_actions"][:-1].astype(bool))
    if "teacher_actions" in steps:
        labels, label_mask = steps["teacher_actions"], steps["teacher_mask"]
        if not np.isin(label_mask, [0, 1]).all():
            raise ValueError("Nonbinary teacher_mask")
        valid = label_mask[..., 0].astype(bool)
        if np.any(valid & ~(frames["present"][:-1].astype(bool) & frames["alive"][:-1].astype(bool))):
            raise ValueError("Teacher labels on inactive units")
        if np.any((labels < 0) | (labels >= 8)):
            raise ValueError("Teacher action out of range")
        if not np.take_along_axis(frames["avail_actions"][:-1], labels, axis=-1)[..., 0][valid].all():
            raise ValueError("Illegal teacher action")
    if not np.all(steps["terminated"][:-1] == 0) or steps["terminated"][-1, 0] != 1:
        raise ValueError("Exactly the final transition must be terminal")
    if not np.isclose(steps["reward"].sum(dtype=np.float64), stats["return"], rtol=1e-6, atol=2e-5):
        raise ValueError("Return does not equal the sum of rewards")
    if int(stats["end_reason"]) not in (1, 2, 3):
        raise ValueError("Unknown terminal end reason")
    if int(stats["winner"]) != (0 if stats["is_win"] else (-1 if stats["end_reason"] == 3 else 1)):
        raise ValueError("Inconsistent winner")
    return length


def trajectory_hash(episode):
    digest = hashlib.sha256()
    for name in ("obs", "state"):
        digest.update(episode["frames"][name].tobytes())
    digest.update(episode["transitions"]["actions"].tobytes())
    if "teacher_actions" in episode["transitions"]:
        for name in LABEL_FIELDS:
            digest.update(episode["transitions"][name].tobytes())
    extra_frames, extra_steps = _maicc_fields(episode["frames"], episode["transitions"])
    for group, fields in (("frames", extra_frames), ("transitions", extra_steps)):
        for name in fields:
            digest.update(episode[group][name].tobytes())
    return digest.hexdigest()


def shard_layout(metadata):
    if metadata.get("layout_version") != LAYOUT_VERSION or metadata.get("simulator_contract") != SIMULATOR_CONTRACT:
        raise ValueError("HDF5 uses legacy or unspecified TABX layout/simulator semantics")
    if "native_shape" not in metadata:
        raise ValueError("HDF5 must record the real native_shape")
    layout = TABXLayout(*metadata["native_shape"])
    for name in ("n_ally", "n_enemy", "n_zone"):
        if name in metadata and metadata[name] != getattr(layout, name):
            raise ValueError(f"Inconsistent shard metadata: {name}")
    return layout


def write_shard(path, episodes, metadata):
    path = Path(path)
    metadata = dict(metadata)
    metadata.update(shard_layout(metadata).metadata())
    if not episodes:
        raise ValueError("Cannot publish an empty shard")
    fields = transition_fields(episodes[0]["transitions"])
    if any(set(transition_fields(ep["transitions"])) != set(fields) for ep in episodes):
        raise ValueError("Cannot mix labeled and legacy episodes in one shard")
    schema = SCHEMA_VERSION if "teacher_actions" in fields else LEGACY_SCHEMA_VERSION
    extra_frames, extra_steps = _maicc_fields(episodes[0]["frames"], episodes[0]["transitions"])
    _validate_maicc_marker(metadata, bool(extra_frames))
    if any(_maicc_fields(ep["frames"], ep["transitions"])[0] != extra_frames for ep in episodes):
        raise ValueError("Cannot mix MAICC and legacy episodes in one shard")
    metadata.setdefault("label_source", "deterministic_teacher" if schema == SCHEMA_VERSION else "executed_actions")
    hard = metadata.get("maicc", {}).get("reference", {}).get("hard")
    lengths = [validate_episode(ep, metadata.get("episode_limit", 512), reference_hard=hard) for ep in episodes]
    if len({ep["episode"]["seed"] for ep in episodes}) != len(episodes):
        raise ValueError("Duplicate seeds in shard")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, tmp = tempfile.mkstemp(prefix=".shard-", suffix=".h5", dir=path.parent)
    os.close(descriptor)
    try:
        with h5py.File(tmp, "w") as data:
            data.attrs["schema_version"] = schema
            data.attrs["metadata"] = json.dumps(metadata, sort_keys=True, allow_nan=False)
            for group, fields in (("frames", dict(FRAME_FIELDS, **extra_frames)),
                                  ("transitions", dict(fields, **extra_steps))):
                for name in fields:
                    values = np.concatenate([ep[group][name] for ep in episodes], axis=0)
                    data.create_dataset(f"{group}/{name}", data=values, chunks=True, compression="gzip", compression_opts=4,
                                        shuffle=True, fletcher32=True)
            data.create_dataset("episodes/frame_offsets", data=np.r_[0, np.cumsum(np.array(lengths) + 1)].astype(np.int64))
            data.create_dataset("episodes/step_offsets", data=np.r_[0, np.cumsum(lengths)].astype(np.int64))
            for name, dtype in EPISODE_FIELDS.items():
                data.create_dataset(f"episodes/{name}", data=np.asarray([ep["episode"][name] for ep in episodes], dtype=dtype))
            data.create_dataset("episodes/trajectory_hash", data=np.asarray([trajectory_hash(ep).encode() for ep in episodes], dtype="S64"))
            data.flush()
        verify_shard(tmp)
        # A hard link publishes without overwriting a file from another writer.
        os.link(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def read_episode(path, index):
    with h5py.File(path, "r") as data:
        metadata = json.loads(data.attrs["metadata"])
        frames, fields = _shard_fields(data, metadata)
        fo, so = data["episodes/frame_offsets"], data["episodes/step_offsets"]
        if not 0 <= index < len(fo) - 1:
            raise IndexError(index)
        result = {
            "frames": {name: data[f"frames/{name}"][fo[index]:fo[index + 1]] for name in frames},
            "transitions": {name: data[f"transitions/{name}"][so[index]:so[index + 1]] for name in fields},
            "label_source": metadata.get("label_source", "executed_actions"),
            "episode": {name: data[f"episodes/{name}"][index].item() for name in EPISODE_FIELDS},
        }
    return result


def _shard_fields(data, metadata):
    schema = data.attrs["schema_version"]
    if schema not in (SCHEMA_VERSION, LEGACY_SCHEMA_VERSION):
        raise ValueError("Unknown HDF5 schema")
    fields = dict(STEP_FIELDS, **LABEL_FIELDS) if schema == SCHEMA_VERSION else STEP_FIELDS
    if schema == LEGACY_SCHEMA_VERSION and any(f"transitions/{key}" in data for key in LABEL_FIELDS):
        raise ValueError("Legacy schema cannot contain unversioned teacher labels")
    extra_frames, extra_steps = _maicc_fields(data["frames"], data["transitions"])
    _validate_maicc_marker(metadata, bool(extra_frames))
    return dict(FRAME_FIELDS, **extra_frames), dict(fields, **extra_steps)


def verify_shard(path, expected=None, *, verify_trajectories=True, include_outcomes=False):
    """Validate a shard's structure, optionally decoding its episode payloads."""
    with h5py.File(path, "r") as data:
        schema = data.attrs["schema_version"]
        metadata = json.loads(data.attrs["metadata"])
        frames, fields = _shard_fields(data, metadata)
        layout = shard_layout(metadata)
        if expected:
            for key, value in expected.items():
                if metadata.get(key) != value:
                    raise ValueError(f"Shard metadata mismatch: {key}")
        fo, so = data["episodes/frame_offsets"][:], data["episodes/step_offsets"][:]
        lengths = data["episodes/length"][:]
        if (fo.dtype != np.int64 or so.dtype != np.int64 or len(fo) != len(lengths) + 1 or
                len(so) != len(fo) or fo[0] != 0 or so[0] != 0 or
                not np.array_equal(np.diff(fo), lengths + 1) or not np.array_equal(np.diff(so), lengths)):
            raise ValueError("Invalid independent frame/step offsets")
        for group, fields, count in (("frames", frames, fo[-1]), ("transitions", fields, so[-1])):
            for name, (dtype, shape) in fields.items():
                dataset = data[f"{group}/{name}"]
                if dataset.shape != (count, *shape) or dataset.dtype != np.dtype(dtype):
                    raise ValueError(f"Invalid dataset {group}/{name}")
        seeds = data["episodes/seed"][:].tolist()
        hashes = data["episodes/trajectory_hash"][:].astype(str).tolist()
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seeds")
        for name, dtype in EPISODE_FIELDS.items():
            if data[f"episodes/{name}"].shape != (len(lengths),) or data[f"episodes/{name}"].dtype != np.dtype(dtype):
                raise ValueError(f"Invalid episode dataset {name}")
        outcomes = {}
        if include_outcomes:
            returns = data["episodes/return"][:].tolist()
            wins = data["episodes/is_win"][:].tolist()
            outcomes["outcomes"] = [dict(is_win=win, **{"return": reward}) for reward, win in zip(returns, wins)]
    if verify_trajectories:
        for index in range(len(lengths)):
            episode = read_episode(path, index)
            hard = metadata.get("maicc", {}).get("reference", {}).get("hard")
            validate_episode(episode, metadata.get("episode_limit", 512), reference_hard=hard)
            expected_present = np.broadcast_to(layout.present[:10], episode["frames"]["present"].shape)
            if not np.array_equal(episode["frames"]["present"], expected_present):
                raise ValueError("Present masks differ from the native roster")
            if trajectory_hash(episode) != hashes[index]:
                raise ValueError("Trajectory checksum mismatch")
    return dict(episodes=len(lengths), steps=int(so[-1]), frames=int(fo[-1]), seeds=seeds,
                trajectory_hashes=hashes, metadata=metadata, schema_version=schema,
                label_source=metadata.get("label_source", "executed_actions"), bytes=Path(path).stat().st_size, **outcomes)


def collection_outcomes(rows):
    returns = np.sort([row["return"] for row in rows])
    wins = sum(row["is_win"] for row in rows)
    low, median, high = np.quantile(returns, [0.05, 0.50, 0.95]).tolist()
    return dict(episodes=len(rows), wins=wins, win_rate=wins / len(rows), mean_return=float(returns.mean()),
                return_std=float(returns.std()), min_return=float(returns[0]), max_return=float(returns[-1]),
                return_p05=low, return_median=median, return_p95=high)


def read_episode_batch(path, indices=None, device="cpu"):
    """Return (batch, lengths). Only the first lengths[i] actions are valid.

    `filled` includes the terminal FRAME, as in EpisodeRunner. The additional
    transition_mask makes it impossible to mistake its unexecuted action for data.
    """
    with h5py.File(path, "r") as data:
        metadata = json.loads(data.attrs["metadata"])
        _shard_fields(data, metadata)
        shard_layout(metadata)
        count = len(data["episodes/length"])
    indices = list(range(count)) if indices is None else list(indices)
    episodes = [read_episode(path, index) for index in indices]
    return episodes_to_batch(episodes, device)


def episodes_to_batch(episodes, device="cpu"):
    """Build a recurrent batch from episodes, including executed-action masks."""
    import torch as th
    from components.episode_buffer import EpisodeBatch
    from components.batch_schema import build_batch_schema
    if not episodes:
        raise ValueError("No episodes selected")
    lengths = np.array([ep["episode"]["length"] for ep in episodes], dtype=np.int64)
    env_info = dict(n_agents=10, n_actions=8, obs_shape=378, state_shape=340)
    scheme, groups, preprocess = build_batch_schema(env_info)
    scheme["transition_mask"] = {"vshape": (1,), "dtype": th.uint8}
    for name, (dtype, shape) in LABEL_FIELDS.items():
        scheme[name] = {"vshape": (1,), "group": "agents", "dtype": th.long if name == "teacher_actions" else th.uint8}
    scheme["has_teacher_labels"] = {"vshape": (1,), "dtype": th.uint8, "episode_const": True}
    scheme["episode_win"] = {"vshape": (1,), "dtype": th.uint8, "episode_const": True}
    for name in ("present", "alive"):
        scheme[name] = {"vshape": (1,), "group": "agents", "dtype": th.uint8}
    batch = EpisodeBatch(scheme, groups, len(episodes), int(max(lengths)) + 1, preprocess=preprocess, device=device)
    for index, ep in enumerate(episodes):
        length = int(lengths[index])
        batch.update({name: th.as_tensor(ep["frames"][name][None], device=device,
                                         dtype=batch.scheme[name].get("dtype", th.float32))
                      for name in FRAME_FIELDS},
                     bs=slice(index, index + 1), ts=slice(0, length + 1))
        labeled = "teacher_actions" in ep["transitions"]
        batch.update({"has_teacher_labels": th.tensor([[int(labeled)]], device=device, dtype=th.uint8),
                      "episode_win": th.tensor([[int(ep["episode"]["is_win"])]], device=device, dtype=th.uint8)},
                     bs=slice(index, index + 1), mark_filled=False)
        values = {name: ep["transitions"][name][None] for name in transition_fields(ep["transitions"])}
        values["transition_mask"] = np.ones((1, length, 1), dtype=np.uint8)
        values = {name: th.as_tensor(value, device=device, dtype=batch.scheme[name].get("dtype", th.float32))
                  for name, value in values.items()}
        batch.update(values, bs=slice(index, index + 1), ts=slice(0, length), mark_filled=False)
    return batch, lengths
