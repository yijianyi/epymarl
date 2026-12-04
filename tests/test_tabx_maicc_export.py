"""Regression coverage for the H5 extension and MAICC episode packing."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from envs.tabx_layout import TABXLayout
import tabx_coach_runtime
from tabx_dataset import FRAME_FIELDS, MAICC_EXTENSION, MAICC_FRAME_FIELDS, MAICC_STEP_FIELDS, read_episode, write_shard
from tabx_maicc_export import FIELDS, behavior_mapping, export_records, inspect_source, validate_record
from tabx_storage import atomic_json, file_sha256, read_json


@pytest.fixture
def source(tmp_path, request):
    hard = getattr(request, "param", "argmax")
    layout = TABXLayout(9, 9, 0)
    episodes = []
    for seed, length, reason in ((10, 3, 1), (11, 4, 2), (12, 2, 1)):
        frames = {name: np.zeros((length + 1, *shape), dtype=dtype)
                  for name, (dtype, shape) in (FRAME_FIELDS | MAICC_FRAME_FIELDS).items()}
        frames["obs"][:, 0, 0] = np.arange(length + 1) + seed
        frames["state"][:, 30] = np.arange(length + 1) + seed  # ally 2, x
        frames["present"][:] = layout.present[:10]
        frames["alive"][:] = layout.present[:10]
        frames["avail_actions"][..., 7] = 1
        frames["avail_actions"][:, :9, 0] = 1
        frames["attack_target"][:] = -1
        frames["attack_target"][:, layout.unit_slots] = 10
        frames["unit_is_alive"][:] = layout.present
        frames["unit_max_health"][:] = 5 * layout.present
        frames["visible_matrix"][:, 0, 10] = 1
        transitions = {name: np.zeros((length, *shape), dtype=dtype)
                       for name, (dtype, shape) in MAICC_STEP_FIELDS.items()}
        transitions.update(actions=np.full((length, 10, 1), 7, dtype=np.int64),
                           reward=np.ones((length, 1), dtype=np.float32),
                           terminated=np.zeros((length, 1), dtype=np.uint8))
        transitions["terminated"][-1] = 1
        transitions["actions_reference"][:] = 7
        if hard == "heuristic_advanced":
            transitions["actions_reference"][:, :9] = 0
        transitions["actions_reference_distribution"][..., 7] = 1
        episodes.append(dict(frames=frames, transitions=transitions,
                             episode=dict(seed=seed, length=length, is_win=int(reason == 1),
                                          winner=int(reason == 2), end_reason=reason, hit_time_limit=int(reason == 2),
                                          ally_hp_ratio=1., enemy_hp_ratio=0., **{"return": length})))
    metadata = dict(layout.metadata(), task_id="1340", episode_limit=4, timeout_rule="hp", tier="half",
                    checkpoint_hash="actor", maicc=dict(version=MAICC_EXTENSION,
                                                       reference={"hard": hard},
                                                       individual_reward={"config": {"enabled": True}}))
    return write_shard(tmp_path / "sample.h5", episodes, metadata)


@pytest.mark.parametrize("packing, sizes, dropped", [("prefix", [5, 2], 2), ("whole-episodes", [3, 4, 2], 0)])
def test_export_reads_stored_fields_and_preserves_episode_boundaries(tmp_path, source, packing, sizes, dropped):
    shards, metadata, layout = inspect_source(source)
    mapping = tmp_path / "mapping.json"
    atomic_json(mapping, {"actor": {"name": "mappo_half", "policy_id": 9, "policy_tag": 7}})
    behavior = behavior_mapping(mapping, metadata)
    output = tmp_path / "records"
    for _ in range(2):  # Retrying the same export must reuse the published records.
        report = export_records(shards, metadata, layout, behavior, output, 1340, record_steps=5, packing=packing)
        assert report["written_timesteps"] == sum(sizes)
        assert report["dropped_episode_tail_timesteps"] == dropped
    records = sorted((output / "task_01340_1340").glob("record-*"))
    assert [read_json(path / "meta.json")["total_timesteps"] for path in records] == sizes
    first = records[0]
    meta = read_json(first / "meta.json")
    assert meta["behavior_mix"] == [dict(behavior, kind="oracle", weight=1.0, epsilon=0.0,
                                         heuristic=None, action_mode="argmax")]
    assert meta["policy_id_mapping"] == [behavior, {"name": "mask", "policy_id": None, "policy_tag": 8}]
    assert behavior["tier"] == "half" and behavior["checkpoint_hash"] == "actor"
    assert (np.load(first / "behavior_policy_id.npy") == 9).all()
    assert (np.load(first / "policy_tag.npy") == 7).all()
    assert {p.stem for p in first.glob("*.npy")} == FIELDS.keys()
    assert np.load(first / "unit_position.npy")[0, 2, 0] == 10
    assert np.load(first / "attack_target.npy")[0, 0] == 10
    assert np.load(first / "attack_target.npy")[0, 9] == -1
    assert np.load(first / "visible_matrix.npy")[0, 0, 10] == 1
    assert np.load(first / "is_win.npy").tolist()[:3] == [0, 0, 1]
    if packing == "prefix":
        assert np.load(first / "obs_flat.npy")[:, 0, 0].tolist() == [10, 11, 12, 11, 12]
        assert np.load(first / "done.npy").tolist() == [0, 0, 1, 0, 0]
        assert np.load(first / "episode_id.npy").tolist() == [0, 0, 0, 1, 1]
        segment = read_json(first / "meta.json")["segments"][1]
        assert (segment["record_start"], segment["frame_offset"], segment["step_offset"], segment["length"]) == (3, 4, 3, 2)
    else:
        assert np.load(records[1] / "truncation.npy").tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("source", ["heuristic_advanced"], indirect=True)
def test_advanced_labels_can_differ_from_the_rl_argmax(tmp_path, source):
    shards, metadata, layout = inspect_source(source)
    mapping = tmp_path / "mapping.json"
    atomic_json(mapping, {"actor": {"name": "mappo_half", "policy_id": 9}})
    behavior = behavior_mapping(mapping, metadata)
    export_records(shards, metadata, layout, behavior, tmp_path, 1340)
    record = tmp_path / "task_01340_1340/record-000000"
    meta = read_json(record / "meta.json")
    arrays = {name: np.load(record / f"{name}.npy") for name in FIELDS}
    assert meta["reference_hard"] == "heuristic_advanced"
    assert (arrays["actions_reference"][:, :9] != arrays["actions_reference_distribution"].argmax(-1)[:, :9]).all()
    with pytest.raises(ValueError, match="probability argmax"):
        validate_record(arrays, dict(meta, reference_hard="argmax"))
    arrays["actions_reference_distribution"][0, 0, 7] = 0.5
    with pytest.raises(ValueError, match="Invalid reference probabilities"):
        validate_record(arrays, meta)


@pytest.mark.parametrize("tag", [6, 8])
def test_behavior_map_rejects_non_oracle_tags(tmp_path, tag):
    mapping = tmp_path / "mapping.json"
    atomic_json(mapping, {"actor": {"name": "mappo_half", "policy_id": 9, "policy_tag": tag}})
    with pytest.raises(ValueError, match="require AnyTABX policy_tag=7"):
        behavior_mapping(mapping, {"checkpoint_hash": "actor", "action_selection": "greedy", "evaluation_epsilon": 0.0})


def _collection_args(tmp_path):
    return SimpleNamespace(maicc_reward_module=tmp_path / "reward.py",
                           maicc_reference_snapshot=tmp_path / "snapshot",
                           maicc_reference_hard="heuristic_advanced", episodes_per_tier=3)


def test_old_checkout_fails_before_running_collector(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "tabx_dataset.py").write_text(f"MAICC_EXTENSION = {MAICC_EXTENSION!r}\n")
    (src / "tabx_pipeline.py").write_text("# No reference mode support\n")
    (src / "tabx_coach_collection.py").write_text(
        "from pathlib import Path\nPath('collector-ran').touch()\n")
    with pytest.raises(RuntimeError, match="MAICC preflight failed"):
        tabx_coach_runtime.run_training_collection((tmp_path, sys.executable), _collection_args(tmp_path),
                                                  tmp_path / "output", {"snapshot": tmp_path, "metadata": {}})
    assert not (tmp_path / "collector-ran").exists()
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("claims_fields", [False, True])
def test_cross_checkout_rejects_legacy_shards_even_after_success(tmp_path, source, monkeypatch, claims_fields):
    shards, metadata, _ = inspect_source(source)
    metadata = dict(metadata)
    marker = metadata.pop("maicc")
    episodes = [read_episode(source, i) for i in range(shards[0].summary["episodes"])]
    for episode in episodes:
        for name in MAICC_FRAME_FIELDS:
            del episode["frames"][name]
        for name in MAICC_STEP_FIELDS:
            del episode["transitions"][name]
    target = tmp_path / "output"
    legacy = write_shard(target / "legacy.h5", episodes, metadata)
    reported_metadata = dict(metadata, maicc=marker) if claims_fields else metadata
    atomic_json(target / "manifest.json", dict(metadata=reported_metadata, requested_episodes=3,
                                              shards=[dict(path=legacy.name, sha256=file_sha256(legacy))]))
    monkeypatch.setattr(tabx_coach_runtime, "_check_collection_runtime", lambda *_: marker)
    monkeypatch.setattr(tabx_coach_runtime.subprocess, "run", lambda *_args, **_kw: SimpleNamespace(returncode=0))
    error = "Shard metadata mismatch: maicc" if claims_fields else "Collected MAICC provenance differs"
    with pytest.raises(ValueError, match=error):
        tabx_coach_runtime.run_training_collection((tmp_path, sys.executable), _collection_args(tmp_path), target,
                                                  {"snapshot": tmp_path, "metadata": metadata})
