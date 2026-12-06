"""Regression coverage for the H5 extension and MAICC episode packing."""
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import h5py
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from envs.tabx_layout import TABXLayout
from envs.tabx_tasks import load_task
import tabx_coach_runtime
import tabx_maicc_replay
from tabx_dataset import FRAME_FIELDS, MAICC_EXTENSION, MAICC_FRAME_FIELDS, MAICC_STEP_FIELDS, read_episode, write_shard
from tabx_maicc_batch import discover_jobs, run_batch
from tabx_maicc_export import (FIELDS, _fingerprint, behavior_mapping, export_records, export_source, inspect_source,
                              validate_record)
from tabx_storage import atomic_json, file_sha256, read_json, runtime_versions, simulator_identity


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


def _batch_source(root, source, task_id, version, tier, selection, *, checkpoint=None, embedded=False, sidecar=None,
                  bank=None, shard_episodes=3):
    _, metadata, _ = inspect_source(source)
    target = root / "hp/coach-batch" / task_id / version / tier
    metadata.update(task_id=task_id, task_hash=f"task-{task_id}", bank_hash="bank", tier=tier,
                    checkpoint_hash=checkpoint or f"{tier}-actor", coach_selection_sha256=selection, tiers_hash=selection)
    if bank:
        _, manifest = load_task(bank, task_id)
        metadata.update(task_hash=manifest["task_hash"], bank_hash=manifest["bank_hash"],
                        official_tabx=simulator_identity())
    if sidecar is not None:
        path = target.parent / "selection.json"
        atomic_json(path, sidecar)
        metadata["tiers_hash"] = file_sha256(path)
        del metadata["coach_selection_sha256"]
    if tier == "high" and checkpoint is not None:
        metadata["tier_metrics"] = dict(snapshot=f"snapshots/{task_id}", checkpoint_hash=checkpoint)
    episodes = [read_episode(source, i) for i in range(3)]
    if not embedded:
        del metadata["maicc"]
        for episode in episodes:
            for name in MAICC_FRAME_FIELDS:
                del episode["frames"][name]
            for name in MAICC_STEP_FIELDS:
                del episode["transitions"][name]
    shards = []
    for i in range(0, len(episodes), shard_episodes):
        shard = write_shard(target / f"sample-{i}.h5", episodes[i:i + shard_episodes], metadata)
        shards.append(dict(path=shard.name, sha256=file_sha256(shard)))
    atomic_json(target / "manifest.json", dict(shards=shards, metadata=metadata))
    return target


def _batch_checkpoint(root, task_id, bank, *, critic=False):
    weights = root / "snapshots" / task_id / "agent.th"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(f"fixture {task_id}".encode())
    config = weights.parent / "config.json"
    atomic_json(config, dict(env="tabx", runner="episode", action_selector="multinomial", agent_output_type="pi_logits"))
    _, task = load_task(bank, task_id)
    official = simulator_identity()
    provenance = dict(tabx=official, versions=runtime_versions())
    manifest = dict(task_id=task_id, task_hash=task["task_hash"], bank_hash=task["bank_hash"], timeout_rule="hp",
                    layout_version=official["layout_version"], simulator_contract=official["simulator_contract"],
                    agent_sha256=file_sha256(weights), config_sha256=file_sha256(config), provenance=provenance)
    if critic:
        critic_path = weights.parent / "critic.th"
        critic_path.write_bytes(b"critic")
        manifest["critic_sha256"] = file_sha256(critic_path)
    atomic_json(weights.parent / "manifest.json", manifest)
    return manifest["agent_sha256"]


@pytest.fixture
def batch_dependencies(tmp_path):
    bank, reward = tmp_path / "bank.json", tmp_path / "individual_reward.py"
    tasks = [dict(task_id=task_id, scenario={"fixture": task_id}, zone_scenario={}) for task_id in ("130", "147", "651")]
    atomic_json(bank, dict(schema_version="1.0", tasks=tasks))
    reward.write_text("# Fixture reward source\n")
    return dict(bank=bank, reward_module=reward)


def test_batch_dry_run_pairs_split_versions_and_resolves_half_only_selection(tmp_path, source, batch_dependencies):
    root, refs, output = (tmp_path / label for label in ("input", "references", "output"))
    bank = batch_dependencies["bank"]
    checkpoint = _batch_checkpoint(refs, "651", bank)
    for tier, version in (("high", "abc"), ("half", "def")):
        _batch_source(root, source, "651", version, tier, "original",
                      checkpoint=checkpoint if tier == "high" else None, bank=bank,
                      sidecar=dict(source_selection_sha256="original", task_id="651", tier=tier, batch_id="coach-batch"))
    original = refs / "_batches/hp/coach-batch/coaches/130/coach_selection.json"
    fallback = _batch_checkpoint(refs, "130", bank)
    _, task = load_task(bank, "130")
    atomic_json(original, dict(rule="hp", batch_id="coach-batch", task_id="130", task_hash=task["task_hash"],
                               bank_hash=task["bank_hash"],
                               selected={"high": dict(snapshot="snapshots/130", checkpoint_hash=fallback)}))
    half = _batch_source(root, source, "130", "only-half", "half", file_sha256(original), bank=bank)
    report = run_batch(root, output, coach_run_root=refs, dry_run=True, **batch_dependencies)
    assert report["statuses"] == {"ready": 3}
    assert {ref["checkpoint_hash"] for ref in report["high_checkpoints"]} == {checkpoint, fallback}
    pair = [job for job in report["jobs"] if job["task_id"] == "651"]
    assert {job["selection_hash"] for job in pair} == {"original"}
    assert all(job["reference"]["checkpoint_hash"] == checkpoint for job in pair)
    assert not output.exists()
    assert report["jobs"][0]["reference"]["source"] == str(original)

    # Editing the original selection cannot silently choose another checkpoint.
    original.write_text("{}")
    report = run_batch(root, output, coach_run_root=refs, dry_run=True, **batch_dependencies)
    assert report["statuses"] == {"ready": 2, "failed": 1}
    assert "Selection SHA-256 mismatch" in report["jobs"][0]["error"]
    assert report["jobs"][0]["input"] == str(half)


def test_batch_reports_bad_sidecar_wrong_hash_and_ambiguous_pair(tmp_path, source, batch_dependencies):
    root, refs, output = (tmp_path / label for label in ("input", "references", "output"))
    bank = batch_dependencies["bank"]
    checkpoint = _batch_checkpoint(refs, "147", bank)
    _batch_source(root, source, "147", "original", "high", "selection", checkpoint=checkpoint, bank=bank)
    _batch_source(root, source, "147", "alternate", "high", "selection", checkpoint="wrong-sha256", bank=bank)
    _batch_source(root, source, "147", "half", "half", "selection", bank=bank)
    bad = _batch_source(root, source, "130", "bad", "half", "selection", sidecar={})
    (bad.parent / "selection.json").write_text('{"source_selection_sha256":"other"}')
    assert len(discover_jobs(root)) == 4
    jobs = run_batch(root, output, coach_run_root=refs, dry_run=True, **batch_dependencies)["jobs"]
    errors = [job["error"] for job in jobs if job["error"]]
    for expected in ("Ambiguous High snapshots", "High checkpoint SHA-256 mismatch", "Selection SHA-256 mismatch"):
        assert any(expected in error for error in errors)
    assert sum(job["status"] == "ready" for job in jobs) == 1


def test_parallel_batch_reuses_output_and_keeps_other_jobs_when_one_fails(tmp_path, source):
    root, output = tmp_path / "input", tmp_path / "output"
    for version in ("a", "b"):
        _batch_source(root, source, "alpha", version, "half", version, embedded=True)
    _batch_source(root, source, "651", "a", "high", "selection", embedded=True)
    _batch_source(root, source, "999", "missing", "half", "selection")

    report = run_batch(root, output, task_indices={"alpha": 42}, workers=2, packing="whole-episodes", record_steps=5)
    assert report["statuses"] == {"complete": 3, "failed": 1}
    assert read_json(output / "conversion_report.json") == report
    for job in report["jobs"]:
        assert job["source_timesteps"] == 9
        if job["status"] == "complete":
            assert job["written_timesteps"] == 9
            assert job["reference"]["source"] == "h5"
        else:
            assert "No paired High trajectories" in job["error"]
    alpha = output / "hp/coach-batch/half"
    records = [alpha / version / "task_00042_alpha/record-000000" for version in ("", "b")]
    before = [record.stat().st_mtime_ns for record in records]
    retried = run_batch(root, output, task_indices={"alpha": 42}, packing="whole-episodes", record_steps=5)
    assert retried["routes"] == report["routes"]
    assert all(job.get("reused") for job in retried["jobs"] if job["status"] == "complete")
    assert [record.stat().st_mtime_ns for record in records] == before


@pytest.mark.parametrize("legacy_report", [False, True])
def test_batch_version_growth_keeps_original_route(tmp_path, source, legacy_report):
    root, output = tmp_path / "input", tmp_path / "output"
    _batch_source(root, source, "1340", "a", "half", "a", embedded=True)
    first = run_batch(root, output, packing="whole-episodes")
    canonical = output / "hp/coach-batch/half/task_01340_1340"
    if legacy_report:
        first.pop("routes")
        atomic_json(output / "conversion_report.json", first)
    before = (output / "conversion_report.json").read_bytes()
    # The new version sorts before the original job.
    _batch_source(root, source, "1340", "0-more", "half", "b", embedded=True)
    planned = run_batch(root, output, packing="whole-episodes", dry_run=True)
    assert [row["output"] for row in planned["jobs"]] == [
        str(canonical.parent / "0-more/task_01340_1340"), str(canonical)]
    assert (output / "conversion_report.json").read_bytes() == before
    added = run_batch(root, output, packing="whole-episodes")
    assert added["statuses"] == {"complete": 2}
    assert added["jobs"][1]["reused"]
    assert len(list(output.rglob("obs_flat.npy"))) == 2
    # Removing a source does not release its route.
    (root / "hp/coach-batch/1340/a").rename(tmp_path / "removed")
    assert run_batch(root, output, packing="whole-episodes")["routes"] == added["routes"]


def test_batch_legacy_route_conflict_names_both_paths_without_publishing(tmp_path, source):
    root, output = tmp_path / "input", tmp_path / "output"
    _batch_source(root, source, "1340", "a", "half", "a", embedded=True)
    report = run_batch(root, output)
    canonical = Path(report["jobs"][0]["output"])
    duplicate = canonical.parent / "a" / canonical.name
    shutil.copytree(canonical, duplicate)
    (duplicate / "export_report.json").unlink()
    (output / "conversion_report.json").unlink()
    moved = root.rename(tmp_path / "moved")
    _batch_source(moved, source, "651", "a", "half", "a", embedded=True)

    planned = run_batch(moved, output, dry_run=True)
    row = planned["jobs"][0]
    assert row["status"] == "failed"
    assert str(canonical) in row["error"] and str(duplicate) in row["error"]
    assert planned["jobs"][1]["status"] == "ready"
    assert len(list(output.rglob("obs_flat.npy"))) == 2
    assert run_batch(moved, output)["statuses"] == {"failed": 1, "complete": 1}
    assert len(list(output.rglob("obs_flat.npy"))) == 3


@pytest.mark.parametrize("keep_empty_dir", [False, True])
def test_batch_recovers_after_registered_duplicate_is_removed(tmp_path, source, keep_empty_dir):
    root, output = tmp_path / "input", tmp_path / "output"
    _batch_source(root, source, "1340", "a", "half", "a", embedded=True)
    options = dict(packing="whole-episodes")

    first = run_batch(root, output, **options)
    kept = Path(first["jobs"][0]["output"])
    duplicate = kept.parent / "a" / kept.name
    shutil.copytree(kept, duplicate)

    route = "hp/coach-batch/1340/half/a"
    report_path = output / "conversion_report.json"
    first["routes"][route] = str(duplicate.relative_to(output))
    first["jobs"][0]["output"] = str(duplicate)
    atomic_json(report_path, first)
    previous_report = report_path.read_bytes()
    moved = root.rename(tmp_path / "moved")

    blocked = run_batch(moved, output, dry_run=True, **options)["jobs"][0]
    assert blocked["status"] == "failed"
    assert str(kept) in blocked["error"] and str(duplicate) in blocked["error"]

    duplicate.rename(tmp_path / "archived-duplicate")
    if keep_empty_dir:
        duplicate.mkdir()
        (duplicate / ".writer.lock").touch()

    record = kept / "record-000000"
    original_meta = (record / "meta.json").read_bytes()
    expected_route = str(kept.relative_to(output))

    preview = run_batch(moved, output, dry_run=True, **options)
    assert preview["jobs"][0]["status"] == "ready"
    assert preview["routes"][route] == expected_route
    assert report_path.read_bytes() == previous_report

    resumed = run_batch(moved, output, **options)
    assert resumed["jobs"][0]["status"] == "complete"
    assert resumed["jobs"][0]["reused"] is True
    assert read_json(report_path)["routes"][route] == expected_route
    assert list(output.rglob("obs_flat.npy")) == [record / "obs_flat.npy"]
    assert (record / "meta.json").read_bytes() == original_meta


def test_batch_preflight_reports_dependency_paths_and_accepts_embedded_h5(tmp_path, source, batch_dependencies):
    root, refs, output = (tmp_path / label for label in ("input", "references", "output"))
    bank = batch_dependencies["bank"]
    checkpoint = _batch_checkpoint(refs, "130", bank, critic=True)
    snapshot = refs / "snapshots/130"
    _batch_source(root, source, "130", "a", "high", "a", checkpoint=checkpoint, bank=bank)
    _batch_source(root, source, "1340", "a", "half", "a", embedded=True)
    (snapshot / "manifest.json").unlink()
    (snapshot / "config.json").unlink()
    report = run_batch(root, output, coach_run_root=refs, dry_run=True)
    error = report["jobs"][0]["error"]
    for missing in ("--bank", "--reward-module", str(snapshot / "manifest.json"), str(snapshot / "config.json")):
        assert missing in error
    assert report["jobs"][1]["status"] == "ready"
    assert not output.exists()

    _batch_checkpoint(refs, "130", bank, critic=True)
    critic = snapshot / "critic.th"
    critic.unlink()
    error = run_batch(root, output, coach_run_root=refs, dry_run=True, **batch_dependencies)["jobs"][0]["error"]
    assert str(critic) in error

    _batch_checkpoint(refs, "130", bank)
    bank.write_text(bank.read_text() + "\n")
    error = run_batch(root, output, coach_run_root=refs, dry_run=True, **batch_dependencies)["jobs"][0]["error"]
    assert "Task bank SHA-256 mismatch" in error


@pytest.fixture
def batch_replay(source, monkeypatch):
    replayed = []
    episodes = {seed: read_episode(source, index) for index, seed in enumerate((10, 11, 12))}

    def fake_replay_environment(metadata, _):
        replayed.append(metadata["task_id"])
        return SimpleNamespace(manifest=metadata, rule="hp", close=lambda: None)

    def fake_replay(_, episode, __):
        recorded = episodes[episode["episode"]["seed"]]
        return ({name: recorded["frames"][name] for name in MAICC_FRAME_FIELDS},
                {"reward_individual": recorded["transitions"]["reward_individual"]})

    def fake_reference(*args, validated, **kwargs):
        def label(episode):
            steps = episodes[episode["episode"]["seed"]]["transitions"]
            return {name: steps[name] for name in ("actions_reference", "actions_reference_distribution")}
        return label, validated[1]

    monkeypatch.setattr(tabx_maicc_replay, "replay_environment", fake_replay_environment)
    monkeypatch.setattr(tabx_maicc_replay, "replay_episode", fake_replay)
    monkeypatch.setattr(tabx_maicc_replay, "individual_reward", lambda *a: (lambda *args: None, {"config": {}}))
    monkeypatch.setattr(tabx_maicc_replay, "reference_policy", fake_reference)
    return replayed


def test_batch_retry_only_replays_failed_job_and_checks_existing_files(tmp_path, source, batch_dependencies, batch_replay):
    root, refs, output = (tmp_path / label for label in ("input", "references", "output"))
    bank = batch_dependencies["bank"]
    for task in ("130", "651"):
        checkpoint = _batch_checkpoint(refs, task, bank)
        _batch_source(root, source, task, "a", "high", "a", checkpoint=checkpoint, bank=bank)
    weight = refs / "snapshots/651/agent.th"
    saved = weight.read_bytes()
    weight.unlink()
    replayed = batch_replay
    options = dict(coach_run_root=refs, packing="whole-episodes", **batch_dependencies)
    first = run_batch(root, output, **options)
    assert replayed == ["130"]
    assert first["statuses"] == {"complete": 1, "failed": 1}
    assert str(weight) in first["jobs"][1]["error"]
    a = Path(first["jobs"][0]["output"])
    saved_report = read_json(a / "export_report.json")
    assert len(saved_report["input_fingerprint"]) == 64
    assert len(saved_report["output_checksums"]) == 22

    weight.write_bytes(saved)
    replayed.clear()
    retried = run_batch(root, output, **options)
    assert retried["statuses"] == {"complete": 2}
    assert retried["jobs"][0]["reused"] and replayed == ["651"]
    assert all(row["written_timesteps"] == row["source_timesteps"] == 9 for row in retried["jobs"])

    replayed.clear()
    np.save(a / "record-000000/obs_flat.npy", np.zeros((9, 10, 378), dtype=np.float32))
    damaged = run_batch(root, output, **options)
    assert replayed == ["130"]
    assert damaged["jobs"][0]["status"] == "failed" and damaged["jobs"][1]["reused"]


@pytest.mark.parametrize("legacy_fingerprint", [False, True])
def test_batch_recovers_moved_source_and_reuses_complete_report(tmp_path, source, batch_dependencies,
                                                         batch_replay, legacy_fingerprint):
    root, refs, output = (tmp_path / label for label in ("input", "references", "output"))
    bank = batch_dependencies["bank"]
    checkpoint = _batch_checkpoint(refs, "130", bank)
    _batch_source(root, source, "130", "a", "high", "a", checkpoint=checkpoint, bank=bank)
    options = dict(coach_run_root=refs, packing="whole-episodes", **batch_dependencies)
    first = run_batch(root, output, **options)["jobs"][0]
    assert first["status"] == "complete" and batch_replay == ["130"]
    task_dir = Path(first["output"])
    report_path = task_dir / "export_report.json"
    if legacy_fingerprint:
        report = read_json(report_path)
        inputs = report["input_checksums"]
        inputs["version"] = 1
        del inputs["task_id"]
        report["input_fingerprint"] = _fingerprint(inputs)
        atomic_json(report_path, report)
    old_report = report_path.read_bytes()
    record = task_dir / "record-000000/meta.json"
    before = record.read_bytes()
    (output / "conversion_report.json").unlink()
    moved = root.rename(tmp_path / "moved")
    # Manifest bytes are for traceability. Shard bytes and order remain the same.
    manifest = moved / "hp/coach-batch/130/a/high/manifest.json"
    manifest.write_text(manifest.read_text() + "\n")

    batch_replay.clear()
    result = run_batch(moved, output, **options)
    assert result["jobs"][0]["reused"] and batch_replay == []
    assert result["jobs"][0]["output"] == first["output"]
    assert Path(result["jobs"][0]["input"]).is_relative_to(moved)
    assert result["routes"]["hp/coach-batch/130/high/a"] == str(task_dir.relative_to(output))
    assert record.read_bytes() == before and report_path.read_bytes() == old_report
    assert len(list(output.rglob("obs_flat.npy"))) == 1


def test_batch_recovers_partial_output_by_shard_digest_without_reports(tmp_path, source):
    root, output = tmp_path / "input", tmp_path / "output"
    _batch_source(root, source, "1340", "a", "half", "a", embedded=True, shard_episodes=1)
    options = dict(packing="whole-episodes", record_steps=4)
    first = run_batch(root, output, max_records=1, **options)["jobs"][0]
    task_dir = Path(first["output"])
    record = task_dir / "record-000000/meta.json"
    before = record.read_bytes()
    assert first["status"] == "partial"
    (task_dir / "export_report.json").unlink()
    (output / "conversion_report.json").unlink()
    moved = root.rename(tmp_path / "moved")

    verified = run_batch(moved, output, **options)["jobs"][0]
    assert verified["status"] == "complete" and verified["output"] == first["output"]
    assert record.read_bytes() == before
    assert len(list(output.rglob("obs_flat.npy"))) == 3
    assert len(read_json(task_dir / "export_report.json")["output_checksums"]) == 3 * 22


@pytest.mark.parametrize("changed", ["shard", "reference", "packing"])
def test_export_moved_source_without_task_report_rejects_changed_content(tmp_path, source, batch_dependencies,
                                                                        batch_replay, changed):
    root, refs, output = (tmp_path / label for label in ("input", "references", "output"))
    bank = batch_dependencies["bank"]
    checkpoint = _batch_checkpoint(refs, "130", bank)
    original = _batch_source(root, source, "130", "a", "high", "a", checkpoint=checkpoint, bank=bank)
    snapshot = refs / "snapshots/130"
    options = dict(output_root=output, task_index=130, policy_map={checkpoint: dict(name="mappo_high", policy_id=7)},
                   reference_snapshot=snapshot, packing="whole-episodes", record_steps=4, **batch_dependencies)
    export_source(original, **options)
    task_dir = output / "task_00130_130"
    (task_dir / "export_report.json").unlink()
    moved = original.rename(tmp_path / "moved")
    if changed == "shard":
        manifest = read_json(moved / "manifest.json")
        entry = manifest["shards"][0]
        path = moved / entry["path"]
        with h5py.File(path, "r+") as handle:
            handle.attrs["test_appendix"] = "changes the file SHA-256 while keeping data identical"
        entry["sha256"] = file_sha256(path)
        atomic_json(moved / "manifest.json", manifest)
    elif changed == "reference":
        weight = snapshot / "agent.th"
        weight.write_bytes(b"new weight content")
        manifest = read_json(snapshot / "manifest.json")
        manifest["agent_sha256"] = file_sha256(weight)
        atomic_json(snapshot / "manifest.json", manifest)
    else:
        options["record_steps"] = 9

    with pytest.raises(FileExistsError, match="Existing MAICC record differs.*record-000000"):
        export_source(moved, **options)


def test_batch_pauses_for_unverifiable_existing_source(tmp_path, source):
    root, output = tmp_path / "input", tmp_path / "output"
    _batch_source(root, source, "1340", "a", "half", "a", embedded=True)
    first = run_batch(root, output)["jobs"][0]
    task_dir = Path(first["output"])
    meta_path = task_dir / "record-000000/meta.json"
    meta = read_json(meta_path)
    for segment in meta["segments"]:
        del segment["source_sha256"]
    atomic_json(meta_path, meta)
    (task_dir / "export_report.json").unlink()
    (output / "conversion_report.json").unlink()
    moved = root.rename(tmp_path / "moved")
    row = run_batch(moved, output, dry_run=True)["jobs"][0]
    assert row["status"] == "failed" and str(task_dir) in row["error"]
    assert not (output / "conversion_report.json").exists()
