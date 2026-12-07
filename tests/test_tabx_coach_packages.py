"""Test checkpoint selection, verification and publication of Coach packages."""
import json
from types import SimpleNamespace

import pytest

from envs.tabx_layout import LAYOUT_VERSION, SIMULATOR_CONTRACT
from envs.tabx_tasks import UNIT_FIELDS, ZONE_FIELDS, task_hash
from tabx_coach_packages import main
from tabx_coach_selection import MEDIUM_PARAMETERS, SCHEMA, selection_path
from tabx_pipeline import collection_lock
from tabx_storage import SEED_PROTOCOL, atomic_json, file_sha256, read_json


@pytest.fixture
def coach(tmp_path):
    scenario = {name: [[1] * width, [1] * width] for name, width in UNIT_FIELDS.items()}
    scenario.update(teams=[[0], [1]], is_disabled=[[0], [0]])
    task = dict(task_id="1340", scenario=scenario,
                zone_scenario=dict(n_zone=0, **{field: [] for field in ZONE_FIELDS}))
    bank = tmp_path / "bank.json"
    atomic_json(bank, dict(schema_version="1.0", manifest={"n_tasks": 2},
                           tasks=[dict(task, task_id="other"), task]))
    root, data, supplemental, output = [tmp_path / name for name in ("runs", "data", "data-supplement", "packages")]
    identity = dict(task_id="1340", task_hash=task_hash(task), bank_hash=file_sha256(bank))
    steps = 512
    official = dict(layout_version=LAYOUT_VERSION, simulator_contract=SIMULATOR_CONTRACT,
                    parameter_json_sha256={MEDIUM_PARAMETERS: "medium"})
    semantics = dict(layout_version=LAYOUT_VERSION, simulator_contract=SIMULATOR_CONTRACT)
    atomic_json(root / "tabx_semantics.json", official)
    batch = root / "_batches/hp/coach"
    atomic_json(batch / "batch.json", dict(batch_id="coach", rule="hp", bank_hash=identity["bank_hash"],
                task_hashes={"1340": identity["task_hash"]},
                training_config=dict(env_args=dict(max_episode_steps=steps))))

    def seal(step, *, weights_step=None):
        run_id = f"run-{step}"
        run = root / "hp/1340/1" / run_id
        snapshot = run / "checkpoints" / str(step)
        snapshot.mkdir(parents=True)
        weights_step = step if weights_step is None else weights_step
        (snapshot / "agent.th").write_bytes(f"agent-{weights_step}".encode())
        (snapshot / "critic.th").write_bytes(f"critic-{weights_step}".encode())
        atomic_json(snapshot / "config.json", dict(env_args=dict(max_episode_steps=steps, timeout_rule="hp")))
        run_identity = dict(identity, timeout_rule="hp", run_id=run_id, train_seed=1)
        atomic_json(run / "manifest.json", dict(run_identity, group="B", batch_id="coach"))
        hashes = {f"{name}_sha256": file_sha256(snapshot / filename)
                  for name, filename in (("agent", "agent.th"), ("critic", "critic.th"), ("config", "config.json"))}
        atomic_json(snapshot / "manifest.json", dict(run_identity, t_env=step, **hashes, **semantics))
        manifest_hash = file_sha256(snapshot / "manifest.json")
        completion = run / "training_complete.json"
        atomic_json(completion, dict(run_identity, schema_version="tabx-training-complete-1",
                    status="complete", final_t_env=step, checkpoints=[
                        dict(path=f"checkpoints/{step}", t_env=step, manifest_sha256=manifest_hash,
                             agent_sha256=hashes["agent_sha256"], config_sha256=hashes["config_sha256"])]))
        return dict(run=str(run.relative_to(root)), snapshot=str(snapshot.relative_to(root)),
                    run_id=run_id, group="B", train_seed=1, t_env=step, checkpoint_hash=hashes["agent_sha256"],
                    critic_sha256=hashes["critic_sha256"], snapshot_manifest_sha256=manifest_hash,
                    training_complete_sha256=file_sha256(completion))

    original = seal(5926450)
    selection = selection_path(batch, "1340")
    atomic_json(selection, dict(identity, schema_version=SCHEMA, batch_id="coach", rule="hp",
                episode_limit=steps, medium_parameter_sha256="medium", official_tabx=official, **semantics,
                seed_protocol=SEED_PROTOCOL, action_selection="greedy", evaluation_epsilon=0.0,
                selected=dict(high=original, half=None), missing_reasons=dict(half="no_half_in_range")))

    def collect(version, tier, item, *, supplement=False):
        directory = (supplemental if supplement else data) / "hp/coach/1340" / version
        path = directory / tier / "manifest.json"
        selection_hash = file_sha256(selection)
        tiers_hash = selection_hash
        if supplement:
            sidecar = directory / "selection.json"
            atomic_json(sidecar, dict(task_id="1340", batch_id="coach", checkpoint=item,
                        source_selection_sha256=selection_hash, source_selection=str(selection)))
            tiers_hash = file_sha256(sidecar)
        metadata = dict(identity, timeout_rule="hp", tier=tier, episode_limit=steps, tiers_hash=tiers_hash,
                        tier_metrics=item, **semantics, **{key: item[key] for key in (
                            "run_id", "group", "train_seed", "training_complete_sha256",
                            "snapshot_manifest_sha256", "checkpoint_hash")})
        atomic_json(path, dict(metadata=metadata, shards=[dict(sha256="1" * 64)]))
        return path

    args = ["--root", str(root), "--bank", str(bank), "--batch-id", "coach", "--tasks", "1340",
            "--output-root", str(output)]
    return SimpleNamespace(root=root, data=data, supplemental=supplemental, output=output, args=args, task=task,
                           original=original, seal=seal, collect=collect)


def lines(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_export_uses_published_reselection_and_supplement_then_reuses(coach, capsys, tmp_path):
    high, half = coach.seal(5930000), coach.seal(5957195)
    coach.collect("first", "high", high)
    coach.collect("repeat", "high", high)
    supplement = coach.collect("supplement", "half", half, supplement=True)
    empty = tmp_path / "unpublished"
    empty.mkdir()
    args = [*coach.args, "--data-root", str(empty), "--data-root", str(coach.data),
            "--data-root", str(coach.supplemental), "--data-root", str(coach.data)]

    assert main([*args, "--dry-run"]) == 0
    dry_high, dry_half = lines(capsys)
    assert [row["sources"][0]["t_env"] for row in (dry_high, dry_half)] == [5930000, 5957195]
    assert len(dry_high["sources"]) == 2
    assert dry_half["sources"][0]["manifest"] == str(supplement)
    assert not coach.output.exists()

    assert main(args) == 0
    assert [row["status"] for row in lines(capsys)] == ["ready", "ready", "published", "published"]
    for tier, item in (("high", high), ("half", half)):
        package = coach.output / tier / "task_00001_1340"
        meta = read_json(package / "meta.json")
        assert (meta["tier"], meta["run_id"], meta["t_env"], meta["checkpoint_hash"]) == (
            tier, item["run_id"], item["t_env"], item["checkpoint_hash"])
        assert read_json(package / "task.json")["tasks"] == [coach.task]
        for name in ("agent.th", "critic.th", "config.json", "manifest.json"):
            assert file_sha256(package / "oracle" / name) == file_sha256(coach.root / item["snapshot"] / name)

    assert main(args) == 0
    assert [row["status"] for row in lines(capsys)] == ["reuse", "reuse"]
    target = coach.output / "high" / "task_00001_1340"
    (target / "oracle/critic.th").write_bytes(b"changed")
    assert main(args) == 1
    assert "Package conflict" in lines(capsys)[0]["error"]


def test_export_reports_conflicting_collection_sources_before_writing(coach, capsys):
    ready = coach.collect("half", "half", coach.seal(5957195), supplement=True)
    first = coach.collect("first", "high", coach.original)
    second = coach.collect("second", "high", coach.seal(5930000), supplement=True)
    assert main([*coach.args, "--data-root", str(coach.data), "--data-root", str(coach.supplemental)]) == 1
    error, half = lines(capsys)
    assert "Different weights" in error["error"]
    assert [entry["manifest"] for entry in error["sources"]] == [str(first), str(second)]
    assert half["status"] == "ready" and half["sources"][0]["manifest"] == str(ready)
    assert not coach.output.exists()


def test_export_reuses_package_and_adds_verified_collection_source(coach, capsys):
    assert main(coach.args) == 0
    assert [row["status"] for row in lines(capsys)] == ["ready", "missing", "published"]
    target = coach.output / "high/task_00001_1340"
    meta = target / "meta.json"
    original = read_json(meta)
    original_mtime = meta.stat().st_mtime_ns
    immutable_files = [target / "task.json", *(target / "oracle").iterdir()]
    immutable_mtimes = {path: path.stat().st_mtime_ns for path in immutable_files}

    manifest = coach.collect("actual", "high", coach.original)
    args = [*coach.args, "--data-root", str(coach.data)]
    assert main([*args, "--dry-run"]) == 0
    high, half = lines(capsys)
    assert (high["status"], half["status"]) == ("update_sources", "missing")
    assert high["sources"][0]["manifest"] == str(manifest)
    assert meta.stat().st_mtime_ns == original_mtime

    with collection_lock(target.parent):
        assert main(args) == 1
        high, half, failure = lines(capsys)
        assert (high["status"], half["status"], failure["status"]) == ("update_sources", "missing", "error")
        assert failure["target"] == str(target)
        assert "Another collector owns" in failure["error"]
        assert read_json(meta) == original

    assert main(args) == 0
    high, half, merged = lines(capsys)
    assert (high["status"], half["status"], merged["status"]) == ("update_sources", "missing", "sources_updated")
    assert read_json(meta) == dict(original, sources=original["sources"] + high["sources"])
    assert {path: path.stat().st_mtime_ns for path in immutable_files} == immutable_mtimes

    updated_mtime = meta.stat().st_mtime_ns
    assert main(args) == 0
    assert [row["status"] for row in lines(capsys)] == ["reuse", "missing"]
    assert meta.stat().st_mtime_ns == updated_mtime


def test_export_reuses_archived_snapshot_after_reordering_data_roots(coach, capsys):
    first = coach.original
    second = coach.seal(5930000, weights_step=first["t_env"])
    for field in ("checkpoint_hash", "critic_sha256"):
        assert first[field] == second[field]
    assert first["snapshot_manifest_sha256"] != second["snapshot_manifest_sha256"]
    formal = coach.collect("original", "high", first)
    supplement = coach.collect("supplement", "high", second, supplement=True)
    source_a = ["--data-root", str(coach.data)]
    source_b = ["--data-root", str(coach.supplemental)]

    assert main([*coach.args, *source_a]) == 0
    assert [row["status"] for row in lines(capsys)] == ["ready", "missing", "published"]
    target = coach.output / "high/task_00001_1340"
    meta = target / "meta.json"
    original = read_json(meta)
    oracle = target / "oracle/manifest.json"
    assert file_sha256(oracle) == first["snapshot_manifest_sha256"]

    reordered = [*coach.args, *source_b, *source_a]
    assert main([*reordered, "--dry-run"]) == 0
    high, half = lines(capsys)
    assert (high["status"], half["status"]) == ("update_sources", "missing")
    assert [source["manifest"] for source in high["sources"]] == [str(supplement), str(formal)]

    assert main(reordered) == 0
    assert [row["status"] for row in lines(capsys)] == ["update_sources", "missing", "sources_updated"]
    updated = dict(original, sources=original["sources"] + [high["sources"][0]])
    assert read_json(meta) == updated
    assert file_sha256(oracle) == first["snapshot_manifest_sha256"]

    assert main([*coach.args, *source_a, *source_b]) == 0
    assert [row["status"] for row in lines(capsys)] == ["reuse", "missing"]
    assert read_json(meta) == updated

    assert main([*coach.args, *source_b]) == 1
    assert "Archived snapshot is absent from the verified sources" in lines(capsys)[0]["error"]
    assert read_json(meta) == updated

    oracle.write_bytes((coach.root / second["snapshot"] / "manifest.json").read_bytes())
    assert main([*reordered, "--dry-run"]) == 1
    assert "Snapshot manifest SHA-256 mismatch" in lines(capsys)[0]["error"]


def test_export_rejects_invalid_data_root_even_when_another_has_sources(coach, capsys):
    coach.collect("actual", "high", coach.original)
    invalid = coach.root / "tabx_semantics.json"
    with pytest.raises(SystemExit) as error:
        main([*coach.args, "--data-root", str(coach.data), "--data-root", str(invalid), "--dry-run"])
    assert error.value.code == 1
    assert f"Coach collection root is not a directory: {invalid}" in capsys.readouterr().err
    assert not coach.output.exists()


def test_export_fallback_reports_missing_and_rejects_modified_actor(coach, capsys):
    args = [*coach.args, "--dry-run"]
    assert main(args) == 0
    high, half = lines(capsys)
    assert high["status"] == "ready"
    assert half["missing_reason"] == "no_half_in_range"
    (coach.root / coach.original["snapshot"] / "agent.th").write_bytes(b"changed actor")
    assert main(args) == 1
    assert "Snapshot agent SHA-256 mismatch" in lines(capsys)[0]["error"]
    assert not coach.output.exists()
