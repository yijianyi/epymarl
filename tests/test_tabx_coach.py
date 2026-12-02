"""Regression tests for ordered B/C/D admission and paired coach selection."""
import os
from types import SimpleNamespace

import pytest

import tabx_coach_reselection
from tabx_coach_collection import load_coach_tiers
from tabx_coach_scheduler import CoachScheduler, coach_jobs
from tabx_coach_selection import (MEDIUM_PARAMETERS, SCHEMA, SCHEMA_V1, coach_eval_request, coach_eval_scope,
                                 confirm_selection, eligible_snapshot, pure_ppo_start, screen_candidates, selection_path)
from tabx_medium_cli import parser
from tabx_reporting import read_csv
from tabx_storage import EvalQueue, SEED_PROTOCOL, atomic_json, file_sha256, read_json


def test_coach_defaults_and_common_window():
    args = parser("coach").parse_args(["--bank", "bank.json", "--tasks", "25,147", "--gpus", "0"])
    assert (args.seeds, args.t_max, args.batch_size, args.bc_steps, args.jobs_per_gpu) == ("1", 3000000, 32, 10000, 12)
    assert (args.screen_episodes, args.confirm_episodes, args.save_model_interval) == (32, 128, 25000)
    mix = dict(tabx_mix_start=args.mix_start, tabx_mix_decay_steps=args.mix_decay_steps,
               tabx_mappo_temp_peak=1.0, tabx_mappo_temp_end_step=args.temp_end_step)
    assert pure_ppo_start([mix]) == 50_000
    assert pure_ppo_start([mix, dict(mix, tabx_mappo_temp_peak=args.temp_peak)]) == 100_000
    assert pure_ppo_start([dict(mix, tabx_mix_start=0.0)]) == 0
    manifest = dict(policy_stage="online_ppo", batch_start_t_env=98_000, t_env=105_000,
                    learner_updates=42, teacher_probability=0.0, policy_temperature=1.0)
    assert not eligible_snapshot(manifest, 100_000)
    pure = dict(manifest, batch_start_t_env=100_000)
    assert eligible_snapshot(pure, 100_000)
    assert not eligible_snapshot(dict(pure, policy_stage="after_bc_before_online", t_env=0), 100_000)
    assert not eligible_snapshot(dict(pure, learner_updates=0), 100_000)
    assert not eligible_snapshot(dict(pure, teacher_probability=0.001), 100_000)
    assert not eligible_snapshot(dict(pure, policy_temperature=1.001), 100_000)


def stats(mean, wins, episodes=8):
    return dict(mean_return=mean, wins=wins, episodes=episodes)


def test_screen_nominates_wins_return_and_unused_half_with_weight_deduplication():
    values = [("B", "wins", 2, -4, 6), ("B", "wins", 3, -4, 6), ("B", "return", 6, -2, 3),
              ("B", "half", 4, -3.6, 4), ("C", "same", 3, -3, 5), ("C", "same", 5, -3, 5)]
    screens = [dict(group=group, checkpoint_hash=actor, t_env=step, train_seed=1, run_id=group,
                    screen=stats(reward, wins)) for group, actor, step, reward, wins in values]
    groups = {group: {} for group in "BCD"}
    candidates, reference = screen_candidates(screens, groups, stats(-6, 1))
    assert reference["top_mean_return"] == -2
    assert [(c["group"], c["role"], c["t_env"], c["q_screen"]) for c in candidates] == [
        ("B", "wins", 2, 0.5), ("B", "return", 6, 1.0), ("B", "half", 4, 0.6),
        ("C", "wins+return+half", 3, 0.75)]
    assert groups["B"]["screened_distinct_weights"] == 3
    assert groups["D"]["screened_distinct_weights"] == 0

    for random in (None, stats(-2, 2)):
        candidates, _ = screen_candidates(screens, {group: {} for group in "BCD"}, random)
        assert [(c["group"], c["role"]) for c in candidates] == [("B", "wins"), ("B", "return"), ("C", "wins+return")]
        assert all(c["q_screen"] is None for c in candidates)


def candidate(group, step, reward, wins, episodes=8, train_seed=1):
    return dict(group=group, checkpoint_hash=f"{group}-{step}-{train_seed}", t_env=step, train_seed=train_seed,
                run_id=group, confirm=stats(reward, wins, episodes))


def test_confirmation_sorts_high_by_wins_then_step_and_allows_outside_half():
    candidates = [candidate("B", 32, 15, 7), candidate("C", 64, 30, 7),
                  candidate("D", 48, 40, 6), candidate("C", 16, 7, 3),
                  candidate("B", 16, 5, 1), candidate("D", 8, 99, 8, episodes=7)]
    selected, reasons, _ = confirm_selection(candidates, stats(8, 4), stats(0, 1))
    assert reasons == dict(high=None, half=None)
    assert selected["high"] is candidates[0]
    assert selected["half"] is candidates[3]
    assert selected["half"]["q_confirm"] == 7 / 40
    assert selected["half"]["half_in_range"] is False
    assert selected["half"]["medium_comparison"] == "below_medium"
    assert selected["half"]["win_rate_diff_pp"] == -12.5
    assert not candidates[-1]["collectable"]

    same_step = [candidate("D", 32, 25, 7, train_seed=2), candidate("C", 32, 20, 7), candidates[0]]
    assert confirm_selection(same_step, stats(8, 4), stats(0, 1))[0]["high"] is candidates[0]


@pytest.mark.parametrize("random, reason", [(None, "missing_random_confirmation"),
                                            (stats(8, 1), "no_positive_confirm_gap"),
                                            (stats(0, 1), "no_distinct_candidate_with_lower_return")])
def test_confirmation_can_publish_only_high(random, reason):
    candidates = [candidate("B", 32, 8, 7), dict(candidate("C", 16, 7, 5), confirm=None)]
    selected, reasons, _ = confirm_selection(candidates, stats(4, 4), random)
    assert selected["high"] is candidates[0] and selected["half"] is None
    assert reasons == dict(high=None, half=reason)
    selected, reasons, _ = confirm_selection(candidates, stats(4, 4), random, training_incomplete=True)
    assert selected == dict(high=None, half=None)
    assert reasons == dict(high="training_incomplete", half="training_incomplete")


@pytest.fixture
def sealed_coach(tmp_path):
    official = dict(layout_version="layout", simulator_contract="contract",
                    parameter_json_sha256={MEDIUM_PARAMETERS: "medium"})
    directory = tmp_path / "_batches/hp/coach"
    batch = dict(batch_id="coach", rule="hp", bank_hash="bank", task_hashes={"25": "task"},
                 training_config=dict(env_args=dict(max_episode_steps=8)))
    identity = dict(task_id="25", task_hash="task", bank_hash="bank", timeout_rule="hp", run_id="run", train_seed=1)
    run = tmp_path / "hp/25/1/run"
    atomic_json(run / "manifest.json", dict(identity, batch_id="coach", group="B", provenance={}, native_shape={}))
    snapshot = run / "checkpoints/32"
    atomic_json(snapshot / "config.json", dict(env_args=dict(max_episode_steps=8, timeout_rule="hp")))
    config_hash = file_sha256(snapshot / "config.json")
    atomic_json(snapshot / "manifest.json", dict(identity, t_env=32, agent_sha256="actor", critic_sha256="critic",
                                                config_sha256=config_hash, layout_version="layout", simulator_contract="contract"))
    snapshot_hash = file_sha256(snapshot / "manifest.json")
    atomic_json(run / "training_complete.json", dict(
        identity, schema_version="tabx-training-complete-1", status="complete", final_t_env=64,
        checkpoints=[dict(path="checkpoints/32", t_env=32, agent_sha256="actor", config_sha256=config_hash,
                          manifest_sha256=snapshot_hash), dict(path="checkpoints/64", t_env=64)]))
    tier = dict(run=str(run.relative_to(tmp_path)), snapshot=str(snapshot.relative_to(tmp_path)), t_env=32,
                run_id="run", group="B", train_seed=1, checkpoint_hash="actor", critic_sha256="critic",
                snapshot_manifest_sha256=snapshot_hash, training_complete_sha256=file_sha256(run / "training_complete.json"),
                q_confirm=0.8, confirm=stats(8, 1), medium_comparison="below_medium")
    selection = dict(schema_version=SCHEMA, batch_id="coach", task_id="25", task_hash="task",
                     bank_hash="bank", rule="hp", episode_limit=8, medium_parameter_sha256="medium",
                     official_tabx=official, layout_version="layout", simulator_contract="contract",
                     seed_protocol=SEED_PROTOCOL, action_selection="greedy", evaluation_epsilon=0.0,
                     selected=dict(high=None, half=tier), missing_reasons=dict(high="missing_high", half=None),
                     confirm_reference=dict(medium=stats(4, 4)), master_seed=0, screen_seeds=[1], confirm_seeds=[2])
    path = selection_path(directory, "25")

    def load():
        atomic_json(path, selection)
        return load_coach_tiers(tmp_path, directory, batch, "25", official)

    return SimpleNamespace(selection=selection, load=load, path=path, snapshot=snapshot)


@pytest.mark.parametrize("schema", [SCHEMA_V1, SCHEMA])
def test_collection_reads_only_selected_from_v1_and_v2(sealed_coach, schema):
    sealed_coach.selection["schema_version"] = schema
    path, _, jobs, reasons = sealed_coach.load()
    assert path == sealed_coach.path
    assert len(jobs) == 1 and jobs[0]["snapshot"] == sealed_coach.snapshot
    assert jobs[0]["metadata"]["tier_metrics"]["q_confirm"] == 0.8
    assert jobs[0]["excluded_seeds"] == [1, 2]
    assert reasons == sealed_coach.selection["missing_reasons"]


@pytest.mark.parametrize("key, value, match", [
    ("batch_id", "other", "batch_id mismatch"),
    ("t_env", 64, "sealed checkpoint"),
    ("snapshot", "hp/25/1/run/checkpoints/64", "sealed checkpoint"),
    ("snapshot_manifest_sha256", "wrong", "sealed checkpoint"),
])
def test_collection_rejects_wrong_selection_identity_or_reference(sealed_coach, key, value, match):
    record = sealed_coach.selection if key == "batch_id" else sealed_coach.selection["selected"]["half"]
    record[key] = value
    with pytest.raises(ValueError, match=match):
        sealed_coach.load()


def test_collection_returns_published_empty_reasons(sealed_coach):
    selection = sealed_coach.selection
    selection["selected"]["half"] = None
    selection["missing_reasons"]["half"] = "training_incomplete"
    _, _, jobs, reasons = sealed_coach.load()
    assert not jobs and reasons == selection["missing_reasons"]


@pytest.fixture
def reselection_batch(tmp_path, monkeypatch):
    official = dict(layout_version="layout", simulator_contract="contract",
                    parameter_json_sha256={MEDIUM_PARAMETERS: "medium"})
    monkeypatch.setattr(tabx_coach_reselection, "simulator_identity", lambda: official)
    tasks = ["23", "25"]
    root = tmp_path / "runs"
    directory = root / "_batches/hp/coach"
    output = directory / "reselection-v2-cached"
    batch = dict(batch_id="coach", rule="hp", bank_hash="bank", tasks=tasks, task_hashes={task: task for task in tasks},
                 training_config=dict(env_args=dict(max_episode_steps=8)))
    args = SimpleNamespace(cached_only=True, batch_id="coach", rule="hp", poll_seconds=0.01)
    queue = EvalQueue(root)
    scope = coach_eval_scope(args.batch_id)
    reports = {}

    def save_report(task, name, mean, wins):
        path, report = reports[task, name]
        for index, row in enumerate(report["episodes"]):
            row.update(return_value=mean, is_win=int(index < wins))
        atomic_json(path, report)

    def cache(selection, policy, mean, wins, item=None):
        request = coach_eval_request(selection, scope, "coach_confirm", policy, item)
        key = queue.enqueue(request)
        name = policy if item is None else item["role"]
        rows = [dict(seed=seed, end_reason=2) for seed in request["seeds"]]
        reports[selection["task_id"], name] = queue.result_path(key), dict(request=request, episodes=rows)
        save_report(selection["task_id"], name, mean, wins)
        return key

    for task in tasks:
        selection = dict(schema_version=SCHEMA_V1, batch_id="coach", task_id=task, task_hash=task,
                         bank_hash="bank", rule="hp", episode_limit=8, official_tabx=official,
                         layout_version="layout", simulator_contract="contract", medium_parameter_sha256="medium",
                         seed_protocol=SEED_PROTOCOL, action_selection="greedy", evaluation_epsilon=0.0,
                         pure_ppo_start=16, confirm_seeds=[10, 20], screen_reference=dict(random=stats(0, 0), gap=8),
                         groups={"B": dict(distinct_eligible_weights=2, screened_distinct_weights=2,
                                          failed_screens=0, incomplete_runs=[])}, candidates=[])
        selection["confirm_medium_request_id"] = cache(selection, "medium", 4, 1)
        selection["confirm_uniform_legal_request_id"] = cache(selection, "uniform_legal", 0, 0)
        for role, step, mean, wins in [("best", 32, 8, 2), ("half", 48, 4, 1)]:
            run_id = f"run-{task}"
            snapshot = root / "hp" / task / run_id / str(step)
            manifest = snapshot / "manifest.json"
            weight = f"actor-{step}"
            atomic_json(manifest, dict(agent_sha256=weight, task_id=task, task_hash=task, bank_hash="bank",
                                       run_id=run_id, timeout_rule="hp", t_env=step))
            item = dict(task_id=task, group="B", role=role, t_env=step, train_seed=1, run_id=run_id,
                        snapshot=str(snapshot.relative_to(root)), checkpoint_hash=weight,
                        snapshot_manifest_sha256=file_sha256(manifest), screen=stats(mean, wins), q_screen=mean / 8)
            item["confirm_request_id"] = cache(selection, "coach_checkpoint", mean, wins, item)
            selection["candidates"].append(item)
        atomic_json(selection_path(directory, task), selection)

    def run(*requested, cached_only=True):
        options = SimpleNamespace(**dict(vars(args), cached_only=cached_only))
        return tabx_coach_reselection.reselect(options, root, directory, batch, requested or tasks)

    def remove_report(task, name):
        path = reports[task, name][0]
        path.rename(path.with_suffix(".hidden"))

    return SimpleNamespace(output=output, run=run, save_report=save_report, remove_report=remove_report)


@pytest.mark.parametrize("missing, reason", [(("medium",), "missing_medium_confirmation"),
                                             (("best", "half"), "confirm_evaluation_incomplete")])
def test_reselection_preserves_previous_and_skips_first_publication(reselection_batch, capsys, missing, reason):
    batch = reselection_batch
    assert batch.run("23") == 0
    previous = selection_path(batch.output, "23")
    original = previous.read_bytes()
    assert all(read_json(previous)["selected"].values())
    for task in ("23", "25"):
        for name in missing:
            batch.remove_report(task, name)
    assert batch.run() == 1
    assert previous.read_bytes() == original
    assert not selection_path(batch.output, "25").exists()
    errors = capsys.readouterr().err
    assert f"task=23 reason={reason} previous_selection=kept" in errors
    assert f"task=25 reason={reason} previous_selection=absent" in errors


def test_reselection_subset_and_mixed_outcome_rebuild_batch_reports(reselection_batch, capsys):
    batch = reselection_batch

    def assert_batch_reports():
        lines = (batch.output / "COACH_REPORT.md").read_text().splitlines()
        assert [line for line in lines if line.startswith("## Task ")] == ["## Task 23", "## Task 25"]
        rows = read_csv(batch.output / "coach_candidates.csv")
        assert [row["task_id"] for row in rows] == ["23", "23", "25", "25"]

    assert batch.run("25", "23") == 0
    assert_batch_reports()
    first, second = (selection_path(batch.output, task) for task in ("23", "25"))
    first_bytes, second_bytes = first.read_bytes(), second.read_bytes()
    batch.save_report("25", "best", 10, 2)
    assert batch.run("25") == 0
    assert first.read_bytes() == first_bytes and second.read_bytes() != second_bytes
    assert_batch_reports()
    second_bytes = second.read_bytes()

    batch.remove_report("23", "medium")
    batch.save_report("25", "best", 12, 2)
    assert batch.run() == 1
    assert first.read_bytes() == first_bytes and second.read_bytes() != second_bytes
    assert "task=23 reason=missing_medium_confirmation previous_selection=kept" in capsys.readouterr().err
    assert_batch_reports()


def test_reselection_checks_evidence_after_supplemental_evaluation(reselection_batch, monkeypatch):
    batch = reselection_batch
    batch.remove_report("25", "medium")
    monkeypatch.setattr(tabx_coach_reselection, "read_screen_inventories", lambda *args: ([], {}))
    monkeypatch.setattr(tabx_coach_reselection, "expand_candidates", lambda *args: set())

    def evaluate(self, requests):
        request, = requests
        assert request["request_type"] == "medium" and request["seeds"] == [10, 20]
        rows = [dict(seed=seed, is_win=int(index == 0), end_reason=2, return_value=4)
                for index, seed in enumerate(request["seeds"])]
        return {self.queue.request_id(request): dict(request=request, episodes=rows)}, {}

    monkeypatch.setattr(tabx_coach_reselection.CoachEvaluation, "evaluate", evaluate)
    assert batch.run("25", cached_only=False) == 0
    updated = read_json(selection_path(batch.output.with_name("reselection-v2"), "25"))
    assert all(updated["selected"].values())


def test_reselection_publishes_high_without_random_and_empty_when_no_winner(reselection_batch):
    batch = reselection_batch
    assert batch.run() == 0
    batch.save_report("23", "best", 8, 1)
    batch.remove_report("25", "uniform_legal")
    assert batch.run() == 0
    first, second = (read_json(selection_path(batch.output, task)) for task in ("23", "25"))
    assert first["selected"] == dict(high=None, half=None)
    assert first["missing_reasons"]["high"] == "no_candidate_above_medium"
    assert second["selected"]["high"] is not None and second["selected"]["half"] is None
    assert second["missing_reasons"] == dict(high=None, half="missing_random_confirmation")


class TrainingProcess:
    pid = 0

    def __init__(self, pass_fds):
        self.fd = os.dup(pass_fds[0])
        self.returncode = None

    def poll(self):
        return self.returncode

    def exit(self):
        if self.returncode is None:
            os.close(self.fd)
            self.returncode = 17


@pytest.fixture
def make_scheduler(tmp_path, monkeypatch):
    batches = []

    def make(tasks, *, gpus=("0", "1"), jobs_per_gpu=2, seeds=(1,), demos=None):
        args = SimpleNamespace(root=str(tmp_path), rule="hp", gpus=list(gpus), jobs_per_gpu=jobs_per_gpu,
                               batch_id="coach", resume=False, eval_workers=1, poll_seconds=0.01)
        jobs = [dict(spec, status="pending", attempts=[]) for spec in coach_jobs(tasks, seeds)]
        batch = CoachScheduler(args, tmp_path / "_batches/hp/coach", dict(training_config={}), dict(jobs=jobs))
        batch.pool.register()
        batches.append(batch)
        batch.prepare_resume()
        ready_demos = set(tasks if demos is None else demos)
        sealed, started, children = set(), [], {}
        launch = batch.launch

        def record_launch(job, gpu):
            launch(job, gpu)
            key = (job["task_id"], job["train_seed"], job["group"])
            started.append(key)
            children[key] = batch.running[job["attempts"][-1]["run_id"]][0]

        def finish(task, group="B", seed=1):
            children[task, seed, group].exit()
            assert batch.poll_training()

        monkeypatch.setattr("tabx_scheduler.subprocess.Popen",
                            lambda *args, pass_fds, **kwargs: TrainingProcess(pass_fds))
        monkeypatch.setattr(batch, "training_command", lambda job, attempt: [])
        monkeypatch.setattr(batch, "launch", record_launch)
        monkeypatch.setattr(batch, "demo_ready", lambda task: task in ready_demos)
        monkeypatch.setattr(batch, "source_ready", lambda job: (job["task_id"], job["train_seed"]) in sealed)
        return SimpleNamespace(batch=batch, started=started, sealed=sealed, finish=finish, ready_demos=ready_demos)

    yield make

    for batch in batches:
        for process, stream, _ in batch.running.values():
            process.exit()
            stream.close()
        batch.dispatcher.close()
        batch.log.close()
        batch.pool.unregister()


def test_four_slots_start_four_b_jobs_and_refill_one_at_a_time(make_scheduler):
    tasks = ["25", "147", *(str(task) for task in range(200, 230))]
    scheduler = make_scheduler(tasks)
    batch = scheduler.batch
    batch.fill_slots()
    assert scheduler.started == [(task, 1, "B") for task in tasks[:4]]
    assert batch.gpu_in_use == {"0": 2, "1": 2}
    ready = [batch.jobs_by_id[job_id] for job_id in batch.pending_train
             if batch.jobs_by_id[job_id]["dependency_status"] == "waiting_gpu"]
    assert [job["task_id"] for job in ready] == tasks[4:]
    assert all(job["group"] == "B" for job in ready)

    scheduler.sealed.add(("25", 1))
    batch.fill_slots()
    ready_queue = [batch.jobs_by_id[job_id] for job_id in list(batch.pending_train)[:30]]
    assert [(job["task_id"], job["group"]) for job in ready_queue] == (
        [(task, "B") for task in tasks[4:]] + [("25", "C"), ("25", "D")])
    scheduler.sealed.add(("147", 1))
    scheduler.finish("147")
    assert scheduler.started == [(task, 1, "B") for task in tasks[:5]]
    assert batch.gpu_in_use == {"0": 2, "1": 2}


def test_single_slot_runs_b_then_c_and_d(make_scheduler):
    scheduler = make_scheduler(["25"], gpus=("0",), jobs_per_gpu=1)
    batch = scheduler.batch
    batch.fill_slots()
    assert scheduler.started == [("25", 1, "B")]
    assert [job["dependency_status"] for job in batch.jobs[1:]] == ["waiting_step0", "waiting_step0"]
    scheduler.sealed.add(("25", 1))
    batch.fill_slots()
    assert [job["dependency_status"] for job in batch.jobs[1:]] == ["waiting_gpu", "waiting_gpu"]
    scheduler.finish("25")
    assert scheduler.started == [("25", 1, "B"), ("25", 1, "C")]
    scheduler.finish("25", "C")
    assert scheduler.started == [("25", 1, group) for group in "BCD"]


def test_waiting_demo_does_not_block_other_b_or_overtake_ready_jobs(make_scheduler):
    scheduler = make_scheduler(["25", "147"], gpus=("0",), jobs_per_gpu=1, demos=["147"])
    batch = scheduler.batch
    batch.fill_slots()
    assert scheduler.started == [("147", 1, "B")]
    assert batch.jobs[0]["dependency_status"] == "waiting_demo"
    scheduler.sealed.add(("147", 1))
    batch.fill_slots()
    scheduler.ready_demos.add("25")
    batch.fill_slots()

    scheduler.finish("147")
    assert scheduler.started[-1] == ("147", 1, "C")
    scheduler.finish("147", "C")
    assert scheduler.started[-1] == ("147", 1, "D")
    scheduler.finish("147", "D")
    assert scheduler.started[-1] == ("25", 1, "B")


def test_c_and_d_can_start_while_their_b_is_running(make_scheduler):
    scheduler = make_scheduler(["25"], seeds=(9, 1))
    batch = scheduler.batch
    batch.fill_slots()
    assert scheduler.started == [("25", 9, "B"), ("25", 1, "B")]
    scheduler.sealed.add(("25", 9))
    batch.fill_slots()
    assert scheduler.started[2:] == [("25", 9, "C"), ("25", 9, "D")]
    assert len(batch.running) == 4
    assert [job["dependency_status"] for job in batch.jobs if job["group"] != "B" and job["train_seed"] == 1] == [
        "waiting_step0", "waiting_step0"]


@pytest.mark.parametrize("sealed", [False, True])
def test_b_failure_only_blocks_its_dependents_if_step0_is_missing(make_scheduler, sealed):
    scheduler = make_scheduler(["25", "147"])
    batch = scheduler.batch
    batch.fill_slots()
    if sealed:
        scheduler.sealed.add(("25", 1))
    scheduler.finish("25")
    if sealed:
        assert scheduler.started[2:] == [("25", 1, "C"), ("25", 1, "D")]
        assert all(not job.get("dependency_error") for job in batch.jobs[1:3])
    else:
        assert scheduler.started == [("25", 1, "B"), ("147", 1, "B")]
        assert all("B failed before sealing step 0: Training exited with code 17" == job["dependency_error"]
                   for job in batch.jobs[1:3])
        assert all(job["dependency_status"] == "dependency_failed" and not job["needs_training"]
                   for job in batch.jobs[1:3])
    assert all(job["dependency_status"] == "waiting_step0" for job in batch.jobs[4:])
