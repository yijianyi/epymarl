"""Reconstruct MAICC fields on the original TABX behavior trajectory."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from envs.tabx_tasks import import_tabx, official_tabx_root
from tabx_dataset import MAICC_EXTENSION, MAICC_REFERENCE_HARD_MODES, episodes_to_batch
from tabx_storage import file_sha256, read_json, runtime_versions, simulator_identity, validate_snapshot


def validate_replay_environment(metadata):
    recorded = metadata.get("official_tabx") or metadata.get("provenance", {}).get("tabx")
    if not recorded:
        raise ValueError("H5 lacks simulator provenance required for replay")
    current = simulator_identity()
    for key in ("source_hash", "submodule_commit", "parameter_json_sha256", "outcome_definition"):
        if recorded.get(key) != current[key]:
            raise ValueError(f"H5 simulator differs from the pinned simulator: {key}")
    versions = metadata.get("provenance", {}).get("versions", {})
    local = runtime_versions()
    for key in ("jax", "jaxlib"):
        if versions.get(key) and versions[key] != local[key]:
            raise ValueError(f"H5 replay requires {key}={versions[key]}, found {local[key]}")


def replay_environment(metadata, bank):
    from envs.tabx_wrapper import TABXWrapper

    validate_replay_environment(metadata)
    return TABXWrapper(metadata["task_id"], task_bank=bank, timeout_rule=metadata["timeout_rule"],
                       max_episode_steps=metadata["episode_limit"], expected_task_hash=metadata["task_hash"],
                       expected_bank_hash=metadata["bank_hash"])


def validate_reference_snapshot(snapshot, task_manifest, rule, hard, *, expected_checkpoint=None):
    if hard not in MAICC_REFERENCE_HARD_MODES:
        raise ValueError(f"Unsupported reference hard-label mode: {hard}")
    snapshot = Path(snapshot)
    manifest = validate_snapshot(snapshot, task_manifest, rule, check_epymarl_source=False)
    if expected_checkpoint is not None and manifest["agent_sha256"] != expected_checkpoint:
        raise ValueError(f"High checkpoint SHA-256 mismatch: {snapshot / 'agent.th'}")
    config = read_json(snapshot / "config.json")
    if config["env"] != "tabx" or config["runner"] != "episode":
        raise ValueError("Reference snapshot must use the TABX episode runner")
    selector = config["action_selector"]
    output = config["agent_output_type"]
    if (selector, output) not in (("multinomial", "pi_logits"), ("epsilon_greedy", "q")):
        raise ValueError(f"Unsupported reference policy: {selector}/{output}")
    reference = dict(checkpoint_hash=manifest["agent_sha256"], config_hash=manifest["config_sha256"],
                     distribution="masked_actor" if output == "pi_logits" else "greedy_q", hard=hard)
    if hard == "heuristic_advanced":
        from tabx_expert import HEURISTIC_SEED_PROTOCOL

        params = official_tabx_root() / "src/tabx/heuristic_policy/parameters/advanced.json"
        reference["hard_policy"] = dict(name=hard, parameter_sha256=file_sha256(params),
                                        epsilon=read_json(params)["epsilon"][0], seed_protocol=HEURISTIC_SEED_PROTOCOL)
    return config, reference


def reference_policy(snapshot, task_manifest, rule, *, hard="argmax", env=None, validated=None):
    """Label action-time frames with a recurrent RL policy and optional Advanced teacher."""
    import torch
    from components.batch_schema import build_batch_schema
    from components.episode_buffer import EpisodeBatch
    from controllers import REGISTRY

    config, reference = validated if validated is not None else validate_reference_snapshot(snapshot, task_manifest, rule, hard)
    teacher = None
    if hard == "heuristic_advanced":
        from tabx_expert import HeuristicTeacher

        if env is None:
            raise ValueError("Advanced reference labels require the source TABX layout and physics")
        teacher = HeuristicTeacher(env, name="advanced")
    output = config["agent_output_type"]
    info = dict(n_agents=10, n_actions=8, obs_shape=378, state_shape=340)
    args = SimpleNamespace(**dict(config, **info, device="cpu", use_cuda=False))
    scheme, groups, preprocess = build_batch_schema(info)
    batch_scheme = EpisodeBatch(scheme, groups, 1, 1, preprocess=preprocess).scheme
    mac = REGISTRY[args.mac](batch_scheme, groups, args)
    mac.load_models(str(snapshot))
    mac.agent.eval()

    @torch.inference_mode()
    def label(episode):
        batch, (length,) = episodes_to_batch([episode])
        mac.init_hidden(batch_size=1)
        if teacher is not None:
            teacher.reset(episode["episode"]["seed"])
        frames = episode["frames"]
        actions, probabilities = [], []
        for step in range(length):
            legal = batch["avail_actions"][:, step].bool()
            scores = mac.forward(batch, step, test_mode=True)
            if not torch.isfinite(scores).all():
                raise ValueError(f"Non-finite reference policy output at step {step}")
            if output == "pi_logits":
                probs = scores.masked_fill(~legal, 0)
                probs = probs / probs.sum(dim=-1, keepdim=True)
                greedy = probs.argmax(dim=-1)
            else:
                # The zero-epsilon Q policy places all probability on its greedy action.
                greedy = scores.masked_fill(~legal, -torch.inf).argmax(dim=-1)
                probs = torch.nn.functional.one_hot(greedy, num_classes=8).float()
            action = (greedy[0].numpy() if teacher is None else
                      teacher.actions_from_frame(frames["obs"][step], frames["alive"][step],
                                                 frames["avail_actions"][step]))
            actions.append(action.astype(np.int32))
            probabilities.append(probs[0].numpy())
        return dict(actions_reference=np.stack(actions), actions_reference_distribution=np.stack(probabilities))

    return label, reference


def _reward_config(module_path):
    """Load AnyTABX's reward function while keeping official TABX imports pinned."""
    import_tabx()
    path = Path(module_path).resolve(strict=True)
    name = "_tabx_maicc_individual_reward"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Expected AnyTABX individual_reward.py: {path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses uses the defining module while resolving deferred annotations.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    config = module.IndividualRewardConfig()
    return module.compute_shaped_rewards, config, dict(source_sha256=file_sha256(path), config=asdict(config))


def collection_provenance(settings, metadata):
    """Resolve the requested provenance in the runtime used for collection."""
    reward_module, snapshot, hard = settings
    _, reference = validate_reference_snapshot(snapshot, metadata, metadata["timeout_rule"], hard)
    _, _, reward = _reward_config(reward_module)
    return dict(version=MAICC_EXTENSION, reference=reference, individual_reward=reward)


def individual_reward(module_path, env):
    import jax
    import jax.numpy as jnp

    compute_shaped_rewards, config, provenance = _reward_config(module_path)
    units, allies = list(env.base_env.unit_keys), list(env.base_env.ally_keys)

    @jax.jit
    def shaped_reward(previous, following, reward):
        shaped, _ = compute_shaped_rewards(
            unit_keys=units, agent_keys=allies, prev_state=previous, next_state=following,
            team_reward_by_agent=dict.fromkeys(allies, reward),
            damage_dealt=jnp.stack([following[key].damage_dealt for key in units]), config=config)
        return jnp.stack([shaped[key] for key in allies]).reshape(-1)

    def reward_row(previous, following, reward):
        result = np.zeros(10, dtype=np.float32)
        result[:len(allies)] = shaped_reward(previous, following, np.float32(reward))
        return result

    return reward_row, provenance


def frame_fields(env):
    state = env.env_state["state"]
    manager = state["game_manager"]
    slots = env.layout.unit_slots
    visible = np.zeros((20, 20), dtype=np.uint8)
    visible[np.ix_(slots, slots)] = np.asarray(manager.visible_matrix, dtype=np.uint8)
    native_targets = np.asarray(manager.attack_target).reshape(-1)
    if native_targets.shape != slots.shape or np.any((native_targets < 0) | (native_targets >= len(slots))):
        raise ValueError("TABX attack target outside the native roster")
    targets = np.full(20, -1, dtype=np.int32)
    targets[slots] = slots[native_targets]
    max_health = np.zeros(20, dtype=np.float32)
    max_health[slots] = [np.asarray(state[key].status.max_health).item() for key in env.base_env.unit_keys]
    return dict(visible_matrix=visible, attack_target=targets, unit_max_health=max_health,
                unit_is_alive=env.layout.pack_alive(env._native_alive))


class Capture:
    """Capture environment fields during either original collection or verified replay."""

    def __init__(self, env, reward):
        self.env = env
        self.reward = reward

    def start(self):
        self.previous = self.env.env_state["state"]
        return frame_fields(self.env)

    def step(self, reward):
        following = self.env.env_state["state"]
        shaped = self.reward(self.previous, following, reward)
        self.previous = following
        return frame_fields(self.env), shaped


def replay_episode(env, episode, reward=None):
    """Verify every frame including the final post-action frame before returning extras."""
    stats, frames, steps = episode["episode"], episode["frames"], episode["transitions"]

    def compare_frame(index):
        for name, actual in env.get_frame().items():
            expected = frames[name][index]
            matches = (np.allclose(actual, expected, atol=2e-5, rtol=1e-6) if actual.dtype.kind == "f"
                       else np.array_equal(actual, expected))
            if not matches:
                difference = np.max(np.abs(actual.astype(np.float64) - expected))
                raise ValueError(f"Replay seed={stats['seed']} frame={index} field={name} max_error={difference:g}")

    env.reset(seed=stats["seed"])
    compare_frame(0)
    capture = Capture(env, reward) if reward is not None else None
    captured_frames = [capture.start()] if capture else []
    rewards = []
    for step, action in enumerate(steps["actions"][..., 0]):
        _, actual_reward, ended, truncated, info = env.step(action)
        compare_frame(step + 1)
        if (bool(ended or truncated) != bool(steps["terminated"][step, 0])
                or not np.isclose(actual_reward, steps["reward"][step, 0], atol=2e-6, rtol=1e-6)):
            raise ValueError(f"Replay seed={stats['seed']} transition={step}: reward or terminal mismatch")
        if capture:
            next_frame, shaped = capture.step(steps["reward"][step, 0])
            captured_frames.append(next_frame)
            rewards.append(shaped)
    for name in ("is_win", "end_reason", "hit_time_limit", "ally_hp_ratio", "enemy_hp_ratio"):
        if not np.isclose(info[name], stats[name], atol=2e-6, rtol=1e-6):
            raise ValueError(f"Replay seed={stats['seed']}: terminal {name} mismatch")
    if capture:
        return ({name: np.stack([frame[name] for frame in captured_frames]) for name in captured_frames[0]},
                dict(reward_individual=np.stack(rewards)))
