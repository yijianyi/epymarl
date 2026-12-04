#!/usr/bin/env python3
"""Convert a TABX H5 file or a published shard directory to MAICC NPY records."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tabx_pipeline import configure_cpu


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="H5 file or directory with manifest.json")
    parser.add_argument("--output-root", type=Path, help="Destination root for this behavior tier")
    parser.add_argument("--task-index", type=int, help="MAICC task index, independent of the H5 task ID")
    parser.add_argument("--record-steps", type=int, default=3000, help="Record capacity (default: 3000)")
    parser.add_argument("--packing", choices=("prefix", "whole-episodes"), default="prefix",
                        help="Use an episode prefix to fill a record, or preserve all transitions")
    parser.add_argument("--max-records", type=int, help="Stop after this many records")
    parser.add_argument("--policy-map", type=Path,
                        help="JSON keyed by behavior checkpoint SHA-256 with name, policy_id and optional policy_tag=7")
    parser.add_argument("--bank", type=Path, help="Original TABX task bank for replay")
    parser.add_argument("--reward-module", type=Path, help="AnyTABX src/tabx/wrappers/individual_reward.py")
    parser.add_argument("--reference-snapshot", type=Path, help="EPyMARL TABX checkpoint for reference probabilities")
    parser.add_argument("--reference-hard", choices=("argmax", "heuristic_advanced"),
                        help="Hard-label source for replay (default: argmax)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Check source and print coverage without exporting")
    modes.add_argument("--verify-replay", action="store_true", help="Replay and verify the first episode without exporting")
    args = parser.parse_args(argv)
    if args.record_steps < 1 or (args.max_records is not None and args.max_records < 1):
        parser.error("--record-steps and --max-records must be positive")
    if args.task_index is not None and args.task_index < 0:
        parser.error("--task-index must be nonnegative")
    if not args.dry_run and not args.verify_replay and (args.output_root is None or args.task_index is None):
        parser.error("export requires --output-root and --task-index")
    configure_cpu()

    from tabx_dataset import MAICC_FRAME_FIELDS
    from tabx_maicc_export import behavior_mapping, coverage, export_records, inspect_source, iter_episodes

    env = None
    try:
        shards, metadata, layout = inspect_source(args.input)
        behavior = behavior_mapping(args.policy_map, metadata) if args.policy_map else None
        stored = metadata.get("maicc")
        if stored and args.reference_hard is not None and args.reference_hard != stored["reference"]["hard"]:
            raise ValueError(f"H5 stores {stored['reference']['hard']} hard labels; requested {args.reference_hard}")
        if args.dry_run:
            print(json.dumps(coverage(shards, metadata, behavior, reference_hard=args.reference_hard), indent=2))
            return 0

        from tabx_maicc_replay import individual_reward, reference_policy, replay_environment, replay_episode

        if args.verify_replay:
            if not args.bank:
                raise ValueError("--verify-replay requires --bank")
            env = replay_environment(metadata, args.bank)
            episode, segment = next(iter_episodes(shards, layout))
            reward, _ = individual_reward(args.reward_module, env) if args.reward_module else (None, None)
            replay_episode(env, episode, reward)
            print(json.dumps(dict(status="verified", task_id=metadata["task_id"], **segment), indent=2))
            return 0

        missing = []
        if not behavior:
            missing.append("behavior_policy_id, policy_tag (--policy-map)")
        if not stored:
            if not args.bank:
                missing.append(f"{', '.join(MAICC_FRAME_FIELDS)}, reward_individual (--bank)")
            if not args.reward_module:
                missing.append("reward_individual (--reward-module)")
            if not args.reference_snapshot:
                missing.append("actions_reference, actions_reference_distribution (--reference-snapshot)")
        if missing:
            raise ValueError("Missing MAICC fields: " + "; ".join(missing))
        if stored and (args.reward_module or args.reference_snapshot):
            raise ValueError("H5 already stores reference labels and individual rewards; use its recorded provenance")

        kwargs = {}
        if not stored:
            import torch
            torch.set_num_threads(1)
            env = replay_environment(metadata, args.bank)
            reward, reward_meta = individual_reward(args.reward_module, env)
            reference, reference_meta = reference_policy(args.reference_snapshot, env.manifest, env.rule, env=env,
                                                         hard=args.reference_hard or "argmax")
            kwargs.update(env=env, reward=reward, reference=reference,
                          provenance=dict(individual_reward=reward_meta, reference=reference_meta))
        report = export_records(shards, metadata, layout, behavior, args.output_root, args.task_index,
                                record_steps=args.record_steps, max_records=args.max_records, packing=args.packing,
                                **kwargs)
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        parser.exit(1, f"MAICC export: {error}\n")
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    sys.exit(main())
