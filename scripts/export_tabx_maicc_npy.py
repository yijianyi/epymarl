#!/usr/bin/env python3
"""Convert TABX H5 trajectories to MAICC NPY records, singly or in batches."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tabx_pipeline import configure_cpu


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="H5 file or directory with manifest.json")
    inputs.add_argument("--input-root", type=Path, help="Coach data root containing rule/batch/task/version/tier")
    parser.add_argument("--output-root", type=Path, help="Destination for the exported records")
    parser.add_argument("--task-index", type=int, help="MAICC task index, independent of the H5 task ID")
    parser.add_argument("--task-index-map", type=Path, help="Batch JSON object mapping task IDs to MAICC indices")
    parser.add_argument("--coach-run-root", type=Path, help="Coach training root for batch High snapshots")
    parser.add_argument("--workers", type=int, help="Batch worker processes (default: 1)")
    parser.add_argument("--record-steps", type=int, default=3000, help="Record capacity (default: 3000)")
    parser.add_argument("--packing", choices=("prefix", "whole-episodes"), default="prefix",
                        help="Use an episode prefix to fill a record, or preserve all transitions")
    parser.add_argument("--max-records", type=int, help="Stop after this many records per source")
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
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.input_root:
        if args.task_index is not None or args.policy_map or args.reference_snapshot or args.verify_replay:
            parser.error("--task-index, --policy-map, --reference-snapshot and --verify-replay require --input")
        if not args.dry_run and args.output_root is None:
            parser.error("batch export requires --output-root")
    else:
        if args.coach_run_root or args.task_index_map or args.workers is not None:
            parser.error("--coach-run-root, --task-index-map and --workers require --input-root")
        if not args.dry_run and not args.verify_replay and (args.output_root is None or args.task_index is None):
            parser.error("export requires --output-root and --task-index")
    configure_cpu()

    from tabx_storage import read_json

    options = dict(bank=args.bank, reward_module=args.reward_module, reference_hard=args.reference_hard,
                   record_steps=args.record_steps, max_records=args.max_records, packing=args.packing,
                   dry_run=args.dry_run)
    try:
        if args.input_root:
            from tabx_maicc_batch import run_batch

            indices = read_json(args.task_index_map) if args.task_index_map else None
            report = run_batch(args.input_root, args.output_root or Path("maicc-merged"),
                               coach_run_root=args.coach_run_root, task_indices=indices,
                               workers=args.workers or 1, **options)
        else:
            from tabx_maicc_export import export_source

            policy = read_json(args.policy_map) if args.policy_map else None
            report = export_source(args.input, output_root=args.output_root, task_index=args.task_index,
                                   policy_map=policy, reference_snapshot=args.reference_snapshot,
                                   verify_replay=args.verify_replay, **options)
        print(json.dumps(report, indent=2))
        return int(bool(report.get("statuses", {}).get("failed")))
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        parser.exit(1, f"MAICC export: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
