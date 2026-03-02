#!/usr/bin/env python3
"""Extract scalar metrics from TensorBoard event files as JSON.

Usage:
    python tb_extract.py <logdir> [--last N] [--tags TAG1,TAG2]

Output:
    JSON to stdout with structure:
    {
        "logdir": "/path/to/logs",
        "tags": {
            "train/loss": {"steps": [0,100,...], "values": [2.3,1.8,...], "wall_times": [...]},
            "val/loss": {...},
            ...
        },
        "summary": {
            "train/loss": {"first": 2.3, "last": 0.5, "min": 0.4, "max": 2.3, "num_steps": 500},
            ...
        }
    }
"""

import argparse
import json
import sys
from pathlib import Path


def find_event_files(logdir: str) -> list[Path]:
    """Find all TensorBoard event files recursively."""
    logdir = Path(logdir)
    return sorted(logdir.rglob("events.out.tfevents.*"))


def extract_scalars(event_files: list[Path], last_n: int | None = None, tags_filter: set[str] | None = None) -> dict:
    """Extract scalar summaries from event files."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print(json.dumps({"error": "tensorboard not installed. Run: pip install tensorboard"}), file=sys.stderr)
        sys.exit(1)

    all_tags: dict[str, dict] = {}

    for ef in event_files:
        ea = EventAccumulator(str(ef.parent))
        ea.Reload()

        for tag in ea.Tags().get("scalars", []):
            if tags_filter and tag not in tags_filter:
                continue

            events = ea.Scalars(tag)
            if tag not in all_tags:
                all_tags[tag] = {"steps": [], "values": [], "wall_times": []}

            for e in events:
                all_tags[tag]["steps"].append(e.step)
                all_tags[tag]["values"].append(e.value)
                all_tags[tag]["wall_times"].append(e.wall_time)

    # Apply --last N filter
    if last_n is not None:
        for tag in all_tags:
            for key in ("steps", "values", "wall_times"):
                all_tags[tag][key] = all_tags[tag][key][-last_n:]

    return all_tags


def compute_summary(tags: dict) -> dict:
    """Compute summary statistics for each tag."""
    summary = {}
    for tag, data in tags.items():
        values = data["values"]
        if not values:
            continue
        summary[tag] = {
            "first": values[0],
            "last": values[-1],
            "min": min(values),
            "max": max(values),
            "mean": sum(values) / len(values),
            "num_points": len(values),
            "first_step": data["steps"][0] if data["steps"] else None,
            "last_step": data["steps"][-1] if data["steps"] else None,
        }
        # Check for NaN/Inf
        nan_count = sum(1 for v in values if v != v)  # NaN != NaN
        inf_count = sum(1 for v in values if abs(v) == float("inf"))
        if nan_count > 0:
            summary[tag]["nan_count"] = nan_count
        if inf_count > 0:
            summary[tag]["inf_count"] = inf_count
        # Trend: compare last 10% to first 10%
        n = len(values)
        if n >= 10:
            chunk = max(1, n // 10)
            early_avg = sum(values[:chunk]) / chunk
            late_avg = sum(values[-chunk:]) / chunk
            if early_avg != 0:
                summary[tag]["change_pct"] = round((late_avg - early_avg) / abs(early_avg) * 100, 2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Extract TensorBoard scalars as JSON")
    parser.add_argument("logdir", help="Path to TensorBoard log directory")
    parser.add_argument("--last", type=int, default=None, help="Only return last N data points per tag")
    parser.add_argument("--tags", type=str, default=None, help="Comma-separated list of tags to extract")
    parser.add_argument("--summary-only", action="store_true", help="Only output summary, not raw data")
    args = parser.parse_args()

    logdir = Path(args.logdir)
    if not logdir.exists():
        print(json.dumps({"error": f"Directory not found: {logdir}"}))
        sys.exit(1)

    event_files = find_event_files(args.logdir)
    if not event_files:
        print(json.dumps({"error": f"No TensorBoard event files found in {logdir}", "searched": str(logdir)}))
        sys.exit(1)

    tags_filter = set(args.tags.split(",")) if args.tags else None
    tags = extract_scalars(event_files, last_n=args.last, tags_filter=tags_filter)
    summary = compute_summary(tags)

    result = {
        "logdir": str(logdir.resolve()),
        "event_files": [str(f) for f in event_files],
        "summary": summary,
    }
    if not args.summary_only:
        result["tags"] = tags

    json.dump(result, sys.stdout, indent=2, default=str)
    print()


if __name__ == "__main__":
    main()
