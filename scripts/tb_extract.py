#!/usr/bin/env python3
"""Extract scalar metrics from TensorBoard event files as JSON.

Designed to work with ANY project — auto-discovers all logged tags regardless
of naming conventions. Carefully validates metric values to avoid wrong
statistics from NaN/Inf contamination.

Usage:
    python tb_extract.py <logdir> [--last N] [--tags TAG1,TAG2]
    python tb_extract.py <logdir> --discover          # list all tags with counts
    python tb_extract.py <logdir> --summary-only      # stats without raw data
    python tb_extract.py <logdir> --grep loss          # tags matching pattern

Output:
    JSON to stdout with structure:
    {
        "logdir": "/path/to/logs",
        "tags": {
            "train/loss": {
                "steps": [0,100,...],
                "values": [2.3,1.8,...],
                "wall_times": [...]
            }
        },
        "summary": {
            "train/loss": {
                "first": 2.3, "last": 0.5, "min": 0.4, "max": 2.3,
                "valid_count": 490, "total_count": 500,
                "nan_count": 8, "inf_count": 2,
                "change_pct": -78.26
            }
        },
        "discovered_tags": {
            "scalars": ["train/loss", "val/loss", ...],
            "histograms": [...],
            "images": [...]
        }
    }
"""

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path


def find_event_files(logdir: str) -> list[Path]:
    """Find all TensorBoard event files recursively."""
    logdir = Path(logdir)
    return sorted(logdir.rglob("events.out.tfevents.*"))


def is_valid(v: float) -> bool:
    """Check if a value is a valid finite number."""
    if isinstance(v, float):
        return not (math.isnan(v) or math.isinf(v))
    return True  # int values are always valid


def classify_value(v: float) -> str:
    """Classify a value as 'valid', 'nan', 'inf', or 'ninf'."""
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "ninf"
    return "valid"


def discover_tags(event_files: list[Path]) -> dict[str, list[str]]:
    """Discover all available tags across all event files, grouped by type."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print(json.dumps({"error": "tensorboard not installed. Run: pip install tensorboard"}), file=sys.stderr)
        sys.exit(1)

    # Track unique tags per type, preserving order
    seen_dirs = set()
    all_types: dict[str, dict[str, int]] = {}

    for ef in event_files:
        parent = str(ef.parent)
        if parent in seen_dirs:
            continue
        seen_dirs.add(parent)

        ea = EventAccumulator(parent)
        ea.Reload()

        tag_map = ea.Tags()
        for tag_type, tag_list in tag_map.items():
            if tag_type not in all_types:
                all_types[tag_type] = {}
            for tag in tag_list:
                if tag_type == "scalars":
                    events = ea.Scalars(tag)
                    all_types[tag_type][tag] = all_types[tag_type].get(tag, 0) + len(events)
                else:
                    all_types[tag_type][tag] = all_types[tag_type].get(tag, 0) + 1

    return all_types


def extract_scalars(
    event_files: list[Path],
    last_n: int | None = None,
    tags_filter: set[str] | None = None,
    tags_grep: str | None = None,
) -> dict:
    """Extract scalar summaries from event files.

    Auto-discovers all scalar tags. Optionally filter by exact names or regex pattern.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print(json.dumps({"error": "tensorboard not installed. Run: pip install tensorboard"}), file=sys.stderr)
        sys.exit(1)

    grep_pattern = re.compile(tags_grep, re.IGNORECASE) if tags_grep else None

    all_tags: dict[str, dict] = {}
    seen_dirs = set()

    for ef in event_files:
        parent = str(ef.parent)
        if parent in seen_dirs:
            continue
        seen_dirs.add(parent)

        ea = EventAccumulator(parent)
        ea.Reload()

        for tag in ea.Tags().get("scalars", []):
            # Apply filters
            if tags_filter and tag not in tags_filter:
                continue
            if grep_pattern and not grep_pattern.search(tag):
                continue

            events = ea.Scalars(tag)
            if tag not in all_tags:
                all_tags[tag] = {"steps": [], "values": [], "wall_times": []}

            for e in events:
                all_tags[tag]["steps"].append(e.step)
                all_tags[tag]["values"].append(e.value)
                all_tags[tag]["wall_times"].append(e.wall_time)

    # Sort by step within each tag (events from multiple files may be unordered)
    for tag in all_tags:
        combined = sorted(
            zip(all_tags[tag]["steps"], all_tags[tag]["values"], all_tags[tag]["wall_times"])
        )
        if combined:
            all_tags[tag]["steps"], all_tags[tag]["values"], all_tags[tag]["wall_times"] = (
                list(x) for x in zip(*combined)
            )

    # Deduplicate by step (keep last occurrence if same step logged multiple times)
    for tag in all_tags:
        seen_steps: dict[int, int] = {}  # step -> index of last occurrence
        for i, step in enumerate(all_tags[tag]["steps"]):
            seen_steps[step] = i
        if len(seen_steps) < len(all_tags[tag]["steps"]):
            keep = sorted(seen_steps.values())
            for key in ("steps", "values", "wall_times"):
                all_tags[tag][key] = [all_tags[tag][key][i] for i in keep]

    # Apply --last N filter
    if last_n is not None:
        for tag in all_tags:
            for key in ("steps", "values", "wall_times"):
                all_tags[tag][key] = all_tags[tag][key][-last_n:]

    return all_tags


def compute_summary(tags: dict) -> dict:
    """Compute summary statistics for each tag.

    Carefully separates valid values from NaN/Inf so that statistics
    are computed only on valid numbers. Reports invalid value counts
    prominently so Claude can flag them.
    """
    summary = {}
    for tag, data in tags.items():
        values = data["values"]
        steps = data["steps"]
        if not values:
            continue

        # Classify every value
        total_count = len(values)
        nan_count = sum(1 for v in values if classify_value(v) == "nan")
        inf_count = sum(1 for v in values if classify_value(v) in ("inf", "ninf"))
        valid_values = [v for v in values if is_valid(v)]
        valid_count = len(valid_values)

        entry: dict = {
            "total_count": total_count,
            "valid_count": valid_count,
            "first_step": steps[0] if steps else None,
            "last_step": steps[-1] if steps else None,
        }

        # Always report invalid counts so Claude knows about them
        entry["nan_count"] = nan_count
        entry["inf_count"] = inf_count

        if valid_count == 0:
            # All values are invalid — flag clearly
            entry["error"] = "ALL_VALUES_INVALID"
            entry["first"] = None
            entry["last"] = None
            entry["min"] = None
            entry["max"] = None
            entry["mean"] = None
            summary[tag] = entry
            continue

        # Find first and last VALID values (not just first/last in sequence)
        first_valid = None
        first_valid_step = None
        last_valid = None
        last_valid_step = None
        for i, v in enumerate(values):
            if is_valid(v):
                if first_valid is None:
                    first_valid = v
                    first_valid_step = steps[i]
                last_valid = v
                last_valid_step = steps[i]

        entry["first"] = first_valid
        entry["first_step_valid"] = first_valid_step
        entry["last"] = last_valid
        entry["last_step_valid"] = last_valid_step
        entry["min"] = min(valid_values)
        entry["max"] = max(valid_values)
        entry["mean"] = round(sum(valid_values) / valid_count, 6)

        # Warn if many invalid values
        if nan_count + inf_count > 0:
            invalid_ratio = (nan_count + inf_count) / total_count
            entry["invalid_ratio"] = round(invalid_ratio, 4)
            if invalid_ratio > 0.5:
                entry["warning"] = "MAJORITY_INVALID"
            elif invalid_ratio > 0.1:
                entry["warning"] = "SIGNIFICANT_INVALID"

            # Report where invalids first/last appeared
            invalid_steps = [steps[i] for i, v in enumerate(values) if not is_valid(v)]
            entry["first_invalid_step"] = invalid_steps[0]
            entry["last_invalid_step"] = invalid_steps[-1]

        # Trend: compare last 10% to first 10% using ONLY valid values
        if valid_count >= 10:
            chunk = max(1, valid_count // 10)
            early_avg = sum(valid_values[:chunk]) / chunk
            late_avg = sum(valid_values[-chunk:]) / chunk
            if early_avg != 0:
                entry["change_pct"] = round((late_avg - early_avg) / abs(early_avg) * 100, 2)
            entry["early_avg"] = round(early_avg, 6)
            entry["late_avg"] = round(late_avg, 6)

        # Stability: std dev of last 10% of valid values
        if valid_count >= 20:
            chunk = max(2, valid_count // 10)
            tail = valid_values[-chunk:]
            tail_mean = sum(tail) / len(tail)
            tail_std = (sum((v - tail_mean) ** 2 for v in tail) / len(tail)) ** 0.5
            entry["tail_std"] = round(tail_std, 6)
            if tail_mean != 0:
                entry["tail_cv"] = round(tail_std / abs(tail_mean), 6)  # coefficient of variation

        summary[tag] = entry
    return summary


def save_tsv(tags: dict, summary: dict, logdir: Path, out_path: Path | None = None) -> Path:
    """Save metrics as a wide-format TSV file in the experiment directory.

    Format:
        step\ttrain/loss\tval/loss\tlr-Adam\t...
        0\t2.3\t\t0.001
        100\t1.8\t1.9\t0.001

    Also appends a metadata header block (commented with #) containing:
    - Extraction timestamp
    - Source logdir
    - Summary statistics

    Values that are NaN/Inf are written as empty cells so downstream
    readers don't accidentally parse them as valid numbers.
    """
    # Collect all unique steps across all tags
    all_steps: set[int] = set()
    for data in tags.values():
        all_steps.update(data["steps"])
    sorted_steps = sorted(all_steps)

    if not sorted_steps:
        return out_path or logdir / "metrics.tsv"

    # Build step -> value lookup per tag
    tag_names = sorted(tags.keys())
    step_lookup: dict[str, dict[int, float]] = {}
    for tag in tag_names:
        step_lookup[tag] = dict(zip(tags[tag]["steps"], tags[tag]["values"]))

    # Determine output path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if out_path is None:
        out_path = logdir / f"metrics_{timestamp}.tsv"

    with open(out_path, "w", newline="") as f:
        # Write metadata header
        f.write(f"# train-and-think metrics export\n")
        f.write(f"# extracted: {datetime.now().isoformat()}\n")
        f.write(f"# logdir: {logdir.resolve()}\n")
        f.write(f"# tags: {len(tag_names)}\n")
        f.write(f"# steps: {len(sorted_steps)} ({sorted_steps[0]}..{sorted_steps[-1]})\n")

        # Write per-tag summary as comments
        for tag in tag_names:
            if tag in summary:
                s = summary[tag]
                parts = [f"valid={s.get('valid_count', '?')}/{s.get('total_count', '?')}"]
                if s.get("nan_count", 0) > 0:
                    parts.append(f"nan={s['nan_count']}")
                if s.get("inf_count", 0) > 0:
                    parts.append(f"inf={s['inf_count']}")
                if "change_pct" in s:
                    parts.append(f"change={s['change_pct']}%")
                if "last" in s and s["last"] is not None:
                    parts.append(f"last={s['last']}")
                f.write(f"# {tag}: {', '.join(parts)}\n")

        f.write("#\n")

        # Write TSV data
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["step"] + tag_names)

        for step in sorted_steps:
            row = [step]
            for tag in tag_names:
                v = step_lookup[tag].get(step)
                if v is None:
                    row.append("")  # no data at this step for this tag
                elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    row.append("")  # invalid value -> empty cell
                else:
                    row.append(v)
            writer.writerow(row)

    return out_path


def make_json_safe(obj):
    """Replace NaN/Inf with string representations for JSON serialization."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description="Extract TensorBoard scalars as JSON")
    parser.add_argument("logdir", help="Path to TensorBoard log directory")
    parser.add_argument("--last", type=int, default=None, help="Only return last N data points per tag")
    parser.add_argument("--tags", type=str, default=None, help="Comma-separated list of tags to extract")
    parser.add_argument("--grep", type=str, default=None, help="Regex pattern to filter tag names (case-insensitive)")
    parser.add_argument("--summary-only", action="store_true", help="Only output summary, not raw data")
    parser.add_argument("--discover", action="store_true", help="List all available tags with data point counts")
    parser.add_argument("--save-tsv", nargs="?", const="auto", default=None,
                        help="Save metrics as TSV in the logdir (or specify output path)")
    args = parser.parse_args()

    logdir = Path(args.logdir)
    if not logdir.exists():
        print(json.dumps({"error": f"Directory not found: {logdir}"}))
        sys.exit(1)

    event_files = find_event_files(args.logdir)
    if not event_files:
        print(json.dumps({"error": f"No TensorBoard event files found in {logdir}", "searched": str(logdir)}))
        sys.exit(1)

    # Discovery mode: just list what's available
    if args.discover:
        all_types = discover_tags(event_files)
        result = {
            "logdir": str(logdir.resolve()),
            "event_files_count": len(event_files),
            "available_tags": all_types,
        }
        json.dump(result, sys.stdout, indent=2)
        print()
        return

    tags_filter = set(args.tags.split(",")) if args.tags else None
    tags = extract_scalars(event_files, last_n=args.last, tags_filter=tags_filter, tags_grep=args.grep)
    summary = compute_summary(tags)

    # Save TSV if requested
    tsv_path = None
    if args.save_tsv is not None:
        out_path = None if args.save_tsv == "auto" else Path(args.save_tsv)
        tsv_path = save_tsv(tags, summary, logdir, out_path)

    result: dict = {
        "logdir": str(logdir.resolve()),
        "event_files": [str(f) for f in event_files],
        "num_tags_extracted": len(tags),
        "all_tag_names": sorted(tags.keys()),
        "summary": summary,
    }
    if tsv_path:
        result["tsv_saved"] = str(tsv_path)
    if not args.summary_only:
        result["tags"] = tags

    # Safely serialize (NaN/Inf are not valid JSON)
    json.dump(make_json_safe(result), sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
