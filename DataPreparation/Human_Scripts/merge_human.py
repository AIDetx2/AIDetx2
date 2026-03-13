#!/usr/bin/env python3
"""
merge_human.py — Merge NDJSON files (one JSON object per line) up to a target
size, deduplicating by the 'text' field.

Each line is expected to be: {"label": "...", "text": "..."}

Usage:
    python merge_human.py --input-dir ./my_jsons --output merged.jsonl
    python merge_human.py --input-dir ./my_jsons --output merged.jsonl --target-gb 2.5
    python merge_human.py --input-dir ./my_jsons --output merged.jsonl --pattern "*.json" --target-gb 2.5
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path


TARGET_GB_DEFAULT = 2.5
BYTES_PER_GB = 1024 ** 3


def human_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.2f} TB"


def merge_ndjson_files(
    input_dir: str,
    output_path: str,
    pattern: str = "*.json",
    target_gb: float = TARGET_GB_DEFAULT,
    dedup_key: str = "text",
) -> None:
    target_bytes = int(target_gb * BYTES_PER_GB)
    search = os.path.join(input_dir, "**", pattern)
    files = sorted(glob.glob(search, recursive=True))

    if not files:
        print(f"[ERROR] No files matching '{pattern}' found in: {input_dir}")
        sys.exit(1)

    print(f"Found {len(files)} file(s) in '{input_dir}'")
    print(f"Target output size : {human_size(target_bytes)}")
    print(f"Dedup key          : '{dedup_key}'\n")

    seen_keys: set = set()
    total_written = 0
    total_dupes = 0
    total_errors = 0
    output_bytes = 0

    with open(output_path, "w", encoding="utf-8") as out_f:
        for file_idx, filepath in enumerate(files, 1):
            file_size = os.path.getsize(filepath)
            file_written = 0
            file_dupes = 0
            file_errors = 0

            print(f"[{file_idx}/{len(files)}] {Path(filepath).name}  ({human_size(file_size)})")

            with open(filepath, "r", encoding="utf-8") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        file_errors += 1
                        continue

                    key_val = obj.get(dedup_key)
                    if key_val is not None:
                        key_hash = hash(key_val)
                        if key_hash in seen_keys:
                            file_dupes += 1
                            continue
                        seen_keys.add(key_hash)

                    serialized = json.dumps(obj, ensure_ascii=False) + "\n"
                    out_f.write(serialized)
                    output_bytes += len(serialized.encode("utf-8"))
                    file_written += 1

            total_written += file_written
            total_dupes += file_dupes
            total_errors += file_errors

            print(
                f"         written: {file_written:,}  |  dupes skipped: {file_dupes:,}"
                + (f"  |  parse errors: {file_errors:,}" if file_errors else "")
                + f"  |  output so far: {human_size(output_bytes)}"
            )

            if output_bytes >= target_bytes:
                print(f"\n Reached {human_size(target_bytes)} target after {file_idx} file(s). Stopping.")
                break

    print(f"\n{'='*60}")
    print(f"  Records written   : {total_written:,}")
    print(f"  Duplicates skipped: {total_dupes:,}")
    print(f"  Parse errors      : {total_errors:,}")
    print(f"  Output size       : {human_size(output_bytes)}")
    print(f"  Output path       : {os.path.abspath(output_path)}")
    print(f"{'='*60}")

    if output_bytes < target_bytes:
        print(
            f"\n  Output is {human_size(output_bytes)}, below the {target_gb} GB target.\n"
            "   You may not have enough source data to reach the target size."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Merge NDJSON files up to a target size, deduplicating by a key field."
    )
    parser.add_argument(
        "--input-dir", "-i",
        required=True,
        help="Directory containing source NDJSON files (searched recursively).",
    )
    parser.add_argument(
        "--output", "-o",
        default="merged.jsonl",
        help="Output file path (default: merged.jsonl).",
    )
    parser.add_argument(
        "--pattern", "-p",
        default="*.jsonl",
        help="Glob pattern for input files (default: *.json).",
    )
    parser.add_argument(
        "--target-gb", "-t",
        type=float,
        default=TARGET_GB_DEFAULT,
        help=f"Target output size in GB (default: {TARGET_GB_DEFAULT}).",
    )
    parser.add_argument(
        "--dedup-key", "-d",
        default="text",
        help="JSON field to use for deduplication (default: 'text').",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"[ERROR] Input directory not found: {args.input_dir}")
        sys.exit(1)

    merge_ndjson_files(
        input_dir=args.input_dir,
        output_path=args.output,
        pattern=args.pattern,
        target_gb=args.target_gb,
        dedup_key=args.dedup_key,
    )


if __name__ == "__main__":
    main()