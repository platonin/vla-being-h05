#!/usr/bin/env python3
"""Compare original MCAP collections with converted LeRobot datasets.

The reliable identity check uses SHA-256 hashes stored by convert_lerobot.py in
episode_mapping.json. Directory names are shown for context but are not trusted.

Example:
    python examples/franka/audit_franka_datasets.py \
      --source data1=/path/to/data1_mcap \
      --source data2=/path/to/data2_mcap \
      --converted data1_v21=/path/to/data1_v21 \
      --converted data2_v21=/path/to/data2_v21
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def parse_labeled_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"Expected NAME=PATH, got {value!r}")
    label, raw_path = value.split("=", 1)
    label = label.strip()
    if not label or not raw_path.strip():
        raise argparse.ArgumentTypeError(f"Expected non-empty NAME=PATH, got {value!r}")
    return label, Path(raw_path).expanduser().resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        type=parse_labeled_path,
        required=True,
        metavar="NAME=PATH",
        help="Original directory containing MCAP files; repeat for data1/data2",
    )
    parser.add_argument(
        "--converted",
        action="append",
        type=parse_labeled_path,
        required=True,
        metavar="NAME=PATH",
        help="Converted LeRobot directory; may be v2.1, v3.0, or Being-H-prepared",
    )
    parser.add_argument(
        "--hash-workers",
        type=int,
        default=4,
        help="Parallel MCAP hash workers (default: 4; use 1 for slow/network disks)",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optionally save the complete machine-readable report",
    )
    args = parser.parse_args()
    if args.hash_workers < 1:
        parser.error("--hash-workers must be at least 1")
    return args


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def unique_labeled_paths(items: list[tuple[str, Path]], option: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for label, path in items:
        if label in result:
            raise ValueError(f"Duplicate {option} label: {label}")
        result[label] = path
    return result


def inspect_sources(paths: dict[str, Path], workers: int) -> dict[str, dict]:
    reports: dict[str, dict] = {}
    for label, root in paths.items():
        if not root.is_dir():
            raise FileNotFoundError(f"Source {label!r} is not a directory: {root}")
        files = sorted(root.glob("**/*.mcap"))
        if not files:
            raise FileNotFoundError(f"Source {label!r} has no MCAP files: {root}")

        print(f"Hashing source {label}: {len(files)} MCAP files with {workers} worker(s)...", flush=True)
        hashes: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_path = {executor.submit(sha256_file, path): path for path in files}
            completed = 0
            for future in as_completed(future_to_path):
                path = future_to_path[future]
                hashes[str(path)] = future.result()
                completed += 1
                if completed % 10 == 0 or completed == len(files):
                    print(f"  {label}: {completed}/{len(files)}", flush=True)

        file_records = [
            {
                "path": str(path),
                "name": path.name,
                "size": path.stat().st_size,
                "sha256": hashes[str(path)],
            }
            for path in files
        ]
        reports[label] = {
            "path": str(root),
            "file_count": len(files),
            "total_bytes": sum(record["size"] for record in file_records),
            "files": file_records,
        }
    return reports


def infer_vector_dims(parquet_path: Path) -> dict[str, int | None]:
    try:
        import pandas as pd
    except ModuleNotFoundError:
        return {"observation.state": None, "action": None, "actions": None}

    df = pd.read_parquet(parquet_path)
    if df.empty:
        return {"observation.state": None, "action": None, "actions": None}

    dimensions: dict[str, int | None] = {}
    for column in ("observation.state", "action", "actions"):
        if column not in df.columns:
            dimensions[column] = None
            continue
        value = df[column].iloc[0]
        try:
            dimensions[column] = len(value)
        except TypeError:
            dimensions[column] = 1
    return dimensions


def count_video_files(root: Path) -> tuple[int, int]:
    videos_root = root / "videos"
    if not videos_root.exists():
        return 0, 0

    count = 0
    total_bytes = 0
    for directory, _, filenames in os.walk(videos_root, followlinks=True):
        for filename in filenames:
            if not filename.lower().endswith(".mp4"):
                continue
            path = Path(directory) / filename
            count += 1
            total_bytes += path.stat().st_size
    return count, total_bytes


def inspect_converted(paths: dict[str, Path]) -> dict[str, dict]:
    reports: dict[str, dict] = {}
    for label, root in paths.items():
        if not root.is_dir():
            raise FileNotFoundError(f"Converted dataset {label!r} is not a directory: {root}")
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Converted dataset {label!r} has no {info_path}")

        info = load_json(info_path)
        mapping_path = root / "episode_mapping.json"
        mapping = load_json(mapping_path) if mapping_path.is_file() else []
        if not isinstance(mapping, list):
            raise ValueError(f"Expected a JSON list in {mapping_path}")

        parquet_files = sorted((root / "data").glob("**/*.parquet"))
        video_count, video_bytes = count_video_files(root)
        dimensions = infer_vector_dims(parquet_files[0]) if parquet_files else {}
        marker_path = root / "meta" / "beingh_franka_conversion.json"

        mapping_tasks = sorted({str(item.get("task")) for item in mapping if item.get("task")})
        original_parents = sorted(
            {
                str(Path(item["original_file"]).parent)
                for item in mapping
                if item.get("original_file")
            }
        )
        output_frames_from_mapping = sum(
            int(item.get("num_output_frames", 0)) for item in mapping
        )

        reports[label] = {
            "path": str(root),
            "codebase_version": info.get("codebase_version"),
            "total_episodes": info.get("total_episodes"),
            "total_frames": info.get("total_frames"),
            "fps": info.get("fps"),
            "duration_seconds": (
                float(info["total_frames"]) / float(info["fps"])
                if info.get("total_frames") is not None and info.get("fps")
                else None
            ),
            "parquet_files": len(parquet_files),
            "video_files": video_count,
            "video_bytes": video_bytes,
            "mapping_entries": len(mapping),
            "mapping_output_frames": output_frames_from_mapping,
            "mapping_tasks": mapping_tasks,
            "recorded_original_directories": original_parents,
            "vector_dimensions": dimensions,
            "beingh_marker": marker_path.is_file(),
            "mapping": mapping,
        }
    return reports


def build_source_indices(source_reports: dict[str, dict]) -> tuple[dict, dict]:
    hash_index: dict[str, set[str]] = defaultdict(set)
    fallback_index: dict[tuple[str, int], set[str]] = defaultdict(set)
    for label, report in source_reports.items():
        for record in report["files"]:
            hash_index[record["sha256"]].add(label)
            fallback_index[(record["name"], record["size"])].add(label)
    return hash_index, fallback_index


def match_converted_to_sources(
    converted_reports: dict[str, dict],
    source_reports: dict[str, dict],
) -> dict[str, dict]:
    hash_index, fallback_index = build_source_indices(source_reports)
    results: dict[str, dict] = {}

    for converted_label, report in converted_reports.items():
        unique_counts: Counter[str] = Counter()
        ambiguous = 0
        unknown = 0
        entries_without_hash = 0
        per_episode: list[dict] = []

        for item in report["mapping"]:
            saved_hash = item.get("file_hash")
            labels = hash_index.get(saved_hash, set()) if saved_hash else set()
            method = "sha256"

            if not saved_hash:
                entries_without_hash += 1
            if not labels:
                original_file = item.get("original_file")
                saved_size = item.get("file_size")
                if original_file and saved_size is not None:
                    labels = fallback_index.get((Path(original_file).name, int(saved_size)), set())
                    method = "name+size"

            if len(labels) == 1:
                unique_counts[next(iter(labels))] += 1
            elif len(labels) > 1:
                ambiguous += 1
            else:
                unknown += 1

            per_episode.append(
                {
                    "episode_index": item.get("episode_index"),
                    "original_file": item.get("original_file"),
                    "matched_sources": sorted(labels),
                    "method": method if labels else None,
                }
            )

        mapping_entries = len(report["mapping"])
        if mapping_entries == 0:
            conclusion = "NO_MAPPING"
            detail = "episode_mapping.json is missing or empty"
        elif len(unique_counts) == 1 and sum(unique_counts.values()) == mapping_entries:
            source_label, count = unique_counts.most_common(1)[0]
            conclusion = "MATCH"
            detail = f"{count}/{mapping_entries} episodes uniquely match source {source_label!r}"
        elif len(unique_counts) > 1:
            conclusion = "MIXED"
            detail = "episodes match more than one source: " + ", ".join(
                f"{label}={count}" for label, count in unique_counts.most_common()
            )
        elif ambiguous and not unknown:
            conclusion = "AMBIGUOUS"
            detail = (
                f"{ambiguous}/{mapping_entries} episodes are present identically "
                "in more than one source"
            )
        else:
            conclusion = "INCOMPLETE"
            detail = f"unique={sum(unique_counts.values())}, ambiguous={ambiguous}, unknown={unknown}"

        results[converted_label] = {
            "conclusion": conclusion,
            "detail": detail,
            "unique_match_counts": dict(unique_counts),
            "ambiguous": ambiguous,
            "unknown": unknown,
            "entries_without_hash": entries_without_hash,
            "per_episode": per_episode,
        }
    return results


def print_report(
    source_reports: dict[str, dict],
    converted_reports: dict[str, dict],
    matches: dict[str, dict],
) -> None:
    print("\n" + "=" * 78)
    print("ORIGINAL MCAP COLLECTIONS")
    print("=" * 78)
    for label, report in source_reports.items():
        names = [record["name"] for record in report["files"]]
        print(f"[{label}] {report['path']}")
        print(f"  MCAP files: {report['file_count']}")
        print(f"  Total size: {human_bytes(report['total_bytes'])}")
        print(f"  First/last: {names[0]} / {names[-1]}")

    source_labels = list(source_reports)
    if len(source_labels) > 1:
        print("\nShared identical MCAP files between sources:")
        for index, left in enumerate(source_labels):
            left_hashes = {record["sha256"] for record in source_reports[left]["files"]}
            for right in source_labels[index + 1 :]:
                right_hashes = {record["sha256"] for record in source_reports[right]["files"]}
                print(f"  {left} <-> {right}: {len(left_hashes & right_hashes)}")

    print("\n" + "=" * 78)
    print("CONVERTED DATASETS")
    print("=" * 78)
    for label, report in converted_reports.items():
        duration = report["duration_seconds"]
        duration_text = f"{duration:.1f} s ({duration / 60:.2f} min)" if duration is not None else "unknown"
        print(f"[{label}] {report['path']}")
        print(
            "  Format / episodes / frames / fps: "
            f"{report['codebase_version']} / {report['total_episodes']} / "
            f"{report['total_frames']} / {report['fps']}"
        )
        print(f"  Duration: {duration_text}")
        print(f"  Parquet / MP4: {report['parquet_files']} / {report['video_files']}")
        print(f"  Video size: {human_bytes(report['video_bytes'])}")
        print(
            "  Mapping entries / mapped frames: "
            f"{report['mapping_entries']} / {report['mapping_output_frames']}"
        )
        print(f"  Vector dimensions: {report['vector_dimensions']}")
        print(f"  Being-H marker: {report['beingh_marker']}")
        print(f"  Tasks: {report['mapping_tasks']}")
        print(f"  Recorded original directories: {report['recorded_original_directories']}")

    print("\n" + "=" * 78)
    print("IDENTITY CHECK")
    print("=" * 78)
    for label, result in matches.items():
        print(f"[{label}] {result['conclusion']}: {result['detail']}")
        print(
            f"  counts={result['unique_match_counts']}, ambiguous={result['ambiguous']}, "
            f"unknown={result['unknown']}"
        )

    mixed_or_unknown = {
        label: result
        for label, result in matches.items()
        if result["conclusion"] not in {"MATCH"}
    }
    if mixed_or_unknown:
        print("\nATTENTION: at least one converted dataset is mixed or could not be identified.")
    else:
        print("\nAll converted episodes were identified by their source MCAP hashes.")


def strip_large_fields_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: strip_large_fields_for_json(item)
            for key, item in value.items()
            if key != "mapping"
        }
    if isinstance(value, list):
        return [strip_large_fields_for_json(item) for item in value]
    return value


def main() -> None:
    args = parse_args()
    sources = unique_labeled_paths(args.source, "source")
    converted = unique_labeled_paths(args.converted, "converted")

    source_reports = inspect_sources(sources, args.hash_workers)
    converted_reports = inspect_converted(converted)
    matches = match_converted_to_sources(converted_reports, source_reports)
    print_report(source_reports, converted_reports, matches)

    if args.json_output:
        output = args.json_output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sources": source_reports,
            "converted": strip_large_fields_for_json(converted_reports),
            "matches": matches,
        }
        with output.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
        print(f"JSON report: {output}")


if __name__ == "__main__":
    main()
