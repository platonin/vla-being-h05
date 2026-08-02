#!/usr/bin/env python3
"""Prepare an existing Franka LeRobot v2.1 dataset for Being-H0.5.

The MCAP converter stores a 10D vector:
    xyz(3) + rotation6d(6) + mean_gripper(1)

Being-H's pretrained Franka slots expect:
    state:  xyz(3) + axis_angle(3) + left_finger + right_finger
    action: absolute next xyz(3) + axis_angle(3) + gripper(1)

This script creates a new dataset and never modifies the source dataset. By
default, videos are symlinked so preparing a dataset is fast and uses little
additional disk space.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


STATE_NAMES = [
    "eef_pos_x",
    "eef_pos_y",
    "eef_pos_z",
    "eef_axis_angle_x",
    "eef_axis_angle_y",
    "eef_axis_angle_z",
    "finger_left",
    "finger_right",
]

ACTION_NAMES = [
    "target_eef_pos_x",
    "target_eef_pos_y",
    "target_eef_pos_z",
    "target_eef_axis_angle_x",
    "target_eef_axis_angle_y",
    "target_eef_axis_angle_z",
    "target_gripper",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source LeRobot v2.1 dataset")
    parser.add_argument("--output", type=Path, required=True, help="New Being-H-ready dataset")
    parser.add_argument(
        "--video-mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="How to expose source videos in the output (default: symlink)",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def dump_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
        file.write("\n")


def stack_vector_column(df: pd.DataFrame, column: str, expected_dim: int) -> np.ndarray:
    if column not in df.columns:
        raise ValueError(f"Missing Parquet column: {column}")
    values = np.stack([np.asarray(value, dtype=np.float32) for value in df[column]])
    if values.ndim != 2 or values.shape[1] != expected_dim:
        raise ValueError(
            f"Column {column!r} must have shape (N, {expected_dim}), got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"Column {column!r} contains NaN or infinity")
    return values


def converter_rotation6d_to_axis_angle(rotation6d: np.ndarray) -> np.ndarray:
    """Decode the column-major 6D representation used by convert_lerobot.py."""
    # convert_lerobot.py used matrix[:3, :2].flatten(), giving
    # [r00, r01, r10, r11, r20, r21]. Recover the two matrix columns.
    col1 = rotation6d[:, [0, 2, 4]].astype(np.float64)
    col2 = rotation6d[:, [1, 3, 5]].astype(np.float64)

    norm1 = np.linalg.norm(col1, axis=1, keepdims=True)
    if np.any(norm1 < 1e-8):
        raise ValueError("Invalid rotation6d: first basis vector has zero length")
    col1 = col1 / norm1

    col2 = col2 - np.sum(col1 * col2, axis=1, keepdims=True) * col1
    norm2 = np.linalg.norm(col2, axis=1, keepdims=True)
    if np.any(norm2 < 1e-8):
        raise ValueError("Invalid rotation6d: basis vectors are collinear")
    col2 = col2 / norm2
    col3 = np.cross(col1, col2)

    matrices = np.stack((col1, col2, col3), axis=-1)
    return Rotation.from_matrix(matrices).as_rotvec().astype(np.float32)


def convert_vectors(raw: np.ndarray, *, state: bool) -> np.ndarray:
    xyz = raw[:, :3]
    axis_angle = converter_rotation6d_to_axis_angle(raw[:, 3:9])
    gripper = raw[:, 9:10]
    if state:
        return np.concatenate((xyz, axis_angle, gripper, gripper), axis=1).astype(np.float32)
    return np.concatenate((xyz, axis_angle, gripper), axis=1).astype(np.float32)


def vector_stats(values: np.ndarray) -> dict[str, list[float]]:
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def install_videos(source: Path, staging: Path, mode: str) -> None:
    source_videos = source / "videos"
    if not source_videos.is_dir():
        raise FileNotFoundError(f"Missing videos directory: {source_videos}")

    output_videos = staging / "videos"
    if mode == "symlink":
        output_videos.symlink_to(source_videos.resolve(), target_is_directory=True)
    elif mode == "hardlink":
        shutil.copytree(source_videos, output_videos, copy_function=os.link)
    else:
        shutil.copytree(source_videos, output_videos)


def prepare_dataset(source: Path, output: Path, video_mode: str) -> None:
    source = source.resolve()
    output = output.absolute()
    info_path = source / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {info_path}")
    info = load_json(info_path)
    if info.get("codebase_version") != "v2.1":
        raise ValueError(
            f"Expected LeRobot v2.1, found {info.get('codebase_version')!r} in {info_path}"
        )
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Use a new path; the source is intentionally never overwritten."
        )
    if output == source or source in output.parents:
        raise ValueError("Output must not be the source directory or a child of it")

    parquet_files = sorted((source / "data").glob("**/episode_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No v2.1 episode Parquet files found under {source / 'data'}")

    staging = output.parent / f".{output.name}.preparing-{os.getpid()}"
    if staging.exists():
        raise FileExistsError(f"Temporary output already exists: {staging}")
    output.parent.mkdir(parents=True, exist_ok=True)

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    total_rows = 0

    try:
        shutil.copytree(source / "meta", staging / "meta")
        install_videos(source, staging, video_mode)

        mapping_path = source / "episode_mapping.json"
        if mapping_path.is_file():
            shutil.copy2(mapping_path, staging / mapping_path.name)

        for index, parquet_path in enumerate(parquet_files, start=1):
            relative_path = parquet_path.relative_to(source)
            output_parquet = staging / relative_path
            output_parquet.parent.mkdir(parents=True, exist_ok=True)

            df = pd.read_parquet(parquet_path)
            raw_state = stack_vector_column(df, "observation.state", 10)
            raw_action = stack_vector_column(df, "actions", 10)
            state = convert_vectors(raw_state, state=True)
            action = convert_vectors(raw_action, state=False)

            converted = df.drop(columns=["actions"]).copy()
            converted["observation.state"] = list(state)
            converted["action"] = list(action)
            converted.to_parquet(output_parquet, index=False)

            all_states.append(state)
            all_actions.append(action)
            total_rows += len(converted)
            print(f"[{index}/{len(parquet_files)}] {relative_path}: {len(converted)} frames", flush=True)

        state_values = np.concatenate(all_states, axis=0)
        action_values = np.concatenate(all_actions, axis=0)

        features = info.get("features", {})
        if "observation.state" not in features or "actions" not in features:
            raise ValueError("info.json must define 'observation.state' and 'actions' features")
        state_feature = dict(features["observation.state"])
        action_feature = dict(features["actions"])
        state_feature.update(dtype="float32", shape=[8], names=STATE_NAMES)
        action_feature.update(dtype="float32", shape=[7], names=ACTION_NAMES)
        features["observation.state"] = state_feature
        features["action"] = action_feature
        features.pop("actions", None)
        info["features"] = features

        expected_frames = info.get("total_frames")
        if expected_frames is not None and int(expected_frames) != total_rows:
            raise ValueError(
                f"Frame count mismatch: info.json says {expected_frames}, Parquet has {total_rows}"
            )
        expected_episodes = info.get("total_episodes")
        if expected_episodes is not None and int(expected_episodes) != len(parquet_files):
            raise ValueError(
                f"Episode count mismatch: info.json says {expected_episodes}, found {len(parquet_files)} files"
            )
        dump_json(staging / "meta" / "info.json", info)

        stats_path = staging / "meta" / "stats.json"
        stats = load_json(stats_path) if stats_path.is_file() else {}
        stats["observation.state"] = vector_stats(state_values)
        stats["action"] = vector_stats(action_values)
        stats.pop("actions", None)
        dump_json(stats_path, stats)

        marker = {
            "format": "beingh_franka_axis_angle_v1",
            "source_dataset": str(source),
            "source_state_layout": "xyz(3)+rotation6d_column_major(6)+gripper_mean(1)",
            "state_layout": "xyz(3)+axis_angle(3)+finger_left(1)+finger_right(1)",
            "action_layout": "absolute_next_xyz(3)+absolute_next_axis_angle(3)+gripper(1)",
            "video_mode": video_mode,
            "total_episodes": len(parquet_files),
            "total_frames": total_rows,
        }
        dump_json(staging / "meta" / "beingh_franka_conversion.json", marker)

        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    print("\nBeing-H Franka dataset is ready")
    print(f"Output: {output}")
    print(f"Episodes: {len(parquet_files)}")
    print(f"Frames: {total_rows}")
    print(f"State/action dims: 8 / 7")
    print(f"Videos: {video_mode}")


def main() -> None:
    args = parse_args()
    prepare_dataset(args.source, args.output, args.video_mode)


if __name__ == "__main__":
    main()
