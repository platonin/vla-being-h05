#!/usr/bin/env python3
"""Preview and verify the exact Being-H episode-level validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from BeingH.dataset.episode_split import split_episode_indices


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument("--dataset-group", default="franka_posttrain")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = args.dataset.resolve()
    episodes_path = dataset / "meta" / "episodes.jsonl"
    info_path = dataset / "meta" / "info.json"
    if not episodes_path.is_file() or not info_path.is_file():
        raise FileNotFoundError(
            f"Expected meta/episodes.jsonl and meta/info.json under {dataset}"
        )

    with open(episodes_path, "r", encoding="utf-8") as file:
        episodes = [json.loads(line) for line in file if line.strip()]
    with open(info_path, "r", encoding="utf-8") as file:
        info = json.load(file)

    namespace = f"{args.dataset_group}/{dataset.name}"
    train_indices, validation_indices = split_episode_indices(
        (episode["episode_index"] for episode in episodes),
        validation_fraction=args.validation_fraction,
        seed=args.validation_seed,
        namespace=namespace,
    )
    by_index = {int(episode["episode_index"]): episode for episode in episodes}
    train_frames = sum(int(by_index[index].get("length", 0)) for index in train_indices)
    validation_frames = sum(
        int(by_index[index].get("length", 0)) for index in validation_indices
    )

    result = {
        "dataset": str(dataset),
        "namespace": namespace,
        "source_total_episodes": info.get("total_episodes"),
        "source_total_frames": info.get("total_frames"),
        "validation_fraction": args.validation_fraction,
        "validation_seed": args.validation_seed,
        "train_episode_count": len(train_indices),
        "validation_episode_count": len(validation_indices),
        "train_frames": train_frames,
        "validation_frames": validation_frames,
        "train_episode_indices": train_indices,
        "validation_episode_indices": validation_indices,
        "overlap": sorted(set(train_indices).intersection(validation_indices)),
    }
    if result["overlap"]:
        raise RuntimeError(f"Episode leakage detected: {result['overlap']}")
    if sorted(train_indices + validation_indices) != sorted(by_index):
        raise RuntimeError("Split does not cover every source episode exactly once")

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
