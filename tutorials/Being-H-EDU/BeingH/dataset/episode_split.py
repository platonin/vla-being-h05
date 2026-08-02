# Copyright (c) 2026 BeingBeyond Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, episode-level train/validation splitting."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Iterable


def split_episode_indices(
    episode_indices: Iterable[int],
    validation_fraction: float,
    seed: int,
    namespace: str,
) -> tuple[list[int], list[int]]:
    """Return disjoint train/validation episode IDs.

    The namespace makes independent datasets use independent, but reproducible,
    permutations without relying on Python's process-randomized ``hash()``.
    """

    indices = sorted(int(index) for index in episode_indices)
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate episode_index values in {namespace!r}")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError(
            f"validation_fraction must be in [0, 1), got {validation_fraction}"
        )
    if validation_fraction == 0.0:
        return indices, []
    if len(indices) < 2:
        raise ValueError(
            f"At least two episodes are required for validation in {namespace!r}; "
            f"found {len(indices)}"
        )

    validation_count = max(1, math.ceil(len(indices) * validation_fraction))
    validation_count = min(validation_count, len(indices) - 1)

    digest = hashlib.sha256(f"{seed}:{namespace}".encode("utf-8")).digest()
    namespace_seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
    shuffled = indices.copy()
    random.Random(namespace_seed).shuffle(shuffled)

    validation_indices = sorted(shuffled[:validation_count])
    validation_set = set(validation_indices)
    train_indices = [index for index in indices if index not in validation_set]

    assert set(train_indices).isdisjoint(validation_set)
    assert sorted(train_indices + validation_indices) == indices
    return train_indices, validation_indices
