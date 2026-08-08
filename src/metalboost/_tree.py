"""Compact tree representation shared by Metal and NumPy inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Node:
    leaf_value: float
    gradient_sum: float
    hessian_sum: float
    sample_count: int
    split_feature: int = -1
    split_bin: int = 0
    default_left: bool = True
    left: int = -1
    right: int = -1
    gain: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.split_feature < 0


@dataclass
class Tree:
    nodes: list[Node]

    def arrays(self) -> tuple[np.ndarray, ...]:
        n_nodes = len(self.nodes)
        split_features = np.zeros(n_nodes, dtype=np.uint32)
        split_bins = np.zeros(n_nodes, dtype=np.uint16)
        left = np.full(n_nodes, -1, dtype=np.int32)
        right = np.full(n_nodes, -1, dtype=np.int32)
        flags = np.ones(n_nodes, dtype=np.uint32)
        leaves = np.zeros(n_nodes, dtype=np.float32)
        for index, node in enumerate(self.nodes):
            leaves[index] = node.leaf_value
            if node.is_leaf:
                continue
            split_features[index] = node.split_feature
            split_bins[index] = node.split_bin
            left[index] = node.left
            right[index] = node.right
            flags[index] = 2 if node.default_left else 0
        return split_features, split_bins, left, right, flags, leaves

    def to_dict(self) -> dict:
        return {"nodes": [asdict(node) for node in self.nodes]}

    @classmethod
    def from_dict(cls, payload: dict) -> "Tree":
        return cls(nodes=[Node(**node) for node in payload["nodes"]])


def pack_ensemble(trees: list[Tree]) -> tuple[np.ndarray, ...]:
    offsets = [0]
    feature_parts = []
    bin_parts = []
    left_parts = []
    right_parts = []
    flag_parts = []
    leaf_parts = []
    for tree in trees:
        features, bins, left, right, flags, leaves = tree.arrays()
        offset = offsets[-1]
        internal = flags == 0
        internal |= flags == 2
        left = left.copy()
        right = right.copy()
        left[internal] += offset
        right[internal] += offset
        feature_parts.append(features)
        bin_parts.append(bins)
        left_parts.append(left)
        right_parts.append(right)
        flag_parts.append(flags)
        leaf_parts.append(leaves)
        offsets.append(offset + len(features))

    def concatenate(parts: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
        if not parts:
            return np.empty(0, dtype=dtype)
        return np.ascontiguousarray(np.concatenate(parts), dtype=dtype)

    return (
        np.ascontiguousarray(offsets, dtype=np.uint32),
        concatenate(feature_parts, np.uint32),
        concatenate(bin_parts, np.uint16),
        concatenate(left_parts, np.int32),
        concatenate(right_parts, np.int32),
        concatenate(flag_parts, np.uint32),
        concatenate(leaf_parts, np.float32),
    )
