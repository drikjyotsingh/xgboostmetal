"""Execution backends shared by the estimators and tests."""

from __future__ import annotations

import platform
from typing import Protocol

import numpy as np

from ._native import MetalBackend, MetalBackendError


MISSING_BIN = np.uint16(65535)


class Dataset(Protocol):
    n_rows: int
    n_features: int
    max_bins: int

    def set_gradients(self, gradients: np.ndarray, hessians: np.ndarray) -> None: ...

    def reset_nodes(self, row_mask: np.ndarray | None = None) -> None: ...

    def histogram(
        self, features: np.ndarray, n_nodes: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def apply_splits(
        self,
        split_features: np.ndarray,
        split_bins: np.ndarray,
        default_left: np.ndarray,
        left_ids: np.ndarray,
        right_ids: np.ndarray,
    ) -> None: ...

    def predict_tree(self, arrays: tuple[np.ndarray, ...]) -> np.ndarray: ...

    def predict_ensemble(
        self, arrays: tuple[np.ndarray, ...], base_score: float
    ) -> np.ndarray: ...


class NumpyBackend:
    """Portable reference implementation used for CI and correctness comparisons."""

    name = "cpu"
    device_name = "NumPy reference backend"

    def dataset(self, bins: np.ndarray, max_bins: int) -> "NumpyDataset":
        return NumpyDataset(bins, max_bins)

    def close(self) -> None:
        return None


class NumpyDataset:
    def __init__(self, bins: np.ndarray, max_bins: int) -> None:
        self.bins = np.ascontiguousarray(bins, dtype=np.uint16)
        self.n_rows, self.n_features = self.bins.shape
        self.max_bins = int(max_bins)
        self.gradients = np.empty(self.n_rows, dtype=np.float32)
        self.hessians = np.empty(self.n_rows, dtype=np.float32)
        self.node_ids = np.zeros(self.n_rows, dtype=np.uint32)

    def set_gradients(self, gradients: np.ndarray, hessians: np.ndarray) -> None:
        self.gradients[:] = np.asarray(gradients, dtype=np.float32)
        self.hessians[:] = np.asarray(hessians, dtype=np.float32)

    def reset_nodes(self, row_mask: np.ndarray | None = None) -> None:
        self.node_ids.fill(0)
        if row_mask is not None:
            self.node_ids[~np.asarray(row_mask, dtype=bool)] = np.iinfo(np.uint32).max

    def histogram(
        self, features: np.ndarray, n_nodes: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        features = np.asarray(features, dtype=np.uint32)
        shape = (n_nodes, len(features), self.max_bins)
        gradient_hist = np.zeros(shape, dtype=np.float32)
        hessian_hist = np.zeros(shape, dtype=np.float32)
        count_hist = np.zeros(shape, dtype=np.uint32)
        for node in range(n_nodes):
            rows = self.node_ids == node
            if not np.any(rows):
                continue
            node_gradients = self.gradients[rows]
            node_hessians = self.hessians[rows]
            for active_index, feature in enumerate(features):
                feature_bins = self.bins[rows, feature]
                valid = feature_bins != MISSING_BIN
                if not np.any(valid):
                    continue
                valid_bins = feature_bins[valid].astype(np.intp, copy=False)
                gradient_hist[node, active_index] = np.bincount(
                    valid_bins,
                    weights=node_gradients[valid],
                    minlength=self.max_bins,
                )[: self.max_bins]
                hessian_hist[node, active_index] = np.bincount(
                    valid_bins,
                    weights=node_hessians[valid],
                    minlength=self.max_bins,
                )[: self.max_bins]
                count_hist[node, active_index] = np.bincount(
                    valid_bins, minlength=self.max_bins
                )[: self.max_bins]
        return gradient_hist, hessian_hist, count_hist

    def apply_splits(
        self,
        split_features: np.ndarray,
        split_bins: np.ndarray,
        default_left: np.ndarray,
        left_ids: np.ndarray,
        right_ids: np.ndarray,
    ) -> None:
        inactive = np.iinfo(np.uint32).max
        next_ids = np.full(self.n_rows, inactive, dtype=np.uint32)
        for node, feature in enumerate(split_features):
            rows = self.node_ids == node
            if not np.any(rows) or left_ids[node] < 0:
                continue
            values = self.bins[rows, feature]
            go_left = values <= split_bins[node]
            missing = values == MISSING_BIN
            go_left[missing] = bool(default_left[node])
            next_ids[rows] = np.where(go_left, left_ids[node], right_ids[node]).astype(
                np.uint32
            )
        self.node_ids = next_ids

    def predict_tree(self, arrays: tuple[np.ndarray, ...]) -> np.ndarray:
        split_features, split_bins, left, right, flags, leaves = arrays
        output = np.empty(self.n_rows, dtype=np.float32)
        for row in range(self.n_rows):
            node = 0
            while not flags[node] & 1:
                value = self.bins[row, split_features[node]]
                go_left = (
                    bool(flags[node] & 2)
                    if value == MISSING_BIN
                    else value <= split_bins[node]
                )
                node = int(left[node] if go_left else right[node])
            output[row] = leaves[node]
        return output

    def predict_ensemble(
        self, arrays: tuple[np.ndarray, ...], base_score: float
    ) -> np.ndarray:
        offsets, split_features, split_bins, left, right, flags, leaves = arrays
        output = np.full(self.n_rows, base_score, dtype=np.float32)
        for tree in range(len(offsets) - 1):
            begin = int(offsets[tree])
            end = int(offsets[tree + 1])
            for row in range(self.n_rows):
                node = begin
                while node < end and not flags[node] & 1:
                    value = self.bins[row, split_features[node]]
                    go_left = (
                        bool(flags[node] & 2)
                        if value == MISSING_BIN
                        else value <= split_bins[node]
                    )
                    node = int(left[node] if go_left else right[node])
                if node < end:
                    output[row] += leaves[node]
        return output


def make_backend(device: str):
    normalized = str(device).lower()
    if normalized == "auto":
        normalized = (
            "metal"
            if platform.system() == "Darwin" and platform.machine() == "arm64"
            else "cpu"
        )
    if normalized in {"metal", "mps", "gpu"}:
        return MetalBackend()
    if normalized == "cpu":
        return NumpyBackend()
    if normalized.startswith("cuda"):
        raise MetalBackendError(
            "MetalBoost does not emulate CUDA device strings; use device='metal' on "
            "Apple Silicon, or use the upstream xgboost package on NVIDIA hardware"
        )
    raise ValueError("device must be one of: 'metal', 'auto', or 'cpu'")
