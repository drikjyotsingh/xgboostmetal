"""Compact ELLPACK-like quantization for Metal histogram construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._backend import MISSING_BIN


def as_float_matrix(X: Any) -> tuple[np.ndarray, list[str] | None]:
    feature_names = None
    if hasattr(X, "columns"):
        feature_names = [str(name) for name in X.columns]
    matrix = np.asarray(X, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("X must be a two-dimensional dense matrix")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("X must contain at least one row and one feature")
    if np.isinf(matrix).any():
        raise ValueError("X contains infinity; replace it with a finite value or NaN")
    return np.ascontiguousarray(matrix), feature_names


@dataclass
class QuantileBinner:
    max_bins: int = 256
    # 128 observations per bin at the default max_bin gives a stable sketch
    # while keeping the one-time CPU partition step small on very large data.
    quantile_sample_size: int = 32_768

    def fit(self, X: np.ndarray) -> "QuantileBinner":
        if not 2 <= int(self.max_bins) <= 65534:
            raise ValueError("max_bin must be between 2 and 65534")
        self.n_features_in_ = X.shape[1]
        probabilities = np.arange(1, self.max_bins, dtype=np.float64) / self.max_bins
        self.thresholds_: list[np.ndarray] = []
        for feature in range(self.n_features_in_):
            values = X[:, feature]
            values = values[~np.isnan(values)]
            if values.size > self.quantile_sample_size:
                indices = (
                    np.arange(self.quantile_sample_size, dtype=np.int64)
                    * values.size
                    // self.quantile_sample_size
                )
                values = values[indices]
            if values.size <= 1:
                thresholds = np.empty(0, dtype=np.float32)
            else:
                thresholds = np.unique(
                    np.quantile(values, probabilities, method="linear").astype(np.float32)
                )
                # A threshold at the feature maximum creates an empty right child.
                if thresholds.size and thresholds[-1] >= np.max(values):
                    thresholds = thresholds[:-1]
            self.thresholds_.append(np.ascontiguousarray(thresholds, dtype=np.float32))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but this model expects {self.n_features_in_}"
            )
        bins = np.empty(X.shape, dtype=np.uint16, order="C")
        for feature, thresholds in enumerate(self.thresholds_):
            values = X[:, feature]
            missing = np.isnan(values)
            encoded = np.searchsorted(thresholds, values, side="right").astype(
                np.uint16, copy=False
            )
            encoded[missing] = MISSING_BIN
            bins[:, feature] = encoded
        return bins

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
