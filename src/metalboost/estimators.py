"""Scikit-learn-style gradient boosted trees accelerated by Apple Metal.

The implementation follows XGBoost's regularized second-order histogram method.
It intentionally exposes a focused subset of the XGBoost estimator API instead
of pretending that CUDA-only features (distributed training, GPUTreeShap, DART)
already exist on Metal.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ._backend import make_backend
from ._binning import QuantileBinner, as_float_matrix
from ._tree import Node, Tree, pack_ensemble


def _soft_threshold(value: np.ndarray | float, alpha: float):
    value = np.asarray(value)
    return np.sign(value) * np.maximum(np.abs(value) - alpha, 0.0)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-value))


@dataclass
class _Split:
    feature: int
    bin: int
    default_left: bool
    gain: float
    left_gradient: float
    left_hessian: float
    left_count: int
    right_gradient: float
    right_hessian: float
    right_count: int


class _BoosterView:
    """Small compatibility view for common ``get_booster().get_score()`` use."""

    def __init__(self, estimator: "MetalXGBModel") -> None:
        self.estimator = estimator
        self.feature_names = estimator.feature_names_in_.tolist()

    def get_score(self, fmap: str = "", importance_type: str = "weight") -> dict[str, float]:
        del fmap
        supported = {"weight", "gain", "total_gain", "cover", "total_cover"}
        if importance_type not in supported:
            raise ValueError(f"importance_type must be one of {sorted(supported)}")
        totals: dict[int, float] = {}
        counts: dict[int, int] = {}
        for tree in self.estimator.trees_:
            for node in tree.nodes:
                if node.is_leaf:
                    continue
                counts[node.split_feature] = counts.get(node.split_feature, 0) + 1
                if importance_type in {"gain", "total_gain"}:
                    value = node.gain
                elif importance_type in {"cover", "total_cover"}:
                    value = node.hessian_sum
                else:
                    value = 1.0
                totals[node.split_feature] = totals.get(node.split_feature, 0.0) + value
        if importance_type in {"gain", "cover"}:
            totals = {feature: value / counts[feature] for feature, value in totals.items()}
        return {
            self.feature_names[feature]: float(value)
            for feature, value in totals.items()
        }


class MetalXGBModel:
    """Common implementation for MetalXGBRegressor and MetalXGBClassifier."""

    _default_objective = "reg:squarederror"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.3,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        min_child_weight: float = 1.0,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.0,
        gamma: float = 0.0,
        max_bin: int = 256,
        max_delta_step: float = 0.0,
        base_score: float | None = None,
        objective: str | None = None,
        eval_metric: str | None = None,
        early_stopping_rounds: int | None = None,
        random_state: int | None = 0,
        device: str = "metal",
        tree_method: str = "hist",
        n_jobs: int | None = None,
        verbosity: int = 1,
        **kwargs: Any,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.max_bin = max_bin
        self.max_delta_step = max_delta_step
        self.base_score = base_score
        self.objective = objective
        self.eval_metric = eval_metric
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.device = device
        self.tree_method = tree_method
        self.n_jobs = n_jobs
        self.verbosity = verbosity
        self._extra_params = dict(kwargs)
        self._backend = None

    def _validate_parameters(self) -> None:
        if self.tree_method != "hist":
            raise ValueError("MetalBoost currently implements tree_method='hist' only")
        if int(self.n_estimators) < 1:
            raise ValueError("n_estimators must be positive")
        if not 0 <= int(self.max_depth) <= 16:
            raise ValueError("max_depth must be between 0 and 16")
        if int(self.max_depth) == 0:
            raise ValueError("unlimited max_depth is not supported; provide a value from 1 to 16")
        if not 0 < float(self.learning_rate) <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 < float(self.subsample) <= 1:
            raise ValueError("subsample must be in (0, 1]")
        if not 0 < float(self.colsample_bytree) <= 1:
            raise ValueError("colsample_bytree must be in (0, 1]")
        if float(self.min_child_weight) < 0 or float(self.reg_lambda) < 0:
            raise ValueError("min_child_weight and reg_lambda must be non-negative")
        if float(self.reg_alpha) < 0 or float(self.gamma) < 0:
            raise ValueError("reg_alpha and gamma must be non-negative")
        if not 2 <= int(self.max_bin) <= 65534:
            raise ValueError("max_bin must be between 2 and 65534")
        unsupported = sorted(self._extra_params)
        if unsupported:
            raise TypeError(
                "unsupported XGBoost parameters for the Metal backend: "
                + ", ".join(unsupported)
            )

    @property
    def _objective_name(self) -> str:
        return self.objective or self._default_objective

    def _prepare_target(self, y: Any, *, fitting: bool) -> np.ndarray:
        target = np.asarray(y, dtype=np.float32)
        if target.ndim != 1:
            target = np.ravel(target)
        if not target.size or not np.isfinite(target).all():
            raise ValueError("y must be a non-empty, finite one-dimensional array")
        return target

    def _initial_margin(self, target: np.ndarray, weights: np.ndarray) -> float:
        if self.base_score is not None:
            return float(self.base_score)
        return float(np.average(target, weights=weights))

    def _gradient_hessian(
        self, margin: np.ndarray, target: np.ndarray, weights: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        objective = self._objective_name
        residual = margin - target
        if objective == "reg:squarederror":
            gradient = residual
            hessian = np.ones_like(residual)
        elif objective == "reg:pseudohubererror":
            scale = np.sqrt(1.0 + residual * residual)
            gradient = residual / scale
            hessian = 1.0 / (scale * scale * scale)
        else:
            raise ValueError(
                f"objective={objective!r} is not implemented by {type(self).__name__}"
            )
        return (
            np.ascontiguousarray(gradient * weights, dtype=np.float32),
            np.ascontiguousarray(hessian * weights, dtype=np.float32),
        )

    def _prediction_from_margin(self, margin: np.ndarray) -> np.ndarray:
        return margin

    def _leaf_value(self, gradient: float, hessian: float) -> float:
        numerator = float(_soft_threshold(gradient, float(self.reg_alpha)))
        value = -numerator / (hessian + float(self.reg_lambda))
        if self.max_delta_step and abs(value) > self.max_delta_step:
            value = math.copysign(float(self.max_delta_step), value)
        return float(self.learning_rate) * value

    def _score_term(self, gradient: np.ndarray, hessian: np.ndarray) -> np.ndarray:
        thresholded = _soft_threshold(gradient, float(self.reg_alpha))
        return thresholded * thresholded / (hessian + float(self.reg_lambda))

    def _best_splits(
        self,
        nodes: list[Node],
        active_features: np.ndarray,
        gradient_hist: np.ndarray,
        hessian_hist: np.ndarray,
        count_hist: np.ndarray,
    ) -> list[_Split | None]:
        """Reduce a complete depth's histograms in a few vectorized operations.

        Keeping this reduction out of a Python node/feature loop is material: a
        full depth can contain tens of thousands of split candidates.
        """

        n_nodes, n_features, _ = gradient_hist.shape
        gradients = gradient_hist.astype(np.float64, copy=False)
        hessians = hessian_hist.astype(np.float64, copy=False)
        counts = count_hist.astype(np.int64, copy=False)
        prefix_gradient = np.cumsum(gradients, axis=2)[:, :, :-1]
        prefix_hessian = np.cumsum(hessians, axis=2)[:, :, :-1]
        prefix_count = np.cumsum(counts, axis=2)[:, :, :-1]
        node_gradient = np.asarray([node.gradient_sum for node in nodes], dtype=np.float64)
        node_hessian = np.asarray([node.hessian_sum for node in nodes], dtype=np.float64)
        node_count = np.asarray([node.sample_count for node in nodes], dtype=np.int64)
        missing_gradient = node_gradient[:, None] - np.sum(gradients, axis=2)
        missing_hessian = node_hessian[:, None] - np.sum(hessians, axis=2)
        missing_count = node_count[:, None] - np.sum(counts, axis=2)
        parent_score = self._score_term(node_gradient, node_hessian)[:, None, None]

        best_gain = np.full(n_nodes, -np.inf, dtype=np.float64)
        best_feature_index = np.zeros(n_nodes, dtype=np.intp)
        best_bin = np.zeros(n_nodes, dtype=np.intp)
        best_default_left = np.zeros(n_nodes, dtype=bool)
        tolerance = 1e-12
        for use_missing_left in (False, True):
            if use_missing_left:
                left_gradient = prefix_gradient + missing_gradient[:, :, None]
                left_hessian = prefix_hessian + missing_hessian[:, :, None]
                left_count = prefix_count + missing_count[:, :, None]
            else:
                left_gradient = prefix_gradient
                left_hessian = prefix_hessian
                left_count = prefix_count
            right_gradient = node_gradient[:, None, None] - left_gradient
            right_hessian = node_hessian[:, None, None] - left_hessian
            right_count = node_count[:, None, None] - left_count
            valid = (
                (left_hessian >= float(self.min_child_weight))
                & (right_hessian >= float(self.min_child_weight))
                & (left_count > 0)
                & (right_count > 0)
            )
            gain = 0.5 * (
                self._score_term(left_gradient, left_hessian)
                + self._score_term(right_gradient, right_hessian)
                - parent_score
            )
            gain[~valid] = -np.inf
            flat_gain = gain.reshape(n_nodes, -1)
            flat_index = np.argmax(flat_gain, axis=1)
            candidate_gain = flat_gain[np.arange(n_nodes), flat_index]
            replace = candidate_gain > best_gain + tolerance
            best_gain[replace] = candidate_gain[replace]
            candidate_feature, candidate_bin = np.divmod(
                flat_index, prefix_gradient.shape[2]
            )
            best_feature_index[replace] = candidate_feature[replace]
            best_bin[replace] = candidate_bin[replace]
            best_default_left[replace] = use_missing_left

        results: list[_Split | None] = []
        for node_index in range(n_nodes):
            gain = float(best_gain[node_index])
            if not np.isfinite(gain) or gain <= float(self.gamma) + tolerance:
                results.append(None)
                continue
            feature_index = int(best_feature_index[node_index])
            split_bin = int(best_bin[node_index])
            default_left = bool(best_default_left[node_index])
            left_gradient = float(prefix_gradient[node_index, feature_index, split_bin])
            left_hessian = float(prefix_hessian[node_index, feature_index, split_bin])
            left_count = int(prefix_count[node_index, feature_index, split_bin])
            if default_left:
                left_gradient += float(missing_gradient[node_index, feature_index])
                left_hessian += float(missing_hessian[node_index, feature_index])
                left_count += int(missing_count[node_index, feature_index])
            results.append(
                _Split(
                    feature=int(active_features[feature_index]),
                    bin=split_bin,
                    default_left=default_left,
                    gain=gain,
                    left_gradient=left_gradient,
                    left_hessian=left_hessian,
                    left_count=left_count,
                    right_gradient=float(node_gradient[node_index] - left_gradient),
                    right_hessian=float(node_hessian[node_index] - left_hessian),
                    right_count=int(node_count[node_index] - left_count),
                )
            )
        return results

    def _build_tree(
        self,
        dataset,
        active_features: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        row_mask: np.ndarray | None,
    ) -> Tree:
        selected = np.ones(len(gradients), dtype=bool) if row_mask is None else row_mask
        root_gradient = float(np.sum(gradients[selected], dtype=np.float64))
        root_hessian = float(np.sum(hessians[selected], dtype=np.float64))
        root_count = int(np.count_nonzero(selected))
        root = Node(
            leaf_value=self._leaf_value(root_gradient, root_hessian),
            gradient_sum=root_gradient,
            hessian_sum=root_hessian,
            sample_count=root_count,
        )
        tree = Tree(nodes=[root])
        active_nodes = [0]
        subtraction_parent_ids: np.ndarray | None = None
        subtraction_build_flags: np.ndarray | None = None
        for depth in range(int(self.max_depth)):
            if not active_nodes:
                break
            depth_nodes = [tree.nodes[index] for index in active_nodes]
            if hasattr(dataset, "best_splits"):
                (
                    best_features,
                    best_bins,
                    best_defaults,
                    best_gains,
                    best_left_gradients,
                    best_left_hessians,
                    best_left_counts,
                    best_valid,
                ) = dataset.best_splits(
                    active_features,
                    np.asarray([node.gradient_sum for node in depth_nodes], dtype=np.float32),
                    np.asarray([node.hessian_sum for node in depth_nodes], dtype=np.float32),
                    np.asarray([node.sample_count for node in depth_nodes], dtype=np.uint32),
                    parent_ids=subtraction_parent_ids,
                    build_flags=subtraction_build_flags,
                    reg_lambda=float(self.reg_lambda),
                    reg_alpha=float(self.reg_alpha),
                    min_child_weight=float(self.min_child_weight),
                    gamma=float(self.gamma),
                )
                splits: list[_Split | None] = []
                for node_index, node in enumerate(depth_nodes):
                    if not best_valid[node_index]:
                        splits.append(None)
                        continue
                    left_gradient = float(best_left_gradients[node_index])
                    left_hessian = float(best_left_hessians[node_index])
                    left_count = int(best_left_counts[node_index])
                    splits.append(
                        _Split(
                            feature=int(best_features[node_index]),
                            bin=int(best_bins[node_index]),
                            default_left=bool(best_defaults[node_index]),
                            gain=float(best_gains[node_index]),
                            left_gradient=left_gradient,
                            left_hessian=left_hessian,
                            left_count=left_count,
                            right_gradient=float(node.gradient_sum - left_gradient),
                            right_hessian=float(node.hessian_sum - left_hessian),
                            right_count=int(node.sample_count - left_count),
                        )
                    )
            else:
                gradient_hist, hessian_hist, count_hist = dataset.histogram(
                    active_features, len(active_nodes)
                )
                splits = self._best_splits(
                    depth_nodes,
                    active_features,
                    gradient_hist,
                    hessian_hist,
                    count_hist,
                )
            split_features = np.zeros(len(active_nodes), dtype=np.uint32)
            split_bins = np.zeros(len(active_nodes), dtype=np.uint16)
            default_left = np.zeros(len(active_nodes), dtype=np.uint8)
            left_ids = np.full(len(active_nodes), -1, dtype=np.int32)
            right_ids = np.full(len(active_nodes), -1, dtype=np.int32)
            next_active_nodes: list[int] = []
            next_parent_ids: list[int] = []
            next_build_flags: list[int] = []
            for local_node, (tree_node, split) in enumerate(zip(active_nodes, splits)):
                node = tree.nodes[tree_node]
                if split is None:
                    continue
                left_tree_id = len(tree.nodes)
                right_tree_id = left_tree_id + 1
                node.split_feature = split.feature
                node.split_bin = split.bin
                node.default_left = split.default_left
                node.left = left_tree_id
                node.right = right_tree_id
                node.gain = split.gain
                tree.nodes.append(
                    Node(
                        leaf_value=self._leaf_value(
                            split.left_gradient, split.left_hessian
                        ),
                        gradient_sum=split.left_gradient,
                        hessian_sum=split.left_hessian,
                        sample_count=split.left_count,
                    )
                )
                tree.nodes.append(
                    Node(
                        leaf_value=self._leaf_value(
                            split.right_gradient, split.right_hessian
                        ),
                        gradient_sum=split.right_gradient,
                        hessian_sum=split.right_hessian,
                        sample_count=split.right_count,
                    )
                )
                left_ids[local_node] = len(next_active_nodes)
                next_active_nodes.append(left_tree_id)
                right_ids[local_node] = len(next_active_nodes)
                next_active_nodes.append(right_tree_id)
                next_parent_ids.extend((local_node, local_node))
                build_left = split.left_count <= split.right_count
                next_build_flags.extend((int(build_left), int(not build_left)))
                split_features[local_node] = split.feature
                split_bins[local_node] = split.bin
                default_left[local_node] = split.default_left
            if not next_active_nodes:
                break
            if depth + 1 < int(self.max_depth):
                dataset.apply_splits(
                    split_features,
                    split_bins,
                    default_left,
                    left_ids,
                    right_ids,
                )
                subtraction_parent_ids = np.asarray(next_parent_ids, dtype=np.uint32)
                subtraction_build_flags = np.asarray(next_build_flags, dtype=np.uint8)
            active_nodes = next_active_nodes
        return tree

    def _metric(self, y: np.ndarray, margin: np.ndarray, name: str) -> float:
        prediction = self._prediction_from_margin(margin)
        if name == "rmse":
            return float(np.sqrt(np.mean((prediction - y) ** 2)))
        if name == "mae":
            return float(np.mean(np.abs(prediction - y)))
        if name == "logloss":
            probability = np.clip(prediction, 1e-7, 1 - 1e-7)
            return float(-np.mean(y * np.log(probability) + (1 - y) * np.log(1 - probability)))
        if name == "error":
            return float(np.mean((prediction >= 0.5) != y))
        if name == "auc":
            return _binary_auc(y, prediction)
        if name in {"aucpr", "ap"}:
            return _average_precision(y, prediction)
        raise ValueError(
            "eval_metric must be one of: rmse, mae, logloss, error, auc, aucpr"
        )

    def _default_metric(self) -> str:
        return "rmse"

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        sample_weight: Any | None = None,
        eval_set: Iterable[tuple[Any, Any]] | None = None,
        verbose: bool | int | None = None,
    ) -> "MetalXGBModel":
        self._validate_parameters()
        matrix, feature_names = as_float_matrix(X)
        target = self._prepare_target(y, fitting=True)
        if len(target) != len(matrix):
            raise ValueError("X and y have different row counts")
        if sample_weight is None:
            weights = np.ones(len(target), dtype=np.float32)
        else:
            weights = np.asarray(sample_weight, dtype=np.float32)
            if (
                weights.shape != target.shape
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
            ):
                raise ValueError("sample_weight must be finite, non-negative, and match y")
            if not np.any(weights > 0):
                raise ValueError("sample_weight must contain a positive value")
        self.n_features_in_ = matrix.shape[1]
        self.feature_names_in_ = np.asarray(
            feature_names or [f"f{index}" for index in range(self.n_features_in_)],
            dtype=object,
        )
        self.binner_ = QuantileBinner(int(self.max_bin))
        self.binner_.fit(matrix)
        if self._backend is not None:
            self._backend.close()
        self._backend = make_backend(self.device)
        self.backend_ = self._backend.name
        self.device_name_ = self._backend.device_name
        dataset = self._dataset_from_matrix(matrix)
        self.base_score_ = self._initial_margin(target, weights)
        margin = np.full(len(target), self.base_score_, dtype=np.float32)
        validation: list[dict[str, Any]] = []
        for index, pair in enumerate(eval_set or []):
            validation_matrix, _ = as_float_matrix(pair[0])
            validation_target = self._prepare_target(pair[1], fitting=False)
            if len(validation_matrix) != len(validation_target):
                raise ValueError(f"validation_{index} X and y have different row counts")
            validation.append(
                {
                    "name": f"validation_{index}",
                    "target": validation_target,
                    "dataset": self._dataset_from_matrix(validation_matrix),
                    "margin": np.full(len(validation_target), self.base_score_, dtype=np.float32),
                }
            )
        metric_name = self.eval_metric or self._default_metric()
        self.evals_result_ = {item["name"]: {metric_name: []} for item in validation}
        maximize = metric_name in {"auc", "aucpr", "ap"}
        best_score = -np.inf if maximize else np.inf
        best_iteration = -1
        rounds_without_improvement = 0
        rng = np.random.default_rng(self.random_state)
        self.trees_: list[Tree] = []
        self.training_time_ = 0.0
        started = time.perf_counter()
        show_every = self._verbose_interval(verbose)
        for iteration in range(int(self.n_estimators)):
            gradients, hessians = self._gradient_hessian(margin, target, weights)
            dataset.set_gradients(gradients, hessians)
            if float(self.subsample) < 1:
                row_mask = rng.random(len(target)) < float(self.subsample)
                if not np.any(row_mask):
                    row_mask[rng.integers(0, len(row_mask))] = True
            else:
                row_mask = None
            dataset.reset_nodes(row_mask)
            n_active = max(1, int(math.ceil(self.n_features_in_ * float(self.colsample_bytree))))
            if n_active == self.n_features_in_:
                active_features = np.arange(self.n_features_in_, dtype=np.uint32)
            else:
                active_features = np.sort(
                    rng.choice(self.n_features_in_, size=n_active, replace=False)
                ).astype(np.uint32)
            tree = self._build_tree(
                dataset, active_features, gradients, hessians, row_mask
            )
            self.trees_.append(tree)
            arrays = tree.arrays()
            margin += dataset.predict_tree(arrays)
            for item in validation:
                item["margin"] += item["dataset"].predict_tree(arrays)
                score = self._metric(item["target"], item["margin"], metric_name)
                self.evals_result_[item["name"]][metric_name].append(score)
            if validation:
                monitored = self.evals_result_[validation[-1]["name"]][metric_name][-1]
                improved = monitored > best_score if maximize else monitored < best_score
                if improved:
                    best_score = monitored
                    best_iteration = iteration
                    rounds_without_improvement = 0
                else:
                    rounds_without_improvement += 1
                if show_every and (
                    iteration == 0 or (iteration + 1) % show_every == 0
                ):
                    print(f"[{iteration}] {validation[-1]['name']}-{metric_name}:{monitored:.6f}")
                if (
                    self.early_stopping_rounds is not None
                    and rounds_without_improvement >= int(self.early_stopping_rounds)
                ):
                    break
        self.training_time_ = time.perf_counter() - started
        if validation:
            self.best_iteration = best_iteration
            self.best_score = float(best_score)
            if self.early_stopping_rounds is not None and best_iteration + 1 < len(self.trees_):
                self.trees_ = self.trees_[: best_iteration + 1]
        else:
            self.best_iteration = len(self.trees_) - 1
            self.best_score = None
        self.n_estimators_ = len(self.trees_)
        self._packed_ensemble = pack_ensemble(self.trees_)
        self.feature_importances_ = self._feature_importances()
        return self

    def _verbose_interval(self, verbose: bool | int | None) -> int:
        if verbose is False:
            return 0
        if isinstance(verbose, int) and not isinstance(verbose, bool):
            return max(0, verbose)
        return 1 if verbose is True else 0

    def _dataset_from_matrix(self, matrix: np.ndarray):
        if hasattr(self._backend, "dataset_from_matrix"):
            return self._backend.dataset_from_matrix(
                matrix, self.binner_.thresholds_, int(self.max_bin)
            )
        return self._backend.dataset(self.binner_.transform(matrix), int(self.max_bin))

    def _check_fitted(self) -> None:
        if not hasattr(self, "trees_"):
            raise RuntimeError("this MetalBoost estimator is not fitted")

    def _raw_predict(
        self, X: Any, *, iteration_range: tuple[int, int] | None = None
    ) -> np.ndarray:
        self._check_fitted()
        matrix, _ = as_float_matrix(X)
        if self._backend is None:
            self._backend = make_backend(self.device)
            self.backend_ = self._backend.name
            self.device_name_ = self._backend.device_name
        dataset = self._dataset_from_matrix(matrix)
        if iteration_range is None:
            arrays = self._packed_ensemble
        else:
            begin, end = iteration_range
            arrays = pack_ensemble(self.trees_[begin:end])
        return dataset.predict_ensemble(arrays, self.base_score_)

    def predict(
        self,
        X: Any,
        *,
        output_margin: bool = False,
        iteration_range: tuple[int, int] | None = None,
    ) -> np.ndarray:
        margin = self._raw_predict(X, iteration_range=iteration_range)
        return margin if output_margin else self._prediction_from_margin(margin)

    def _feature_importances(self) -> np.ndarray:
        importance = np.zeros(self.n_features_in_, dtype=np.float64)
        for tree in self.trees_:
            for node in tree.nodes:
                if not node.is_leaf:
                    importance[node.split_feature] += node.gain
        total = np.sum(importance)
        if total > 0:
            importance /= total
        return importance.astype(np.float32)

    def get_booster(self) -> _BoosterView:
        self._check_fitted()
        return _BoosterView(self)

    def evals_result(self) -> dict[str, dict[str, list[float]]]:
        self._check_fitted()
        return self.evals_result_

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        names = (
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "reg_lambda",
            "reg_alpha",
            "gamma",
            "max_bin",
            "max_delta_step",
            "base_score",
            "objective",
            "eval_metric",
            "early_stopping_rounds",
            "random_state",
            "device",
            "tree_method",
            "n_jobs",
            "verbosity",
        )
        return {name: getattr(self, name) for name in names} | dict(self._extra_params)

    def set_params(self, **params: Any) -> "MetalXGBModel":
        known = self.get_params()
        for name, value in params.items():
            if name in known and hasattr(self, name):
                setattr(self, name, value)
            else:
                self._extra_params[name] = value
        return self

    def save_model(self, path: str | Path) -> None:
        self._check_fitted()
        payload = {
            "format": "metalboost-json-v1",
            "estimator": type(self).__name__,
            "params": self.get_params(),
            "n_features_in": self.n_features_in_,
            "feature_names": self.feature_names_in_.tolist(),
            "base_score_margin": self.base_score_,
            "thresholds": [values.tolist() for values in self.binner_.thresholds_],
            "trees": [tree.to_dict() for tree in self.trees_],
        }
        Path(path).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    def load_model(self, path: str | Path) -> "MetalXGBModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "metalboost-json-v1":
            raise ValueError("not a supported MetalBoost model file")
        self.set_params(**payload["params"])
        self.n_features_in_ = int(payload["n_features_in"])
        self.feature_names_in_ = np.asarray(payload["feature_names"], dtype=object)
        self.base_score_ = float(payload["base_score_margin"])
        self.binner_ = QuantileBinner(int(self.max_bin))
        self.binner_.n_features_in_ = self.n_features_in_
        self.binner_.thresholds_ = [
            np.ascontiguousarray(values, dtype=np.float32)
            for values in payload["thresholds"]
        ]
        self.trees_ = [Tree.from_dict(tree) for tree in payload["trees"]]
        self.n_estimators_ = len(self.trees_)
        self.best_iteration = self.n_estimators_ - 1
        self.best_score = None
        self.evals_result_ = {}
        self._packed_ensemble = pack_ensemble(self.trees_)
        self.feature_importances_ = self._feature_importances()
        return self

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_backend"] = None
        return state


class MetalXGBRegressor(MetalXGBModel):
    """Regularized second-order histogram regressor for Apple Silicon GPUs."""

    _default_objective = "reg:squarederror"
    _estimator_type = "regressor"

    def score(self, X: Any, y: Any) -> float:
        target = np.asarray(y, dtype=np.float32)
        prediction = self.predict(X)
        residual = float(np.sum((target - prediction) ** 2))
        total = float(np.sum((target - np.mean(target)) ** 2))
        return 1.0 - residual / total if total else 0.0


class MetalXGBClassifier(MetalXGBModel):
    """Binary logistic histogram classifier for Apple Silicon GPUs."""

    _default_objective = "binary:logistic"
    _estimator_type = "classifier"

    def __init__(self, *, scale_pos_weight: float = 1.0, **kwargs: Any) -> None:
        self.scale_pos_weight = scale_pos_weight
        super().__init__(**kwargs)

    def _validate_parameters(self) -> None:
        super()._validate_parameters()
        if self._objective_name != "binary:logistic":
            raise ValueError("MetalXGBClassifier currently supports objective='binary:logistic'")
        if float(self.scale_pos_weight) <= 0:
            raise ValueError("scale_pos_weight must be positive")

    def _prepare_target(self, y: Any, *, fitting: bool) -> np.ndarray:
        raw = np.asarray(y)
        if raw.ndim != 1:
            raw = np.ravel(raw)
        if fitting:
            classes = np.unique(raw)
            if len(classes) != 2:
                raise ValueError("MetalXGBClassifier currently supports exactly two classes")
            self.classes_ = classes
        if not hasattr(self, "classes_"):
            raise RuntimeError("classifier classes are not fitted")
        unknown = ~np.isin(raw, self.classes_)
        if np.any(unknown):
            raise ValueError("validation target contains a class absent from the training target")
        return np.ascontiguousarray(raw == self.classes_[1], dtype=np.float32)

    def _initial_margin(self, target: np.ndarray, weights: np.ndarray) -> float:
        if self.base_score is not None:
            probability = float(self.base_score)
        else:
            probability = float(np.average(target, weights=weights))
        probability = float(np.clip(probability, 1e-6, 1 - 1e-6))
        return math.log(probability / (1.0 - probability))

    def _gradient_hessian(
        self, margin: np.ndarray, target: np.ndarray, weights: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        probability = _sigmoid(margin)
        class_weight = np.where(target > 0.5, float(self.scale_pos_weight), 1.0)
        combined_weight = weights * class_weight
        gradient = (probability - target) * combined_weight
        hessian = np.maximum(probability * (1.0 - probability), 1e-6) * combined_weight
        return (
            np.ascontiguousarray(gradient, dtype=np.float32),
            np.ascontiguousarray(hessian, dtype=np.float32),
        )

    def _prediction_from_margin(self, margin: np.ndarray) -> np.ndarray:
        return _sigmoid(margin)

    def _default_metric(self) -> str:
        return "logloss"

    def predict_proba(
        self, X: Any, *, iteration_range: tuple[int, int] | None = None
    ) -> np.ndarray:
        positive = self._prediction_from_margin(
            self._raw_predict(X, iteration_range=iteration_range)
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(
        self,
        X: Any,
        *,
        output_margin: bool = False,
        iteration_range: tuple[int, int] | None = None,
    ) -> np.ndarray:
        margin = self._raw_predict(X, iteration_range=iteration_range)
        if output_margin:
            return margin
        positive = self._prediction_from_margin(margin) >= 0.5
        return self.classes_[positive.astype(np.intp)]

    def score(self, X: Any, y: Any) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return super().get_params(deep=deep) | {"scale_pos_weight": self.scale_pos_weight}

    def load_model(self, path: str | Path) -> "MetalXGBClassifier":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        # Class labels are stored separately because they need not be JSON floats.
        classes = payload.get("classes")
        super().load_model(path)
        if classes is None:
            self.classes_ = np.asarray([0, 1])
        else:
            self.classes_ = np.asarray(classes)
        return self

    def save_model(self, path: str | Path) -> None:
        super().save_model(path)
        model_path = Path(path)
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        payload["classes"] = self.classes_.tolist()
        model_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def _binary_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    positive = int(np.sum(y > 0.5))
    negative = len(y) - positive
    if positive == 0 or negative == 0:
        raise ValueError("AUC is undefined when an evaluation set contains one class")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_score[end] == sorted_score[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    rank_sum = float(np.sum(ranks[y > 0.5]))
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def _average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64) > 0.5
    positive = int(np.sum(y))
    if positive == 0:
        raise ValueError("AUC-PR is undefined without positive examples")
    order = np.argsort(-np.asarray(score), kind="mergesort")
    sorted_y = y[order]
    precision = np.cumsum(sorted_y) / np.arange(1, len(y) + 1)
    return float(np.sum(precision[sorted_y]) / positive)
