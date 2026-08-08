"""Thin, dependency-light ctypes binding for the native Metal kernels."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class MetalBackendError(RuntimeError):
    """Raised when compilation, allocation, or a Metal command fails."""


_SOURCE = Path(__file__).with_name("native") / "metalboost.mm"


def _cache_library_path() -> Path:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(platform.platform().encode())
    key = digest.hexdigest()[:20]
    cache_root = Path(
        os.environ.get(
            "METALBOOST_CACHE_DIR",
            Path.home() / "Library" / "Caches" / "metalboost",
        )
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root / f"libmetalboost-{key}.dylib"


def _build_native_library() -> Path:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise MetalBackendError(
            "device='metal' requires macOS on Apple Silicon (arm64); "
            "use device='cpu' for the portable reference backend"
        )
    library = _cache_library_path()
    if library.exists():
        return library
    compiler = os.environ.get("CXX", "/usr/bin/clang++")
    if not Path(compiler).exists():
        raise MetalBackendError(
            "Apple clang was not found. Install the Command Line Tools with "
            "`xcode-select --install`."
        )
    fd, temporary_name = tempfile.mkstemp(
        prefix="libmetalboost-", suffix=".dylib", dir=library.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-fobjc-arc",
        "-dynamiclib",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        str(_SOURCE),
        "-o",
        str(temporary),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if completed.returncode:
            details = completed.stderr.strip() or completed.stdout.strip()
            raise MetalBackendError(f"failed to compile MetalBoost native library: {details}")
        try:
            os.replace(temporary, library)
        except OSError:
            if not library.exists():
                raise
        return library
    finally:
        temporary.unlink(missing_ok=True)


def _configure_library(library: ctypes.CDLL) -> None:
    void_pointer = ctypes.c_void_p
    u16_pointer = ctypes.POINTER(ctypes.c_uint16)
    u32_pointer = ctypes.POINTER(ctypes.c_uint32)
    i32_pointer = ctypes.POINTER(ctypes.c_int32)
    u8_pointer = ctypes.POINTER(ctypes.c_uint8)
    f32_pointer = ctypes.POINTER(ctypes.c_float)

    library.mb_last_error.restype = ctypes.c_char_p
    library.mb_context_create.restype = void_pointer
    library.mb_context_destroy.argtypes = [void_pointer]
    library.mb_context_device_name.argtypes = [void_pointer]
    library.mb_context_device_name.restype = ctypes.c_char_p
    library.mb_dataset_create.argtypes = [
        void_pointer,
        u16_pointer,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.mb_dataset_create.restype = void_pointer
    library.mb_dataset_create_from_float.argtypes = [
        void_pointer,
        f32_pointer,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        f32_pointer,
        ctypes.c_uint32,
        u32_pointer,
    ]
    library.mb_dataset_create_from_float.restype = void_pointer
    library.mb_dataset_destroy.argtypes = [void_pointer]
    library.mb_dataset_set_gradients.argtypes = [void_pointer, f32_pointer, f32_pointer]
    library.mb_dataset_set_gradients.restype = ctypes.c_int
    library.mb_dataset_reset_nodes.argtypes = [void_pointer, u8_pointer]
    library.mb_dataset_reset_nodes.restype = ctypes.c_int
    library.mb_dataset_build_histogram.argtypes = [
        void_pointer,
        u32_pointer,
        ctypes.c_uint32,
        ctypes.c_uint32,
        f32_pointer,
        f32_pointer,
        u32_pointer,
    ]
    library.mb_dataset_build_histogram.restype = ctypes.c_int
    library.mb_dataset_build_best_splits.argtypes = [
        void_pointer,
        u32_pointer,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u32_pointer,
        u8_pointer,
        f32_pointer,
        f32_pointer,
        u32_pointer,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        u32_pointer,
        u32_pointer,
        u32_pointer,
        f32_pointer,
        f32_pointer,
        f32_pointer,
        u32_pointer,
        u32_pointer,
    ]
    library.mb_dataset_build_best_splits.restype = ctypes.c_int
    library.mb_dataset_apply_splits.argtypes = [
        void_pointer,
        ctypes.c_uint32,
        u32_pointer,
        u16_pointer,
        u8_pointer,
        i32_pointer,
        i32_pointer,
    ]
    library.mb_dataset_apply_splits.restype = ctypes.c_int
    library.mb_dataset_predict_tree.argtypes = [
        void_pointer,
        ctypes.c_uint32,
        u32_pointer,
        u16_pointer,
        i32_pointer,
        i32_pointer,
        u32_pointer,
        f32_pointer,
        f32_pointer,
    ]
    library.mb_dataset_predict_tree.restype = ctypes.c_int
    library.mb_dataset_predict_ensemble.argtypes = [
        void_pointer,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u32_pointer,
        u32_pointer,
        u16_pointer,
        i32_pointer,
        i32_pointer,
        u32_pointer,
        f32_pointer,
        ctypes.c_float,
        f32_pointer,
    ]
    library.mb_dataset_predict_ensemble.restype = ctypes.c_int


def _pointer(array: np.ndarray, ctype: Any) -> Any:
    return array.ctypes.data_as(ctypes.POINTER(ctype))


class MetalBackend:
    """Owns the reusable device, command queue, and compiled compute pipelines."""

    name = "metal"

    def __init__(self) -> None:
        library_path = _build_native_library()
        self._library = ctypes.CDLL(str(library_path))
        _configure_library(self._library)
        self._handle = self._library.mb_context_create()
        if not self._handle:
            raise MetalBackendError(self._last_error())
        raw_name = self._library.mb_context_device_name(self._handle)
        self.device_name = raw_name.decode("utf-8", "replace")

    def _last_error(self) -> str:
        raw = self._library.mb_last_error()
        return raw.decode("utf-8", "replace") if raw else "unknown MetalBoost error"

    def _check(self, result: int) -> None:
        if not result:
            raise MetalBackendError(self._last_error())

    def dataset(self, bins: np.ndarray, max_bins: int) -> "MetalDataset":
        return MetalDataset(self, bins, max_bins)

    def dataset_from_matrix(
        self, matrix: np.ndarray, thresholds: list[np.ndarray], max_bins: int
    ) -> "MetalDataset":
        return MetalDataset.from_float(self, matrix, thresholds, max_bins)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._library.mb_context_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class MetalDataset:
    """A row-major quantized matrix kept resident in unified GPU memory."""

    def __init__(self, backend: MetalBackend, bins: np.ndarray, max_bins: int) -> None:
        self._backend = backend
        self.bins = np.ascontiguousarray(bins, dtype=np.uint16)
        if self.bins.ndim != 2 or not self.bins.size:
            raise ValueError("bins must be a non-empty 2D uint16 array")
        self.n_rows, self.n_features = self.bins.shape
        self.max_bins = int(max_bins)
        self._handle = backend._library.mb_dataset_create(
            backend._handle,
            _pointer(self.bins, ctypes.c_uint16),
            self.n_rows,
            self.n_features,
            self.max_bins,
        )
        if not self._handle:
            raise MetalBackendError(backend._last_error())

    @classmethod
    def from_float(
        cls,
        backend: MetalBackend,
        matrix: np.ndarray,
        thresholds: list[np.ndarray],
        max_bins: int,
    ) -> "MetalDataset":
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if matrix.ndim != 2 or not matrix.size:
            raise ValueError("matrix must be a non-empty 2D float32 array")
        if len(thresholds) != matrix.shape[1]:
            raise ValueError("threshold count must match the feature count")
        offsets = np.zeros(matrix.shape[1] + 1, dtype=np.uint32)
        parts: list[np.ndarray] = []
        for index, values in enumerate(thresholds):
            values = np.ascontiguousarray(values, dtype=np.float32)
            parts.append(values)
            offsets[index + 1] = offsets[index] + len(values)
        flattened = (
            np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
            if offsets[-1]
            else np.empty(0, dtype=np.float32)
        )
        instance = cls.__new__(cls)
        instance._backend = backend
        instance.bins = None
        instance.n_rows, instance.n_features = matrix.shape
        instance.max_bins = int(max_bins)
        threshold_pointer = (
            _pointer(flattened, ctypes.c_float) if flattened.size else None
        )
        instance._handle = backend._library.mb_dataset_create_from_float(
            backend._handle,
            _pointer(matrix, ctypes.c_float),
            instance.n_rows,
            instance.n_features,
            instance.max_bins,
            threshold_pointer,
            len(flattened),
            _pointer(offsets, ctypes.c_uint32),
        )
        if not instance._handle:
            raise MetalBackendError(backend._last_error())
        return instance

    def set_gradients(self, gradients: np.ndarray, hessians: np.ndarray) -> None:
        gradients = np.ascontiguousarray(gradients, dtype=np.float32)
        hessians = np.ascontiguousarray(hessians, dtype=np.float32)
        if gradients.shape != (self.n_rows,) or hessians.shape != (self.n_rows,):
            raise ValueError("gradient and hessian arrays must match the row count")
        self._backend._check(
            self._backend._library.mb_dataset_set_gradients(
                self._handle,
                _pointer(gradients, ctypes.c_float),
                _pointer(hessians, ctypes.c_float),
            )
        )

    def reset_nodes(self, row_mask: np.ndarray | None = None) -> None:
        if row_mask is None:
            pointer = None
        else:
            row_mask = np.ascontiguousarray(row_mask, dtype=np.uint8)
            if row_mask.shape != (self.n_rows,):
                raise ValueError("row mask must match the row count")
            pointer = _pointer(row_mask, ctypes.c_uint8)
        self._backend._check(
            self._backend._library.mb_dataset_reset_nodes(self._handle, pointer)
        )

    def histogram(
        self, features: np.ndarray, n_nodes: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        features = np.ascontiguousarray(features, dtype=np.uint32)
        if features.ndim != 1 or not features.size:
            raise ValueError("at least one active feature is required")
        shape = (int(n_nodes), len(features), self.max_bins)
        gradients = np.empty(shape, dtype=np.float32)
        hessians = np.empty(shape, dtype=np.float32)
        counts = np.empty(shape, dtype=np.uint32)
        self._backend._check(
            self._backend._library.mb_dataset_build_histogram(
                self._handle,
                _pointer(features, ctypes.c_uint32),
                len(features),
                n_nodes,
                _pointer(gradients, ctypes.c_float),
                _pointer(hessians, ctypes.c_float),
                _pointer(counts, ctypes.c_uint32),
            )
        )
        return gradients, hessians, counts

    def apply_splits(
        self,
        split_features: np.ndarray,
        split_bins: np.ndarray,
        default_left: np.ndarray,
        left_ids: np.ndarray,
        right_ids: np.ndarray,
    ) -> None:
        split_features = np.ascontiguousarray(split_features, dtype=np.uint32)
        split_bins = np.ascontiguousarray(split_bins, dtype=np.uint16)
        default_left = np.ascontiguousarray(default_left, dtype=np.uint8)
        left_ids = np.ascontiguousarray(left_ids, dtype=np.int32)
        right_ids = np.ascontiguousarray(right_ids, dtype=np.int32)
        n_nodes = len(split_features)
        if any(len(value) != n_nodes for value in (split_bins, default_left, left_ids, right_ids)):
            raise ValueError("split arrays must have equal length")
        self._backend._check(
            self._backend._library.mb_dataset_apply_splits(
                self._handle,
                n_nodes,
                _pointer(split_features, ctypes.c_uint32),
                _pointer(split_bins, ctypes.c_uint16),
                _pointer(default_left, ctypes.c_uint8),
                _pointer(left_ids, ctypes.c_int32),
                _pointer(right_ids, ctypes.c_int32),
            )
        )

    def best_splits(
        self,
        features: np.ndarray,
        node_gradients: np.ndarray,
        node_hessians: np.ndarray,
        node_counts: np.ndarray,
        *,
        parent_ids: np.ndarray | None = None,
        build_flags: np.ndarray | None = None,
        reg_lambda: float,
        reg_alpha: float,
        min_child_weight: float,
        gamma: float,
    ) -> tuple[np.ndarray, ...]:
        """Build histograms and reduce their best candidates entirely on Metal."""

        features = np.ascontiguousarray(features, dtype=np.uint32)
        node_gradients = np.ascontiguousarray(node_gradients, dtype=np.float32)
        node_hessians = np.ascontiguousarray(node_hessians, dtype=np.float32)
        node_counts = np.ascontiguousarray(node_counts, dtype=np.uint32)
        n_nodes = len(node_gradients)
        if len(node_hessians) != n_nodes or len(node_counts) != n_nodes:
            raise ValueError("node statistic arrays must have equal length")
        if (parent_ids is None) != (build_flags is None):
            raise ValueError("parent_ids and build_flags must be provided together")
        if parent_ids is None:
            parent_pointer = None
            build_pointer = None
        else:
            parent_ids = np.ascontiguousarray(parent_ids, dtype=np.uint32)
            build_flags = np.ascontiguousarray(build_flags, dtype=np.uint8)
            if len(parent_ids) != n_nodes or len(build_flags) != n_nodes:
                raise ValueError("histogram subtraction arrays must match node count")
            parent_pointer = _pointer(parent_ids, ctypes.c_uint32)
            build_pointer = _pointer(build_flags, ctypes.c_uint8)
        out_features = np.empty(n_nodes, dtype=np.uint32)
        out_bins = np.empty(n_nodes, dtype=np.uint32)
        out_defaults = np.empty(n_nodes, dtype=np.uint32)
        out_gains = np.empty(n_nodes, dtype=np.float32)
        out_left_gradients = np.empty(n_nodes, dtype=np.float32)
        out_left_hessians = np.empty(n_nodes, dtype=np.float32)
        out_left_counts = np.empty(n_nodes, dtype=np.uint32)
        out_valid = np.empty(n_nodes, dtype=np.uint32)
        self._backend._check(
            self._backend._library.mb_dataset_build_best_splits(
                self._handle,
                _pointer(features, ctypes.c_uint32),
                len(features),
                n_nodes,
                parent_pointer,
                build_pointer,
                _pointer(node_gradients, ctypes.c_float),
                _pointer(node_hessians, ctypes.c_float),
                _pointer(node_counts, ctypes.c_uint32),
                float(reg_lambda),
                float(reg_alpha),
                float(min_child_weight),
                float(gamma),
                _pointer(out_features, ctypes.c_uint32),
                _pointer(out_bins, ctypes.c_uint32),
                _pointer(out_defaults, ctypes.c_uint32),
                _pointer(out_gains, ctypes.c_float),
                _pointer(out_left_gradients, ctypes.c_float),
                _pointer(out_left_hessians, ctypes.c_float),
                _pointer(out_left_counts, ctypes.c_uint32),
                _pointer(out_valid, ctypes.c_uint32),
            )
        )
        return (
            out_features,
            out_bins,
            out_defaults,
            out_gains,
            out_left_gradients,
            out_left_hessians,
            out_left_counts,
            out_valid,
        )

    def predict_tree(self, arrays: tuple[np.ndarray, ...]) -> np.ndarray:
        split_features, split_bins, left, right, flags, leaves = arrays
        output = np.empty(self.n_rows, dtype=np.float32)
        n_nodes = len(split_features)
        self._backend._check(
            self._backend._library.mb_dataset_predict_tree(
                self._handle,
                n_nodes,
                _pointer(split_features, ctypes.c_uint32),
                _pointer(split_bins, ctypes.c_uint16),
                _pointer(left, ctypes.c_int32),
                _pointer(right, ctypes.c_int32),
                _pointer(flags, ctypes.c_uint32),
                _pointer(leaves, ctypes.c_float),
                _pointer(output, ctypes.c_float),
            )
        )
        return output

    def predict_ensemble(
        self, arrays: tuple[np.ndarray, ...], base_score: float
    ) -> np.ndarray:
        offsets, split_features, split_bins, left, right, flags, leaves = arrays
        output = np.empty(self.n_rows, dtype=np.float32)
        n_trees = len(offsets) - 1
        n_nodes = len(split_features)
        self._backend._check(
            self._backend._library.mb_dataset_predict_ensemble(
                self._handle,
                n_trees,
                n_nodes,
                _pointer(offsets, ctypes.c_uint32),
                _pointer(split_features, ctypes.c_uint32),
                _pointer(split_bins, ctypes.c_uint16),
                _pointer(left, ctypes.c_int32),
                _pointer(right, ctypes.c_int32),
                _pointer(flags, ctypes.c_uint32),
                _pointer(leaves, ctypes.c_float),
                float(base_score),
                _pointer(output, ctypes.c_float),
            )
        )
        return output

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._backend._library.mb_dataset_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def metal_is_available() -> bool:
    """Return whether this process can initialize the Apple Silicon Metal backend."""

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        backend = MetalBackend()
        backend.close()
        return True
    except (MetalBackendError, OSError):
        return False
