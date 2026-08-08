#!/usr/bin/env python3
"""Repeatable local benchmark against upstream XGBoost's CPU histogram path."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from metalboost import MetalXGBRegressor, metal_is_available


def synthetic_regression(rows: int, features: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, features)).astype(np.float32)
    informative = min(12, features)
    coefficients = rng.normal(size=informative)
    y = X[:, :informative] @ coefficients
    if features > informative:
        y += 0.5 * X[:, informative] ** 2
    y += rng.normal(0, 0.1, rows)
    return X, y.astype(np.float32)


def measure(name: str, estimator, X: np.ndarray, y: np.ndarray) -> dict:
    started = time.perf_counter()
    estimator.fit(X, y)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    prediction = estimator.predict(X)
    predict_seconds = time.perf_counter() - started
    return {
        "backend": name,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "rows_per_second_fit": len(X) / fit_seconds,
        "rows_per_second_predict": len(X) / predict_seconds,
        "rmse": float(np.sqrt(np.mean((prediction - y) ** 2))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--max-bin", type=int, default=256)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--skip-upstream", action="store_true")
    parser.add_argument(
        "--cold-start",
        action="store_true",
        help="include the one-time native-library compilation in fit time",
    )
    args = parser.parse_args()
    if not args.cold_start and not metal_is_available():
        raise SystemExit("Apple Silicon Metal is unavailable")
    X, y = synthetic_regression(args.rows, args.features, args.seed)
    common = dict(
        n_estimators=args.estimators,
        max_depth=args.depth,
        learning_rate=0.1,
        max_bin=args.max_bin,
        random_state=args.seed,
        verbosity=0,
    )
    results = [
        measure(
            "metalboost-metal",
            MetalXGBRegressor(device="metal", **common),
            X,
            y,
        )
    ]
    if not args.skip_upstream:
        try:
            from xgboost import XGBRegressor
        except ImportError:
            pass
        else:
            results.append(
                measure(
                    "xgboost-cpu",
                    XGBRegressor(tree_method="hist", device="cpu", **common),
                    X,
                    y,
                )
            )
    print(json.dumps({"config": vars(args), "results": results}, indent=2))


if __name__ == "__main__":
    main()
