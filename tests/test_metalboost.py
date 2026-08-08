from __future__ import annotations

import platform

import numpy as np
import pytest

from metalboost import MetalXGBClassifier, MetalXGBRegressor


def regression_data(rows: int = 900) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(41)
    X = rng.normal(size=(rows, 7)).astype(np.float32)
    X[::19, 3] = np.nan
    y = (
        1.8 * X[:, 0]
        - 0.7 * X[:, 1] ** 2
        + 0.9 * np.nan_to_num(X[:, 3], nan=1.2)
        + rng.normal(0, 0.08, rows)
    ).astype(np.float32)
    return X, y


def test_cpu_reference_regressor_learns_nonlinear_signal() -> None:
    X, y = regression_data()
    model = MetalXGBRegressor(
        n_estimators=35,
        max_depth=4,
        learning_rate=0.12,
        max_bin=64,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=7,
        device="cpu",
        verbosity=0,
    ).fit(X, y)
    prediction = model.predict(X)
    baseline_rmse = np.sqrt(np.mean((y - np.mean(y)) ** 2))
    model_rmse = np.sqrt(np.mean((y - prediction) ** 2))
    assert model_rmse < baseline_rmse * 0.3
    assert model.feature_importances_.shape == (X.shape[1],)
    assert np.isclose(model.feature_importances_.sum(), 1.0)
    assert model.get_booster().get_score(importance_type="gain")


def test_binary_classifier_probability_and_missing_value_routing() -> None:
    X, signal = regression_data()
    y = np.where(signal > np.median(signal), "up", "down")
    model = MetalXGBClassifier(
        n_estimators=30,
        max_depth=4,
        learning_rate=0.15,
        max_bin=64,
        device="cpu",
        verbosity=0,
    ).fit(X, y)
    probability = model.predict_proba(X)
    assert probability.shape == (len(X), 2)
    assert np.allclose(probability.sum(axis=1), 1.0)
    assert model.score(X, y) > 0.95
    assert set(model.predict(X)) == {"down", "up"}


def test_eval_history_and_early_stopping_are_xgboost_style() -> None:
    X, y = regression_data(700)
    model = MetalXGBRegressor(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.1,
        early_stopping_rounds=5,
        eval_metric="rmse",
        max_bin=32,
        device="cpu",
        verbosity=0,
    ).fit(X[:500], y[:500], eval_set=[(X[500:], y[500:])])
    history = model.evals_result()["validation_0"]["rmse"]
    assert history
    assert np.isfinite(history).all()
    assert model.best_iteration >= 0
    assert model.n_estimators_ == model.best_iteration + 1


def test_json_round_trip_preserves_predictions(tmp_path) -> None:
    X, y = regression_data(500)
    fitted = MetalXGBRegressor(
        n_estimators=12,
        max_depth=3,
        max_bin=32,
        device="cpu",
        verbosity=0,
    ).fit(X, y)
    path = tmp_path / "model.metalboost.json"
    fitted.save_model(path)
    restored = MetalXGBRegressor(device="cpu").load_model(path)
    assert np.array_equal(fitted.predict(X), restored.predict(X))


def test_classifier_json_round_trip_preserves_labels_and_probabilities(tmp_path) -> None:
    X, signal = regression_data(400)
    y = np.where(signal > np.median(signal), "positive", "negative")
    fitted = MetalXGBClassifier(
        n_estimators=10,
        max_depth=3,
        max_bin=32,
        device="cpu",
        verbosity=0,
    ).fit(X, y)
    path = tmp_path / "classifier.metalboost.json"
    fitted.save_model(path)
    restored = MetalXGBClassifier(device="cpu").load_model(path)
    assert np.array_equal(fitted.classes_, restored.classes_)
    assert np.array_equal(fitted.predict(X), restored.predict(X))
    assert np.array_equal(fitted.predict_proba(X), restored.predict_proba(X))


@pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="Metal parity requires Apple Silicon",
)
def test_metal_and_reference_backends_build_equivalent_models() -> None:
    X, y = regression_data(1200)
    parameters = dict(
        n_estimators=18,
        max_depth=4,
        learning_rate=0.1,
        max_bin=64,
        reg_lambda=1.5,
        random_state=17,
        verbosity=0,
    )
    reference = MetalXGBRegressor(device="cpu", **parameters).fit(X, y)
    accelerated = MetalXGBRegressor(device="metal", **parameters).fit(X, y)
    assert accelerated.backend_ == "metal"
    assert "Apple" in accelerated.device_name_
    assert len(reference.trees_) == len(accelerated.trees_)
    assert [len(tree.nodes) for tree in reference.trees_] == [
        len(tree.nodes) for tree in accelerated.trees_
    ]
    assert np.allclose(reference.predict(X), accelerated.predict(X), atol=2e-5)
