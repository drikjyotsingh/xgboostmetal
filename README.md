# MetalBoost: histogram gradient boosting on Apple Silicon

[![CI](https://github.com/drikjyotsingh/xgboostmetal/actions/workflows/ci.yml/badge.svg)](https://github.com/drikjyotsingh/xgboostmetal/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

> **Project status:** experimental research software. The implemented API is a
> useful XGBoost-style subset, not a drop-in replacement for every XGBoost
> feature or model format.

MetalBoost is a focused, native Metal implementation of the regularized
second-order histogram tree algorithm used by XGBoost. It gives Python users an
Apple GPU training and inference path without CUDA, PyTorch, or MLX.

It is intentionally a separate package, not a monkey-patch of the upstream
`xgboost` binary. Upstream XGBoost currently accepts `device="cuda"` for GPU
training and its macOS Apple Silicon wheels do not contain a GPU backend. A
separate estimator makes the compatibility boundary explicit while the Metal
implementation matures.

## Quick start

The only Python dependency is NumPy. Apple Command Line Tools are needed once
to compile the small Objective-C++ bridge; Metal shaders compile at runtime, so
full Xcode is not required.

```bash
git clone https://github.com/drikjyotsingh/xgboostmetal.git
cd xgboostmetal
python3 -m pip install .
```

```python
from metalboost import XGBRegressor

model = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method="hist",
    device="metal",
)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
prediction = model.predict(X_test)

print(model.device_name_)       # for example: Apple M4 Pro
print(model.feature_importances_)
```

For codebases that also import upstream XGBoost, use the unambiguous class
names `MetalXGBRegressor` and `MetalXGBClassifier`.

## Design

The training path is depth-wise and keeps the compact feature matrix resident
on the GPU:

1. A deterministic sampled quantile sketch finds at most `max_bin - 1`
   thresholds per feature.
2. A Metal kernel binary-searches those thresholds and writes a row-major
   `uint16` matrix. `65535` is reserved for missing values.
3. Each boosting round uploads one gradient and hessian vector into Apple
   unified memory.
4. One histogram dispatch covers every active node and selected feature in a
   depth. GPU atomics accumulate gradient, hessian, and count statistics.
5. Two Metal reductions select the best regularized split per feature and then
   per node. Only one compact split record per node returns to Python.
6. Row-to-node assignments are updated on the GPU. For every sibling pair, the
   smaller child histogram is built and the other is obtained by subtracting
   it from its parent histogram.
7. Batched inference quantizes on Metal and traverses the entire ensemble with
   one GPU thread per row.

This layout avoids a CUDA emulation layer, keeps feature storage at two bytes
per value, batches work by tree depth rather than node, and exploits Apple
Silicon's unified memory. Native code is compiled into
`~/Library/Caches/metalboost` by default; set `METALBOOST_CACHE_DIR` to choose a
different cache.

## API coverage

Implemented:

- dense NumPy arrays and pandas data frames;
- `reg:squarederror`, `reg:pseudohubererror`, and binary `binary:logistic`;
- missing-value default directions;
- `sample_weight`, `subsample`, and `colsample_bytree`;
- L1/L2 regularization, `gamma`, `min_child_weight`, and `max_delta_step`;
- evaluation sets, RMSE/MAE/log-loss/error/AUC/AUC-PR, and early stopping;
- `predict`, `predict_proba`, `feature_importances_`, a small
  `get_booster().get_score()` compatibility view, and JSON model persistence;
- a strict NumPy reference backend through `device="cpu"` for CI and parity
  testing.

Not yet implemented:

- multiclass, ranking, quantile, survival, or user-defined objectives;
- sparse/categorical matrices, external memory, or distributed training;
- monotone/interaction constraints, DART, SHAP, or training continuation;
- import/export of upstream XGBoost's model format;
- exact behavioral equivalence for every XGBoost parameter.

Unsupported parameters fail explicitly. This prevents a training script from
silently believing a constraint or objective was honored.

## Performance

Run the benchmark on the target Mac rather than relying on a portable speedup
claim:

```bash
PYTHONPATH=src python3 benchmarks/benchmark_metalboost.py \
  --rows 50000 --features 32 --estimators 100
```

On the development M4 Pro (16 GPU cores), the warm 50,000 × 32, 100-tree,
depth-6 benchmark produced approximately 0.77 seconds training and 0.0022
seconds inference. Upstream XGBoost 3.4's optimized CPU histogram path took
approximately 0.29 seconds and 0.0060 seconds respectively. In other words,
Metal inference was about 2.7× faster in this case, while Metal training was
still about 2.6× slower. Results depend strongly on rows, features, depth,
thermal state, and CPU thread count. The benchmark reports accuracy beside
timing because speed without comparable loss is not meaningful.

The first use also compiles and caches the native bridge. Pass `--cold-start`
to include that one-time cost.

## Development and community

Contributions are welcome through GitHub issues, discussions, and pull
requests. Start with [CONTRIBUTING.md](CONTRIBUTING.md), follow the
[Code of Conduct](CODE_OF_CONDUCT.md), and use the repository's private
vulnerability reporting channel for security issues.

For a development install:

```bash
python3 -m pip install -e ".[dev]"
pytest -q
```

Before migrating a production model, replay and forward-validate the different
quantile sketch and floating-point reduction order against the existing model.

## Learn Create ML

The [Create ML examples](CreateML-Examples/README.md) are a small, runnable
introduction to Apple's native training framework. They compare the main
tabular classification and regression algorithms, demonstrate collaborative
recommendation, and use real CSV datasets with clear licensing.

MetalBoost was created and is maintained by **Ikjyot Singh Kohli**. It is an
independent project and is not affiliated with or endorsed by the XGBoost
project or the DMLC.

## License

Apache License 2.0. See [LICENSE](LICENSE).
