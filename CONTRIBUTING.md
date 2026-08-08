# Contributing to MetalBoost

Thank you for helping make GPU gradient boosting available to Apple Silicon
users. Bug reports, benchmarks, documentation, tests, and implementation work
are all welcome.

## Before opening an issue

- Search existing issues and discussions first.
- Include the Mac model, macOS version, Python version, dataset shape, and the
  smallest reproducer you can share.
- For performance reports, include both accuracy and timing. Run the benchmark
  more than once so one-time compilation is not mistaken for steady-state
  performance.
- Report security problems privately as described in [SECURITY.md](SECURITY.md).

## Development setup

```bash
git clone https://github.com/drikjyotsingh/xgboostmetal.git
cd xgboostmetal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
```

The NumPy backend runs on Linux, macOS, and CI using `device="cpu"`. Metal tests
run when the test host is an arm64 Mac. Building the native bridge requires
Apple Command Line Tools but not the full Xcode application.

## Pull requests

1. Fork the repository and create a focused branch.
2. Add or update tests for behavioral changes.
3. Run `pytest -q` and, for native changes, compile and exercise the Metal path
   on Apple Silicon.
4. Update the README when API coverage, performance, or limitations change.
5. Open a pull request explaining the motivation, implementation, validation,
   and compatibility impact.

Keep changes narrow enough to review. Avoid drive-by formatting mixed with a
behavioral change. New XGBoost parameters must either be implemented and tested
or rejected explicitly; silently ignoring a parameter is not acceptable.

## Benchmark changes

Use the included benchmark for comparable before/after results:

```bash
PYTHONPATH=src python benchmarks/benchmark_metalboost.py \
  --rows 50000 --features 32 --estimators 100
```

Report hardware, thermal conditions where relevant, package versions, full
configuration, training time, inference time, and RMSE.

## Licensing

By contributing, you agree that your contribution is licensed under the
repository's Apache License 2.0.
