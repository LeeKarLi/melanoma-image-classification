# Software validation

These checks validate implementation and record handling. They do not reproduce the original dataset, verify historical performance or establish clinical usefulness.

## Check coverage

- **23 automated tests:** reject null labels, missing grouping columns, patient overlap, renamed identical image bytes across splits, altered inputs and in-memory edits. Preserve leading-zero IDs. Check AP-based selection with paired metrics, earliest exact ties, unique run IDs, checkpoint integrity, incomplete runs and one-time test reports. Exercise end-to-end fitting with a small generated fixture model and reject altered threshold/source records.
- **Real architecture checks:** initialize ResNet18, DenseNet121 and EfficientNet-B0 without pretrained weights, exercise forward/backward computation and check frozen BatchNorm behaviour. No project data is used.
- **Nine notebook files:** schema validation, Python syntax checks and verification that outputs and execution counters are empty. These comprise three root reading guides, three optional appendix rerun notebooks and three preserved legacy notebooks. The legacy notebooks retain their pre-refactor sanitised source bytes.
- **Three reading-guide execution checks:** `scripts/check_reading_guides.py` executes the root notebooks on a minimal copy containing only the guides and public result records. Private images/labels, local configuration and the model package are absent. The guides load saved results without fitting a model or scoring validation/test predictions.
- **Three advanced-notebook smoke checks:** `scripts/smoke_notebooks.py` executes the optional `notebooks/appendix/*-run.ipynb` code paths with generated images/labels, one epoch, batch size two and non-pretrained weights. Evaluation is validation-only; no test scoring is invoked. Temporary run artifacts are removed and notebook outputs are not saved. No fixture figures or scores are presented as study results.
- **Missing-input behaviour:** preflight stops with an explicit missing-config/input message instead of generating a result.

The reference software environment is macOS arm64, Python 3.14 and CPU. Direct dependencies are recorded in `requirements.txt`, with the complete installed package freeze in [`environments/smoke-macos-arm64-py314.txt`](../environments/smoke-macos-arm64-py314.txt). This is a new software-check environment, not a recovered original training environment. CUDA, pretrained-weight download and the real dataset are not validated by these checks.

## Run the checks

From the repository root, using the documented environment:

```bash
python -m unittest discover -s tests -v
python scripts/validate_notebooks.py
python scripts/check_reading_guides.py
python scripts/smoke_notebooks.py
```

The generated-fixture helper is in `tests/fixtures.py`. Historical observations are separately sourced in [`experiments/historical_observations.csv`](../experiments/historical_observations.csv); they are not test fixtures and remain unreproduced.

## Software checks are separate from the test dataset

Automated tests and generated-fixture smoke checks verify software behaviour; they are not evaluations of the study's test dataset. The model package still exposes a separate `evaluate_test` API, whose record-handling behaviour is covered by software tests. The current reading guides and advanced rerun notebooks do not invoke that API. No test predictions were calculated for the three recorded real-data baselines.

## Supplied-data checks and subsequent run

The [data audit](DATA_AUDIT.md) documents the actual local inputs. A new [recorded ResNet18 baseline](../experiments/recorded_runs/resnet18-head_only-s42-20261214T104224Z/README.md) completed five epochs and was independently reloaded for matching validation metrics. These records are separate from the synthetic software checks above. Test scoring was not invoked.

## Completed three-model comparison

All three runs completed five epochs, matched the same full data/config/environment records (architecture excepted), passed checkpoint pairing/hash checks and reproduced validation ranking metrics on a separate reload. Validation thresholds were rechecked as well, including a fresh ResNet18 reference check. No new test scoring was invoked. See the [comparison](../experiments/VALIDATION_COMPARISON.md).
