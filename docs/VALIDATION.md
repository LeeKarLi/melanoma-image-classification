# Software validation

These checks validate implementation and record handling. They do not reproduce the original dataset, verify historical performance or establish clinical usefulness.

## Checks performed

- **23 automated tests:** reject null labels, missing grouping columns, patient overlap, renamed identical image bytes across splits, altered inputs and in-memory edits. Preserve leading-zero IDs. Check AP-based selection with paired metrics, earliest exact ties, unique run IDs, checkpoint integrity, incomplete runs and one-time test reports. Exercise end-to-end fitting with a small generated fixture model and reject altered threshold/source records.
- **Real architecture checks:** initialize ResNet18, DenseNet121 and EfficientNet-B0 without pretrained weights, exercise forward/backward computation and check frozen BatchNorm behaviour. No project data is used.
- **Six notebook files:** schema validation, Python syntax checks and verification that outputs and execution counters are empty. Three preserved legacy notebooks match the pre-refactor sanitized source bytes.
- **Three notebook execution checks:** execute each new notebook's code cells in order with generated images/labels, one epoch, batch size two, non-pretrained weights and explicit synthetic test scoring. Temporary run artifacts are removed and notebook outputs are not saved. No figures or metric values from these fixtures are presented as study results.
- **Missing-input behaviour:** preflight stops with an explicit missing-config/input message instead of generating a result.

The reference software environment is macOS arm64, Python 3.14 and CPU. Direct dependencies are recorded in `requirements.txt`, with the complete installed package freeze in [`environments/smoke-macos-arm64-py314.txt`](../environments/smoke-macos-arm64-py314.txt). This is a new software-check environment, not a recovered original training environment. CUDA, pretrained-weight download and the real dataset are not validated by these checks.

## Run the checks

From the repository root, using the documented environment:

```bash
python -m unittest discover -s tests -v
python scripts/validate_notebooks.py
python scripts/smoke_notebooks.py
```

The generated-fixture helper is in `tests/fixtures.py`. Historical observations are separately sourced in [`experiments/historical_observations.csv`](../experiments/historical_observations.csv); they are not test fixtures and remain unreproduced.

## Supplied-data checks and subsequent run

The [data audit](DATA_AUDIT.md) documents the actual local inputs. A new [recorded ResNet18 baseline](../experiments/recorded_runs/resnet18-head_only-s42-20261214T104224Z/README.md) completed five epochs and was independently reloaded for matching validation metrics. These records are separate from the synthetic software checks above. Test scoring was not invoked.

## Completed three-model comparison

All three runs completed five epochs, matched the same full data/config/environment records (architecture excepted), passed checkpoint pairing/hash checks and reproduced validation ranking metrics on a separate reload. Validation thresholds were rechecked as well, including a fresh ResNet18 reference check. No new test scoring was invoked. See the [comparison](../experiments/VALIDATION_COMPARISON.md).
