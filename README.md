# Melanoma Image Classification

An academic group project exploring transfer learning for melanoma image classification. My contribution covers image preparation, class-imbalance investigation and experiments with ResNet18, DenseNet121 and EfficientNet-B0.

**Project status:** the experiment workflow has been reorganised and software-checked. Original-data training and final model comparison remain blocked by missing external inputs. No final model winner is claimed.

## Start here

| Entry point | Purpose |
| --- | --- |
| [Metric audit](docs/METRIC_AUDIT.md) | Exact historical inconsistencies, evidence sources and withdrawn claims |
| [Data requirements](data/README.md) | Files, schema and provenance still required |
| [Reproduction guide](docs/REPRODUCIBILITY.md) | Setup, configuration, protocol and run artifacts |
| [Historical observation ledger](experiments/historical_observations.csv) | Aggregate saved observations, explicitly not reproduced results |

## Recorded experiment notebooks

| Architecture | Notebook |
| --- | --- |
| ResNet18 | [ResNet18.ipynb](ResNet18.ipynb) |
| DenseNet121 | [DenseNet121.ipynb](DenseNet121.ipynb) |
| EfficientNet-B0 | [EfficientNet-B0.ipynb](EfficientNet-B0.ipynb) |

Each notebook follows the same sequence: environment, configuration, input preflight, aggregate class review, training, checkpoint selection, optional test evaluation and interpretation. Shared code lives in [`melanoma/`](melanoma/).

The original output-cleared notebooks are preserved in [`notebooks/legacy/`](notebooks/legacy/). Their historical narratives are superseded by the metric audit. The new workflow is a fresh protocol, not an exact replay of those experiments.

## What changed

- Name `average_precision_score` results **Average Precision (AP)**, avoiding ambiguity with trapezoidal precision-recall area.
- Select checkpoints by validation AP and report ROC-AUC from the same epoch; retain the earliest exact AP tie.
- Bind configuration, input fingerprints, epoch history and checkpoint hashes to a unique run ID.
- Check image/patient separation, identical image bytes across splits, label validity and readable inputs before training.
- Keep frozen BatchNorm statistics fixed; document this and other differences from the original recipes.
- Choose the decision threshold using validation data only. Held-out test scoring requires explicit opt-in and produces one aggregate report per run.

## Reproduce a new run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp configs/local.example.json configs/local.json
# Set your private input paths in configs/local.json.
python scripts/check_data.py --config configs/local.json
python -m unittest discover -s tests
python scripts/validate_notebooks.py
jupyter lab
```

Run a top-level notebook from a fresh kernel using this environment, with the repository root as the working directory. Input images must already be extracted. The workflow does not mount Drive or download project data automatically.

**Missing for real-data runs:** the matching images, `train_labels.csv`, `val_labels.csv`, `test_labels.csv`, dataset source/version/usage terms, and the split-generation policy. To reconcile old results, matching original logs and any retained checkpoint/environment artifacts are also needed. See the [full checklist](data/README.md).

## Validation and limits

Implementation checks use generated fixtures and non-pretrained model smoke tests. They check software behaviour, notebook validity and record consistency; they do not establish melanoma performance or reproduce historical results. The recorded reference environment is macOS arm64 / Python 3.14 / CPU; original training and CUDA environments remain unknown.

The notebooks support academic experimentation with no clinical validation. Group attribution and dataset/course publication rights must be preserved. Generated runs, private labels and raw images are ignored by Git. Historical public commits still contain earlier saved outputs; this refactor does not rewrite history.
