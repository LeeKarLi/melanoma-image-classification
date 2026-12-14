# Melanoma Image Classification

An academic group project exploring transfer learning for melanoma image classification. This repository documents my contribution through experiments with ResNet18, DenseNet121 and EfficientNet-B0.

## My contribution

- Explore image data and class distribution.
- Prepare training, validation and test inputs.
- Apply image preprocessing and augmentation.
- Investigate class imbalance and train image-classification models.
- Compare evaluation approaches and interpret sensitivity and false-positive trade-offs.

The work forms part of a group project. These notebooks cover the image-model experiments, rather than a completed fusion-model study.

## Repository contents

| Notebook | Architecture |
| --- | --- |
| [ResNet18.ipynb](ResNet18.ipynb) | ResNet18 |
| [DenseNet121.ipynb](DenseNet121.ipynb) | DenseNet121 |
| [EfficientNet-B0.ipynb](EfficientNet-B0.ipynb) | EfficientNet-B0 |

**Tools:** Python, pandas, NumPy, Matplotlib, PyTorch, torchvision, scikit-learn and Google Colab.

## Evaluation and current status

The notebooks explore ROC-AUC, average precision and classification thresholds under class imbalance. They contain exploratory runs and historical commentary that require reconciliation under a consistent experiment and checkpoint-selection process.

No final model winner is claimed. Narrative metric summaries inside the notebooks are provisional and should not be treated as a verified comparison. A clean rerun with consistent data splits, selection rules and recorded environments is required before publishing final results.

Saved notebook outputs and Colab provenance metadata have been cleared from the current version to minimise unnecessary exposure of dataset images, patient-level rows and workspace identifiers. Code and analytical commentary are retained. Earlier commits still contain the historical outputs.

## Data and reproduction prerequisites

The notebooks were written for Google Colab and mount Google Drive. They expect external inputs that are not included here:

- `sample_images.zip` within the course-specific Drive workspace.
- `train_labels.csv`, `val_labels.csv` and `test_labels.csv` within a `splits(FINAL)` directory.
- Local path adjustments, including an additional nested image directory in the ResNet notebook.

The repository does not yet include data-acquisition instructions, split-generation code or a tested dependency lock. Data access and publication rights must be confirmed before reuse. Exact dependency versions should be captured from a successful execution environment, rather than inferred.

## Next validation steps

1. Record the dataset source, usage terms, label schema and documented data-access process.
2. Make input paths configurable and document split generation.
3. Verify image and patient separation across all splits and models.
4. Use one documented validation criterion for checkpoint selection and report metrics from that checkpoint.
5. Reconcile narrative summaries with a clean run and retain aggregate, reproducible results.
6. Confirm course and group publication permissions before wider promotion.

## Scope

This is exploratory academic work with no clinical validation. Group attribution and data rights should be preserved when extending or presenting the project.
