# Recorded ResNet18 validation baseline

Run ID: `resnet18-head_only-s42-20261214T104224Z`  
Executed source: [`039fb32`](https://github.com/LeeKarLi/melanoma-image-classification/tree/039fb32046fb9f295289c43a5eca60959f0a8099)

This is a new local run on the supplied course data, not a reproduction of the historical notebook runs. The input files passed [the data audit](../../../docs/DATA_AUDIT.md). The supplied [patient-level split method and seed 42](../../../docs/SPLIT_PROVENANCE.md) have been reconstructed with exact membership agreement. Upstream dataset identity and pre-split cohort selection remain unresolved.

## Protocol

ImageNet-initialized ResNet18, classifier head only, frozen backbone and BatchNorm statistics, seed 42, five epochs, batch size 32, Adam learning rate 1e-4 and the shared light augmentation protocol. Checkpoint selection uses maximum validation AP, retaining the earliest exact tie. All reported validation metrics come from the same selected checkpoint.

## Observed validation record

| Field | Value |
| --- | ---: |
| Selected epoch | 5 |
| Validation ROC-AUC | 0.758899 |
| Validation Average Precision | 0.130247 |
| Validation-selected threshold | 0.447462 |
| Sensitivity at that threshold | 0.931034 |
| Specificity at that threshold | 0.359741 |

AP means `average_precision_score`. This validation split has 1,266 images, including 29 positive annotations, from 85 patient identifiers. These estimates were used for checkpoint/threshold selection; they are not an independent test result, confidence interval or clinical validation. A single seed and this small positive count do not establish stability or a model ranking.

![Observed learning curves](learning_curves.png)

## Record checks

- Full epoch history, paired selection metrics, configuration and environment are retained.
- Checkpoint SHA-256 and run/data/code identity were checked on reload.
- Validation ranking metrics were recalculated after a separate reload and matched the saved report.
- Test scoring was not invoked. The nominal test split was evaluated historically and is not a newly untouched holdout.
- No raw images, CSV rows, patient-level predictions or trained weights are published here. The trained checkpoint remains local; its hash is in `selection.json`.

The [reproduction guide](../../../docs/REPRODUCIBILITY.md) describes a new run. Matching these numbers requires the documented input fingerprint, code, dependencies and execution settings. Historical EfficientNet checkpoint mismatches remain unresolved by this new baseline.
