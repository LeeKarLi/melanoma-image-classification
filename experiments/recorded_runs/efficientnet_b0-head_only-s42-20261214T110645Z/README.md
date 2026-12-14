# Recorded EfficientNet-B0 validation baseline

Run ID: `efficientnet_b0-head_only-s42-20261214T110645Z`  
Executed source: [`49aee15`](https://github.com/LeeKarLi/melanoma-image-classification/tree/49aee15cfaa05e7b6e46ad013fc16b6fdbb36ac5)

New ImageNet-initialised, head-only run on the supplied course data. It matches the ResNet18 reference recipe: seed 42, five epochs, batch 32, Adam learning rate 1e-4, 224x224 inputs, shared light augmentation and frozen backbone BatchNorm statistics. Checkpoint selection maximises validation AP, retaining the earliest exact tie. Native classifier details remain architecture-specific.

| Selected-checkpoint validation field | Value |
| --- | ---: |
| Epoch | 5 |
| Average Precision | 0.126375 |
| Paired ROC-AUC | 0.833914 |
| Validation-selected threshold | 0.488519 |
| Sensitivity | 0.931034 |
| Specificity | 0.635408 |
| False positives among 1,237 negatives | 451 |
| False negatives among 29 positives | 2 |

![Recorded learning curves](learning_curves.png)

Checkpoint bytes, run/data/config identity and paired metrics passed checks. A separate reload reproduced validation AP, ROC-AUC and the threshold record. Aggregate confusion counts are derived from the full-precision stored operating point and exact validation class totals, with integer-consistency checks.

No test score was calculated. These are selection-conditioned measurements from one seed and 85 validation patient groups; they do not establish clinical performance, statistical significance or a universally superior architecture. The [three-model comparison](../../VALIDATION_COMPARISON.md) describes scope and limitations.

Raw images, label rows, patient-level predictions and trained weights remain local. Public records include configuration, input/code fingerprints, epoch history and checkpoint hash. The [split provenance](../../../docs/SPLIT_PROVENANCE.md) records patient-level stratification with seed 42; upstream source/version and pre-split cohort selection remain unresolved.
