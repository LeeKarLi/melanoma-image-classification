# Three-model validation comparison

**ResNet18 recorded the highest validation AP (0.130247)** in this fixed seed-42, head-only comparison. The top-two absolute AP difference is 0.003872; its uncertainty is not quantified here. ROC-AUC and the high-sensitivity operating point are reported from each model's **same AP-selected checkpoint**. These are selection-conditioned validation observations from one recipe and seed.

## Selected-checkpoint results

| Model | AP-selected epoch | Validation AP | Paired validation ROC-AUC |
| --- | ---: | ---: | ---: |
| [ResNet18](recorded_runs/resnet18-head_only-s42-20261214T104224Z/README.md) | 5 | 0.130247 | 0.758899 |
| [EfficientNet-B0](recorded_runs/efficientnet_b0-head_only-s42-20261214T110645Z/README.md) | 5 | 0.126375 | 0.833914 |
| [DenseNet121](recorded_runs/densenet121-head_only-s42-20261214T110634Z/README.md) | 5 | 0.072585 | 0.669138 |

AP is `sklearn.metrics.average_precision_score`. Checkpoints maximise validation AP over exactly five epochs, retaining the earliest epoch on an exact tie. The ROC-AUC column is not a separate maximum over epochs. Full-precision values and artifact links are retained in [validation_comparison.json](validation_comparison.json) and [recorded_runs.csv](recorded_runs.csv).

![Recorded validation comparison](figures/validation_comparison.png)

## Findings

1. Primary AP: ResNet18 has the highest observed value under this common recipe. Absolute AP differences against the ResNet18 reference are DenseNet121: -0.057662; EfficientNet-B0: -0.003872. These are descriptive differences, without significance or stability claims.
2. Secondary paired ROC-AUC: EfficientNet-B0 has the highest observed paired ROC-AUC (0.833914). AP remains the declared primary comparison measure under the strong class imbalance.
3. At the shared validation sensitivity objective, EfficientNet-B0 has the fewest false positives (451 of 1,237 negatives). The table below preserves achieved sensitivity as well; a threshold's numerical size is not a calibration or model-quality ranking.
4. These records support a reproducible starting comparison for subsequent repeated-seed or separately justified tuning experiments. The fifth and final epoch is AP-selected for ResNet18, DenseNet121, EfficientNet-B0; this budget-boundary observation does not establish convergence. No architecture is established as universally superior, and the historical notebook claims are not retrospectively validated.

## Validation operating points

Thresholds are selected on validation data after reloading the AP-selected checkpoint: sensitivity at least 0.90, minimum false-positive rate, then highest threshold on a tie.

| Model | Threshold | Sensitivity | Specificity | FN / 29 | FP / 1,237 | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 0.447462 | 93.10% | 35.97% | 2 | 792 | 3.30% |
| DenseNet121 | 0.519717 | 93.10% | 29.10% | 2 | 877 | 2.99% |
| EfficientNet-B0 | 0.488519 | 93.10% | 63.54% | 2 | 451 | 5.65% |

There are 29 positive and 1,237 negative validation images. Counts are recovered from full-precision saved sensitivity/specificity and these exact denominators, after checking consistency with integer counts. With only 29 positives, sensitivity changes in discrete steps; the rule does not guarantee exactly 90.0%. Precision and false-positive burden must accompany a high-sensitivity claim.

## Shared protocol and verification

- Exact same split CSV hashes, referenced-image digest and dataset fingerprint: `8afe66ee6983c1b7c522a1e34d0e41e2960cc65db6a4e9839d6291f0ebfe4e5b`.
- Train: 5,598 images, 337 patient identifiers, 99 positive annotations. Validation: 1,266 images, 85 patient identifiers, 29 positive annotations (2.29%).
- Patient-level stratified split with seed 42, nominal patient fractions 64% / 16% / 20%; [membership reconstruction](../docs/SPLIT_PROVENANCE.md) matches the supplied CSVs exactly.
- Model seed 42, ImageNet initialisation, `head_only`, 224x224 input, batch 32, Adam learning rate 1e-4, five epochs, `light_v1` augmentation, training-label-weighted BCE and frozen backbone BatchNorm statistics.
- Full recorded configs match except architecture. Full data/provenance and recorded environments match the ResNet18 reference, including Python/package versions, CPU and four PyTorch threads.
- Identical shared package fingerprint: `295857b20a9775cc13fb33f4f006b1660539f053525089a9bb79f591fbdc5a46`. The reference used source commit `039fb32`; the new models used `49aee15`, whose training package is identical.
- Every run has five finite sequential epoch records, AP/ROC pairing checks and a verified checkpoint hash. A separate reload matched validation metrics and threshold records.
- No new test score, test curve or `test.json` was created. Raw images, label rows, patient predictions and model weights remain local.

## Interpretation limits

One split and one seed do not establish statistical significance, robustness or external performance. The same validation data selects checkpoints, thresholds and this comparison's ranking. Images are clustered within 85 patients, and there are only 29 positive validation images; image count is not an independent patient count. No confidence interval or clinical validation is claimed.

This is a **common-recipe configuration comparison**. Native classifier widths differ, and EfficientNet retains its classifier Dropout while the other new binary heads are linear. The same seed and augmentation policy do not guarantee identical augmentation draws across architectures, because model initialisation and dropout consume random state differently. The recipe is not a separately tuned optimum for each architecture.

The new jobs overlap on the same CPU, while the reference ran earlier. Runtime and efficiency are not compared. The nominal test split was evaluated historically; leaving it unscored in these runs does not make it newly untouched. Upstream dataset identity/terms and pre-split cohort selection remain unresolved in the [data audit](../docs/DATA_AUDIT.md).
