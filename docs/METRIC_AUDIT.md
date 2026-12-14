# Historical metric audit

The previous model-winner claims are withdrawn. The available record does not establish a final winner across architectures. This audit documents historical evidence and reporting corrections; it does not reproduce any training or establish clinical usefulness.

## Evidence and provenance

Sources are the original output-bearing notebooks at commit `c2fdccd647d38e8d603c01dc857491c81290df77`:

- [DenseNet121](https://github.com/LeeKarLi/melanoma-image-classification/blob/c2fdccd647d38e8d603c01dc857491c81290df77/DenseNet121.ipynb)
- [ResNet18](https://github.com/LeeKarLi/melanoma-image-classification/blob/c2fdccd647d38e8d603c01dc857491c81290df77/ResNet18.ipynb)
- [EfficientNet-B0](https://github.com/LeeKarLi/melanoma-image-classification/blob/c2fdccd647d38e8d603c01dc857491c81290df77/EfficientNet-B0.ipynb)

Every cell reference below is **zero-based in that original commit**, including Markdown cells. Current top-level notebooks use the new run protocol; their cell positions differ. The original notebook sources and narratives are preserved under `notebooks/legacy/` from the [sanitized baseline `bfeb89c`](https://github.com/LeeKarLi/melanoma-image-classification/tree/bfeb89c1868c6f3f67d821bb27e6d194125371f5). Saved outputs and private runtime metadata were cleared at that baseline. Legacy narrative statements are historical records, superseded by this audit.

The [aggregate observation ledger](../experiments/historical_observations.csv) separates:

- **Saved output:** numbers displayed in historical stream logs or aggregate tables, with their displayed precision. They have not been recalculated from predictions or reproduced.
- **Narrative claim:** a number stated only in Markdown, without matching saved output. Such claims are discussed below and are not entered as observed metrics.
- **Missing output:** an explicit ledger row with blank numeric fields. Blank means unavailable, never zero.

The ledger has no patient records, image identifiers, images, or new experimental results. A source commit and cell identify a snapshot; they do not prove a coherent run, recover trained weights, or establish how often the test set was inspected.

## Metric definition and selection

The original code calls `sklearn.metrics.average_precision_score`. The precise label is **average precision (AP)**. It weights precision by increases in recall and differs from trapezoidal precision-recall area, which interpolates between points. Historical labels such as `PR-AUC` and `pr_auc` are interpreted as AP here; this is a naming correction, not a conversion or recomputation. See the [official scikit-learn definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

A maximum ROC-AUC and a maximum AP can occur at different epochs. Pairing their independent maxima in one model row can imply a checkpoint that never existed. Retrospective selections below use the largest **displayed** validation AP, then the earliest displayed tie, and take ROC-AUC from that same epoch. Rounding can conceal differences, so this does not recover a full-precision historical selection decision.

## DenseNet121 corrections

Original cells 8, 11 and 14 contain three unseeded exploratory loops. Cell 8 has one saved epoch (validation ROC-AUC 0.805; AP 0.125), followed by `KeyboardInterrupt`. The baseline values 0.842 / 0.151 in cell 9 are therefore unsupported by that saved log. Cells 11 and 14 have no saved epoch outputs. Their later claims in cells 12, 15 and 17 remain unverified narrative values. Cell 12 quotes ROC-AUC 0.894 / AP 0.206 at epoch 4, then ROC-AUC 0.900 / AP 0.185 at epoch 5; cell 17 combines the independent maxima 0.900 / 0.206. Cell 15 claims 0.931 / 0.282 at epoch 3. They are excluded from observed comparisons.

Cells 23, 25 and 27 have five saved seeded epoch logs each. The following is a provenance reconciliation within DenseNet, not a verified performance table or an architecture ranking:

| Historical log | Original cell | Retrospective AP-selected epoch | Paired validation ROC-AUC | Validation AP |
|---|---:|---:|---:|---:|
| Seeded baseline | 23 | 5 | 0.866 | 0.181 |
| Seeded partial fine-tuning | 25 | 2 | 0.913 | 0.218 |
| Seeded fine-tuning with stronger augmentation | 27 | 4 | 0.910 | 0.236 |

Cell 28 calls 0.913 the highest ROC-AUC, although cell 25 logs 0.925 at epoch 3 with AP 0.196. In cell 27, the largest logged ROC-AUC is 0.914 at epoch 3; the AP-selected epoch 4 has ROC-AUC 0.910. The table in cell 28 uses AP-selected pairs without explaining that distinction. The hard-coded chart in cell 39 repeats these numbers rather than deriving them from histories.

The final loop in cells 31–34 repeats the stronger-augmentation configuration and loads an epoch-4 state held only in memory. Its saved epoch values match cell 27. No persisted checkpoint or run manifest is available to establish an independent execution. Cell 36 displays test ROC-AUC 0.869 and AP 0.101; these are historical aggregate outputs only. The code does not establish the narrative assertion that test evaluation occurred exactly once.

The cross-model tables and winner language in cells 19 and 29 mix unmatched configurations and incomplete evidence. They are withdrawn without a replacement ranking.

## ResNet18 corrections

Cells 9, 12, 15 and 18 contain four unseeded, five-epoch saved logs. The original loops do not save selected checkpoints.

- Cell 8 describes baseline AP as approximately 0.13, but cell 9 peaks at displayed AP 0.108 (epoch 2, paired ROC-AUC 0.848).
- Cell 15's partial-fine-tuning log reaches its largest displayed ROC-AUC, 0.880, at epoch 3 with AP 0.142. Its largest displayed AP is instead 0.240 at epoch 5, paired with ROC-AUC 0.841. Cells 20–21 incorrectly treat 0.142 as its best AP.
- Cell 18's stronger-augmentation log reaches AP 0.213 at epoch 4, paired with ROC-AUC 0.850. Cell 21's claim that this is the highest AP across the experiments conflicts with the 0.240 in cell 15.
- Cell 12's lighter-augmentation log prints AP 0.094 at both epochs 3 and 4, paired with ROC-AUC 0.823 and 0.831 respectively. An earliest-tie selection from rounded logs would pick epoch 3; the hidden full-precision values and a selected checkpoint are unavailable.

These corrections identify inconsistencies in the record. They do not establish a reproducible best ResNet configuration.

## EfficientNet-B0 run mismatch

Cell 20's saved training log and selection summary identify **epoch 3**, validation AP **0.2524** (ROC-AUC displayed as 0.831). Cell 25 instead prints a loaded **epoch 4** checkpoint with AP **0.2897284321776946** and ROC-AUC **0.8196415131157138**. The source reuses one checkpoint filename and does not bind it to a run ID, configuration or data hash. The saved snapshots cannot be reconciled as one demonstrated run.

Cell 27 prints a validation-selected threshold of 0.362618. Cell 29's aggregate test snapshot reports epoch 4, ROC-AUC 0.858902, AP 0.103641, sensitivity 0.967742 and specificity 0.464997, with 30 true positives, 1 false negative, 1,047 false positives and 910 true negatives. These are preserved as an **unreconciled output snapshot**, not verified model performance. The high sensitivity must not be quoted without the false-positive burden and the provenance limitation.

Cell 31 rounds the checkpoint snapshot to AP 0.290 at epoch 4 and describes the test result. Its assertion that this is the training run's highest validation AP conflicts with cell 20's selected epoch. Recovering the matching checkpoint, training history and environment is required to resolve the discrepancy; editing prose cannot resolve it.

## New runs and remaining limits

The revised protocol selects the maximum finite validation AP, retains the earliest exact tie, and reports ROC-AUC from the selected epoch. Each new run has a unique directory; checkpoint hashes are bound to the run ID, configuration and data fingerprint. Threshold selection uses validation data only; held-out test evaluation requires explicit opt-in. Frozen BatchNorm modules remain in evaluation mode during training, a documented change from the original whole-model `train()` behavior.

New configuration, checkpoint and metric records belong to **new runs**. They must not be presented as historical reproduction. The original images, split CSVs, data source/licence, publication clearance and complete execution environment remain external requirements. No training or held-out evaluation on the original dataset was performed. Software checks use generated fixtures only.

## Subsequent local baseline

A new [validation-only ResNet18 run](../experiments/recorded_runs/resnet18-head_only-s42-20261214T104224Z/README.md) is recorded on the supplied course data. It uses the shared protocol and its own run identity; it does not resolve the provenance of the historical results above. No new test scoring was performed.

## New common-recipe comparison

The [three-model validation comparison](../experiments/VALIDATION_COMPARISON.md) now records completed seed-42 head-only runs with one coherent selection policy and run-bound artifacts. It is separate from the historical snapshots audited above and does not retroactively establish their provenance. No new test score is created.
