# Technical appendix

This page keeps execution details and evidence separate from the introductory [project README](../README.md). The main notebooks explain the work and read recorded aggregate results; they do not start training or score the test dataset.

## Three ways to read the project

| Purpose | ResNet18 | DenseNet121 | EfficientNet-B0 |
| --- | --- | --- | --- |
| Start with a short walkthrough | [ResNet18 guide](../ResNet18.ipynb) | [DenseNet121 guide](../DenseNet121.ipynb) | [EfficientNet-B0 guide](../EfficientNet-B0.ipynb) |
| Inspect the preserved coursework | [Original ResNet18 experiments](../notebooks/legacy/ResNet18.ipynb) | [Original DenseNet121 experiments](../notebooks/legacy/DenseNet121.ipynb) | [Original EfficientNet-B0 experiments](../notebooks/legacy/EfficientNet-B0.ipynb) |
| Run the later shared protocol | [Advanced ResNet18 rerun](../notebooks/appendix/ResNet18-run.ipynb) | [Advanced DenseNet121 rerun](../notebooks/appendix/DenseNet121-run.ipynb) | [Advanced EfficientNet-B0 rerun](../notebooks/appendix/EfficientNet-B0-run.ipynb) |

The legacy files preserve the previously output-cleared coursework notebooks. Their historical metric commentary remains available, with inconsistencies documented in the [metric audit](METRIC_AUDIT.md). The later shared implementation, reader guides and consistent baseline reruns were prepared with AI assistance. They should be distinguished from the account owner's original contribution to the university group project.

## Recorded results and interpretation

| Evidence | What it contains |
| --- | --- |
| [Three-model comparison](../experiments/VALIDATION_COMPARISON.md) | Full findings, operating points, matched recipe and limitations. |
| [Full-precision comparison JSON](../experiments/validation_comparison.json) | Selected-checkpoint values and verification summary. |
| [Recorded run index](../experiments/recorded_runs.csv) | Run IDs, selected epochs, metrics and fingerprints. |
| [ResNet18 run](../experiments/recorded_runs/resnet18-head_only-s42-20261214T104224Z/README.md) | Reference run records and learning curves. |
| [DenseNet121 run](../experiments/recorded_runs/densenet121-head_only-s42-20261214T110634Z/README.md) | Matching head-only run records and learning curves. |
| [EfficientNet-B0 run](../experiments/recorded_runs/efficientnet_b0-head_only-s42-20261214T110645Z/README.md) | Matching head-only run records and learning curves. |
| [Historical observation ledger](../experiments/historical_observations.csv) | Saved legacy observations, kept separate from the verified later runs. |

Each later run uses seed 42, ImageNet initialization, the same split, five epochs, batch size 32, Adam at `1e-4` and shared light augmentation. Only the classification head is trained; frozen backbone BatchNorm statistics stay fixed. This differs from the original recipes and does not reproduce their historical results.

Checkpoint selection uses validation AP, retaining the earliest exact tie. ROC-AUC is reported from that same selected checkpoint. The validation threshold targets sensitivity of at least 0.90, then minimises false-positive rate, with the highest threshold breaking a tie. Thresholds are selected using validation data only.

The comparison uses one seed and one validation split, not a separate tuned optimum for each architecture. EfficientNet retains native head Dropout, and model-specific random-state consumption means identical seeds do not guarantee identical augmentation draws. Concurrent CPU execution makes elapsed time unsuitable for a speed comparison. No cross-seed robustness, statistical significance or clinical usefulness is established. Selection at the final budgeted epoch does not establish convergence.

## Data and provenance

| Reference | What to check |
| --- | --- |
| [Data requirements](../data/README.md) | CSV schema, image naming and external input requirements. |
| [Supplied-data audit](DATA_AUDIT.md) | Aggregate counts, missing metadata, exact-byte checks and archive/CSV hashes. |
| [Split reconstruction](SPLIT_PROVENANCE.md) | Patient-level stratification, two seed-42 calls and exact membership checks. |

The actual course images and split CSVs were supplied locally and passed integrity checks. They are not distributed in this repository. Reading the main notebooks' recorded results does not require those private inputs. Running a new experiment does require matching images and all three split CSVs, with paths supplied in the ignored `configs/local.json`.

The observed split has no patient/image identifier overlaps or identical encoded image bytes across splits. Near duplicates were not tested. Fifty-two images not referenced by the CSVs are excluded. Diagnosis fields directly encode the target and are excluded from image-only predictors; they are unsuitable as future fusion predictors. Approximate-age variation and uneven anatomical-site missingness remain documented caveats.

The split-generation code and seed are now known. The exact upstream source/version, usage terms and pre-split cohort-selection code remain unresolved. Keep raw images, patient-level labels and predictions private rather than committing them with the code.

## Optional setup and reruns

Use the [full reproduction guide](REPRODUCIBILITY.md) for environment setup, local configuration, preflight and the experiment protocol. For training, choose an **advanced rerun notebook** from the table above rather than a main reading guide. Run from a fresh kernel in the repository root, using the environment associated with that kernel.

The tested CPU environment is documented in [requirements.txt](../requirements.txt) and the [complete environment freeze](../environments/smoke-macos-arm64-py314.txt). These are later execution records, not recovered historical training versions or evidence of CUDA validation. Initial model creation may download the architecture's ImageNet weights; project data is not downloaded automatically.

Shared code remains in [`melanoma/`](../melanoma/). New executions write to a unique ignored local run directory. Public evidence keeps aggregate histories, configuration, selection records and hashes; raw model checkpoints remain local. Keep original recorded runs unchanged when adding a new experiment.

## Software checks versus the test dataset

**Automated tests are software checks.** They use generated fixtures to check such things as label validation, patient separation, checkpoint selection and record consistency. Notebook validation checks structure, Python syntax and cleared outputs. These checks are described in [software validation](VALIDATION.md); their synthetic outputs are not study results.

**The test dataset is a separate data split.** It is required for input-integrity checks, but no new test predictions were calculated for the three recorded real-data baselines. The main reading guides do not train or evaluate it. Historical notebooks had already evaluated the nominal test split, so leaving it unscored now does not make it a newly untouched independent holdout.
