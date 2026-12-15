# Reproducibility

This repository separates the original academic experiments from a new, shared experiment workflow. The workflow improves configuration, data checks and record keeping. Three local [validation baselines](../experiments/VALIDATION_COMPARISON.md) are now recorded on the supplied course data using the shared recipe. It does not reproduce the historical runs or establish independent test performance.

**External inputs:** matching images and three private split CSVs are required but not distributed here. A supplied local copy has passed preflight. The patient-level split procedure and seed 42 are documented in [split provenance](SPLIT_PROVENANCE.md); upstream dataset source/version, usage terms and cohort selection remain unresolved. Reconciling an old claim additionally requires the original logs, available checkpoints/evaluation files and original environment records.

## What is available

- The three top-level notebooks are read-only guides. They load public saved results and explain the question, method, findings and limitations without training, private data or local configuration.
- Three optional execution notebooks in [`notebooks/appendix/`](../notebooks/appendix/) run the later shared protocol: [ResNet18](../notebooks/appendix/ResNet18-run.ipynb), [DenseNet121](../notebooks/appendix/DenseNet121-run.ipynb) and [EfficientNet-B0](../notebooks/appendix/EfficientNet-B0-run.ipynb). They fit on training data and select/evaluate on validation data; they do not score the test dataset.
- `melanoma/data.py`, `melanoma/training.py` and `melanoma/tracking.py` provide shared implementation.
- [`notebooks/legacy/`](../notebooks/legacy/) preserves the previously sanitised notebooks without further changes. These retain the original code and historical narrative; their cleared outputs are not a recovered experiment archive.
- Data, original trained checkpoints and original environment records are not included.

The original notebooks relied on Google Drive, external split CSVs and different image-directory layouts. ResNet18 did not extract its images. DenseNet121 retained its selected model only in memory. EfficientNet-B0 saved a checkpoint to Drive, but the checkpoint and matching run records are absent from this repository. Historical metric summaries remain unverified.

## Read the saved results

Start with a top-level reading guide: [ResNet18](../ResNet18.ipynb), [DenseNet121](../DenseNet121.ipynb) or [EfficientNet-B0](../EfficientNet-B0.ipynb). GitHub can display the notebook text, while an appropriate Jupyter environment with pandas and IPython can execute the small result-reading cells. Those cells use only public recorded JSON/CSV files. They do not import the model package, mount Drive, read private inputs or create a new experiment.

There are nine notebooks in total: three reading guides, three preserved legacy notebooks and three advanced rerun notebooks. The [technical appendix](APPENDIX.md) indexes all three routes.

## Inputs for an optional rerun

See the [data contract](../data/README.md) for schema and validation details.

- The original image files, or `sample_images.zip` extracted into a private local directory.
- `train_labels.csv`, `val_labels.csv` and `test_labels.csv` for the intended experiment.
- The dataset source, version, usage terms and access instructions.
- The exact split CSV versions. Their supplied generation method and seed are now documented; upstream cohort-selection code is still unavailable.

All three split files must contain `image_name`, `patient_id` and `target`. The common workflow requires complete binary targets, both classes in each split, unique image IDs, no image or patient overlap across splits, and no identical image bytes assigned to different splits. This strengthens the checks in the original ResNet18 and DenseNet121 notebooks.

The repository does not yet identify a downloadable upstream dataset. It now supplies a read-only reconstruction of the provided patient-level split procedure. Supplying data with a similar name does not establish that it matches the historical experiments.

## Set up an optional rerun environment

Run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp configs/local.example.json configs/local.json
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Edit the ignored `configs/local.json` to set:

| Key | Meaning |
| --- | --- |
| `image_root` | Directory containing the extracted images, including any nested folders. |
| `train_csv` | Path to `train_labels.csv`. |
| `validation_csv` | Path to `val_labels.csv`. |
| `test_csv` | Path to `test_labels.csv`. |
| `run_root` | Private output directory for generated run records and checkpoints. |

The local configuration accepts exactly these five path keys; experiment settings belong in the notebook's `ExperimentConfig`, not this file. Relative paths resolve against the repository root. Absolute paths can point to data outside the checkout. The shared workflow reads extracted images; extract the archive before running preflight. It does not require the original course-specific Drive directory structure.

Run preflight and the implementation checks:

```bash
python scripts/check_data.py --config configs/local.json
python -m unittest discover -s tests
python scripts/validate_notebooks.py
jupyter lab
```

Preflight checks the supplied data contract, fully decodes referenced images as RGB and rejects exact byte duplicates across splits. The test suite checks implementation behaviour. `validate_notebooks.py` checks notebook schema, Python syntax and cleared outputs without executing cells. These checks do not reproduce the original study or validate a model on medical data.

Open the relevant `notebooks/appendix/<Model>-run.ipynb` using the same Python environment as its kernel. Run it from a fresh kernel, in order, with the repository root as the working directory. The top-level notebooks read saved results; they are not training entry points. The advanced notebooks stop after selected-checkpoint validation and interpretation.

### Google Colab

Clone or upload this repository into the Colab runtime, change the working directory to the checkout, and install its requirements. Mount your own Drive only if your inputs are stored there. For a new run, create `configs/local.json` with the corresponding paths, then run the same preflight and advanced appendix notebook sequence. The new shared workflow does not automatically mount Drive or search personal folders.

### Compute and pretrained weights

The models use torchvision's `IMAGENET1K_V1` initialization weights for ResNet18, DenseNet121 and EfficientNet-B0. The first model initialization may download these weights unless they are already cached. They are pretrained initialization weights, not checkpoints trained by this project.

A compatible PyTorch/torchvision installation and the imported Python packages are required. Use an appropriate CPU or CUDA build for the execution environment. No original Python, package or CUDA versions have been inferred. Capture actual versions from a successful run; a dependency list alone is not a validated environment lock.

The direct dependency pins in `requirements.txt` correspond to the local macOS arm64, Python 3.14 CPU smoke environment. Its full package freeze is recorded in [`environments/smoke-macos-arm64-py314.txt`](../environments/smoke-macos-arm64-py314.txt). This is an implementation-check environment, not the recovered historical training environment or evidence of real-data training or GPU validation.

GPU acceleration can shorten training, but no minimum GPU memory or runtime has been established. Record any change to batch size, hardware or device as part of the experiment configuration.

## Shared protocol for new runs

The optional advanced rerun notebooks use a common starting configuration:

| Setting | Default |
| --- | --- |
| Random seed | `42` |
| Input size | `224 × 224` |
| Batch size | `32` |
| Training epochs | `5` |
| Optimizer | Adam |
| Learning rate | `1e-4` |
| Initialization | Architecture-specific ImageNet pretrained weights |
| Augmentation | Resize to 224 × 224, horizontal/vertical flips, rotation up to 20°, and colour jitter with brightness/contrast/saturation `0.1` and hue `0.05`; deterministic evaluation transforms |
| Trainable scope | `head_only`; `last_block` is an explicit alternative |
| Checkpoint selection | Highest validation average precision; earliest epoch retained on an exact tie |
| Validation threshold objective | Sensitivity of at least `0.90`, then minimum false-positive rate; highest threshold breaks a tie |
| Held-out test prediction scoring | Not invoked by the reading guides or advanced rerun notebooks |

Trainable scopes are explicit and architecture-specific:

| Architecture | `head_only` | `last_block` |
| --- | --- | --- |
| ResNet18 | `fc` | `layer4` and `fc` |
| DenseNet121 | `classifier` | `features.denseblock4`, `features.norm5` and `classifier` |
| EfficientNet-B0 | `classifier` | `features[-2:]` and `classifier` |

The alternative scopes do not contain equal numbers of parameters, so changing scope is a separate experimental choice.

Frozen BatchNorm layers remain in evaluation mode during training. This differs from the original notebooks, which could update their running statistics despite frozen parameters. The common augmentation, learning rate, trainable-layer policy and record keeping also change the original experiment setup. New runs are fresh experiments, not exact replays of the original results.

Average precision means `sklearn.metrics.average_precision_score`. It is reported as **AP**, rather than implying a trapezoidal area calculation under the precision-recall curve. Checkpoint summaries pair ROC-AUC and AP from the same selected epoch; they do not combine independent metric maxima.

After AP-based checkpoint selection, choose a threshold on validation data only: reach the configured sensitivity target (`0.90` by default), minimise the false-positive rate, and choose the highest threshold if candidates tie. Record `target_sensitivity` with the run configuration. This follows the original EfficientNet experimental rule; it is not a clinically validated decision policy and does not guarantee the same sensitivity on test data.

Keep the test set out of architecture, epoch and threshold selection. No notebook in the current reading/rerun routes invokes test prediction scoring. All three private split CSVs are still required for input-integrity checks. The package retains a separate `evaluate_test` API, but it is not part of these notebook workflows or the three recorded validation baselines. The nominal test split was evaluated historically; it is not a newly untouched holdout.

## Run records

Each run writes to a unique directory under `run_root`, conventionally `runs/<run_id>/`. An existing run directory must not be overwritten.

| Artifact | Purpose |
| --- | --- |
| `run.json` | Run identity, protocol version, configuration, dataset fingerprint, shared-source hash, execution environment and training status. |
| `history.csv` | Epoch-level training and validation metrics. |
| `best.pt` | Selected model checkpoint. |
| `selection.json` | Selected epoch and selection record. |
| `validation.json` | Aggregate evaluation of the selected checkpoint on validation data. |
| `test.json` | Separate test-API artifact; not created by the current reading guides, advanced rerun notebooks or recorded real-data baselines. |

Keep each checkpoint with its matching configuration and history. Preflight fingerprints the exact split CSV bytes and all referenced image bytes. Input files and in-memory split tables are revalidated before fitting or loading a selected model; each image's bytes are checked again when loaded. Dataset objects copy their input tables and lookup records.

Checkpoint selection records a SHA-256 digest. Reloading checks the run identity, data fingerprint, selected epoch, paired metrics and shared package source hash. Use the recorded source revision when reopening a run. The separate test API, if called outside these notebook routes, recomputes the threshold from the selected checkpoint's validation predictions and checks its stored record. That API writes one report and rejects an existing `test.json`.

Run records are aggregate experiment evidence; they do not require publishing patient-level predictions or dataset images. Keep private inputs, local configuration and generated runs outside public version control.

Seeds help control randomness but do not guarantee identical results across hardware and library versions. A verified result should identify its run, input versions, environment, selected checkpoint and evaluation policy.

## Reconciling historical results

A new run cannot retroactively validate an old metric summary. To reconcile a historical claim, recover the corresponding records where they exist:

- Exact image and split-file versions, with the original split policy.
- Original executed notebooks or complete epoch logs and evaluation outputs.
- The actual Python, package, CUDA/cuDNN and hardware records.
- Threshold-selection output and the rule used to choose it.
- Saved checkpoints and matching histories for runs that persisted them.

For EfficientNet-B0, the original code wrote `best_efficientnet_b0.pt`, `efficientnet_training_history.csv`, `efficientnet_test_metrics.json`, `efficientnet_test_predictions.csv`, `efficientnet_learning_curves.png` and `efficientnet_test_evaluation.png` to an external `efficientnet_outputs` directory. Matching files would help determine which run produced a reported result. Keep the prediction file private.

The original ResNet18 notebook did not save a disk checkpoint. DenseNet121 selected a deep-copied model state in memory without persisting it. Those original checkpoint files may never have existed. Without sufficient original records, retain the historical claim as unreconciled and identify any new result by its own run.

## Software validation

See [VALIDATION.md](VALIDATION.md) for checks and their limits. To check the reading guides on a minimal public-only copy, and exercise the three optional advanced notebooks using generated fixtures without pretrained-weight downloads or saved outputs:

```bash
python scripts/check_reading_guides.py
python scripts/smoke_notebooks.py
```

The guide check excludes private data, configuration and the model package. The advanced-notebook smoke check uses generated images and labels, one epoch and non-pretrained models, with validation-only evaluation and no test scoring. Neither check produces a melanoma performance claim.
