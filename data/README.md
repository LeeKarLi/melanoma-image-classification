# Data inputs

A supplied local copy of the images and three CSVs has passed preflight; see the [data audit](../docs/DATA_AUDIT.md). Those private inputs are not included in this repository. Upstream identity/terms and pre-split cohort selection remain unconfirmed. The supplied patient-level split logic and seed 42 have been reconstructed with exact membership agreement; see [split provenance](../docs/SPLIT_PROVENANCE.md).

The repository does not include the original medical images or split CSVs. Its original notebooks referenced external files in Google Drive; those paths do not identify the dataset source, version or usage terms.

## Required files

Supply the matching images and three split files for a new run:

| Input | Requirement |
| --- | --- |
| Images | Original files, or `sample_images.zip` extracted into a private directory. The image lookup searches recursively for `.jpg`, `.jpeg` and `.png` files. |
| `train_labels.csv` | Training images, patient groups and binary targets. |
| `val_labels.csv` | Validation images, patient groups and binary targets. |
| `test_labels.csv` | Held-out test images, patient groups and binary targets. |

All three CSVs are required by preflight, including when test evaluation is disabled. Integrity checks do not make the test split part of model or threshold selection.

Configure their paths in `configs/local.json`, using [`configs/local.example.json`](../configs/local.example.json) as the starting point. The `image_root` value points to extracted images. The common workflow does not extract the ZIP automatically.

## CSV contract

Each split must contain these columns:

| Column | Meaning |
| --- | --- |
| `image_name` | Image filename stem, without its extension. It must identify exactly one image under `image_root`. Dots inside the stem are allowed; path separators and a trailing `.jpg`, `.jpeg` or `.png` extension are rejected. |
| `patient_id` | Stable pseudonymous patient-group identifier used to check separation across splits. |
| `target` | Complete numeric binary label: `0` for benign and `1` for melanoma, following the original notebook convention. |

The supplied labels must have documented provenance; the column names alone do not establish their medical meaning.

The shared validation requires:

- Non-empty splits and complete required values, with no empty or whitespace-padded image/patient identifiers.
- Targets restricted to `0` and `1`, with both classes present in each split.
- Unique image IDs and unambiguous image filename stems.
- A matching image file for every labelled image ID, with a successful full RGB decode.
- No shared image IDs or patient groups between training, validation and test data.
- No identical image bytes in different splits, even when their filename stems differ.

Image and patient identifiers are read as strings, preserving values such as leading zeros. Case-insensitive comparisons detect ambiguous image IDs and cross-split overlap; the actual image-file lookup still matches the supplied filename stem exactly. Preflight fingerprints the split CSV bytes and all referenced image bytes for the run record. Exact-content separation uses SHA-256 hashes; it does not detect visually similar images with different encoded bytes.

The workflow revalidates files and in-memory split tables before fitting or loading a selected model, and checks each image against its expected bytes during loading. If inputs change, prepare the dataset again and use a new run rather than modifying an existing experiment record.

Multiple images from one patient can belong to the same split. Patient identifiers must not be invented to satisfy the check. Resolve schema, missing-file or overlap errors before training.

## Provenance to document

The original repository does not supply the following information. Record it with the inputs used for a new experiment:

1. Dataset name, provider, source/version and access instructions.
2. Usage and redistribution terms for the images and annotations.
3. Label definitions and any filtering, deduplication or preparation rules.
4. Upstream cohort-selection/filtering code. The patient-level split method and seed are now documented in [split provenance](../docs/SPLIT_PROVENANCE.md); use the exact supplied CSVs for the recorded input version.
5. File hashes or an equivalent versioned manifest that binds the input files to the run.

No dataset URL, licence, patient count or split count is inferred here. Recreating different split files would define a new experiment rather than recover the original setup.

## Original path differences

These details explain why the legacy notebooks did not share a portable setup:

| Legacy notebook | Image handling |
| --- | --- |
| ResNet18 | Expects `/content/data/sample_images/sample_images/sample_images/<image_name>.jpg`; contains no ZIP-extraction step. |
| DenseNet121 | Extracts `sample_images.zip` into `/content/data`, then expects `/content/data/sample_images/sample_images/<image_name>.jpg`. |
| EfficientNet-B0 | Extracts under `/content/data/melanoma_images` and recursively matches image filename stems. |

All three originally read `train_labels.csv`, `val_labels.csv` and `test_labels.csv` from an external `splits(FINAL)` directory. The shared workflow replaces these fixed paths with explicit configuration and one common schema.

Keep images, patient-level CSVs and predictions private unless their publication terms permit sharing. Do not commit credentials or personal Drive configuration. The [reproducibility guide](../docs/REPRODUCIBILITY.md) describes setup, experiment records and the separate evidence needed to reconcile historical results.
