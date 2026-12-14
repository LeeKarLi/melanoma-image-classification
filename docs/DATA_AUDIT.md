# Data Audit

The supplied image and split archives passed the current data preflight. This audit records input integrity and observed grouping; it does not establish dataset identity, publication rights or model performance. Only aggregate information and file hashes are published here.

## Supplied files and coverage

The image archive contains **8,904 images**. The three CSVs reference **8,852 distinct images** across **528 patient identifiers**. The remaining **52 images** are not referenced by any supplied split and are excluded from the experiment datasets.

| Split | Images | Patients | Target 0 | Target 1 | Positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5,598 | 337 | 5,499 | 99 | 1.77% |
| Validation | 1,266 | 85 | 1,237 | 29 | 2.29% |
| Test | 1,988 | 106 | 1,957 | 31 | 1.56% |

Targets follow the supplied annotation convention: `0` is benign and `1` is melanoma. There are 159 positive images in total. This is a consistency check of the provided annotations, not an independent medical assessment.

## Integrity checks

- All three CSVs have the expected columns, complete image/patient identifiers and complete binary targets. Both classes are present in every split.
- No duplicate or case-ambiguous image identifiers, malformed identifier paths, padded identifiers or exact duplicate CSV rows were found.
- No image identifiers or patient identifiers overlap between splits, including conservative case-insensitive comparisons.
- Every referenced image is present and fully decodes as RGB.
- No identical encoded image bytes occur across different splits, based on SHA-256 comparison.

The content check detects byte-identical copies. Near duplicates, re-encoded copies and visually related lesions have not been tested. Patient separation is an observed property of the supplied identifiers; it does not independently verify their accuracy or recover the method that generated the splits.

## Label semantics and metadata

`target`, `benign_malignant` and `diagnosis` are internally consistent: positive targets correspond to `malignant` and `melanoma`, with no conflicting rows found. **`diagnosis` and `benign_malignant` are direct outcome proxies.** They are excluded from the image-only workflow and are unsuitable as predictors in any future fusion model. Image and patient identifiers serve lookup/grouping purposes, not predictive features.

Every patient group contains at least three images. The maximum images per patient are 115 in training, 102 in validation and 114 in test. Some patients have both benign and melanoma images; lesion-level labels should remain attached to individual images. Images from the same patient are correlated observations, so image counts must not be interpreted as independent patient counts.

Two metadata caveats remain unchanged:

- `age_approx` varies within 254 of the 528 patient groups. Among affected groups, the median age range is 5 years and the maximum is 20 years. No nonmissing within-patient sex conflicts were found. The reason for the age variation is not established, and no ages have been corrected or aggregated.
- Anatomical-site values are missing in 82 training rows (1.46%), 114 validation rows (9.00%) and 24 test rows (1.21%). This uneven missingness matters for a future metadata model; the present image-only model does not use these fields.

Most target-0 rows have `diagnosis = unknown` (7,278 of 8,693). This is a recorded diagnosis category, not a missing binary target or evidence of a specific confirmed benign subtype. No labels or metadata were changed during this audit.

## Relationship to historical experiments

The image, patient and class counts in each split match the saved EfficientNet-B0 summary at historical commit `c2fdccd`. Those matching aggregates are consistent with the earlier report, but they do **not** prove identical file bytes, row membership, image content or historical model results.

The nominal test split was already evaluated in the historical notebooks. It is therefore **not a newly untouched independent holdout**. New runs are planned to use validation data for checkpoint and threshold selection, with test scoring disabled by default. That protocol prevents new test-driven selection within these runs; it does not erase the split’s prior use. Any later test result must be described with this history.

## Split provenance and remaining limits

The supplied context describes a lecturer-distributed course copy, with a teammate preparing the splits and the account owner participating. A screenshot documents post-split quality checks with counts matching the current audit.

The subsequently supplied generation code groups images by patient, stratifies on each patient's maximum target, and applies two `train_test_split` calls with `random_state=42`: first 20% test patients, then 20% of the remaining patients for validation. This gives nominal patient proportions of 64% / 16% / 20%.

An independent reconstruction on the supplied cohort matched **all patient and image memberships exactly**. See [SPLIT_PROVENANCE.md](SPLIT_PROVENANCE.md) and the read-only verification script. Patient-level stratification explains why image-level positive rates can differ between splits.

The following remain unavailable or unconfirmed:

- Exact upstream dataset identity, provider/source URL and version.
- Image/annotation licence and publication or redistribution terms.
- The code that selected or filtered the pre-split `sample_df` cohort.
- Original training environment and matching historical run artifacts.

The membership check uses the current recorded software environment. It does not establish original CSV row order, historical package versions or historical model performance. The split-generation seed and the seed used for new model training are separate settings, even though both are 42 here.

## Input fingerprints

These hashes identify the supplied files and current preflight inputs. They do not establish provenance or identify the files used in a historical run. Raw images, CSV rows and patient-level predictions are not published.

| Archive | SHA-256 |
| --- | --- |
| `sample_images-20261214T103326Z-1-001.zip` | `59150855897afef367d14e87d938d6f706812f2444bf937a1d04db9a07fa4e3d` |
| `splits(FINAL)-20261214T103332Z-1-001.zip` | `089a663d473ae7d063d357fe1ee7f2fe52f2eaa25af5fa763086907cb19047d5` |

| Split CSV | SHA-256 |
| --- | --- |
| `train_labels.csv` | `8fbbbbd7e1fe8a3dbdf0bd0bae49d8ae6b24d7b69d25cabb454ead43ed002918` |
| `val_labels.csv` | `641983f964481e1d6f0d1deb20eaeb845787152c9763e8b9366d430360ff0c25` |
| `test_labels.csv` | `fa630f087cec9dd9e73ab225c062fec8111326c7565ee1e23d350d129162caf1` |

Referenced-image manifest digest: `061e60e4c28b744784d65746a8d03d6b1534a462442a1bbd1ba5cf26a089c86e`

Current data fingerprint: `8afe66ee6983c1b7c522a1e34d0e41e2960cc65db6a4e9839d6291f0ebfe4e5b`
