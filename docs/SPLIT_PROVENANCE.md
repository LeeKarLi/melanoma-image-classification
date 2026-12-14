# Split provenance and reconstruction

The account owner supplied the original split-generation code after the first data audit. It constructs one row per patient and uses two stratified `train_test_split` calls, both with `random_state=42`.

## Supplied method

1. Group `sample_df` by `patient_id` and compute `target_max = max(target)` for each patient.
2. Reserve 20% of patients for test, stratifying on `target_max`.
3. From the remaining patients, reserve 20% for validation, again stratifying on `target_max`.
4. Select all images belonging to each assigned patient ID.

The nominal patient allocation is **64% train / 16% validation / 20% test**, subject to integer rounding. The validation allocation is 20% of the remaining 80%, rather than 20% of the full cohort.

A patient with any positive image belongs to the positive patient stratum. This does not make every image from that patient positive. Patient-level stratification does not guarantee identical image-level positive rates, because patients contribute different numbers and labels of images.

## Independent membership check

We reconstructed the 8,852-image cohort by concatenating the supplied CSVs, grouped patients using the supplied code, and reran both seeded calls with pandas 3.1.2 / scikit-learn 1.10.0.

| Split | Patients | Patients with a positive image | Images | Patient membership | Image membership |
| --- | ---: | ---: | ---: | --- | --- |
| Train | 337 | 70 | 5,598 | Exact match | Exact match |
| Validation | 85 | 18 | 1,266 | Exact match | Exact match |
| Test | 106 | 22 | 1,988 | Exact match | Exact match |

All three patient and image memberships matched, with zero patient symmetric differences. The original CSVs were not overwritten. This verifies consistency of the provided split logic with the supplied cohort; it does not establish how `sample_df` was originally filtered, the original software versions or exact CSV row order.

To repeat the read-only check after supplying private CSV paths:

```bash
python scripts/verify_split_membership.py --config configs/local.json
```

The script prints aggregate counts and match flags, returns a nonzero status on a membership mismatch, and never writes split files or prints patient/image IDs. The [data audit](DATA_AUDIT.md) separately checks input integrity and image-byte separation.

## Remaining provenance limits

The upstream dataset source/version, usage terms and code that produced the pre-split `sample_df` have not been recovered. The 52 image files absent from the supplied CSVs remain excluded. Reconstructing these splits does not reproduce any historical trained model or reconcile a mismatched checkpoint.

The original model experiments had already inspected the nominal test split. New validation-only runs do not make that split newly untouched.
