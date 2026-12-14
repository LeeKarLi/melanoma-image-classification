"""Reproduce supplied patient-split logic and compare membership; never rewrite CSVs."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from melanoma.data import read_config, read_split


def verify_membership(frames):
    cohort = pd.concat(frames.values(), ignore_index=True)
    patients = cohort.groupby('patient_id').agg(target_max=('target', 'max')).reset_index()
    train_pool, test = train_test_split(
        patients, test_size=.20, stratify=patients['target_max'], random_state=42,
    )
    train, validation = train_test_split(
        train_pool, test_size=.20, stratify=train_pool['target_max'], random_state=42,
    )
    comparisons = {}
    for name, expected in [('train', train), ('validation', validation), ('test', test)]:
        expected_ids = set(expected['patient_id'])
        supplied_ids = set(frames[name]['patient_id'])
        expected_images = set(cohort.loc[cohort['patient_id'].isin(expected_ids), 'image_name'])
        comparisons[name] = {
            'patients': len(expected_ids), 'positive_patients': int(expected['target_max'].sum()),
            'images': len(expected_images),
            'patient_membership_exact_match': expected_ids == supplied_ids,
            'image_membership_exact_match': expected_images == set(frames[name]['image_name']),
            'patient_symmetric_difference': len(expected_ids ^ supplied_ids),
        }
    return {
        'method': 'two-stage patient-level stratified train_test_split',
        'stratum': 'maximum image target within each patient',
        'random_state_both_stages': 42,
        'test_fraction_of_patients': .20,
        'validation_fraction_of_remaining_patients': .20,
        'nominal_patient_proportions': {'train': .64, 'validation': .16, 'test': .20},
        'software': {'pandas': pd.__version__, 'scikit-learn': sklearn.__version__},
        'comparisons': comparisons,
        'all_memberships_match': all(
            row['patient_membership_exact_match'] and row['image_membership_exact_match']
            for row in comparisons.values()
        ),
        'limitations': [
            'Reconstructs the cohort from supplied CSVs, not upstream sample_df filtering.',
            'Does not establish original CSV row order or historical package versions.',
        ],
        'csv_files_modified': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/local.json')
    args = parser.parse_args()
    config = read_config(args.config)
    frames = {name: read_split(config[name + '_csv'], name) for name in ['train', 'validation', 'test']}
    result = verify_membership(frames)
    print(json.dumps(result, indent=2))
    return 0 if result['all_memberships_match'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
