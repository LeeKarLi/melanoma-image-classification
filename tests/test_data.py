"""Regression checks for leakage and stale input evidence, using generated data."""
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fixtures import make_data
from melanoma.data import prepare_data, revalidate_data


class DataChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config_path, self.config = make_data(self.temp.name)

    def test_valid_bundle_and_preserved_identifiers(self):
        data = prepare_data(self.config_path)
        self.assertEqual(len(data['frames']['train']), 4)
        self.assertTrue(data['provenance']['checks']['exact_image_content_separation'])
        self.assertEqual(revalidate_data(data)['provenance']['fingerprint'], data['provenance']['fingerprint'])

    def test_null_target_is_rejected(self):
        path = self.config['train_csv']
        frame = pd.read_csv(path)
        frame.loc[0, 'target'] = None
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'nonmissing binary'):
            prepare_data(self.config_path)

    def test_missing_patient_column_is_rejected(self):
        path = self.config['validation_csv']
        pd.read_csv(path).drop(columns=['patient_id']).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'required columns'):
            prepare_data(self.config_path)

    def test_patient_overlap_is_rejected(self):
        path = self.config['validation_csv']
        frame = pd.read_csv(path)
        frame.loc[0, 'patient_id'] = 'group_0'
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'patient_id overlap'):
            prepare_data(self.config_path)

    def test_renamed_identical_image_across_splits_is_rejected(self):
        images = Path(self.config['image_root'])
        shutil.copyfile(images / 'fixture_0.png', images / 'fixture_4.png')
        with self.assertRaisesRegex(ValueError, 'identical image bytes'):
            prepare_data(self.config_path)

    def test_in_memory_label_edits_are_rejected(self):
        data = prepare_data(self.config_path)
        data['frames']['train'].loc[0, 'target'] = 1
        with self.assertRaisesRegex(ValueError, 'DataFrames changed'):
            revalidate_data(data)

    def test_replaced_image_is_rejected(self):
        data = prepare_data(self.config_path)
        path = Path(self.config['image_root']) / 'fixture_0.png'
        from PIL import Image
        Image.new('RGB', (24, 24), color='red').save(path)
        with self.assertRaisesRegex(ValueError, 'Input bytes changed'):
            revalidate_data(data)

    def test_missing_image_is_rejected_without_record_ids(self):
        (Path(self.config['image_root']) / 'fixture_0.png').unlink()
        with self.assertRaisesRegex(ValueError, '1 labelled images are missing'):
            prepare_data(self.config_path)

    def test_leading_zero_patient_ids_preserved(self):
        path = self.config['train_csv']
        frame = pd.read_csv(path)
        frame['patient_id'] = ['001', '002', '003', '004']
        frame.to_csv(path, index=False)
        data = prepare_data(self.config_path)
        self.assertEqual(data['frames']['train']['patient_id'].iloc[0], '001')


if __name__ == '__main__':
    unittest.main()
