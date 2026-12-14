"""Software smoke checks only; generated fixtures establish no melanoma result."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from fixtures import make_data
from melanoma.data import prepare_data
from melanoma.training import (
    ExperimentConfig, ImageDataset, build_model, evaluate_test, fit, load_selected,
    training_mode,
)


def tiny_model(config):
    model = nn.Sequential(
        nn.Conv2d(3, 2, 1), nn.BatchNorm2d(2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2, 1),
    )
    model.requires_grad_(False)
    model[-1].requires_grad_(True)
    return model, [model[-1]]


class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config_path, _ = make_data(self.temp.name)
        self.data = prepare_data(self.config_path)

    def fit_fixture(self):
        config = ExperimentConfig('resnet18', epochs=2, batch_size=2, pretrained=False)
        with patch('melanoma.training.build_model', tiny_model), contextlib.redirect_stdout(io.StringIO()):
            return fit(self.data, config, 'synthetic-software-test')

    def test_complete_run_reload_and_one_time_test(self):
        store = self.fit_fixture()
        with patch('melanoma.training.build_model', tiny_model):
            result = evaluate_test(self.data, store.path)
            self.assertEqual(result['test_images'], 2)
            self.assertEqual(result['checkpoint_sha256'], store.verify_checkpoint()['checkpoint_sha256'])
            with self.assertRaises(FileExistsError):
                evaluate_test(self.data, store.path)
            with self.assertRaisesRegex(ValueError, 'Cannot change validation provenance'):
                store.write_validation({'decision_threshold': 0.5})
        self.assertEqual(json.loads((store.path / 'run.json').read_text())['status'], 'training_complete')

    def test_threshold_tampering_is_rejected(self):
        store = self.fit_fixture()
        path = store.path / 'validation.json'
        values = json.loads(path.read_text())
        values['decision_threshold'] += 0.01
        path.write_text(json.dumps(values))
        with patch('melanoma.training.build_model', tiny_model):
            with self.assertRaisesRegex(ValueError, 'Threshold record does not match'):
                evaluate_test(self.data, store.path)
        self.assertFalse((store.path / 'test.json').exists())

    def test_image_change_after_dataset_creation_is_rejected(self):
        dataset = ImageDataset(self.data['frames']['train'], self.data['image_lookup'], self.data['image_hashes'])
        name = self.data['frames']['train'].iloc[0]['image_name']
        self.data['image_lookup'][name].write_bytes(b'changed fixture')
        with self.assertRaisesRegex(ValueError, 'Image bytes changed during execution'):
            dataset[0]

    def test_changed_code_cannot_silently_evaluate_recorded_run(self):
        store = self.fit_fixture()
        with patch('melanoma.training.source_hash', return_value='changed-code'):
            with self.assertRaisesRegex(ValueError, 'source code changed'):
                load_selected(self.data, store.path)

    def test_real_architectures_and_frozen_batchnorm(self):
        for name in ['resnet18', 'densenet121', 'efficientnet_b0']:
            with self.subTest(architecture=name):
                model, active = build_model(ExperimentConfig(name, pretrained=False))
                before = [(module, module.running_mean.clone()) for module in model.modules()
                          if isinstance(module, nn.BatchNorm2d)]
                training_mode(model, active)
                output = model(torch.randn(2, 3, 64, 64))
                self.assertEqual(tuple(output.shape), (2, 1))
                output.sum().backward()
                self.assertTrue(all(not module.training and torch.equal(module.running_mean, mean)
                                    for module, mean in before))
                self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
                del model


if __name__ == '__main__':
    unittest.main()
