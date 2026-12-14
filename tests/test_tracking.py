"""Evidence and lifecycle tests; no model training or torch import is needed."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from melanoma.tracking import PROTOCOL_VERSION, RunStore, sha256_file, write_json


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def create(self, epochs=3, run_id="example"):
        return RunStore.create(
            self.root, run_id, {"epochs": epochs},
            {"fingerprint": "frozen-split-sha256"}, {"python": "test"},
        )

    @staticmethod
    def epoch(number, ap, auc):
        return {
            "epoch": number, "train_loss": 0.8, "validation_loss": 0.9,
            "validation_roc_auc": auc, "validation_average_precision": ap,
        }

    @staticmethod
    def checkpoint(store, content=b"real-checkpoint-placeholder-for-file-tests"):
        path = store.path / "best.pt"
        path.write_bytes(content)
        store.record_checkpoint(path)
        return path

    def test_ap_selection_preserves_paired_metrics_when_roc_disagrees(self):
        store = self.create()
        self.assertTrue(store.record_epoch(self.epoch(1, 0.2, 0.95)))
        self.checkpoint(store, b"epoch1")
        self.assertTrue(store.record_epoch(self.epoch(2, 0.4, 0.7)))
        self.checkpoint(store, b"epoch2")
        self.assertFalse(store.record_epoch(self.epoch(3, 0.3, 0.99)))
        store.complete()
        reloaded = RunStore.open(store.path)
        selection = reloaded.verify_checkpoint()
        self.assertEqual(selection["selected_epoch"], 2)
        self.assertEqual(selection["validation_average_precision"], 0.4)
        self.assertEqual(selection["validation_roc_auc"], 0.7)
        self.assertEqual(selection["protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(selection["dataset_fingerprint"], "frozen-split-sha256")
        self.assertEqual(selection["checkpoint_sha256"], sha256_file(store.path / "best.pt"))
        with (store.path / "history.csv").open(newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)

    def test_earliest_epoch_wins_exact_ap_tie(self):
        store = self.create(epochs=2)
        self.assertTrue(store.record_epoch(self.epoch(1, 0.5, 0.6)))
        self.checkpoint(store)
        self.assertFalse(store.record_epoch(self.epoch(2, 0.5, 0.99)))
        selection = store.verify_checkpoint()
        self.assertEqual(selection["selected_epoch"], 1)
        self.assertEqual(selection["validation_roc_auc"], 0.6)

    def test_duplicate_or_unsafe_run_id_is_rejected(self):
        store = self.create()
        before = (store.path / "run.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual((store.path / "run.json").read_bytes(), before)
        for run_id in ("../other", "/absolute", "..", "bad/id", ""):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                self.create(run_id=run_id)

    def test_stale_checkpoint_metadata_rejects_new_ap_best(self):
        store = self.create(epochs=2)
        store.record_epoch(self.epoch(1, 0.2, 0.9))
        self.checkpoint(store)
        store.record_epoch(self.epoch(2, 0.3, 0.7))
        with self.assertRaisesRegex(ValueError, "selected_epoch"):
            store.verify_checkpoint()

    def test_tampered_checkpoint_or_paired_metric_is_rejected(self):
        store = self.create(epochs=1)
        store.record_epoch(self.epoch(1, 0.2, 0.9))
        checkpoint = self.checkpoint(store)
        checkpoint.write_bytes(b"different weights")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            store.verify_checkpoint()
        self.checkpoint(store)
        selection_path = store.path / "selection.json"
        selection = json.loads(selection_path.read_text())
        selection["validation_roc_auc"] = 0.8
        write_json(selection_path, selection)
        with self.assertRaisesRegex(ValueError, "validation_roc_auc"):
            store.verify_checkpoint()

    def test_partial_training_cannot_complete_or_report_test(self):
        store = self.create(epochs=2)
        store.record_epoch(self.epoch(1, 0.2, 0.9))
        self.checkpoint(store)
        with self.assertRaisesRegex(ValueError, "partial"):
            store.complete()
        with self.assertRaisesRegex(ValueError, "completed training"):
            store.write_test({"roc_auc": 0.8})
        self.assertFalse((store.path / "test.json").exists())
        self.assertEqual(json.loads((store.path / "run.json").read_text())["status"], "training")

    def test_test_report_is_immutable_and_requires_verified_checkpoint(self):
        store = self.create(epochs=1)
        store.record_epoch(self.epoch(1, 0.2, 0.9))
        checkpoint = self.checkpoint(store)
        store.complete()
        checkpoint.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            store.write_test({"roc_auc": 0.8})
        self.checkpoint(store)
        store.write_test({"roc_auc": 0.8})
        before = (store.path / "test.json").read_bytes()
        with self.assertRaises(FileExistsError):
            store.write_test({"roc_auc": 0.1})
        self.assertEqual((store.path / "test.json").read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "after test"):
            store.record_checkpoint(checkpoint)

    def test_epoch_validation_does_not_persist_invalid_or_nonsequential_metrics(self):
        store = self.create(epochs=1)
        invalid = [
            self.epoch(2, 0.2, 0.8), self.epoch(True, 0.2, 0.8),
            self.epoch(1, float("nan"), 0.8), self.epoch(1, 0.2, float("inf")),
            self.epoch(1, 1.1, 0.8), self.epoch(1, 0.2, -0.1),
        ]
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                store.record_epoch(row)
        self.assertFalse((store.path / "history.csv").exists())
        store.record_epoch(self.epoch(1, 0.2, 0.8))
        with self.assertRaises(ValueError):
            store.record_epoch(self.epoch(2, 0.3, 0.8))

    def test_json_rejects_nonfinite_values_without_replacing_existing_file(self):
        path = self.root / "record.json"
        write_json(path, {"loss": 0.4})
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            write_json(path, {"loss": float("nan")})
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
