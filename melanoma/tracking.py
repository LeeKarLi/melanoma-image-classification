"""Standard-library experiment records with paired AP-selected checkpoints.

This module records evidence from real runs. It neither trains a model nor
reconstructs checkpoints from historical metric summaries.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import numbers
import os
from pathlib import Path
import re
import tempfile
from collections.abc import Mapping


PROTOCOL_VERSION = "1.0"
_REQUIRED_METRICS = (
    "train_loss",
    "validation_loss",
    "validation_roc_auc",
    "validation_average_precision",
)
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


def sha256_file(path):
    """Return a file's SHA-256 without loading the whole file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path, text, *, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            # Linking publishes a complete file and atomically rejects an
            # existing destination, including concurrent test-report writers.
            os.link(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def write_json(path, payload):
    """Atomically write strict JSON; NaN and infinity are rejected."""
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_text(path, serialized)


def _read_json(path):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON numeric constant: {value}")

    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject_constant)


def _validate_record(record, path):
    if not isinstance(record, dict):
        raise ValueError("run.json must contain an object")
    if record.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported or missing tracking protocol version")
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be a safe directory name")
    if Path(path).name != run_id:
        raise ValueError("run_id does not match its run directory")
    config = record.get("config")
    if not isinstance(config, dict):
        raise ValueError("config must be an object")
    epochs = config.get("epochs")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("config['epochs'] must be a positive integer")
    dataset = record.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("fingerprint"), str):
        raise ValueError("dataset['fingerprint'] must be a nonempty string")
    if not dataset["fingerprint"].strip():
        raise ValueError("dataset['fingerprint'] must be a nonempty string")
    if not isinstance(record.get("environment"), dict):
        raise ValueError("environment must be an object")
    if record.get("status") not in {"training", "training_complete"}:
        raise ValueError("Invalid run status")
    json.dumps(record, allow_nan=False)


def _validate_epoch(row, expected_epoch, columns=None):
    if not isinstance(row, Mapping):
        raise ValueError("An epoch record must be a metric mapping")
    if "epoch" not in row or any(key not in row for key in _REQUIRED_METRICS):
        raise ValueError("Epoch record is missing required metrics")
    epoch = row["epoch"]
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch != expected_epoch:
        raise ValueError(f"Expected sequential epoch {expected_epoch}")
    if columns is not None and set(row) != set(columns):
        raise ValueError("Metric columns must stay consistent within a run")
    validated = {"epoch": epoch}
    for key, value in row.items():
        if key == "epoch":
            continue
        if not isinstance(key, str) or not key:
            raise ValueError("Metric names must be nonempty strings")
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"Metric {key} must be a finite number")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Metric {key} must be finite")
        if ("roc_auc" in key or "average_precision" in key) and not 0 <= value <= 1:
            raise ValueError(f"Metric {key} must be between zero and one")
        validated[key] = value
    return validated


class RunStore:
    """A unique run directory and its persisted training/evaluation records."""

    def __init__(self, path, record, history):
        self._path = Path(path).resolve()
        self._record = record
        self._history = history

    @classmethod
    def create(cls, runs_root, run_id, config, dataset, environment):
        """Create a new run; an existing run directory is never overwritten."""
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ValueError("run_id must be a safe directory name")
        path = Path(runs_root).resolve() / run_id
        # Round-trip to isolate the record from later mutation of caller data.
        record = json.loads(json.dumps({
            "run_id": run_id,
            "protocol_version": PROTOCOL_VERSION,
            "config": config,
            "dataset": dataset,
            "environment": environment,
            "status": "training",
        }, allow_nan=False))
        _validate_record(record, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir(exist_ok=False)
        try:
            write_json(path / "run.json", record)
        except Exception:
            path.rmdir()
            raise
        return cls(path, record, [])

    @classmethod
    def open(cls, run_dir):
        """Reload and validate a run record and its sequential metric history."""
        path = Path(run_dir).resolve()
        record = _read_json(path / "run.json")
        _validate_record(record, path)
        history = []
        csv_path = path / "history.csv"
        if csv_path.exists():
            with csv_path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = reader.fieldnames
                if not columns or len(columns) != len(set(columns)):
                    raise ValueError("Invalid history.csv header")
                for raw in reader:
                    try:
                        row = {
                            key: int(value) if key == "epoch" else float(value)
                            for key, value in raw.items()
                        }
                    except (ValueError, TypeError) as exc:
                        raise ValueError("Invalid history.csv row") from exc
                    history.append(_validate_epoch(row, len(history) + 1, columns))
        if len(history) > record["config"]["epochs"]:
            raise ValueError("History contains more epochs than configured")
        if record["status"] == "training_complete" and len(history) != record["config"]["epochs"]:
            raise ValueError("Completed run has incomplete training history")
        return cls(path, record, history)

    @property
    def path(self):
        return self._path

    def _best(self):
        if not self._history:
            raise ValueError("No epoch metrics have been recorded")
        # max retains the first row on an exact AP tie.
        return max(self._history, key=lambda row: row["validation_average_precision"])

    def record_epoch(self, row):
        """Persist one epoch and return whether validation AP strictly improved."""
        if self._record["status"] != "training":
            raise ValueError("Cannot append epochs to a completed run")
        if len(self._history) >= self._record["config"]["epochs"]:
            raise ValueError("Configured epoch count has already been reached")
        columns = list(self._history[0]) if self._history else None
        row = _validate_epoch(row, len(self._history) + 1, columns)
        improved = not self._history or (
            row["validation_average_precision"] > self._best()["validation_average_precision"]
        )
        history = self._history + [row]
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
        _atomic_text(self.path / "history.csv", stream.getvalue())
        self._history = history
        return improved

    def record_checkpoint(self, path):
        """Bind best.pt to the current AP-selected epoch and paired metrics."""
        checkpoint = Path(path)
        if checkpoint.name != "best.pt" or checkpoint.resolve() != self.path / "best.pt":
            raise ValueError("Checkpoint must be this run's best.pt")
        if (self.path / "test.json").exists():
            raise ValueError("Cannot replace checkpoint provenance after test evaluation")
        best = self._best()
        selection = {
            "run_id": self._record["run_id"],
            "protocol_version": PROTOCOL_VERSION,
            "dataset_fingerprint": self._record["dataset"]["fingerprint"],
            "selected_epoch": best["epoch"],
            "validation_average_precision": best["validation_average_precision"],
            "validation_roc_auc": best["validation_roc_auc"],
            "checkpoint_sha256": sha256_file(checkpoint),
        }
        write_json(self.path / "selection.json", selection)

    def verify_checkpoint(self):
        """Validate checkpoint bytes and paired AP-selection provenance."""
        selection = _read_json(self.path / "selection.json")
        if not isinstance(selection, dict):
            raise ValueError("selection.json must contain an object")
        best = self._best()
        expected = {
            "run_id": self._record["run_id"],
            "protocol_version": PROTOCOL_VERSION,
            "dataset_fingerprint": self._record["dataset"]["fingerprint"],
            "selected_epoch": best["epoch"],
            "validation_average_precision": best["validation_average_precision"],
            "validation_roc_auc": best["validation_roc_auc"],
        }
        for key, value in expected.items():
            actual = selection.get(key)
            if isinstance(actual, bool) or actual != value:
                raise ValueError(f"Checkpoint selection does not match run history: {key}")
        checkpoint = self.path / "best.pt"
        if checkpoint.resolve() != checkpoint:
            raise ValueError("Checkpoint must not resolve outside its run directory")
        if selection.get("checkpoint_sha256") != sha256_file(checkpoint):
            raise ValueError("Checkpoint SHA-256 does not match selection.json")
        return selection

    def complete(self):
        """Mark training complete only after all configured epochs are recorded."""
        if len(self._history) != self._record["config"]["epochs"]:
            raise ValueError("Cannot complete a partial training run")
        record = {**self._record, "status": "training_complete"}
        write_json(self.path / "run.json", record)
        self._record = record

    def write_validation(self, metrics):
        """Persist a caller-supplied aggregate validation report."""
        if self._record["status"] != "training_complete":
            raise ValueError("Validation reporting requires completed training")
        self.verify_checkpoint()
        if (self.path / "test.json").exists():
            raise ValueError("Cannot change validation provenance after test evaluation")
        if not isinstance(metrics, Mapping):
            raise ValueError("Validation metrics must be a mapping")
        write_json(self.path / "validation.json", dict(metrics))

    def write_test(self, metrics):
        """Publish one immutable aggregate test report for a verified final run."""
        if self._record["status"] != "training_complete":
            raise ValueError("Test evaluation requires completed training")
        self.verify_checkpoint()
        if not isinstance(metrics, Mapping):
            raise ValueError("Test metrics must be a mapping")
        serialized = json.dumps(dict(metrics), indent=2, sort_keys=True, allow_nan=False) + "\n"
        _atomic_text(self.path / "test.json", serialized, overwrite=False)
