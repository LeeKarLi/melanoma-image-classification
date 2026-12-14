"""A new shared protocol; this does not reproduce the historical runs."""

import importlib.metadata
import hashlib
import io
import json
import math
import os
import platform
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .tracking import PROTOCOL_VERSION, RunStore
from .data import revalidate_data


@dataclass(frozen=True)
class ExperimentConfig:
    architecture: str
    variant: str = "head_only"
    seed: int = 42
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 1e-4
    target_sensitivity: float = 0.90
    pretrained: bool = True

    def __post_init__(self):
        if self.architecture not in {"resnet18", "densenet121", "efficientnet_b0"}:
            raise ValueError("Unsupported architecture")
        if self.variant not in {"head_only", "last_block"}:
            raise ValueError("variant must be head_only or last_block")
        for key in ("epochs", "batch_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if isinstance(self.learning_rate, bool) or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if isinstance(self.target_sensitivity, bool) or not math.isfinite(self.target_sensitivity) or not 0 < self.target_sensitivity <= 1:
            raise ValueError("target_sensitivity must be in (0, 1]")
        if not isinstance(self.pretrained, bool):
            raise ValueError("pretrained must be boolean")

    def record(self):
        return {**asdict(self), "optimizer": "Adam", "image_size": 224,
                "augmentation": "light_v1", "selection_metric": "validation_average_precision",
                "selection_tie_break": "earliest_epoch", "frozen_batchnorm": "eval",
                "pretrained_weights": "IMAGENET1K_V1" if self.pretrained else None,
                "num_workers": 0, "protocol_version": PROTOCOL_VERSION}


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def environment_record(device):
    return {"python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "torch_cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_threads": torch.get_num_threads(), "source_sha256": source_hash(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "torchvision", "numpy", "pandas", "Pillow", "scikit-learn", "matplotlib")}}


def source_hash():
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(Path(__file__).parent.glob("*.py"))}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def build_model(config):
    """Return a binary classifier and the modules allowed to enter train mode."""
    weight = config.pretrained
    if config.architecture == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if weight else None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        active = [model.fc]
        if config.variant == "last_block":
            active.insert(0, model.layer4)
    elif config.architecture == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if weight else None)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
        active = [model.classifier]
        if config.variant == "last_block":
            active = [model.features.denseblock4, model.features.norm5, model.classifier]
    else:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if weight else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        active = [model.classifier]
        if config.variant == "last_block":
            active = [model.features[-2:], model.classifier]
    model.requires_grad_(False)
    for module in active:
        module.requires_grad_(True)
    return model, active


def training_mode(model, active_modules):
    # Frozen parameters alone do not freeze BatchNorm running statistics.
    model.eval()
    for module in active_modules:
        module.train()


class ImageDataset(Dataset):
    def __init__(self, frame, lookup, expected_hashes, training=False):
        self.frame = frame.reset_index(drop=True).copy(deep=True)
        self.lookup = dict(lookup)
        self.expected_hashes = dict(expected_hashes)
        operations = [transforms.Resize((224, 224))]
        if training:
            operations += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                           transforms.RandomRotation(20), transforms.ColorJitter(0.1, 0.1, 0.1, 0.05)]
        self.transform = transforms.Compose(operations + [transforms.ToTensor(), transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        content = self.lookup[row["image_name"]].read_bytes()
        if hashlib.sha256(content).hexdigest() != self.expected_hashes[row["image_name"]]:
            raise ValueError("Image bytes changed during execution; run is not valid")
        with Image.open(io.BytesIO(content)) as image:
            inputs = self.transform(image.convert("RGB"))
        return inputs, torch.tensor(row["target"], dtype=torch.float32)


def loader(data, split, config):
    return DataLoader(ImageDataset(data["frames"][split], data["image_lookup"], data["image_hashes"], split == "train"),
                      batch_size=config.batch_size, shuffle=split == "train", num_workers=0,
                      generator=torch.Generator().manual_seed(config.seed), pin_memory=False)


def run_epoch(model, batches, criterion, device, optimizer=None, active_modules=()):
    training_mode(model, active_modules) if optimizer is not None else model.eval()
    total, targets_all, scores_all = 0.0, [], []
    for inputs, targets in batches:
        inputs, targets = inputs.to(device), targets.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(inputs).squeeze(1)
            loss = criterion(logits, targets)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
        total += loss.item() * len(targets)
        targets_all.append(targets.detach().cpu().numpy())
        scores_all.append(torch.sigmoid(logits).detach().cpu().numpy())
    return total / len(batches.dataset), np.concatenate(targets_all), np.concatenate(scores_all)


@torch.no_grad()
def predict(model, batches, device):
    model.eval()
    labels, scores = [], []
    for inputs, targets in batches:
        labels.append(targets.numpy())
        scores.append(torch.sigmoid(model(inputs.to(device)).squeeze(1)).cpu().numpy())
    return np.concatenate(labels), np.concatenate(scores)


def ranking_metrics(labels, scores):
    return {"roc_auc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores))}


def choose_threshold(labels, scores, target_sensitivity):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    eligible = np.flatnonzero((tpr >= target_sensitivity) & np.isfinite(thresholds))
    if not len(eligible):
        raise ValueError("No finite validation threshold reaches the configured sensitivity")
    lowest_fpr = fpr[eligible].min()
    tied = eligible[fpr[eligible] == lowest_fpr]
    chosen = tied[np.argmax(thresholds[tied])]
    return {"decision_threshold": float(thresholds[chosen]), "source_split": "validation",
            "target_sensitivity": target_sensitivity, "sensitivity": float(tpr[chosen]),
            "specificity": float(1 - fpr[chosen]),
            "rule": "minimise_fpr_at_target_sensitivity_then_highest_threshold"}


def fit(data, config, run_id):
    """Train a NEW run; never read or reconstruct historical scores."""
    data = revalidate_data(data)
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = RunStore.create(data["config"]["run_root"], run_id, config.record(),
                            data["provenance"], environment_record(device))
    model, active = build_model(config)
    model.to(device)
    positive = int(data["frames"]["train"]["target"].sum())
    negative = len(data["frames"]["train"]) - positive
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negative / positive], device=device))
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config.learning_rate)
    train_batches, validation_batches = loader(data, "train", config), loader(data, "validation", config)
    for epoch in range(1, config.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_batches, criterion, device, optimizer, active)
        validation_loss, labels, scores = run_epoch(model, validation_batches, criterion, device)
        metrics = ranking_metrics(labels, scores)
        row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss,
               "validation_roc_auc": metrics["roc_auc"],
               "validation_average_precision": metrics["average_precision"]}
        improved = store.record_epoch(row)
        if improved:
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "run_id": run_id, "protocol_version": PROTOCOL_VERSION,
                        "dataset_fingerprint": data["provenance"]["fingerprint"],
                        "config": config.record(), **row}, store.path / "best.pt")
            store.record_checkpoint(store.path / "best.pt")
        print(f"epoch={epoch} validation_roc_auc={metrics['roc_auc']:.6f} "
              f"validation_average_precision={metrics['average_precision']:.6f} selected={improved}")
    store.complete()
    model, _, _ = load_selected(data, store.path)
    labels, scores = predict(model, validation_batches, device)
    # Derive threshold only from the reloaded selected checkpoint and validation data.
    selected = store.verify_checkpoint()
    metrics = ranking_metrics(labels, scores)
    for key in ("roc_auc", "average_precision"):
        if not math.isclose(metrics[key], selected["validation_" + key], rel_tol=0, abs_tol=1e-7):
            raise ValueError("Reloaded checkpoint validation metrics differ from the selected epoch")
    store.write_validation({"run_id": run_id, "selected_epoch": selected["selected_epoch"],
                            "checkpoint_sha256": selected["checkpoint_sha256"],
                            **metrics, **choose_threshold(labels, scores, config.target_sensitivity)})
    return store


def load_selected(data, run_dir):
    store = RunStore.open(run_dir)
    selected = store.verify_checkpoint()
    record = json.loads((store.path / "run.json").read_text())
    if record["status"] != "training_complete":
        raise ValueError("Run is incomplete; do not evaluate a partial run as final")
    data = revalidate_data(data)
    if selected["dataset_fingerprint"] != data["provenance"]["fingerprint"]:
        raise ValueError("Input data fingerprint differs from this run")
    if record["environment"].get("source_sha256") != source_hash():
        raise ValueError("Shared source code changed since this run; use its recorded code revision")
    params = record["config"]
    config = ExperimentConfig(**{key: params[key] for key in ExperimentConfig.__dataclass_fields__})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # No ImageNet download is required when reloading trained weights.
    model, _ = build_model(ExperimentConfig(**{**asdict(config), "pretrained": False}))
    checkpoint = torch.load(store.path / "best.pt", map_location=device, weights_only=True)
    if checkpoint["run_id"] != record["run_id"] or checkpoint["config"] != params:
        raise ValueError("Checkpoint configuration or run identity mismatch")
    if checkpoint["protocol_version"] != PROTOCOL_VERSION or checkpoint["dataset_fingerprint"] != selected["dataset_fingerprint"]:
        raise ValueError("Checkpoint protocol or dataset mismatch")
    if checkpoint["epoch"] != selected["selected_epoch"]:
        raise ValueError("Checkpoint epoch differs from selected history row")
    for key in ("validation_roc_auc", "validation_average_precision"):
        if checkpoint[key] != selected[key]:
            raise ValueError("Checkpoint paired metrics differ from selected history row")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, config, store


def evaluate_test(data, run_dir):
    """Explicit, one-time aggregate test scoring after model/threshold selection."""
    model, config, store = load_selected(data, run_dir)
    if (store.path / "test.json").exists():
        raise FileExistsError("Test report already exists; do not retune against test results")
    selected = store.verify_checkpoint()
    validation = json.loads((store.path / "validation.json").read_text())
    if (validation["run_id"] != json.loads((store.path / "run.json").read_text())["run_id"]
            or validation["selected_epoch"] != selected["selected_epoch"]
            or validation["checkpoint_sha256"] != selected["checkpoint_sha256"]
            or validation["source_split"] != "validation"):
        raise ValueError("Threshold record does not belong to this selected checkpoint")
    device = next(model.parameters()).device
    validation_labels, validation_scores = predict(model, loader(data, "validation", config), device)
    expected_threshold = choose_threshold(validation_labels, validation_scores, config.target_sensitivity)
    if validation.get("rule") != expected_threshold["rule"]:
        raise ValueError("Threshold-selection rule differs from the frozen configuration")
    for key in ("decision_threshold", "target_sensitivity", "sensitivity", "specificity"):
        if not math.isclose(validation[key], expected_threshold[key], rel_tol=0, abs_tol=1e-7):
            raise ValueError("Threshold record does not match this checkpoint's validation predictions")
    labels, scores = predict(model, loader(data, "test", config), device)
    threshold = validation["decision_threshold"]
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    def divide(a, b):
        return a / b if b else None
    metrics = {"run_id": validation["run_id"], "selected_epoch": selected["selected_epoch"],
               "dataset_fingerprint": selected["dataset_fingerprint"],
               "checkpoint_sha256": selected["checkpoint_sha256"], "threshold_source": "validation",
               "decision_threshold": threshold, "evaluation_environment": environment_record(device),
               **ranking_metrics(labels, scores),
               "accuracy": float(np.mean(predictions == labels)),
               "sensitivity": divide(tp, tp + fn), "specificity": divide(tn, tn + fp),
               "precision": divide(tp, tp + fp), "true_positives": tp, "true_negatives": tn,
               "false_positives": fp, "false_negatives": fn, "test_images": len(labels)}
    store.write_test(metrics)
    return metrics
