"""Validate external inputs without printing patient-level records."""

import hashlib
import io
import json
from itertools import combinations
from pathlib import Path

import pandas as pd

PATH_KEYS = ("image_root", "train_csv", "validation_csv", "test_csv", "run_root")
REPO_ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_config(path, repo_root=REPO_ROOT):
    path = Path(path)
    if not path.is_absolute():
        path = Path(repo_root) / path
    if not path.is_file():
        raise FileNotFoundError(
            "Missing local config. Copy configs/local.example.json to "
            "configs/local.json and set the external input paths."
        )
    config = json.loads(path.read_text())
    if set(config) != set(PATH_KEYS):
        raise ValueError("Local config must contain exactly: " + ", ".join(PATH_KEYS))
    for key in PATH_KEYS:
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"Config path is empty or invalid: {key}")
        value = Path(config[key]).expanduser()
        config[key] = value if value.is_absolute() else Path(repo_root) / value
    return config


def read_split(path, name):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {name} CSV; see data/README.md.")
    frame = pd.read_csv(
        path, dtype={"image_name": "string", "patient_id": "string"},
        keep_default_na=False,
    )
    required = {"image_name", "patient_id", "target"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{name}: required columns are image_name, patient_id, target")
    if frame.empty:
        raise ValueError(f"{name}: empty split")
    for column in ("image_name", "patient_id"):
        values = frame[column]
        if values.isna().any() or values.eq("").any() or values.str.strip().ne(values).any():
            raise ValueError(f"{name}: {column} contains empty or padded identifiers")
    if (frame["image_name"].str.contains(r"[/\\]", regex=True).any()
            or frame["image_name"].str.lower().str.endswith((".jpg", ".jpeg", ".png")).any()):
        raise ValueError(f"{name}: image_name must be a filename stem, without a path or extension")
    if frame["image_name"].str.casefold().duplicated().any():
        raise ValueError(f"{name}: duplicate or case-ambiguous image identifiers")
    targets = pd.to_numeric(frame["target"], errors="coerce")
    if targets.isna().any() or not targets.isin([0, 1]).all():
        raise ValueError(f"{name}: target must contain only nonmissing binary values 0/1")
    if set(targets.unique()) != {0, 1}:
        raise ValueError(f"{name}: both classes are required for ROC-AUC and class weighting")
    frame["target"] = targets.astype(int)
    return frame


def prepare_data(config_path="configs/local.json", repo_root=REPO_ROOT):
    """Return validated frames, image lookup and aggregate provenance.

    The fingerprint binds the exact split CSV bytes and all referenced image
    bytes. No patient identifiers, labels or file-level predictions are exported.
    Images must already be extracted; no archive is downloaded or unpacked.
    """
    return _prepare(read_config(config_path, repo_root))


def _prepare(config):
    frames = {
        name: read_split(config[key], name)
        for name, key in (("train", "train_csv"), ("validation", "validation_csv"), ("test", "test_csv"))
    }
    for (name_a, a), (name_b, b) in combinations(frames.items(), 2):
        for column in ("image_name", "patient_id"):
            # Casefold only for conservative collision detection; preserve source IDs.
            if set(a[column].str.casefold()) & set(b[column].str.casefold()):
                raise ValueError(f"{name_a}/{name_b}: {column} overlap detected")
    image_root = config["image_root"]
    if not image_root.is_dir():
        raise FileNotFoundError("Missing extracted image directory; see data/README.md.")
    lookup, folded = {}, set()
    for path in sorted(image_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if path.stem.casefold() in folded:
            raise ValueError("Duplicate or case-ambiguous image stems in the image directory")
        folded.add(path.stem.casefold())
        lookup[path.stem] = path
    expected = set().union(*(set(frame["image_name"]) for frame in frames.values()))
    missing_count = len(expected - set(lookup))
    if missing_count:
        raise ValueError(f"{missing_count} labelled images are missing; identifiers are not printed")
    # Hash only referenced images. Validate their contents before starting a run.
    from PIL import Image
    digest = hashlib.sha256()
    content_hashes = {}
    for name in sorted(expected):
        image_bytes = lookup[name].read_bytes()
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.convert("RGB").load()
        content_hashes[name] = hashlib.sha256(image_bytes).hexdigest()
        digest.update(json.dumps([name, content_hashes[name]], ensure_ascii=True).encode())
    for (name_a, a), (name_b, b) in combinations(frames.items(), 2):
        hashes_a = {content_hashes[name] for name in a["image_name"]}
        hashes_b = {content_hashes[name] for name in b["image_name"]}
        if hashes_a & hashes_b:
            raise ValueError(f"{name_a}/{name_b}: identical image bytes appear in different splits")
    summary = []
    for name, frame in frames.items():
        positive = int(frame["target"].sum())
        summary.append({"split": name, "images": len(frame), "patients": int(frame["patient_id"].nunique()),
                        "positive": positive, "negative": len(frame) - positive,
                        "positive_rate": positive / len(frame)})
    provenance = {
        "split_sha256": {name: file_hash(config[name + "_csv"]) for name in frames},
        "referenced_images_sha256": digest.hexdigest(),
        "summary": summary,
        "checks": {"binary_labels": True, "both_classes": True, "image_separation": True,
                   "patient_separation": True, "exact_image_content_separation": True,
                   "all_images_present_and_readable": True},
    }
    provenance["fingerprint"] = hashlib.sha256(
        json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"config": config, "frames": frames, "image_lookup": lookup,
            "image_hashes": content_hashes, "provenance": provenance}


def revalidate_data(data):
    """Reject stale preflight bundles or in-memory edits before a run/evaluation."""
    fresh = _prepare(data["config"])
    if fresh["provenance"]["fingerprint"] != data["provenance"]["fingerprint"]:
        raise ValueError("Input bytes changed after preflight; prepare a new dataset bundle")
    if any(not fresh["frames"][name].equals(data["frames"][name]) for name in fresh["frames"]):
        raise ValueError("Split DataFrames changed after preflight; edit source files and prepare again")
    if fresh["image_hashes"] != data["image_hashes"] or fresh["image_lookup"] != data["image_lookup"]:
        raise ValueError("Image lookup or hashes changed after preflight")
    return fresh
