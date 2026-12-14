"""Preflight only: never train, download weights or print row-level data."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from melanoma.data import prepare_data

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/local.json")
args = parser.parse_args()
try:
    data = prepare_data(args.config)
except (ValueError, FileNotFoundError) as error:
    parser.exit(2, f"Preflight blocked: {error}\n")
print(json.dumps(data["provenance"], indent=2))
