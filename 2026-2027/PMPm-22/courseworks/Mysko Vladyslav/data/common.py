import csv, hashlib
from pathlib import Path
import yaml


def load_cfg(p="configs/data.yaml"):
    return yaml.safe_load(open(p))


def read_index(p: Path):
    return list(csv.DictReader(open(p)))


def seed_from(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little") >> 1
