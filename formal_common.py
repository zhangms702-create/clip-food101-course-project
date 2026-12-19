"""Paths and fixed configuration shared by the formal experiment scripts."""
import csv
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data" / "formal"
FOOD = DATA / "food-101"
OUTPUT = PROJECT / "outputs" / "formal"
CONFIG = PROJECT / "protocol.json"
PROTOCOL = json.loads(CONFIG.read_text(encoding="utf-8-sig"))


def digest(path, algorithm="sha256"):
    checksum = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
