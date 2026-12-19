"""Check the official archive and define fixed, stratified experiment splits."""
import argparse
from collections import Counter, defaultdict
import subprocess
from pathlib import Path

import numpy as np

from formal_common import CONFIG, DATA, FOOD, OUTPUT, PROTOCOL, digest, write_csv, write_json


def paths_from_meta(name):
    return (FOOD / "meta" / f"{name}.txt").read_text(encoding="utf-8").splitlines()


def archive_extract():
    archive = DATA / "food-101.tar.gz"
    if digest(archive, "md5") != PROTOCOL["archive_md5"]:
        raise ValueError("Food-101 archive failed the expected MD5")
    print("Archive MD5 matched torchvision's Food-101 checksum.", flush=True)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(DATA)], check=True)
    print("Official archive extracted.", flush=True)


def prepare():
    """Reserve a shared validation set and build nested balanced training sets."""
    classes = paths_from_meta("classes")
    class_ids = {name: index for index, name in enumerate(classes)}
    train_paths = paths_from_meta("train")
    test_paths = paths_from_meta("test")
    if len(classes) != 101 or len(set(classes)) != 101:
        raise ValueError("Unexpected official categories")
    if len(set(train_paths)) != 75750 or len(set(test_paths)) != 25250 or set(train_paths) & set(test_paths):
        raise ValueError("Unexpected official split membership")

    train = defaultdict(list)
    for key in sorted(train_paths):
        train[key.split("/")[0]].append(key)
    test_counts = Counter(key.split("/")[0] for key in test_paths)
    if any(len(train[name]) != 750 or test_counts[name] != 250 for name in classes):
        raise ValueError("Official split is not balanced as expected")
    validation_rng = np.random.default_rng(PROTOCOL["validation_seed"])
    seed_rngs = {seed: np.random.default_rng(seed) for seed in PROTOCOL["training_seeds"]}
    validation_count = PROTOCOL["validation_per_class"]
    shots = PROTOCOL["shot_counts"]
    split_rows = []
    training_feature_keys = set()
    for category in classes:
        keys = np.array(train[category])
        # Reserve validation images before sampling any training examples.
        permutation = validation_rng.permutation(len(keys))
        valid_keys = keys[permutation[:validation_count]].tolist()
        eligible = sorted(keys[permutation[validation_count:]].tolist())
        training_feature_keys.update(valid_keys)
        split_rows.extend(
            {"sample_id": key, "label": category, "role": "validation", "seed": "", "shot_rank": ""}
            for key in valid_keys
        )
        for seed, rng in seed_rngs.items():
            # A single 64-image draw supports all nested shot sizes for this seed.
            sampled = rng.choice(eligible, size=max(shots), replace=False).tolist()
            training_feature_keys.update(sampled)
            split_rows.extend(
                {"sample_id": key, "label": category, "role": "train", "seed": seed, "shot_rank": rank}
                for rank, key in enumerate(sampled, start=1)
            )

    def to_feature_rows(keys):
        return [
            {"sample_id": key, "label": key.split("/")[0], "label_id": class_ids[key.split("/")[0]]}
            for key in sorted(keys)
        ]

    rows_by_split = {"test": to_feature_rows(test_paths), "train": to_feature_rows(training_feature_keys)}
    for split, rows in rows_by_split.items():
        for row in rows:
            if not (FOOD / "images" / (row["sample_id"] + ".jpg")).is_file():
                raise FileNotFoundError(row["sample_id"])
        write_csv(OUTPUT / f"features_{split}_manifest.csv", rows)
    write_csv(OUTPUT / "split_manifest.csv", split_rows)
    write_json(OUTPUT / "classes.json", classes)
    write_json(OUTPUT / "data_summary.json", {
        "protocol_sha256": digest(CONFIG), "classes": len(classes), "official_train": len(train_paths),
        "official_test": len(test_paths), "validation": len(classes) * validation_count,
        "unique_train_and_validation_features": len(training_feature_keys),
        "train_per_seed": {shot: len(classes) * shot for shot in shots},
        "official_meta_sha256": {name: digest(FOOD / "meta" / f"{name}.txt") for name in ("train", "test", "classes")}
    })
    print("Wrote experiment manifests.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.extract:
        archive_extract()
    prepare()
