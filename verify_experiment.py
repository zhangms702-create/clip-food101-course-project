"""Cross-check the exported experiment data against the fixed protocol."""
import argparse
from collections import Counter, defaultdict
import csv
import json

import numpy as np

from formal_common import CONFIG, OUTPUT, PROTOCOL, digest, read_csv, write_json


def load(name):
    return json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))


def inspect_predictions(path, expected, test, classes):
    class_ids = dict(zip(classes, range(len(classes))))
    seen = defaultdict(set)
    confusion = defaultdict(lambda: np.zeros((len(classes), len(classes)), dtype=int))
    totals = defaultdict(lambda: [0, 0])
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            experiment, key, true = row["method"], row["sample_id"], row["true_label"]
            if experiment not in expected or test.get(key) != true or key in seen[experiment]:
                raise ValueError(f"Unexpected or repeated prediction: {experiment} {key}")
            seen[experiment].add(key)
            ranks = row["top5_labels"].split("|")
            if len(set(ranks)) != 5 or ranks[0] != row["prediction"]:
                raise ValueError(f"Invalid ranking: {experiment} {key}")
            first, first5 = int(ranks[0] == true), int(true in ranks)
            if first != int(row["correct_top1"]) or first5 != int(row["correct_top5"]):
                raise ValueError(f"Inconsistent prediction flags: {experiment} {key}")
            confusion[experiment][class_ids[true], class_ids[ranks[0]]] += 1
            totals[experiment][0] += first
            totals[experiment][1] += first5
    if set(seen) != set(expected) or any(len(keys) != len(test) for keys in seen.values()):
        raise ValueError("Unexpected prediction counts")
    for method, target in expected.items():
        first, first5 = totals[method]
        mat = confusion[method]
        f1 = (2 * mat.diagonal() / (mat.sum(axis=0) + mat.sum(axis=1))).mean()
        assert first == target["top1_count"] and first5 == target["top5_count"]
        assert abs(f1 - target["macro_f1"]) < 1e-12
        assert abs(first / len(test) - target["top1"]) < 1e-12
        assert abs(first5 / len(test) - target["top5"]) < 1e-12
    return confusion


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--zero-only", action="store_true")
    parsed = args.parse_args()
    classes = load("classes")
    data = load("data_summary")
    assert data["protocol_sha256"] == digest(CONFIG)
    test = {r["sample_id"]: r["label"] for r in read_csv(OUTPUT / "features_test_manifest.csv")}
    members = read_csv(OUTPUT / "split_manifest.csv")
    validation = {r["sample_id"]: r["label"] for r in members if r["role"] == "validation"}
    assert Counter(test.values()) == dict.fromkeys(classes, 250)
    assert Counter(validation.values()) == dict.fromkeys(classes, PROTOCOL["validation_per_class"])
    assert not (test.keys() & validation.keys())
    for seed in PROTOCOL["training_seeds"]:
        selected = [r for r in members if r["seed"] == str(seed)]
        assert len(selected) == 64 * len(classes)
        assert len({r["sample_id"] for r in selected}) == len(selected)
        assert not ({r["sample_id"] for r in selected} & (validation.keys() | test.keys()))
        for k in PROTOCOL["shot_counts"]:
            assert Counter(r["label"] for r in selected if int(r["shot_rank"]) <= k) == dict.fromkeys(classes, k)
    zero_report = load("zero_results")
    zero_results = zero_report["groups"]
    matrix = inspect_predictions(OUTPUT / "predictions_zero.csv", zero_results, test, classes)
    for key, observed in matrix.items():
        expected = np.array([[int(r[c]) for c in classes] for r in read_csv(OUTPUT / f"confusion_{key}.csv")])
        np.testing.assert_array_equal(observed, expected)

    correct = defaultdict(dict)
    with (OUTPUT / "predictions_zero.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            correct[row["method"]][row["sample_id"]] = int(row["correct_top1"])
    coverage_file = OUTPUT / "class_coverage.csv"
    if coverage_file.exists():
        class_counts = defaultdict(lambda: [0, 0, 0])
        for row in read_csv(OUTPUT / "predictions_zero.csv"):
            if row["method"] == "D":
                count = class_counts[row["true_label"]]
                count[0] += 1
                count[1] += int(row["correct_top1"])
                count[2] += int(row["correct_top5"])
        exported = read_csv(coverage_file)
        assert len(exported) == len(classes)
        for row in exported:
            n, top1, top5 = class_counts[row["label"]]
            assert [int(row[key]) for key in ("n", "top1_count", "top5_count")] == [n, top1, top5]
            assert np.isclose(float(row["top1"]), top1 / n) and np.isclose(float(row["top5"]), top5 / n)

    sample_file = OUTPUT / "figure_sample_manifest.csv"
    if sample_file.exists():
        from formal_common import FOOD
        for row in read_csv(sample_file):
            assert test[row["sample_id"]] == row["label"]
            image = FOOD / row["path_in_food101"]
            if image.exists():
                assert digest(image) == row["sha256"]

    for comparison in zero_report["contrasts"]:
        old, new = correct[comparison["reference"]], correct[comparison["new"]]
        bins = Counter(new[key] - old[key] for key in test)
        assert bins[1] == comparison["corrected"] and bins[-1] == comparison["lost"]
        assert np.isclose((bins[1] - bins[-1]) / len(test), comparison["delta"])
        assert -1 <= comparison["low"] <= comparison["high"] <= 1

    if not parsed.zero_only:
        ablation = load("prompt_ablation")
        if "omissions" in ablation:
            variants = ablation["single_templates"] + ablation["omissions"]
            result_by_method = {row["method"]: row for row in variants}
            inspect_predictions(OUTPUT / "predictions_ablation.csv", result_by_method, test, classes)
            ablation_rows = read_csv(OUTPUT / "predictions_ablation.csv")
            gains_losses = defaultdict(lambda: [0, 0])
            for row in ablation_rows:
                delta = int(row["correct_top1"]) - correct["D"][row["sample_id"]]
                gains_losses[row["method"]][0] += int(delta == 1)
                gains_losses[row["method"]][1] += int(delta == -1)
            for row in variants:
                assert gains_losses[row["method"]] == [row["gains_vs_D"], row["losses_vs_D"]]
                assert row["top1_count"] - zero_results["D"]["top1_count"] == row["gains_vs_D"] - row["losses_vs_D"]

        few = load("few_results")
        expected = {f"E{r['shots']}_{r['seed']}": r for r in few["runs"]}
        inspect_predictions(OUTPUT / "predictions_few.csv", expected, test, classes)
        history = read_csv(OUTPUT / "training_history.csv")
        for run in few["runs"]:
            logs = [r for r in history if (int(r["shots"]), int(r["seed"])) == (run["shots"], run["seed"])]
            assert [int(r["epoch"]) for r in logs] == list(range(1, PROTOCOL["epochs"] + 1))
            best = max(logs, key=lambda r: (float(r["val_top1"]), -float(r["val_loss"])))
            assert run["best_epoch"] == int(best["epoch"])
        for shots, summary in few["by_shots"].items():
            for metric, stat in summary.items():
                values = [r[metric] for r in few["runs"] if str(r["shots"]) == shots]
                assert np.isclose(np.mean(values), stat["mean"])
                assert np.isclose(np.std(values, ddof=1), stat["sd"])
    write_json(OUTPUT / ("validation_zero.json" if parsed.zero_only else "validation_complete.json"), {
        "status": "pass",
        "test_size": len(test),
        "validation_size": len(validation),
        "zero_shot_runs": len(zero_results),
        "few_shot_runs": 0 if parsed.zero_only else 12,
        "protocol_sha256": digest(CONFIG),
    })
    print("Exported predictions, data splits, metrics and checkpoints agree.")


if __name__ == "__main__":
    main()
