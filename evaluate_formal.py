"""Evaluate zero-shot prompts, learn linear probes, and export reproducible scores."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from formal_common import OUTPUT, PROTOCOL, read_csv, write_csv, write_json


def complete_features(split):
    state = json.loads((OUTPUT / f"features_{split}_progress.json").read_text(encoding="utf-8"))
    rows = read_csv(OUTPUT / f"features_{split}_manifest.csv")
    features = np.load(OUTPUT / f"features_{split}.npy")
    if state["completed"] != state["total"] or len(features) != len(rows) or len(rows) != state["total"]:
        raise ValueError(f"{split} feature cache is incomplete")
    if not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
        raise ValueError(f"{split} feature cache contains invalid embeddings")
    return features, rows, state


def summarize(scores, truth, classes):
    """Compute top-k accuracy and macro F1 from a single score matrix."""
    rank = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    prediction = rank[:, 0]
    right = prediction == truth
    right5 = (rank == truth[:, None]).any(axis=1)
    count = len(classes)
    table = np.bincount(count * truth + prediction, minlength=count * count).reshape(count, count)
    true_counts = table.sum(axis=1)
    pred_counts = table.sum(axis=0)
    hits = table.diagonal()
    f1 = 2 * hits / (true_counts + pred_counts)
    return {
        "n": len(truth), "top1_count": int(right.sum()), "top5_count": int(right5.sum()),
        "top1": float(right.mean()), "top5": float(right5.mean()), "macro_f1": float(f1.mean()),
    }, rank, right, right5, table


def prediction_rows(method, rows, scores, ranks, right, right5, classes):
    for i, (row, top) in enumerate(zip(rows, ranks)):
        yield {
            "method": method, "sample_id": row["sample_id"], "true_label": row["label"],
            "prediction": classes[top[0]], "top5_labels": "|".join(classes[k] for k in top),
            "score_top1": float(scores[i, top[0]]), "score_true": float(scores[i, int(row["label_id"])]),
            "score_margin": float(scores[i, top[0]] - scores[i, top[1]]),
            "correct_top1": int(right[i]), "correct_top5": int(right5[i]),
        }


def save_predictions(path, predictions):
    fields = ["method", "sample_id", "true_label", "prediction", "top5_labels", "score_top1",
              "score_true", "score_margin", "correct_top1", "correct_top5"]
    write_csv(path, predictions, fields)


def paired_ci(new, reference, labels, rng):
    diff = new.astype(int) - reference.astype(int)
    total = np.zeros(PROTOCOL["bootstrap_repetitions"], dtype=int)
    # For the mean paired difference it is sufficient to resample counts of -1, 0 and +1.
    for category in np.unique(labels):
        subset = diff[labels == category]
        counts = np.bincount(subset + 1, minlength=3)
        draws = rng.multinomial(len(subset), counts / len(subset), size=len(total))
        total += draws[:, 2] - draws[:, 0]
    low, high = np.quantile(total / len(diff), [0.025, 0.975])
    return {
        "delta": float(diff.mean()), "low": float(low), "high": float(high),
        "corrected": int((diff == 1).sum()), "lost": int((diff == -1).sum()),
    }


def run_zero(features, rows, truth, classes, state):
    """Score all fixed prompt groups on identical normalized image features."""
    prototypes = np.load(OUTPUT / "text_prototypes.npz")
    zero_results, correct, confusion, predictions = {}, {}, {}, []
    for group in PROTOCOL["prompts"]:
        start = perf_counter()
        scores = features @ prototypes[group].T
        scoring_seconds = perf_counter() - start
        metrics, rank, right, right5, table = summarize(scores, truth, classes)
        zero_results[group] = {**metrics, "score_seconds": scoring_seconds}
        correct[group] = right
        confusion[group] = table
        predictions.extend(prediction_rows(group, rows, scores, rank, right, right5, classes))
        write_csv(OUTPUT / f"confusion_{group}.csv",
                  [{"true_label": name, **dict(zip(classes, values))} for name, values in zip(classes, table)])
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    comparisons = [
        {"new": new, "reference": old, **paired_ci(correct[new], correct[old], truth, rng)}
        for new, old in PROTOCOL["primary_contrasts"]
    ]
    group = PROTOCOL["error_example_method"]
    counts = confusion[group].copy()
    np.fill_diagonal(counts, 0)
    pairs = sorted(((int(counts[i, j]), i, j) for i, j in zip(*counts.nonzero())),
                   key=lambda item: (-item[0], item[1], item[2]))
    examples = []
    for count, i, j in pairs[:3]:
        candidates = [p for p in predictions if p["method"] == group and p["true_label"] == classes[i]
                      and p["prediction"] == classes[j]]
        example = min(candidates, key=lambda p: (-p["score_margin"], p["sample_id"]))
        examples.append({**example, "pair_count": count})
    write_csv(OUTPUT / "error_cases.csv", examples)
    write_csv(OUTPUT / "confusion_pairs.csv",
              [{"true": classes[i], "predicted": classes[j], "count": count} for count, i, j in pairs])
    save_predictions(OUTPUT / "predictions_zero.csv", predictions)
    write_json(OUTPUT / "zero_results.json", {
        "groups": zero_results, "contrasts": comparisons, "encoder_seconds": state["encoder_seconds"],
    })
    for key, metrics in zero_results.items():
        print(f"{key}: Top-1 {metrics['top1']:.4%}, Top-5 {metrics['top5']:.4%}, Macro-F1 {metrics['macro_f1']:.4f}",
              flush=True)


def run_prompt_ablation(features, rows, truth, classes):
    """Compare the full ensemble with each single template and each template omission."""
    from encode_features import encode_prompt_vectors, load_model

    templates = PROTOCOL["prompts"]["D"]
    model, _ = load_model()
    vectors = encode_prompt_vectors(model, classes, templates)

    def prototype(indices):
        return nn.functional.normalize(vectors[:, indices].mean(dim=1), dim=-1).numpy()

    with np.load(OUTPUT / "text_prototypes.npz") as stored:
        ensemble = prototype(list(range(len(templates))))
        if not np.allclose(ensemble, stored["D"], atol=1e-5):
            raise ValueError("Re-encoded ensemble does not match the main experiment")
        ensemble_scores = features @ stored["D"].T

    baseline, _, baseline_correct, _, _ = summarize(ensemble_scores, truth, classes)
    primary = json.loads((OUTPUT / "zero_results.json").read_text(encoding="utf-8"))
    if baseline["top1_count"] != primary["groups"]["D"]["top1_count"]:
        raise ValueError("The four-template baseline does not match the main experiment")

    singles, omissions, predictions = [], [], []
    for index, template in enumerate(templates):
        for kind, indices in (
            ("single", [index]),
            ("drop", [i for i in range(len(templates)) if i != index]),
        ):
            name = f"{kind}_{index + 1}"
            scores = features @ prototype(indices).T
            metrics, ranks, right, right5, _ = summarize(scores, truth, classes)
            gains = int((right & ~baseline_correct).sum())
            losses = int((~right & baseline_correct).sum())
            result = {
                "method": name, "template": template, **metrics,
                "gains_vs_D": gains, "losses_vs_D": losses,
            }
            (singles if kind == "single" else omissions).append(result)
            predictions.extend(prediction_rows(name, rows, scores, ranks, right, right5, classes))
            print(f"{name}: Top-1 {metrics['top1']:.4%}, Top-5 {metrics['top5']:.4%}, gains {gains}, losses {losses}", flush=True)

    if singles[0]["top1_count"] != primary["groups"]["C"]["top1_count"]:
        raise ValueError("The official template does not match the main experiment")
    save_predictions(OUTPUT / "predictions_ablation.csv", predictions)
    write_json(OUTPUT / "prompt_ablation.json", {
        "baseline": baseline, "single_templates": singles, "omissions": omissions,
    })


def fit_probe(x, y, xv, yv, num_classes, seed):
    """Train a linear classifier on cached features and select by validation accuracy."""
    permutation = torch.Generator().manual_seed(seed)
    probe = nn.Linear(x.shape[1], num_classes)
    with torch.no_grad():
        probe.weight.zero_()
        probe.bias.zero_()
    optimizer = torch.optim.Adam(probe.parameters(), lr=PROTOCOL["learning_rate"])
    best_key, best_state, best_epoch = None, None, None
    logs = []
    start = perf_counter()
    for epoch in range(1, PROTOCOL["epochs"] + 1):
        order = torch.randperm(len(x), generator=permutation)
        loss_total = 0.0
        for batch in order.split(PROTOCOL["batch_size"]):
            scores = probe(x[batch])
            # Apply L2 only to classifier weights, keeping the bias unpenalized.
            loss = cross_entropy(scores, y[batch]) + 0.5 * PROTOCOL["l2"] * probe.weight.square().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(batch)
        with torch.no_grad():
            valid_scores = probe(xv)
            valid_loss = cross_entropy(valid_scores, yv).item()
            valid_correct = int((valid_scores.argmax(dim=1) == yv).sum().item())
        # Prefer higher validation accuracy; break ties using validation cross-entropy.
        key = (valid_correct, -valid_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {name: value.detach().clone() for name, value in probe.state_dict().items()}
        logs.append({"epoch": epoch, "train_objective": loss_total / len(x), "val_loss": valid_loss,
                     "val_top1": valid_correct / len(xv)})
    probe.load_state_dict(best_state)
    return probe, logs, best_epoch, perf_counter() - start


def run_few(features, rows, truth, classes):
    """Evaluate each shot count and sampling seed against the same official test set."""
    x_train, train_rows, _ = complete_features("train")
    indices = {row["sample_id"]: i for i, row in enumerate(train_rows)}
    train_labels = torch.tensor([int(row["label_id"]) for row in train_rows])
    train_features, test_features = torch.from_numpy(x_train), torch.from_numpy(features)
    membership = read_csv(OUTPUT / "split_manifest.csv")
    valid_indices = [indices[row["sample_id"]] for row in membership if row["role"] == "validation"]
    split = defaultdict(list)
    for row in membership:
        if row["role"] == "train":
            split[int(row["seed"])].append((int(row["shot_rank"]), indices[row["sample_id"]]))
    if any(set(valid_indices) & {i for _, i in seed_set} for seed_set in split.values()):
        raise ValueError("Validation and training overlap")
    xv, yv = train_features[valid_indices], train_labels[valid_indices]
    torch.set_num_threads(4)
    runs, logs, predictions = [], [], []
    for shots in PROTOCOL["shot_counts"]:
        for seed in PROTOCOL["training_seeds"]:
            train_indices = [i for rank, i in split[seed] if rank <= shots]
            if len(set(train_indices)) != shots * len(classes):
                raise ValueError("Invalid training count")
            probe, history, epoch, train_seconds = fit_probe(
                train_features[train_indices], train_labels[train_indices], xv, yv, len(classes), seed
            )
            with torch.inference_mode():
                t0 = perf_counter()
                scores = probe(test_features).numpy()
                score_seconds = perf_counter() - t0
            metrics, rank, right, right5, table = summarize(scores, truth, classes)
            method = f"E{shots}_{seed}"
            predictions.extend(prediction_rows(method, rows, scores, rank, right, right5, classes))
            logs.extend({"shots": shots, "seed": seed, **row} for row in history)
            runs.append({
                "shots": shots, "seed": seed, "best_epoch": epoch, "training_seconds": train_seconds,
                "score_seconds": score_seconds, "validation_top1": history[epoch - 1]["val_top1"],
                **metrics,
            })
            print(f"{method}: Top-1 {metrics['top1']:.4%}, epoch {epoch}, {train_seconds:.2f} s", flush=True)
    summary = {}
    for shots in PROTOCOL["shot_counts"]:
        group = [run for run in runs if run["shots"] == shots]
        summary[shots] = {
            key: {"mean": float(np.mean([run[key] for run in group])),
                  "sd": float(np.std([run[key] for run in group], ddof=1))}
            for key in ("top1", "top5", "macro_f1", "training_seconds")
        }
    write_csv(OUTPUT / "few_runs.csv", runs)
    write_csv(OUTPUT / "training_history.csv", logs)
    save_predictions(OUTPUT / "predictions_few.csv", predictions)
    write_json(OUTPUT / "few_results.json", {"by_shots": summary, "runs": runs})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["zero", "few", "prompt-ablation"])
    args = parser.parse_args()
    classes = json.loads((OUTPUT / "classes.json").read_text(encoding="utf-8"))
    features, rows, state = complete_features("test")
    truth = np.array([int(row["label_id"]) for row in rows])
    if args.mode == "zero":
        run_zero(features, rows, truth, classes, state)
    elif args.mode == "prompt-ablation":
        run_prompt_ablation(features, rows, truth, classes)
    else:
        run_few(features, rows, truth, classes)


if __name__ == "__main__":
    main()
