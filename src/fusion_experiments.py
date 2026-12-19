"""Export matched-evaluation predictions or run missing-input ablations on CPU."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import fusion_config as FC
from .fusion_model import FusionModel
from .fusion_train import EmbCache, predict_modality, train
from .matched_benchmark import auroc, choose_thresholds, digest, error_summary


MODES = ("learned", "zero")
SPLITS = ("train", "val", "test")
SEEDS = (17, 42, 73)
DEVICE = torch.device("cpu")


def load_model(checkpoint):
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    if state.get("modalities") != FC.MODALITIES:
        raise ValueError("Checkpoint modality order differs from the repository configuration")
    for mod, spec in FC.TASK_SPECS.items():
        saved = state.get("task_specs", {}).get(mod, {})
        if saved.get("classes") != spec["classes"] or saved.get("type") != spec["type"]:
            raise ValueError(f"{mod}: checkpoint label contract differs from configuration")
    model = FusionModel(missing_input=state.get("missing_input", "learned"))
    model.load_state_dict(state["model_state"])
    return model, state


def cache_input(directory, mod, split):
    cache = EmbCache(mod, split, directory, allow_pickle=False)
    labs = cache.label.numpy()
    spec = FC.TASK_SPECS[mod]
    if cache.emb.ndim != 2 or cache.emb.shape[1] != FC.EMBED_DIM or not torch.isfinite(cache.emb).all():
        raise ValueError(f"{mod}/{split}: invalid embedding shape or values")
    if spec["type"] == "multilabel":
        if labs.shape != (len(cache), spec["n_out"]) or not np.isin(labs, [0, 1]).all():
            raise ValueError(f"{mod}/{split}: invalid multilabel targets")
    elif labs.shape != (len(cache),) or not np.isin(labs, np.arange(spec["n_out"])).all():
        raise ValueError(f"{mod}/{split}: invalid multiclass targets")
    return cache


def probabilities(model, cache):
    logits = torch.from_numpy(predict_modality(model, cache, DEVICE))
    if not torch.isfinite(logits).all():
        raise ValueError(f"{cache.mod}: non-finite logits")
    return (logits.sigmoid() if cache.mod == "xray" else logits.softmax(dim=1)).numpy()


def export_predictions(args):
    model, _ = load_model(args.checkpoint)
    cache = cache_input(args.cache_dir, args.modality, args.split)
    classes = FC.TASK_SPECS[args.modality]["classes"]
    prediction = probabilities(model, cache)
    fields = ["sample_id", "split"]
    labels = [f"true_{name}" for name in classes] if args.modality == "xray" else ["true_class"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields + labels + [f"score_{name}" for name in classes])
        truth = cache.label.numpy().reshape(len(cache), -1)
        for sample, y, p in zip(cache.ids, truth, prediction):
            writer.writerow([sample, args.split, *y.astype(int), *p])
    metadata = {"modality": args.modality, "split": args.split, "class_order": classes,
                "checkpoint_sha256": digest(args.checkpoint),
                "cache_sha256": digest(args.cache_dir / f"{args.modality}_{args.split}.npz")}
    args.output.with_suffix(".provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


def ablation(args):
    if args.output.exists() and not args.output.is_dir():
        raise ValueError("Use a new output directory")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory for a new ablation")
    test = {}
    inputs = {}
    for mod in FC.MODALITIES:
        indices = {}
        hashes = set()
        for split in SPLITS:
            path = args.cache_dir / f"{mod}_{split}.npz"
            cache = cache_input(args.cache_dir, mod, split)
            indices[split] = set(cache.ids)
            with np.load(path, allow_pickle=False) as source:
                sha = str(source["checkpoint_sha256"])
                if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                    raise ValueError(f"{mod}/{split}: missing or invalid encoder checkpoint SHA-256")
                hashes.add(sha)
            inputs[f"{mod}_{split}"] = digest(path)
            if split == "test":
                test[mod] = cache
        if len(hashes) != 1:
            raise ValueError(f"{mod}: split caches came from different encoder checkpoints")
        if sum(map(len, indices.values())) != len(set.union(*indices.values())):
            raise ValueError(f"{mod}: cache sample IDs overlap between splits")

    # Train and select using validation data for every run before scoring any test split.
    runs = []
    for seed in SEEDS:
        for mode in MODES:
            run_dir = args.output / f"{mode}-seed-{seed}"
            cfg = FC.FusionRunConfig(seed=seed)
            train(cfg, DEVICE, missing_input=mode, cache_dir=args.cache_dir, run_dir=run_dir)
            runs.append((seed, mode, run_dir / "fusion_best.pt"))

    rows = []
    for seed, mode, checkpoint in runs:
        model, state = load_model(checkpoint)
        for mod, cache in test.items():
            target = cache.label.numpy()
            if mod != "xray":
                target = np.eye(FC.TASK_SPECS[mod]["n_out"])[target]
            rows.append({"seed": seed, "mode": mode, "modality": mod, "n_test": len(cache),
                         "epoch": state["epoch"], "test_auroc": auroc(target, probabilities(model, cache))})
    with (args.output / "ablation_runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for mod in FC.MODALITIES:
        values = {mode: np.array([row["test_auroc"] for row in rows
                                  if row["mode"] == mode and row["modality"] == mod]) for mode in MODES}
        delta = values["learned"] - values["zero"]
        summary.append({"modality": mod, "metric": FC.TASK_SPECS[mod]["primary"], "n_test": len(test[mod]),
                        "learned_mean": float(values["learned"].mean()),
                        "learned_seed_sd": float(values["learned"].std(ddof=1)),
                        "zero_mean": float(values["zero"].mean()),
                        "zero_seed_sd": float(values["zero"].std(ddof=1)),
                        "learned_minus_zero_by_seed": delta.tolist()})
    result = {"seeds": SEEDS, "cache_sha256": inputs, "runs": rows, "summary": summary}
    (args.output / "ablation_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def routed_baseline(args):
    """Tune per-modality linear heads on the same frozen embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import MultiOutputClassifier

    fusion, _ = load_model(args.checkpoint)
    rows = []
    for mod, spec in FC.TASK_SPECS.items():
        training, validation, test = [cache_input(args.cache_dir, mod, split) for split in SPLITS]
        inputs = {}
        hashes = set()
        for split in SPLITS:
            path = args.cache_dir / f"{mod}_{split}.npz"
            with np.load(path, allow_pickle=False) as packed:
                hashes.add(str(packed["checkpoint_sha256"]))
            inputs[split] = digest(path)
        if len(hashes) != 1:
            raise ValueError(f"{mod}: split caches came from different checkpoints")
        indices = [set(item.ids) for item in (training, validation, test)]
        if sum(map(len, indices)) != len(set.union(*indices)):
            raise ValueError(f"{mod}: sample IDs overlap between splits")
        class_count = spec["n_out"]

        def encoded(cache):
            return torch.nn.functional.layer_norm(cache.emb, (FC.EMBED_DIM,)).numpy()

        def predict(model, features):
            prob = model.predict_proba(features)
            return np.stack([part[:, 1] for part in prob], axis=1) if mod == "xray" else prob

        def truth(cache):
            y = cache.label.numpy()
            return y if mod == "xray" else np.eye(class_count)[y]

        x_train, x_val, x_test = map(encoded, (training, validation, test))
        labels = training.label.numpy()
        y_val, y_test = truth(validation), truth(test)
        if mod != "xray" and not np.array_equal(np.unique(labels), np.arange(class_count)):
            raise ValueError(f"{mod}: training cache does not contain all classes")
        candidates = []
        for c in (0.01, 0.1, 1.0):
            head = LogisticRegression(C=c, max_iter=1000)
            if mod == "xray":
                head = MultiOutputClassifier(head)
            head.fit(x_train, labels)
            val_prob = predict(head, x_val)
            candidates.append((auroc(y_val, val_prob), c, head, val_prob))
        val_score, c, best, val_prob = max(candidates, key=lambda item: item[0])
        route = predict(best, x_test)
        shared = probabilities(fusion, test)
        route_cut, shared_cut = (None, None)
        if mod == "xray":
            route_cut = choose_thresholds(y_val, val_prob)
            shared_cut = choose_thresholds(y_val, probabilities(fusion, validation))
        route_errors, _ = error_summary(y_test, route, spec["classes"], route_cut)
        shared_errors, _ = error_summary(y_test, shared, spec["classes"], shared_cut)
        route_score, shared_score = auroc(y_test, route), auroc(y_test, shared)
        rows.append({"modality": mod, "metric": spec["primary"], "n_test": len(test),
                     "route_val_auroc": val_score, "C": c, "routed_auroc": route_score,
                     "fusion_auroc": shared_score, "fusion_minus_route": shared_score - route_score,
                     "route_errors": route_errors, "fusion_errors": shared_errors, "cache_sha256": inputs})
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"fusion_checkpoint_sha256": digest(args.checkpoint), "comparisons": rows}
    (args.output / "routed_baseline.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(rows, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--modality", choices=FC.MODALITIES, required=True)
    export.add_argument("--split", choices=("val", "test"), required=True)
    run = sub.add_parser("ablate")
    route = sub.add_parser("route")
    route.add_argument("--checkpoint", type=Path, required=True)
    for command in (export, run, route):
        command.add_argument("--cache-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        {"export": export_predictions, "ablate": ablation, "route": routed_baseline}[args.command](args)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
