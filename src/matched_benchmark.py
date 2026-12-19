"""Evaluate paired standalone and fusion predictions on a locked cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

from . import fusion_config as FC


def read_csv(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)):
        raise ValueError(f"{path.name}: empty or duplicate CSV headers")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def indexed(frame: pd.DataFrame, name: str, role: str) -> pd.DataFrame:
    if "sample_id" not in frame or "split" not in frame:
        raise ValueError(f"{name}: sample_id and split columns are required")
    if frame.empty or set(frame["split"]) != {role}:
        raise ValueError(f"{name}: expected nonempty {role} split only")
    ids = frame["sample_id"]
    if (ids.str.strip() == "").any() or ids.duplicated().any():
        raise ValueError(f"{name}: empty or duplicate sample IDs")
    return frame.set_index("sample_id")


def targets(frame, modality, classes):
    if modality == "xray":
        columns = [f"true_{c}" for c in classes]
        truth = frame[columns].to_numpy(dtype=float)
        if not np.isin(truth, [0, 1]).all():
            raise ValueError("Expected binary labels for each X-ray finding")
        return truth.astype(int)
    codes = frame["true_class"].to_numpy(dtype=float)
    if not np.isin(codes, np.arange(len(classes))).all():
        raise ValueError("Multiclass labels must use the documented class indices")
    return np.eye(len(classes), dtype=int)[codes.astype(int)]


def normalize_native(frame, modality, classes):
    """Accept the repository's three standalone evaluator CSV formats."""
    if "sample_id" in frame:
        return frame
    if modality == "xray":
        return frame.rename(columns={"Image Index": "sample_id", "Patient ID": "patient_id"})
    sample = "FileName" if modality == "echo" else "patient_id"
    frame = frame.assign(sample_id=frame[sample])
    return frame.rename(columns={
        f"prob_{i}_{label.replace(' ', '')}": f"score_{label}"
        for i, label in enumerate(classes)
    })


def align(frame, reference, modality, classes, role, name):
    predictions = indexed(normalize_native(frame, modality, classes), name, role)
    missing = reference.index.difference(predictions.index)
    extra = predictions.index.difference(reference.index)
    if len(missing) or len(extra):
        raise ValueError(f"{name}: cohort mismatch ({len(missing)} missing, {len(extra)} extra IDs)")
    predictions = predictions.reindex(reference.index)
    if not np.array_equal(targets(predictions, modality, classes),
                          targets(reference, modality, classes)):
        raise ValueError(f"{name}: labels disagree with locked cohort")
    if "patient_id" in predictions and not predictions["patient_id"].equals(reference["patient_id"]):
        raise ValueError(f"{name}: patient grouping disagrees with locked cohort")
    prob = predictions[[f"score_{c}" for c in classes]].to_numpy(dtype=float)
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError(f"{name}: scores must be finite probabilities in [0, 1]")
    if modality != "xray" and not np.allclose(prob.sum(axis=1), 1, atol=1e-5):
        raise ValueError(f"{name}: multiclass probabilities must sum to 1")
    return prob


def cohort_split(cohort, role):
    return indexed(cohort[cohort["split"] == role], "cohort", role)


def auroc(truth, scores):
    return float(roc_auc_score(truth, scores, average="macro"))


def paired_interval(truth, standalone, fusion, patient, iterations, seed):
    groups = list(pd.Series(np.arange(len(patient))).groupby(patient, sort=False).indices.values())
    if len(groups) < 30:
        return {"interval": None, "valid_replicates": 0, "reason": "fewer than 30 patient groups"}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(iterations):
        selection = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        labels = truth[selection]
        if ((labels.sum(axis=0) == 0) | (labels.sum(axis=0) == len(labels))).any():
            continue
        draws.append(auroc(labels, fusion[selection]) - auroc(labels, standalone[selection]))
    interval = np.percentile(draws, [2.5, 97.5]).tolist() if len(draws) >= 0.9 * iterations else None
    return {"interval": interval, "valid_replicates": len(draws),
            "reason": None if interval else "too many resamples missing a class"}


def choose_thresholds(truth, scores):
    values = []
    for labels, probabilities in zip(truth.T, scores.T):
        if len(np.unique(labels)) != 2:
            raise ValueError("X-ray validation needs positives and negatives for every label")
        precision, recall, thresholds = precision_recall_curve(labels, probabilities)
        denominator = precision[:-1] + recall[:-1]
        f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator, out=np.zeros_like(denominator),
                       where=denominator > 0)
        values.append(float(thresholds[np.argmax(f1)]))
    return np.array(values)


def error_summary(truth, scores, classes, thresholds=None):
    detail = {}
    if thresholds is None:
        prediction = scores.argmax(axis=1)
        matrix = confusion_matrix(truth.argmax(axis=1), prediction, labels=np.arange(len(classes)))
        correct = prediction == truth.argmax(axis=1)
    else:
        prediction = scores >= thresholds
        matrix = None
        correct = prediction == truth
    for i, name in enumerate(classes):
        observed = truth[:, i]
        positive = prediction == i if matrix is not None else prediction[:, i]
        tp = int((positive & (observed == 1)).sum())
        support = int(observed.sum())
        detail[name] = {
            "support": support,
            "auroc": float(roc_auc_score(observed, scores[:, i])),
            "recall": tp / support,
            "precision": tp / int(positive.sum()) if positive.any() else None,
            "f1": float(f1_score(observed, positive, zero_division=0)),
        }
        if thresholds is not None:
            detail[name].update(average_precision=float(average_precision_score(observed, scores[:, i])),
                                validation_threshold=float(thresholds[i]))
    return {"per_class": detail, "confusion": matrix.tolist() if matrix is not None else None}, correct


def benchmark(modality, cohort, standalone_test, fusion_test,
              standalone_val=None, fusion_val=None, iterations=1000, seed=42):
    spec = FC.TASK_SPECS[modality]
    classes = spec["classes"]
    if not {"sample_id", "patient_id", "split"} <= set(cohort):
        raise ValueError("Cohort requires sample_id, patient_id and split columns")
    if cohort["sample_id"].duplicated().any() or (cohort["patient_id"].str.strip() == "").any():
        raise ValueError("Cohort contains duplicate samples or missing patient groups")
    if not set(cohort["split"]) <= {"train", "val", "test"}:
        raise ValueError("Unknown cohort split")
    if (cohort.groupby("patient_id")["split"].nunique() > 1).any():
        raise ValueError("Patient overlap between cohort splits")
    ref = cohort_split(cohort, "test")
    truth = targets(ref, modality, classes)
    if ((truth.sum(axis=0) == 0) | (truth.sum(axis=0) == len(truth))).any():
        raise ValueError("Test split does not support AUROC for every declared class")
    standalone = align(standalone_test, ref, modality, classes, "test", "standalone")
    fusion = align(fusion_test, ref, modality, classes, "test", "fusion")
    thresholds = (None, None)
    if modality == "xray":
        if standalone_val is None or fusion_val is None:
            raise ValueError("X-ray requires both validation prediction files for threshold selection")
        val = cohort_split(cohort, "val")
        thresholds = tuple(
            choose_thresholds(targets(val, modality, classes), align(p, val, modality, classes, "val", name))
            for p, name in ((standalone_val, "standalone validation"), (fusion_val, "fusion validation"))
        )
    first, correct_s = error_summary(truth, standalone, classes, thresholds[0])
    second, correct_f = error_summary(truth, fusion, classes, thresholds[1])
    by_class = {}
    for i, name in enumerate(classes):
        a = correct_s[:, i] if modality == "xray" else correct_s[truth[:, i] == 1]
        b = correct_f[:, i] if modality == "xray" else correct_f[truth[:, i] == 1]
        by_class[name] = {"standalone_only_correct": int((a & ~b).sum()),
                          "fusion_only_correct": int((b & ~a).sum())}
    s, f = auroc(truth, standalone), auroc(truth, fusion)
    return {
        "modality": modality, "metric": spec["primary"], "class_order": classes,
        "n_test": len(ref), "n_patients": int(ref["patient_id"].nunique()),
        "standalone": s, "fusion": f, "paired_delta": f - s,
        "bootstrap_95": paired_interval(truth, standalone, fusion, ref["patient_id"].to_numpy(),
                                         iterations, seed),
        "bootstrap_seed": seed, "bootstrap_requested": iterations, "standalone_errors": first,
        "fusion_errors": second, "disagreements": by_class,
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", required=True, choices=FC.MODALITIES)
    for name in ("cohort", "standalone-test", "fusion-test", "standalone-val", "fusion-val"):
        parser.add_argument(f"--{name}", type=Path, required=not name.endswith("-val"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("Use at least 100 bootstrap replicates")
    keys = ("cohort", "standalone_test", "fusion_test", "standalone_val", "fusion_val")
    paths = [getattr(args, key) for key in keys]
    try:
        result = benchmark(args.modality, *(read_csv(p) if p else None for p in paths),
                           iterations=args.bootstrap, seed=args.seed)
        result["input_sha256"] = {key: digest(path) for key, path in zip(keys, paths) if path}
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "matched_benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output / "matched_benchmark.csv").open("w", newline="") as stream:
        fields = ("modality", "n_test", "n_patients", "metric", "standalone", "fusion", "paired_delta")
        writer = csv.DictWriter(stream, fieldnames=fields + ("ci_low", "ci_high"))
        writer.writeheader()
        low, high = result["bootstrap_95"]["interval"] or (None, None)
        writer.writerow({**{key: result[key] for key in fields}, "ci_low": low, "ci_high": high})


if __name__ == "__main__":
    main()
