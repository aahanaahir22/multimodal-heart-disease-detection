"""Cloud training orchestration for the existing research models.

Run from the repository root. Datasets remain in cloud-mounted storage.
The runner never downloads restricted data, invents labels or publishes weights.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "outputs"
PROCESSED = ROOT / "data/processed"
STAGES = ("xray", "echo", "mri", "fusion")
SPECS = {
    "xray": ("explore", "train", "evaluate", "densenet121", "", "split_index.csv", "Patient ID"),
    "echo": ("echo_explore", "echo_train", "echo_evaluate", "echo_cnn_lstm", "echo", "echo/echo_index.csv", "FileName"),
    "mri": ("mri_explore", "mri_train", "mri_evaluate", "mri_resnet18_bilstm", "mri", "mri/split_index.csv", "patient_id"),
}
NORM_FILES = ("echo/norm_stats.json", "mri/norm_stats.json")


def run(*args):
    print("+", *args, flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


def require(path):
    if not path.exists():
        raise RuntimeError(f"Missing input: {path}")
    return path


def check_raw(stage):
    if stage == "xray":
        require(RAW / "Data_Entry_2017.csv")
        if not any(any(p.is_file() for p in folder.rglob("*.png")) for folder in RAW.glob("images_*")):
            raise RuntimeError("Place extracted NIH images_001...images_012 under data/raw.")
    elif stage == "echo":
        base = RAW / "echonet/EchoNet-Dynamic"
        require(base / "FileList.csv")
        if not any(require(base / "Videos").glob("*.avi")):
            raise RuntimeError("No authorized EchoNet AVI videos were found.")
    elif stage == "mri":
        base = require(RAW / "acdc/training")
        patients = list(base.glob("patient*"))
        if not patients:
            raise RuntimeError("No labeled ACDC patient directories were found.")
        for p in patients:
            require(p / "Info.cfg")


def check_split(stage):
    _, _, _, _, _, idx, patient_key = SPECS[stage]
    with require(PROCESSED / idx).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{stage}: empty dataset index")
    sets = {k: set() for k in ("train", "val", "test")}
    counts = dict.fromkeys(sets, 0)
    for row in rows:
        split = (row.get("split") or row.get("Split") or "").lower()
        if split not in sets:
            raise RuntimeError(f"{stage}: unexpected split {split}")
        sets[split].add(row[patient_key])
        counts[split] += 1
    if not all(counts.values()) or any(sets[a] & sets[b] for a,b in (("train","val"),("train","test"),("val","test"))):
        raise RuntimeError(f"{stage}: empty split or patient leakage: {counts}")
    print(f"{stage}: {counts}; no patient identifier overlap.")
    # Guard against stale, relocated, or incomplete absolute path caches.
    path_fields = ("ed_path", "es_path") if stage == "mri" else ("path",)
    for key in path_fields:
        if key not in rows[0]:
            raise RuntimeError(f"{stage}: expected index column {key}")
        bad = sum(not Path(row[key]).is_file() for row in rows)
        if bad:
            raise RuntimeError(f"{stage}: {bad} unresolved files in {key}; rerun exploration.")
    return counts


def digest(path):
    h = hashlib.sha256()
    with require(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_git_revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def write_manifest(stage, files, counts):
    dest = OUT / "training_manifests" / (stage + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = {"stage": stage, "git_revision": get_git_revision(),
            "split_counts": counts, "artifacts": {str(p.relative_to(ROOT)): digest(p) for p in files},
            "status": "training_and_evaluation_commands_completed",
            "scope": "research only; fusion is evaluated single-modality-present; fusion CSV standalone_baseline values are historical README references, not refreshed standalone metrics"}
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(dest)
    print("Saved manifest:", dest)


def train_stage(stage, resume=False):
    explore, train, evaluate, name, sub, idx, _ = SPECS[stage]
    check_raw(stage)
    ckpt_dir = OUT / "checkpoints" / sub
    best, last = (ckpt_dir / (name + suffix + ".pt") for suffix in ("_best", "_last"))
    if not resume and (best.exists() or last.exists()):
        raise RuntimeError(f"{stage}: checkpoints already exist. Use a new run directory or explicitly resume.")
    if resume:
        require(last)
        require(PROCESSED / idx)
    else:
        run("src." + explore)
    counts = check_split(stage)
    args = ["src." + train]
    if resume:
        args.append("--resume")
    run(*args)
    require(best)
    run("src." + evaluate)
    pred = require(OUT / "logs" / sub / "test_predictions.csv")
    with pred.open(newline="") as f:
        observed = sum(1 for _ in csv.DictReader(f))
    if observed != counts["test"]:
        raise RuntimeError(f"{stage}: expected {counts['test']} held-out predictions, got {observed}")
    files = [best, last, OUT / "logs" / sub / "metrics.csv", pred, PROCESSED / idx]
    if stage in ("echo", "mri"):
        files.append(PROCESSED / stage / "norm_stats.json")
    write_manifest(stage, files, counts)


def train_fusion():
    paths = []
    counts = {}
    for stage, (_, _, _, name, sub, idx, _) in SPECS.items():
        manifest = require(OUT / "training_manifests" / (stage + ".json"))
        data = json.loads(manifest.read_text())
        if data["git_revision"] != get_git_revision():
            raise RuntimeError(f"{stage}: run was created from another source revision.")
        expected = OUT / "checkpoints" / sub / (name + "_best.pt")
        for path, sha in data["artifacts"].items():
            if digest(ROOT / path) != sha:
                raise RuntimeError(f"Artifact changed after evaluation: {path}")
        paths.append(expected)
        counts[stage] = check_split(stage)
    best = OUT / "checkpoints/fusion/fusion_best.pt"
    last = OUT / "checkpoints/fusion/fusion_last.pt"
    if best.exists() or last.exists():
        raise RuntimeError("Fusion checkpoints exist; preserve them and use a new run before retraining.")
    run("src.load_encoders")
    run("src.fusion_train", "--force_precompute")
    run("src.fusion_train", "--validate_only")
    metrics = OUT / "logs/fusion/single_modality_validation.csv"
    with require(metrics).open(newline="") as f:
        results = list(csv.DictReader(f))
    if {r["modality"] for r in results} != set(SPECS):
        raise RuntimeError("Fusion evaluation missing modalities")
    for row in results:
        if int(row["n_test"]) != counts[row["modality"]]["test"]:
            raise RuntimeError("Fusion evaluation used a truncated test set")
        score = float(row["fusion_pathway"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("Invalid fusion evaluation metric")
    write_manifest("fusion", paths + [best, last, metrics, OUT / "logs/fusion/metrics.csv"], counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*STAGES, "all"), required=True)
    parser.add_argument("--check-only", action="store_true", help="Check raw files and GPU, without training.")
    parser.add_argument("--resume", action="store_true", help="Resume one interrupted encoder run, not a smoke test.")
    args = parser.parse_args()
    if args.resume and args.stage not in SPECS:
        parser.error("--resume requires a single encoder stage")
    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage != "fusion":
            check_raw(stage)
    import torch
    import torchvision
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA NVIDIA GPU required by this cloud runner. Enable a GPU accelerator.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__, "Torchvision:", torchvision.__version__)
    if args.check_only:
        return
    for stage in stages:
        if stage == "fusion":
            train_fusion()
        else:
            train_stage(stage, resume=args.resume)


if __name__ == "__main__":
    main()
