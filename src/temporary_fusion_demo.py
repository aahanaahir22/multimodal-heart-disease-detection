"""Train and run the project's fusion head on generated embeddings."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import fusion_config as FC
from .fusion_model import FusionModel


DEMO_KIND = "SYNTHETIC EMBEDDINGS — SOFTWARE TEST ONLY"
DEVICE = torch.device("cpu")
SUBSETS = tuple(
    subset
    for size in range(1, len(FC.MODALITIES) + 1)
    for subset in itertools.combinations(FC.MODALITIES, size)
)


def fixtures(size: int, seed: int) -> tuple[dict, dict]:
    generator = torch.Generator().manual_seed(seed)
    embeddings, targets = {}, {}
    for modality, spec in FC.TASK_SPECS.items():
        width = spec["n_out"]
        features = torch.randn(size, FC.EMBED_DIM, generator=generator) * 0.15
        if spec["type"] == "multilabel":
            target = torch.randint(2, (size, width), generator=generator).float()
            signal = target * 2 - 1
        else:
            target = torch.randint(width, (size,), generator=generator)
            signal = F.one_hot(target, width).float()
        features[:, : width * 16] += signal.repeat_interleave(16, dim=1) * 2
        embeddings[modality] = features
        targets[modality] = target
    return embeddings, targets


def forward(model, embeddings, subset):
    inputs = [embeddings.get(mod) if mod in subset else None for mod in FC.MODALITIES]
    mask = model.mask_for(list(subset), len(embeddings[subset[0]]), DEVICE)
    logits, _ = model(inputs, mask)
    return {mod: logits[mod] for mod in subset}


def train(checkpoint: Path) -> None:
    torch.manual_seed(42)
    model = FusionModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    embeddings, targets = fixtures(448, seed=41)
    for epoch in range(1, 7):
        total_loss = 0.0
        for start in range(0, 448, 32):
            subset = SUBSETS[(start // 32 + epoch) % len(SUBSETS)]
            batch = slice(start, start + 32)
            logits = forward(model, {mod: embeddings[mod][batch] for mod in subset}, subset)
            losses = [
                F.binary_cross_entropy_with_logits(values, targets[mod][batch])
                if FC.TASK_SPECS[mod]["type"] == "multilabel"
                else F.cross_entropy(values, targets[mod][batch])
                for mod, values in logits.items()
            ]
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/6 | synthetic training loss {total_loss / 14:.4f}")
    torch.save({
        "model_state": model.state_dict(),
        "epoch": epoch,
        "scheme": FC.UNIFIED_SCHEME,
        "data_source": DEMO_KIND,
    }, checkpoint)


@torch.inference_mode()
def predict(checkpoint: Path, output_dir: Path) -> None:
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    if state.get("data_source") != DEMO_KIND:
        raise ValueError("Select a checkpoint created by the temporary demo.")
    model = FusionModel()
    model.load_state_dict(state["model_state"])
    model.eval()
    embeddings, targets = fixtures(128, seed=82)
    rows, scores = [], {}
    for subset in SUBSETS:
        combination = "+".join(subset)
        scores[combination] = {}
        for mod, logits in forward(model, embeddings, subset).items():
            spec = FC.TASK_SPECS[mod]
            if not torch.isfinite(logits).all():
                raise ValueError(f"Invalid output for {combination}/{mod}")
            if spec["type"] == "multilabel":
                probs = logits.sigmoid()
                predictions = probs >= 0.5
            else:
                probs = logits.softmax(dim=1)
                predictions = probs.argmax(dim=1)
                torch.testing.assert_close(probs.sum(dim=1), torch.ones(len(probs)))
            scores[combination][mod] = round((predictions == targets[mod]).float().mean().item(), 4)
            for index, sample in enumerate(probs[:5], start=1):
                rows.extend({
                    "data_source": DEMO_KIND,
                    "input_modalities": combination,
                    "sample": index,
                    "output_head": mod,
                    "class": name,
                    "probability": round(float(prob), 5),
                } for name, prob in zip(spec["classes"], sample))
    csv_path = output_dir / "temporary_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"data_source": DEMO_KIND, "fixtures_per_mask": 128,
               "prediction_rows": len(rows), "fixture_accuracy_by_mask": scores}
    (output_dir / "temporary_test_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(scores)} modality combinations and wrote {len(rows)} scores to {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train a fresh temporary checkpoint.")
    parser.add_argument("--output-dir", type=Path, default=Path("temporary_demo"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "fusion_synthetic_demo.pt"
    print(DEMO_KIND)
    if args.train:
        train(checkpoint)
    predict(checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
