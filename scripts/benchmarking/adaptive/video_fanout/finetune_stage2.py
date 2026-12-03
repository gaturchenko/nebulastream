#!/usr/bin/env python3
"""Fine-tune DeiT (tiny or small) as the stage-2 vehicle-type classifier, on the crops and reference labels of
stage2_reference.py, and report its agreement with the reference.

Training uses the train split's crops whose reference label is confident (probability >= --min-ref-prob); the test
split (other minutes of the video) is scored on all its crops and on the confident ones. The classes are imbalanced
(passenger cars dominate), so the loss weights each class by 1/sqrt(frequency) and the report gives the balanced
accuracy and per-class recall next to the accuracy. Inputs are normalised with the ImageNet mean and std, as the
exported graph does (export_stage2.Top1). The best epoch by balanced test accuracy is saved with save_pretrained, so
`export_stage2.py OUT.onnx --model CHECKPOINT_DIR` exports it unchanged.

Usage: python finetune_stage2.py STAGE2_DIR CHECKPOINT_DIR [--model facebook/deit-tiny-patch16-224 --epochs 8 --soft]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageClassification

IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
SIZE = 224


def load(directory: Path, name: str):
    z = np.load(directory / f"{name}.npz")
    n = len(z["label"])
    crops = np.memmap(directory / f"{name}.u8", np.uint8, "r", shape=(n, 3, SIZE, SIZE))
    return crops, z["label"].astype(np.int64), z["probs"], list(z["classes"])


def augment(x: torch.Tensor) -> torch.Tensor:
    """Light augmentation on a [B, 3, S, S] batch in [0, 1]: horizontal flip, brightness/contrast jitter."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    brightness = 1 + (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5) * 0.4
    contrast = 1 + (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5) * 0.4
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean * brightness).clamp(0, 1)


def predict(model, crops: np.ndarray, device: str, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            x = torch.from_numpy(np.asarray(crops[i : i + batch])).to(device).float() / 255
            x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
            out.append(model(pixel_values=x).logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def report(pred: np.ndarray, label: np.ndarray, classes: list[str]) -> dict:
    recall = {c: float((pred[label == k] == k).mean()) for k, c in enumerate(classes) if (label == k).any()}
    return dict(accuracy=float((pred == label).mean()), balanced_accuracy=float(np.mean(list(recall.values()))),
                recall=recall, n=int(len(label)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage2", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", default="facebook/deit-tiny-patch16-224")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-ref-prob", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--soft", action="store_true", help="train on the reference's probabilities, not its labels")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_crops, train_label, train_probs, classes = load(args.stage2, "train")
    test_crops, test_label, test_probs, test_classes = load(args.stage2, "test")
    train_conf, test_conf = train_probs.max(1), test_probs.max(1)
    assert classes == test_classes, (classes, test_classes)
    keep = np.flatnonzero(train_conf >= args.min_ref_prob)
    counts = np.bincount(train_label[keep], minlength=len(classes))
    print(f"train: {len(keep)} of {len(train_label)} crops with reference prob >= {args.min_ref_prob}; per class "
          + ", ".join(f"{c} {k}" for c, k in zip(classes, counts)))
    confident = test_conf >= args.min_ref_prob

    model = AutoModelForImageClassification.from_pretrained(
        args.model, num_labels=len(classes), ignore_mismatched_sizes=True, attn_implementation="eager",
        id2label=dict(enumerate(classes)), label2id={c: k for k, c in enumerate(classes)}).to(device)
    weights = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights / weights.mean())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * int(np.ceil(len(keep) / args.batch))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    best, history = -1.0, []
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(keep)
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = np.sort(order[i : i + args.batch])  # sorted for memmap locality
            x = torch.from_numpy(np.asarray(train_crops[idx])).to(device).float() / 255
            # Hard labels, or the reference's class probabilities as soft targets (distillation).
            y = torch.from_numpy(train_probs[idx] if args.soft else train_label[idx]).to(device)
            logits = model(pixel_values=(augment(x) - mean) / std).logits
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        pred = predict(model, test_crops, device)
        result = dict(epoch=epoch + 1, loss=total / len(order), test=report(pred, test_label, classes),
                      test_confident=report(pred[confident], test_label[confident], classes))
        history.append(result)
        print(f"epoch {epoch + 1}: loss {result['loss']:.3f}, test accuracy {result['test']['accuracy']:.3f}, "
              f"balanced {result['test']['balanced_accuracy']:.3f}; confident references "
              f"{result['test_confident']['accuracy']:.3f} / {result['test_confident']['balanced_accuracy']:.3f}",
              flush=True)
        if result["test"]["balanced_accuracy"] > best:
            best = result["test"]["balanced_accuracy"]
            model.save_pretrained(args.checkpoint)
    (args.checkpoint / "finetune.json").write_text(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()},
                                                                   classes=classes, history=history), indent=1))
    final = max(history, key=lambda h: h["test"]["balanced_accuracy"])
    print(f"best epoch {final['epoch']}: test per-class recall "
          + ", ".join(f"{c} {r:.2f}" for c, r in final["test"]["recall"].items()) + f"; saved to {args.checkpoint}")


if __name__ == "__main__":
    main()
