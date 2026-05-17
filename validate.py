"""validate.py — fixed infrastructure for the SMILES-2026 ZO ResNet task.

Runs three checkpoints and saves results to JSON:
1. Baseline ResNet18 with ImageNet head.
2. ResNet18 with student-initialized CIFAR100 head.
3. Same model after zero-order fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from tqdm import tqdm

from augmentation import get_transforms
from model import get_model, get_model_imagenet_head
from train_data import get_train_dataset_loader
from zo_optimizer import ZeroOrderOptimizer

_MAX_BUDGET = 8192


def seed_everything(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str = "Evaluating",
) -> float:
    """Compute top-1 accuracy on a loader."""
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc=f" {desc}", leave=False, unit="batch"):
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        total += labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return correct / total


def run_finetuning(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: ZeroOrderOptimizer,
    n_batches: int,
    device: torch.device,
    criterion: nn.Module,
) -> None:
    """Run zero-order fine-tuning for exactly n_batches steps."""
    model.to(device)

    def _infinite(loader: DataLoader):
        while True:
            yield from loader

    data_iter = _infinite(train_loader)
    pbar = tqdm(range(n_batches), desc=" Fine-tuning", unit="step")
    for _ in pbar:
        images, labels = next(data_iter)
        images = images.to(device)
        labels = labels.to(device)

        def loss_fn(_images: torch.Tensor = images, _labels: torch.Tensor = labels) -> float:
            model.eval()
            with torch.no_grad():
                logits = model(_images)
                loss = criterion(logits, _labels)
            return float(loss.item())

        loss = optimizer.step(loss_fn)
        pbar.set_postfix(loss=f"{loss:.4f}")
    pbar.close()


def _fmt(value: float) -> str:
    return f"{value * 100:.2f}%"


def print_summary(results: dict) -> None:
    print("\n" + "=" * 60)
    print(" Evaluation Summary")
    print("=" * 60)
    print(f" {'Checkpoint':<30} {'Top-1':>8}")
    print("-" * 60)
    rows = [
        ("1. Baseline (ImageNet head)", results["val_accuracy_top1_imagenet_head"]),
        ("2. Initialized head (no FT)", results["val_accuracy_top1_init_head"]),
        ("3. Fine-tuned (ZO)", results["val_accuracy_top1_finetuned"]),
    ]
    for label, top1 in rows:
        print(f" {label:<30} {_fmt(top1):>8}")
    print("-" * 60)
    print(
        f" Budget: {results['n_batches']} steps × batch {results['batch_size']} "
        f"= {results['n_batches'] * results['batch_size']:,} / {_MAX_BUDGET} samples"
    )
    layers = results.get("layers_tuned") or ["(none)"]
    print(f" Layers tuned: {', '.join(layers)}")
    print(f" Val samples: {results['total_samples']:,}")
    print("=" * 60 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate zero-order fine-tuning of ResNet18 on CIFAR100."
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_batches", type=int, default=32)
    parser.add_argument("--output", type=str, default="results.json")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)

    total_budget = args.n_batches * args.batch_size
    if total_budget > _MAX_BUDGET:
        print(
            f"[Error] Total compute budget (n_batches × batch_size = "
            f"{args.n_batches} × {args.batch_size} = {total_budget:,}) exceeds "
            f"the maximum allowed budget of {_MAX_BUDGET:,}.",
            file=sys.stderr,
        )
        sys.exit(1)

    generator_train = torch.Generator()
    generator_train.manual_seed(args.seed)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"[Device] Using: {device}")

    print(f"[Data] Loading CIFAR100 from '{args.data_dir}' ...")
    train_dataset, train_loader = get_train_dataset_loader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        generator_train=generator_train,
    )
    val_dataset = datasets.CIFAR100(
        root=args.data_dir,
        train=False,
        download=True,
        transform=get_transforms(train=False),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    print(f"[Data] Train: {len(train_dataset):,} samples | Val: {len(val_dataset):,} samples")

    criterion = nn.CrossEntropyLoss()

    print("\n[Checkpoint 1/3] Baseline (ImageNet head)")
    model_imagenet = get_model_imagenet_head()
    top1_imagenet = evaluate(model_imagenet, val_loader, device, desc="Baseline eval")
    print(f" Top-1: {_fmt(top1_imagenet)}")
    del model_imagenet

    print("\n[Checkpoint 2/3] Initialized head (no fine-tuning)")
    model = get_model()
    top1_init = evaluate(model, val_loader, device, desc="Init-head eval")
    print(f" Top-1: {_fmt(top1_init)}")

    print(f"\n[Checkpoint 3/3] ZO fine-tuning ({args.n_batches} steps)")
    optimizer = ZeroOrderOptimizer(model)
    print(f" Active layers: {optimizer.layer_names}")
    run_finetuning(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        n_batches=args.n_batches,
        device=device,
        criterion=criterion,
    )

    print(" Evaluating fine-tuned model ...")
    top1_ft = evaluate(model, val_loader, device, desc="Fine-tuned eval")
    print(f" Top-1: {_fmt(top1_ft)}")

    results = {
        "val_accuracy_top1_imagenet_head": top1_imagenet,
        "val_accuracy_top1_init_head": top1_init,
        "val_accuracy_top1_finetuned": top1_ft,
        "n_batches": args.n_batches,
        "batch_size": args.batch_size,
        "layers_tuned": list(optimizer.layer_names),
        "total_samples": len(val_dataset),
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_summary(results)
    print(f"[Output] Results saved to '{args.output}'")
