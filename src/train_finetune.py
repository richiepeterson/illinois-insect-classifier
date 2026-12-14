from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

from src.features import load_manifest
from src.taxonomy import NUM_CLASSES

logger = logging.getLogger(__name__)

HISTORY_COLUMNS: tuple[str, ...] = (
    "epoch",
    "train_loss",
    "val_top1_acc",
    "val_macro_f1",
    "epoch_seconds",
    "is_best",
)
FROZEN_STAGE_NAMES: tuple[str, ...] = (
    "conv1",
    "bn1",
    "layer1",
    "layer2",
    "layer3",
)


def _configure_torch_threads() -> None:
    try:
        torch.set_num_threads(min(24, os.cpu_count() or 24))
    except RuntimeError:
        pass


def _canonicalize_manifest_path(raw_path: str | Path, project_root: Path) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return candidate.as_posix()
    return candidate.as_posix()


class _LabeledImageDataset(Dataset):
    def __init__(
        self,
        image_paths: Sequence[Path],
        labels: Sequence[int] | np.ndarray,
        transform: Any,
    ) -> None:
        self.image_paths = list(image_paths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.image_paths[index]) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, int(self.labels[index])


def _save_npz_atomic(output_path: Path | str, **arrays: np.ndarray) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp.npz",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            np.savez_compressed(tmp_file, **arrays)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _save_torch_atomic(output_path: Path | str, payload: Any) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp.pt",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            torch.save(payload, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _save_csv_atomic(
    output_path: Path | str,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp.csv",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            writer = csv.DictWriter(tmp_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    logits_f64 = np.asarray(logits, dtype=np.float64)
    shifted = logits_f64 - np.max(logits_f64, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def get_train_transforms() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),
        ]
    )


def get_eval_transforms():
    return ResNet50_Weights.DEFAULT.transforms()


def build_resnet50_finetune_model(
    num_classes: int = NUM_CLASSES, pretrained: bool = True
) -> nn.Module:
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(2048, num_classes),
    )
    return model


def build_optimizer(
    model: nn.Module, epochs: int = 7
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.CosineAnnealingLR, nn.CrossEntropyLoss]:
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.layer4.parameters()), "lr": 1e-4},
            {"params": list(model.fc.parameters()), "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    return optimizer, scheduler, criterion


def compute_logits(
    model: nn.Module, images: torch.Tensor, use_tta: bool = False
) -> torch.Tensor:
    logits = model(images)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits encountered during model evaluation")
    if use_tta:
        flipped_logits = model(torch.flip(images, dims=[3]))
        if not torch.isfinite(flipped_logits).all():
            raise ValueError("Non-finite logits encountered during model evaluation")
        logits = 0.5 * (logits + flipped_logits)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits encountered during model evaluation")
    return logits


def _collect_split_logits(
    model: nn.Module, loader: DataLoader, *, use_tta: bool
) -> tuple[np.ndarray, np.ndarray]:
    logit_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    for images, labels in loader:
        logits = compute_logits(model, images, use_tta=use_tta)
        logit_chunks.append(logits.detach().cpu().numpy())
        label_chunks.append(labels.detach().cpu().numpy().astype(np.int64, copy=False))
    return (
        np.concatenate(logit_chunks, axis=0),
        np.concatenate(label_chunks, axis=0).astype(np.int64, copy=False),
    )


def _evaluate_split_outputs(
    model: nn.Module, loader: DataLoader, *, use_tta: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logits, labels = _collect_split_logits(model, loader, use_tta=use_tta)
    probs = _softmax_np(logits)
    preds = np.argmax(logits, axis=1).astype(np.int64, copy=False)
    return logits, probs, labels, preds


def train_finetune(
    project_root: Path | str = ".",
    *,
    epochs: int = 7,
    batch_size: int = 32,
    num_workers: int = 8,
    pretrained: bool = True,
    include_test: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    root = Path(project_root)
    manifests_dir = root / "data" / "manifests"
    train_manifest = manifests_dir / "train.csv"
    val_manifest = manifests_dir / "val.csv"
    test_manifest = manifests_dir / "test_verified.csv"

    if not train_manifest.is_file():
        raise FileNotFoundError(f"Training manifest not found: {train_manifest}")
    if not val_manifest.is_file():
        raise FileNotFoundError(f"Validation manifest not found: {val_manifest}")
    if include_test and not test_manifest.is_file():
        raise FileNotFoundError(f"Test manifest not found: {test_manifest}")

    train_paths, train_labels, _ = load_manifest(train_manifest, project_root=root)
    val_paths, val_labels, val_manifest_paths = load_manifest(
        val_manifest, project_root=root
    )
    test_paths: list[Path] | None = None
    test_labels: np.ndarray | None = None
    test_manifest_paths: Sequence[str] | None = None
    if include_test:
        test_paths, test_labels, test_manifest_paths = load_manifest(
            test_manifest, project_root=root
        )

    _configure_torch_threads()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_resnet50_finetune_model(
        num_classes=NUM_CLASSES, pretrained=pretrained
    )
    optimizer, scheduler, criterion = build_optimizer(model, epochs=epochs)

    train_dataset = _LabeledImageDataset(
        train_paths, train_labels, get_train_transforms()
    )
    val_dataset = _LabeledImageDataset(
        val_paths, val_labels, get_eval_transforms()
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    history_rows: list[dict[str, Any]] = []
    best_score: tuple[float, float] | None = None
    best_epoch = 1
    best_val_macro_f1 = 0.0
    best_val_top1_acc = 0.0
    best_state_dict: dict[str, torch.Tensor] = {}

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        for stage_name in FROZEN_STAGE_NAMES:
            stage = getattr(model, stage_name, None)
            if stage is not None:
                stage.eval()
        running_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError(
                    f"Non-finite training loss encountered at epoch {epoch}"
                )
            loss.backward()
            optimizer.step()

            batch_count = int(labels.size(0))
            running_loss += float(loss.item()) * batch_count
            total_samples += batch_count

        scheduler.step()
        train_loss = running_loss / total_samples

        model.eval()
        with torch.inference_mode():
            epoch_val_logits, epoch_val_labels = _collect_split_logits(
                model, val_loader, use_tta=False
            )
        epoch_val_preds = np.argmax(epoch_val_logits, axis=1)
        val_top1_acc = float(accuracy_score(epoch_val_labels, epoch_val_preds))
        val_macro_f1 = float(
            f1_score(
                epoch_val_labels,
                epoch_val_preds,
                average="macro",
                zero_division=0,
            )
        )
        epoch_seconds = time.perf_counter() - epoch_start

        score = (val_macro_f1, val_top1_acc)
        if best_score is None or score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_macro_f1 = val_macro_f1
            best_val_top1_acc = val_top1_acc
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_top1_acc": val_top1_acc,
                "val_macro_f1": val_macro_f1,
                "epoch_seconds": epoch_seconds,
                "is_best": "False",
            }
        )
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_top1_acc=%.4f | val_macro_f1=%.4f | %.2fs",
            epoch,
            epochs,
            train_loss,
            val_top1_acc,
            val_macro_f1,
            epoch_seconds,
        )

    history_rows[best_epoch - 1]["is_best"] = "True"
    history_path = root / "artifacts" / "metrics" / "finetune_history.csv"
    _save_csv_atomic(history_path, HISTORY_COLUMNS, history_rows)

    model.load_state_dict(best_state_dict)
    model.eval()

    with torch.inference_mode():
        val_logits_single, val_eval_labels = _collect_split_logits(
            model, val_loader, use_tta=False
        )
        val_logits_tta, _ = _collect_split_logits(
            model, val_loader, use_tta=True
        )

    single_preds = np.argmax(val_logits_single, axis=1)
    tta_preds = np.argmax(val_logits_tta, axis=1)
    single_macro_f1 = float(
        f1_score(val_eval_labels, single_preds, average="macro", zero_division=0)
    )
    tta_macro_f1 = float(
        f1_score(val_eval_labels, tta_preds, average="macro", zero_division=0)
    )
    use_tta = bool(tta_macro_f1 > single_macro_f1)
    val_logits = val_logits_tta if use_tta else val_logits_single
    val_probs = _softmax_np(val_logits)
    val_preds = np.argmax(val_logits, axis=1).astype(np.int64, copy=False)

    logits_payload: dict[str, np.ndarray] = {
        "val_logits": val_logits,
        "val_probs": val_probs,
        "val_labels": val_eval_labels,
        "val_preds": val_preds,
        "val_paths": np.asarray(
            [_canonicalize_manifest_path(p, root) for p in val_manifest_paths],
            dtype=str,
        ),
        "use_tta": np.asarray(use_tta, dtype=bool),
    }

    test_top1_acc: float | None = None
    test_macro_f1: float | None = None
    if (
        include_test
        and test_paths is not None
        and test_labels is not None
        and test_manifest_paths is not None
    ):
        test_dataset = _LabeledImageDataset(
            test_paths, test_labels, get_eval_transforms()
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        with torch.inference_mode():
            test_logits, test_probs, test_eval_labels, test_preds = (
                _evaluate_split_outputs(model, test_loader, use_tta=use_tta)
            )
        logits_payload["test_logits"] = test_logits
        logits_payload["test_probs"] = test_probs
        logits_payload["test_labels"] = test_eval_labels
        logits_payload["test_preds"] = test_preds
        logits_payload["test_paths"] = np.asarray(
            [_canonicalize_manifest_path(p, root) for p in test_manifest_paths],
            dtype=str,
        )
        test_top1_acc = float(accuracy_score(test_eval_labels, test_preds))
        test_macro_f1 = float(
            f1_score(
                test_eval_labels, test_preds, average="macro", zero_division=0
            )
        )

    checkpoint_payload = {
        "model_state_dict": best_state_dict,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_top1_acc": best_val_top1_acc,
        "use_tta": use_tta,
        "num_classes": NUM_CLASSES,
        "pretrained": pretrained,
    }
    checkpoint_path = (
        root / "artifacts" / "checkpoints" / "resnet50_finetuned.pt"
    )
    _save_torch_atomic(checkpoint_path, checkpoint_payload)

    logits_path = root / "artifacts" / "metrics" / "finetuned_logits.npz"
    _save_npz_atomic(logits_path, **logits_payload)

    final_val_top1_acc = float(accuracy_score(val_eval_labels, val_preds))
    final_val_macro_f1 = float(
        f1_score(val_eval_labels, val_preds, average="macro", zero_division=0)
    )

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_top1_acc": best_val_top1_acc,
        "single_macro_f1": single_macro_f1,
        "tta_macro_f1": tta_macro_f1,
        "use_tta": use_tta,
        "val_top1_acc": final_val_top1_acc,
        "val_macro_f1": final_val_macro_f1,
        "test_top1_acc": test_top1_acc,
        "test_macro_f1": test_macro_f1,
        "history_path": str(history_path),
        "checkpoint_path": str(checkpoint_path),
        "logits_path": str(logits_path),
    }


def evaluate_finetuned_checkpoint(
    project_root: Path | str = ".",
    *,
    batch_size: int = 32,
    num_workers: int = 8,
    include_test: bool = False,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    root = Path(project_root)
    manifests_dir = root / "data" / "manifests"
    val_manifest = manifests_dir / "val.csv"
    test_manifest = manifests_dir / "test_verified.csv"
    checkpoint_path = (
        root / "artifacts" / "checkpoints" / "resnet50_finetuned.pt"
    )

    if not val_manifest.is_file():
        raise FileNotFoundError(f"Validation manifest not found: {val_manifest}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if include_test and not test_manifest.is_file():
        raise FileNotFoundError(f"Test manifest not found: {test_manifest}")

    val_paths, val_labels, val_manifest_paths = load_manifest(
        val_manifest, project_root=root
    )
    test_paths: list[Path] | None = None
    test_labels: np.ndarray | None = None
    test_manifest_paths: Sequence[str] | None = None
    if include_test:
        test_paths, test_labels, test_manifest_paths = load_manifest(
            test_manifest, project_root=root
        )

    _configure_torch_threads()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    use_tta = bool(checkpoint["use_tta"])
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))

    model = build_resnet50_finetune_model(
        num_classes=num_classes, pretrained=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    eval_transforms = get_eval_transforms()
    val_dataset = _LabeledImageDataset(val_paths, val_labels, eval_transforms)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    with torch.inference_mode():
        val_logits, val_probs, val_eval_labels, val_preds = (
            _evaluate_split_outputs(model, val_loader, use_tta=use_tta)
        )

    logits_payload: dict[str, np.ndarray] = {
        "val_logits": val_logits,
        "val_probs": val_probs,
        "val_labels": val_eval_labels,
        "val_preds": val_preds,
        "val_paths": np.asarray(
            [_canonicalize_manifest_path(p, root) for p in val_manifest_paths],
            dtype=str,
        ),
        "use_tta": np.asarray(use_tta, dtype=bool),
    }

    test_top1_acc: float | None = None
    test_macro_f1: float | None = None
    if (
        include_test
        and test_paths is not None
        and test_labels is not None
        and test_manifest_paths is not None
    ):
        test_dataset = _LabeledImageDataset(
            test_paths, test_labels, eval_transforms
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        with torch.inference_mode():
            test_logits, test_probs, test_eval_labels, test_preds = (
                _evaluate_split_outputs(model, test_loader, use_tta=use_tta)
            )
        logits_payload["test_logits"] = test_logits
        logits_payload["test_probs"] = test_probs
        logits_payload["test_labels"] = test_eval_labels
        logits_payload["test_preds"] = test_preds
        logits_payload["test_paths"] = np.asarray(
            [_canonicalize_manifest_path(p, root) for p in test_manifest_paths],
            dtype=str,
        )
        test_top1_acc = float(accuracy_score(test_eval_labels, test_preds))
        test_macro_f1 = float(
            f1_score(
                test_eval_labels, test_preds, average="macro", zero_division=0
            )
        )

    logits_path = root / "artifacts" / "metrics" / "finetuned_logits.npz"
    _save_npz_atomic(logits_path, **logits_payload)

    val_top1_acc = float(accuracy_score(val_eval_labels, val_preds))
    val_macro_f1 = float(
        f1_score(val_eval_labels, val_preds, average="macro", zero_division=0)
    )

    return {
        "use_tta": use_tta,
        "val_top1_acc": val_top1_acc,
        "val_macro_f1": val_macro_f1,
        "test_top1_acc": test_top1_acc,
        "test_macro_f1": test_macro_f1,
        "checkpoint_path": str(checkpoint_path),
        "logits_path": str(logits_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate ResNet-50 (layer4 + fc) on Illinois Insect Classifier."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Path to project root directory (default: .).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=7,
        help="Number of training epochs (default: 7).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training and evaluation (default: 32).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of DataLoader worker processes (default: 8).",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Evaluate on data/manifests/test_verified.csv and save test_* arrays.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load existing checkpoint and evaluate without training.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize ResNet-50 without ImageNet pretrained weights.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.eval_only:
        summary = evaluate_finetuned_checkpoint(
            project_root=args.project_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            include_test=args.include_test,
        )
        logger.info(
            "Evaluation complete | use_tta=%s | val_top1_acc=%.4f | val_macro_f1=%.4f | logits=%s",
            summary["use_tta"],
            summary["val_top1_acc"],
            summary["val_macro_f1"],
            summary["logits_path"],
        )
    else:
        summary = train_finetune(
            project_root=args.project_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pretrained=not args.no_pretrained,
            include_test=args.include_test,
        )
        logger.info(
            "Fine-tuning complete | best_epoch=%d | use_tta=%s | val_top1_acc=%.4f | val_macro_f1=%.4f | checkpoint=%s | logits=%s",
            summary["best_epoch"],
            summary["use_tta"],
            summary["val_top1_acc"],
            summary["val_macro_f1"],
            summary["checkpoint_path"],
            summary["logits_path"],
        )

    if summary["test_top1_acc"] is not None and summary["test_macro_f1"] is not None:
        logger.info(
            "Test summary | test_top1_acc=%.4f | test_macro_f1=%.4f",
            summary["test_top1_acc"],
            summary["test_macro_f1"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
