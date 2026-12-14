from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)

logger = logging.getLogger(__name__)

SPLIT_MANIFESTS: dict[str, str] = {
    "train": "train.csv",
    "val": "val.csv",
    "test": "test_verified.csv",
}
VALID_BACKBONES: tuple[str, ...] = ("color", "resnet50", "efficientnet_b0")
CNN_BACKBONES: frozenset[str] = frozenset({"resnet50", "efficientnet_b0"})
REQUIRED_MANIFEST_COLUMNS: tuple[str, str] = ("image_path", "label_idx")


def _configure_torch_threads() -> None:
    try:
        torch.set_num_threads(min(24, os.cpu_count() or 24))
    except RuntimeError:
        pass


class _ManifestImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], transform) -> None:
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        with Image.open(self.image_paths[index]) as img:
            return self.transform(img.convert("RGB"))


def _infer_project_root(manifest_path: Path) -> Path:
    if (
        manifest_path.parent.name == "manifests"
        and manifest_path.parent.parent.name == "data"
    ):
        return manifest_path.parent.parent.parent
    return manifest_path.parent


def _save_npz_atomic(
    output_path: Path | str,
    embeddings: np.ndarray,
    labels: np.ndarray,
    paths: Sequence[str] | np.ndarray,
) -> Path:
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
            np.savez_compressed(
                tmp_file,
                embeddings=embeddings,
                labels=labels,
                paths=np.asarray(paths),
            )
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_manifest(
    manifest_csv: Path | str,
    project_root: Path | str | None = None,
) -> tuple[list[Path], np.ndarray, list[str]]:
    manifest_path = Path(manifest_csv)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    base_root = (
        Path(project_root)
        if project_root is not None
        else _infer_project_root(manifest_path)
    )

    resolved_paths: list[Path] = []
    labels_list: list[int] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest has no header row: {manifest_path}")
        missing_columns = [
            col for col in REQUIRED_MANIFEST_COLUMNS if col not in reader.fieldnames
        ]
        if missing_columns:
            raise ValueError(
                f"Manifest {manifest_path} missing required columns: {missing_columns}"
            )

        for row_idx, row in enumerate(reader, start=1):
            raw_image_path = (row.get("image_path") or "").strip()
            raw_label_idx = (row.get("label_idx") or "").strip()
            if not raw_image_path or not raw_label_idx:
                raise ValueError(
                    f"Manifest {manifest_path} row {row_idx} missing image_path or label_idx"
                )
            try:
                label_idx = int(raw_label_idx)
            except ValueError as exc:
                raise ValueError(
                    f"Manifest {manifest_path} row {row_idx} invalid label_idx: {raw_label_idx!r}"
                ) from exc

            candidate = Path(raw_image_path)
            if candidate.is_absolute():
                resolved = candidate
            else:
                resolved = base_root / candidate
                if (
                    project_root is None
                    and not resolved.is_file()
                    and (manifest_path.parent / candidate).is_file()
                ):
                    resolved = manifest_path.parent / candidate

            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Image referenced in manifest {manifest_path} not found: {resolved}"
                )

            resolved_paths.append(resolved)
            labels_list.append(label_idx)

    if not resolved_paths:
        raise ValueError(f"Manifest contains no rows: {manifest_path}")

    labels = np.asarray(labels_list, dtype=np.int64)
    path_strings = [str(p) for p in resolved_paths]
    return resolved_paths, labels, path_strings


def extract_color_features(
    manifest_csv: Path | str,
    project_root: Path | str | None = None,
    output_path: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    resolved_paths, labels, paths = load_manifest(
        manifest_csv, project_root=project_root
    )

    feature_rows: list[np.ndarray] = []
    for image_path in resolved_paths:
        with Image.open(image_path) as raw_img:
            img = raw_img.convert("RGB")
            hsv = np.asarray(img.convert("HSV"), dtype=np.uint8)
            hists: list[np.ndarray] = []
            for channel in (0, 1, 2):
                hist, _ = np.histogram(hsv[:, :, channel], bins=16, range=(0, 256))
                total = float(hist.sum())
                if total <= 0.0:
                    raise ValueError(f"Empty histogram for image: {image_path}")
                hists.append(hist.astype(np.float32) / total)

            small = img.resize((8, 8), Image.Resampling.BILINEAR)
            rgb_flat = (np.asarray(small, dtype=np.float32) / 255.0).reshape(-1)
            row_features = np.concatenate([*hists, rgb_flat]).astype(
                np.float32, copy=False
            )
            feature_rows.append(row_features)

    features = np.stack(feature_rows, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise ValueError("Extracted color features contain non-finite values")

    if output_path is not None:
        _save_npz_atomic(output_path, features, labels, paths)

    return features, labels, paths


def extract_cnn_embeddings(
    manifest_csv: Path | str,
    backbone_name: str,
    project_root: Path | str | None = None,
    output_path: Path | str | None = None,
    batch_size: int = 64,
    num_workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if backbone_name not in CNN_BACKBONES:
        raise ValueError(
            f"Unsupported CNN backbone {backbone_name!r}; expected one of {sorted(CNN_BACKBONES)}"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    resolved_paths, labels, paths = load_manifest(
        manifest_csv, project_root=project_root
    )
    _configure_torch_threads()

    if backbone_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
        model.fc = nn.Identity()
    else:
        weights = EfficientNet_B0_Weights.DEFAULT
        model = efficientnet_b0(weights=weights)
        model.classifier = nn.Identity()

    transform = weights.transforms()
    model.eval()

    dataset = _ManifestImageDataset(resolved_paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            outputs = model(batch)
            chunks.append(
                outputs.detach().cpu().numpy().astype(np.float32, copy=False)
            )

    embeddings = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(embeddings).all():
        raise ValueError(
            f"Extracted {backbone_name} embeddings contain non-finite values"
        )

    if output_path is not None:
        _save_npz_atomic(output_path, embeddings, labels, paths)

    return embeddings, labels, paths


def cache_split_features(
    project_root: Path | str,
    split: str,
    backbones: tuple[str, ...] | list[str] = ("color", "resnet50", "efficientnet_b0"),
    batch_size: int = 64,
    num_workers: int = 8,
    force: bool = False,
) -> dict[str, Path]:
    if split not in SPLIT_MANIFESTS:
        raise ValueError(
            f"Invalid split {split!r}; expected one of {tuple(SPLIT_MANIFESTS)}"
        )

    backbone_list = list(backbones)
    if not backbone_list:
        raise ValueError("backbones must not be empty")
    for backbone in backbone_list:
        if backbone not in VALID_BACKBONES:
            raise ValueError(
                f"Invalid backbone {backbone!r}; expected one of {VALID_BACKBONES}"
            )

    project_path = Path(project_root)
    manifest_path = project_path / "data" / "manifests" / SPLIT_MANIFESTS[split]
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found for split {split!r}: {manifest_path}"
        )

    embeddings_dir = project_path / "artifacts" / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Path] = {}
    for backbone in backbone_list:
        cache_path = embeddings_dir / f"{backbone}_{split}.npz"
        if cache_path.is_file() and not force:
            logger.info("Cache hit for %s/%s: %s", split, backbone, cache_path)
            results[backbone] = cache_path
            continue

        start_time = time.perf_counter()
        if backbone == "color":
            embeddings, labels, paths = extract_color_features(
                manifest_path,
                project_root=project_path,
            )
        else:
            embeddings, labels, paths = extract_cnn_embeddings(
                manifest_path,
                backbone,
                project_root=project_path,
                batch_size=batch_size,
                num_workers=num_workers,
            )

        _save_npz_atomic(cache_path, embeddings, labels, np.asarray(paths))
        elapsed = time.perf_counter() - start_time
        logger.info(
            "Saved %s/%s embeddings shape=%s dtype=%s to %s (%.2fs)",
            split,
            backbone,
            embeddings.shape,
            embeddings.dtype,
            cache_path,
            elapsed,
        )
        results[backbone] = cache_path

    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract and cache color and CNN features for Illinois Insect Classifier splits."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Project root directory containing data/manifests and artifacts/.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=tuple(SPLIT_MANIFESTS),
        help="Dataset splits to process.",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["color", "resnet50", "efficientnet_b0"],
        choices=VALID_BACKBONES,
        help="Feature extractors to run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for CNN embedding extraction.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of DataLoader worker processes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute features even when cached .npz files already exist.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    total_start = time.perf_counter()
    for split in args.splits:
        cached = cache_split_features(
            project_root=args.project_root,
            split=split,
            backbones=args.backbones,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            force=args.force,
        )
        for backbone, cache_path in cached.items():
            logger.info("Ready [%s/%s]: %s", split, backbone, cache_path)

    total_elapsed = time.perf_counter() - total_start
    logger.info("Feature caching complete in %.2fs", total_elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
