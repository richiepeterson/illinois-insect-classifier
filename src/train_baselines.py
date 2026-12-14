from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
import zipfile
import zlib

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.taxonomy import NUM_CLASSES

logger = logging.getLogger(__name__)

VAL_SWEEPS_COLUMNS: list[str] = [
    "model_name",
    "backbone",
    "hyperparams",
    "val_top1_acc",
    "val_macro_f1",
    "is_best",
]
DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 7, 11, 15)
DEFAULT_WEIGHTS: tuple[str, ...] = ("uniform", "distance")
DEFAULT_CS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
REQUIRED_BACKBONES: tuple[str, ...] = ("color", "resnet50", "efficientnet_b0")
ABSENT_CLASS_LOGIT: float = -1e9


def _canonicalize_manifest_path(raw_path: str | Path, project_root: Path) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return candidate.as_posix()
    return candidate.as_posix()


def l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    else:
        arr = arr.copy()
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    mask = norms > 1e-12
    out = np.zeros_like(arr)
    np.divide(arr, norms, out=out, where=mask)
    return out


def extract_logits_and_probs(
    model: Any,
    x_preprocessed: np.ndarray,
    num_classes: int = NUM_CLASSES,
    is_linear: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    classes = np.asarray(model.classes_, dtype=np.int64)
    n_samples = len(x_preprocessed)

    raw_probs = np.asarray(model.predict_proba(x_preprocessed), dtype=np.float64)
    probs = np.zeros((n_samples, num_classes), dtype=np.float64)
    probs[:, classes] = raw_probs

    if is_linear:
        raw_logits = np.asarray(
            model.decision_function(x_preprocessed), dtype=np.float64
        )
        logits = np.full(
            (n_samples, num_classes), ABSENT_CLASS_LOGIT, dtype=np.float64
        )
        if raw_logits.ndim == 1:
            logits[:, classes[0]] = -raw_logits
            logits[:, classes[1]] = raw_logits
        else:
            logits[:, classes] = raw_logits
    else:
        logits = np.log(np.clip(probs, 1e-12, 1.0))

    preds = np.argmax(probs, axis=1).astype(np.int64)
    return logits, probs, preds


def _evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float]:
    val_top1_acc = float(accuracy_score(y_true, y_pred))
    val_macro_f1 = float(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )
    return val_top1_acc, val_macro_f1


def sweep_knn_color(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    ks: Sequence[int] = DEFAULT_KS,
    weights: Sequence[str] = DEFAULT_WEIGHTS,
) -> dict[str, Any]:
    scaler = StandardScaler().fit(x_train)
    x_train_scaled = scaler.transform(x_train)
    x_val_scaled = scaler.transform(x_val)

    model_name = "knn_color"
    backbone = "color"
    sweep_rows: list[dict[str, Any]] = []
    best_idx = 0
    best_score: tuple[float, float] | None = None
    best_model: KNeighborsClassifier | None = None
    best_hyperparams = ""
    best_acc = 0.0
    best_f1 = 0.0

    for k in ks:
        for w in weights:
            model = KNeighborsClassifier(n_neighbors=k, weights=w)
            model.fit(x_train_scaled, y_train)
            y_pred = model.predict(x_val_scaled)
            val_top1_acc, val_macro_f1 = _evaluate_predictions(y_val, y_pred)
            hyperparams = f"k={k},weights={w}"

            score = (val_macro_f1, val_top1_acc)
            if best_score is None or score > best_score:
                best_score = score
                best_idx = len(sweep_rows)
                best_model = model
                best_hyperparams = hyperparams
                best_acc = val_top1_acc
                best_f1 = val_macro_f1

            sweep_rows.append(
                {
                    "model_name": model_name,
                    "backbone": backbone,
                    "hyperparams": hyperparams,
                    "val_top1_acc": val_top1_acc,
                    "val_macro_f1": val_macro_f1,
                    "is_best": "False",
                }
            )

    if not sweep_rows or best_model is None:
        raise ValueError(f"Empty hyperparameter sweep for {model_name}")
    sweep_rows[best_idx]["is_best"] = "True"

    return {
        "model": best_model,
        "scaler": scaler,
        "normalize": False,
        "backbone": backbone,
        "model_name": model_name,
        "hyperparams": best_hyperparams,
        "val_top1_acc": best_acc,
        "val_macro_f1": best_f1,
        "sweep_rows": sweep_rows,
    }


def sweep_knn_cosine(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    ks: Sequence[int] = DEFAULT_KS,
    weights: Sequence[str] = DEFAULT_WEIGHTS,
) -> dict[str, Any]:
    x_train_norm = l2_normalize(x_train)
    x_val_norm = l2_normalize(x_val)

    model_name = "knn_resnet50"
    backbone = "resnet50"
    sweep_rows: list[dict[str, Any]] = []
    best_idx = 0
    best_score: tuple[float, float] | None = None
    best_model: KNeighborsClassifier | None = None
    best_hyperparams = ""
    best_acc = 0.0
    best_f1 = 0.0

    for k in ks:
        for w in weights:
            model = KNeighborsClassifier(
                n_neighbors=k, weights=w, metric="cosine"
            )
            model.fit(x_train_norm, y_train)
            y_pred = model.predict(x_val_norm)
            val_top1_acc, val_macro_f1 = _evaluate_predictions(y_val, y_pred)
            hyperparams = f"k={k},weights={w}"

            score = (val_macro_f1, val_top1_acc)
            if best_score is None or score > best_score:
                best_score = score
                best_idx = len(sweep_rows)
                best_model = model
                best_hyperparams = hyperparams
                best_acc = val_top1_acc
                best_f1 = val_macro_f1

            sweep_rows.append(
                {
                    "model_name": model_name,
                    "backbone": backbone,
                    "hyperparams": hyperparams,
                    "val_top1_acc": val_top1_acc,
                    "val_macro_f1": val_macro_f1,
                    "is_best": "False",
                }
            )

    if not sweep_rows or best_model is None:
        raise ValueError(f"Empty hyperparameter sweep for {model_name}")
    sweep_rows[best_idx]["is_best"] = "True"

    return {
        "model": best_model,
        "scaler": None,
        "normalize": True,
        "backbone": backbone,
        "model_name": model_name,
        "hyperparams": best_hyperparams,
        "val_top1_acc": best_acc,
        "val_macro_f1": best_f1,
        "sweep_rows": sweep_rows,
    }


def sweep_linear_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    backbone_name: str,
    cs: Sequence[float] = DEFAULT_CS,
    max_iter: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    x_train_norm = l2_normalize(x_train)
    x_val_norm = l2_normalize(x_val)

    model_name = f"linear_probe_{backbone_name}"
    sweep_rows: list[dict[str, Any]] = []
    best_idx = 0
    best_score: tuple[float, float] | None = None
    best_model: LogisticRegression | None = None
    best_hyperparams = ""
    best_acc = 0.0
    best_f1 = 0.0

    for c in cs:
        model = LogisticRegression(
            C=c, max_iter=max_iter, random_state=random_state
        )
        model.fit(x_train_norm, y_train)
        y_pred = model.predict(x_val_norm)
        val_top1_acc, val_macro_f1 = _evaluate_predictions(y_val, y_pred)
        hyperparams = f"C={c}"

        score = (val_macro_f1, val_top1_acc)
        if best_score is None or score > best_score:
            best_score = score
            best_idx = len(sweep_rows)
            best_model = model
            best_hyperparams = hyperparams
            best_acc = val_top1_acc
            best_f1 = val_macro_f1

        sweep_rows.append(
            {
                "model_name": model_name,
                "backbone": backbone_name,
                "hyperparams": hyperparams,
                "val_top1_acc": val_top1_acc,
                "val_macro_f1": val_macro_f1,
                "is_best": "False",
            }
        )

    if not sweep_rows or best_model is None:
        raise ValueError(f"Empty hyperparameter sweep for {model_name}")
    sweep_rows[best_idx]["is_best"] = "True"

    return {
        "model": best_model,
        "scaler": None,
        "normalize": True,
        "backbone": backbone_name,
        "model_name": model_name,
        "hyperparams": best_hyperparams,
        "val_top1_acc": best_acc,
        "val_macro_f1": best_f1,
        "sweep_rows": sweep_rows,
    }


def _load_embedding_cache_with_paths(
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing required embedding cache: {cache_path}")

    try:
        with cache_path.open("rb") as handle:
            data = np.load(handle)
            try:
                if (
                    not hasattr(data, "files")
                    or "embeddings" not in data.files
                    or "labels" not in data.files
                ):
                    raise ValueError(
                        f"Invalid embedding cache {cache_path}: expected keys 'embeddings' and 'labels'"
                    )
                if "paths" not in data.files:
                    raise ValueError(
                        f"Invalid embedding cache {cache_path}: missing required key 'paths'"
                    )
                raw_embeddings = np.asarray(data["embeddings"])
                raw_labels = np.asarray(data["labels"])
                raw_paths = np.asarray(data["paths"])
            finally:
                close = getattr(data, "close", None)
                if callable(close):
                    close()
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        if str(cache_path) in str(exc):
            raise
        raise ValueError(f"Invalid embedding cache {cache_path}: {exc}") from exc

    if not (
        np.issubdtype(raw_embeddings.dtype, np.integer)
        or np.issubdtype(raw_embeddings.dtype, np.floating)
    ):
        raise ValueError(
            f"Invalid embedding cache {cache_path}: embeddings must have numeric dtype, got {raw_embeddings.dtype}"
        )
    if (
        raw_embeddings.ndim != 2
        or raw_embeddings.shape[0] <= 0
        or raw_embeddings.shape[1] <= 0
    ):
        raise ValueError(
            f"Invalid embedding cache {cache_path}: embeddings must be a non-empty 2D array, got shape {raw_embeddings.shape}"
        )
    if not np.isfinite(raw_embeddings).all():
        raise ValueError(
            f"Invalid embedding cache {cache_path}: embeddings contain non-finite values"
        )
    embeddings = raw_embeddings.astype(np.float32, copy=False)
    if not np.isfinite(embeddings).all():
        raise ValueError(
            f"Invalid embedding cache {cache_path}: embeddings overflow float32 range"
        )

    if not (
        np.issubdtype(raw_labels.dtype, np.integer)
        or np.issubdtype(raw_labels.dtype, np.floating)
    ):
        raise ValueError(
            f"Invalid embedding cache {cache_path}: labels must have numeric dtype, got {raw_labels.dtype}"
        )
    if raw_labels.ndim != 1 or raw_labels.shape[0] != embeddings.shape[0]:
        raise ValueError(
            f"Invalid embedding cache {cache_path}: labels must be 1D with length {embeddings.shape[0]}, got shape {raw_labels.shape}"
        )
    if np.issubdtype(raw_labels.dtype, np.floating):
        if not np.isfinite(raw_labels).all():
            raise ValueError(
                f"Invalid embedding cache {cache_path}: labels contain non-finite values"
            )
        if not np.array_equal(raw_labels, np.trunc(raw_labels)):
            raise ValueError(
                f"Invalid embedding cache {cache_path}: floating labels must be integer-valued"
            )
    if np.any((raw_labels < 0) | (raw_labels >= NUM_CLASSES)):
        raise ValueError(
            f"Invalid embedding cache {cache_path}: labels must be in [0, {NUM_CLASSES - 1}]"
        )
    labels = raw_labels.astype(np.int64, copy=False)

    if not np.issubdtype(raw_paths.dtype, np.str_):
        raise ValueError(
            f"Invalid embedding cache {cache_path}: paths must have string dtype, got {raw_paths.dtype}"
        )
    if raw_paths.ndim != 1 or raw_paths.shape[0] != embeddings.shape[0]:
        raise ValueError(
            f"Invalid embedding cache {cache_path}: paths must be 1D with length {embeddings.shape[0]}, got shape {raw_paths.shape}"
        )
    path_strings = [str(p) for p in raw_paths]
    if any(not p.strip() for p in path_strings):
        raise ValueError(
            f"Invalid embedding cache {cache_path}: paths must contain non-empty strings"
        )
    paths = np.asarray(path_strings, dtype=str)

    return embeddings, labels, paths


def _load_embedding_cache(
    embeddings_dir: Path,
    backbone: str | None = None,
    split: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if backbone is None and split is None:
        cache_path = Path(embeddings_dir)
    elif backbone is not None and split is not None:
        cache_path = Path(embeddings_dir) / f"{backbone}_{split}.npz"
    else:
        raise TypeError(
            "_load_embedding_cache requires either (cache_path) or (embeddings_dir, backbone, split)"
        )
    embeddings, labels, _ = _load_embedding_cache_with_paths(cache_path)
    return embeddings, labels


def _preprocess_features(
    x: np.ndarray, scaler: Any | None, normalize: bool
) -> np.ndarray:
    out = scaler.transform(x) if scaler is not None else x
    if normalize:
        out = l2_normalize(out)
    return out


def _atomic_write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".csv.tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_joblib_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".joblib.tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_savez_compressed(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".npz.tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def run_baseline_training(
    project_root: Path | str, include_test: bool = False
) -> dict[str, Any]:
    root = Path(project_root)
    embeddings_dir = root / "artifacts" / "embeddings"
    metrics_dir = root / "artifacts" / "metrics"
    checkpoints_dir = root / "artifacts" / "checkpoints"

    splits_to_load = ["train", "val"]
    if include_test:
        splits_to_load.append("test")

    caches: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for backbone in REQUIRED_BACKBONES:
        for split in splits_to_load:
            cache_path = embeddings_dir / f"{backbone}_{split}.npz"
            caches[(backbone, split)] = _load_embedding_cache_with_paths(cache_path)

    bundles = [
        sweep_knn_color(
            *caches[("color", "train")][:2],
            *caches[("color", "val")][:2],
        ),
        sweep_knn_cosine(
            *caches[("resnet50", "train")][:2],
            *caches[("resnet50", "val")][:2],
        ),
        sweep_linear_probe(
            *caches[("resnet50", "train")][:2],
            *caches[("resnet50", "val")][:2],
            backbone_name="resnet50",
        ),
        sweep_linear_probe(
            *caches[("efficientnet_b0", "train")][:2],
            *caches[("efficientnet_b0", "val")][:2],
            backbone_name="efficientnet_b0",
        ),
    ]

    all_sweep_rows = [
        row for bundle in bundles for row in bundle["sweep_rows"]
    ]
    val_sweeps_path = metrics_dir / "val_sweeps.csv"
    _atomic_write_csv(val_sweeps_path, VAL_SWEEPS_COLUMNS, all_sweep_rows)

    models_summary: dict[str, dict[str, Any]] = {}
    for bundle in bundles:
        model_name = bundle["model_name"]
        backbone = bundle["backbone"]
        is_linear = model_name.startswith("linear_probe_")

        persisted_bundle = {
            "model": bundle["model"],
            "scaler": bundle["scaler"],
            "normalize": bundle["normalize"],
            "backbone": backbone,
            "model_name": model_name,
            "hyperparams": bundle["hyperparams"],
            "val_top1_acc": bundle["val_top1_acc"],
            "val_macro_f1": bundle["val_macro_f1"],
        }
        checkpoint_path = checkpoints_dir / f"{model_name}.joblib"
        _atomic_joblib_dump(checkpoint_path, persisted_bundle)

        x_val, y_val, val_paths = caches[(backbone, "val")]
        x_val_proc = _preprocess_features(
            x_val, bundle["scaler"], bundle["normalize"]
        )
        val_logits, val_probs, val_preds = extract_logits_and_probs(
            bundle["model"],
            x_val_proc,
            num_classes=NUM_CLASSES,
            is_linear=is_linear,
        )

        outputs_payload: dict[str, np.ndarray] = {
            "val_logits": val_logits,
            "val_probs": val_probs,
            "val_labels": y_val,
            "val_preds": val_preds,
            "val_paths": np.asarray(
                [_canonicalize_manifest_path(p, root) for p in val_paths],
                dtype=str,
            ),
            "y_true": y_val,
            "y_pred": val_preds,
        }

        if include_test:
            x_test, y_test, test_paths = caches[(backbone, "test")]
            x_test_proc = _preprocess_features(
                x_test, bundle["scaler"], bundle["normalize"]
            )
            test_logits, test_probs, test_preds = extract_logits_and_probs(
                bundle["model"],
                x_test_proc,
                num_classes=NUM_CLASSES,
                is_linear=is_linear,
            )
            outputs_payload["test_logits"] = test_logits
            outputs_payload["test_probs"] = test_probs
            outputs_payload["test_labels"] = y_test
            outputs_payload["test_preds"] = test_preds
            outputs_payload["test_paths"] = np.asarray(
                [_canonicalize_manifest_path(p, root) for p in test_paths],
                dtype=str,
            )

        outputs_path = checkpoints_dir / f"{model_name}_outputs.npz"
        _atomic_savez_compressed(outputs_path, **outputs_payload)

        models_summary[model_name] = {
            "backbone": backbone,
            "hyperparams": bundle["hyperparams"],
            "val_top1_acc": bundle["val_top1_acc"],
            "val_macro_f1": bundle["val_macro_f1"],
            "checkpoint_path": str(checkpoint_path),
            "outputs_path": str(outputs_path),
        }

    return {
        "models": models_summary,
        "val_sweeps_path": str(val_sweeps_path),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and sweep classical baseline classifiers on cached embeddings."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Path to project root directory (default: .).",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Also compute and save test split outputs in *_outputs.npz.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args(argv)
    summary = run_baseline_training(
        args.project_root, include_test=args.include_test
    )
    logger.info("Saved validation sweep table to %s", summary["val_sweeps_path"])
    for model_name, info in summary["models"].items():
        logger.info(
            "Winner %-28s | backbone=%-15s | %s | val_macro_f1=%.4f | val_top1_acc=%.4f",
            model_name,
            info["backbone"],
            info["hyperparams"],
            info["val_macro_f1"],
            info["val_top1_acc"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
