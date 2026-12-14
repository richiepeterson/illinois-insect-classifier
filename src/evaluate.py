from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
import zipfile
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import binomtest

from src.calibration import (
    DEFAULT_TEMPERATURE_BOUNDS,
    DEFAULT_THRESHOLD_BOUNDS,
    PROPOSED_MODELS,
    compute_ece,
    compute_nll,
    softmax_with_temperature,
)
from src.features import load_manifest
from src.taxonomy import CLASSES, NUM_CLASSES

logger = logging.getLogger(__name__)

MODEL_ORDER: tuple[str, ...] = (
    "knn_color",
    "knn_resnet50",
    "linear_probe_efficientnet_b0",
    "linear_probe_resnet50",
    "finetuned_resnet50",
)

FIGURE_NAMES: tuple[str, ...] = (
    "model_comparison.png",
    "confusion_matrix.png",
    "accuracy_coverage.png",
    "sample_predictions.png",
)

REQUIRED_OUTPUT_KEYS: tuple[str, ...] = (
    "val_logits",
    "val_probs",
    "val_labels",
    "val_preds",
    "val_paths",
    "test_logits",
    "test_probs",
    "test_labels",
    "test_preds",
    "test_paths",
)


def compute_mcnemar_test(
    labels: np.ndarray,
    proposed_preds: np.ndarray,
    baseline_preds: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(labels)
    y_proposed = np.asarray(proposed_preds)
    y_baseline = np.asarray(baseline_preds)

    if y_true.ndim != 1 or y_proposed.ndim != 1 or y_baseline.ndim != 1:
        raise ValueError(
            "labels, proposed_preds, and baseline_preds must be 1D arrays"
        )
    if not (len(y_true) == len(y_proposed) == len(y_baseline)):
        raise ValueError(
            "labels, proposed_preds, and baseline_preds must have matching lengths: "
            f"got {len(y_true)}, {len(y_proposed)}, {len(y_baseline)}"
        )
    if len(y_true) == 0:
        raise ValueError(
            "labels, proposed_preds, and baseline_preds must not be empty"
        )

    n01 = int(np.count_nonzero((y_proposed != y_true) & (y_baseline == y_true)))
    n10 = int(np.count_nonzero((y_proposed == y_true) & (y_baseline != y_true)))
    discordant = n01 + n10
    p_value = (
        float(
            binomtest(
                min(n01, n10), n=discordant, p=0.5, alternative="two-sided"
            ).pvalue
        )
        if discordant > 0
        else 1.0
    )
    return {
        "n01": n01,
        "n10": n10,
        "discordant": discordant,
        "p_value": p_value,
    }


def compute_top_k_accuracy(
    scores: np.ndarray, labels: np.ndarray, k: int = 3
) -> float:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    scores_arr = np.asarray(scores)
    if not (
        np.issubdtype(scores_arr.dtype, np.integer)
        or np.issubdtype(scores_arr.dtype, np.floating)
    ):
        raise ValueError(
            f"scores must have numeric dtype, got {scores_arr.dtype}"
        )
    if scores_arr.ndim != 2 or scores_arr.shape[0] <= 0 or scores_arr.shape[1] <= 0:
        raise ValueError(
            f"scores must be a non-empty 2D array, got shape {scores_arr.shape}"
        )
    scores_f64 = scores_arr.astype(np.float64, copy=False)
    if not np.isfinite(scores_f64).all():
        raise ValueError("scores contain non-finite values")

    labels_arr = np.asarray(labels)
    if not (
        np.issubdtype(labels_arr.dtype, np.integer)
        or np.issubdtype(labels_arr.dtype, np.floating)
    ):
        raise ValueError(
            f"labels must have numeric dtype, got {labels_arr.dtype}"
        )
    if labels_arr.ndim != 1 or labels_arr.shape[0] != scores_f64.shape[0]:
        raise ValueError(
            f"labels must be 1D with length {scores_f64.shape[0]}, got shape {labels_arr.shape}"
        )
    if np.issubdtype(labels_arr.dtype, np.floating):
        if not np.isfinite(labels_arr).all() or not np.array_equal(
            labels_arr, np.trunc(labels_arr)
        ):
            raise ValueError("floating labels must be finite and integer-valued")
    labels_i64 = labels_arr.astype(np.int64, copy=False)
    if np.any((labels_i64 < 0) | (labels_i64 >= scores_f64.shape[1])):
        raise ValueError(
            f"labels must be in [0, {scores_f64.shape[1] - 1}]"
        )

    top_k = np.argsort(scores_f64, axis=1)[:, -min(int(k), scores_f64.shape[1]) :]
    return float(np.mean([label in row for label, row in zip(labels_i64, top_k)]))


def _validate_2d_float_array(
    arr: np.ndarray, name: str, path: Path, expected_rows: int | None = None
) -> np.ndarray:
    raw = np.asarray(arr)
    if not (
        np.issubdtype(raw.dtype, np.integer)
        or np.issubdtype(raw.dtype, np.floating)
    ):
        raise ValueError(
            f"Invalid outputs {path}: {name} must have numeric dtype, got {raw.dtype}"
        )
    if raw.ndim != 2 or raw.shape[0] <= 0 or raw.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"Invalid outputs {path}: {name} must have shape (N, {NUM_CLASSES}) with N > 0, got {raw.shape}"
        )
    if expected_rows is not None and raw.shape[0] != expected_rows:
        raise ValueError(
            f"Invalid outputs {path}: {name} row count {raw.shape[0]} != expected {expected_rows}"
        )
    out = raw.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ValueError(
            f"Invalid outputs {path}: {name} contains non-finite values"
        )
    return out


def _validate_1d_index_array(
    arr: np.ndarray, name: str, path: Path, expected_rows: int
) -> np.ndarray:
    raw = np.asarray(arr)
    if not (
        np.issubdtype(raw.dtype, np.integer)
        or np.issubdtype(raw.dtype, np.floating)
    ):
        raise ValueError(
            f"Invalid outputs {path}: {name} must have numeric dtype, got {raw.dtype}"
        )
    if raw.ndim != 1 or raw.shape[0] != expected_rows:
        raise ValueError(
            f"Invalid outputs {path}: {name} must be 1D with length {expected_rows}, got shape {raw.shape}"
        )
    if np.issubdtype(raw.dtype, np.floating):
        if not np.isfinite(raw).all() or not np.array_equal(raw, np.trunc(raw)):
            raise ValueError(
                f"Invalid outputs {path}: {name} must be finite and integer-valued"
            )
    out = raw.astype(np.int64, copy=False)
    if np.any((out < 0) | (out >= NUM_CLASSES)):
        raise ValueError(
            f"Invalid outputs {path}: {name} values must be in [0, {NUM_CLASSES - 1}]"
        )
    return out


def _validate_1d_path_array(
    arr: np.ndarray, name: str, path: Path, expected_rows: int
) -> np.ndarray:
    raw = np.asarray(arr)
    if not (np.issubdtype(raw.dtype, np.str_) or raw.dtype.kind == "T"):
        raise ValueError(
            f"Invalid outputs {path}: {name} must have string dtype, got {raw.dtype}"
        )
    if raw.ndim != 1 or raw.shape[0] <= 0 or raw.shape[0] != expected_rows:
        raise ValueError(
            f"Invalid outputs {path}: {name} must be 1D non-empty with length {expected_rows}, got shape {raw.shape}"
        )
    out = raw.astype(str, copy=False)
    if any(not entry.strip() for entry in out):
        raise ValueError(
            f"Invalid outputs {path}: {name} contains blank entries"
        )
    return out


def _canonicalize_manifest_path(raw_path: str | Path, project_root: Path) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return candidate.as_posix()
    return candidate.as_posix()


def _load_calibration(calibration_path: Path) -> dict[str, Any]:
    if not calibration_path.is_file():
        raise FileNotFoundError(
            f"Calibration file not found: {calibration_path}"
        )
    try:
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Invalid calibration JSON {calibration_path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid calibration JSON {calibration_path}: expected JSON object"
        )

    model_name = payload.get("model_name")
    if not isinstance(model_name, str) or model_name not in MODEL_ORDER:
        raise ValueError(
            f"Invalid calibration {calibration_path}: model_name {model_name!r} not in {MODEL_ORDER}"
        )

    for key in ("temperature", "threshold"):
        if key not in payload:
            raise ValueError(
                f"Invalid calibration {calibration_path}: missing key {key!r}"
            )

    if isinstance(payload["temperature"], bool) or isinstance(
        payload["threshold"], bool
    ):
        raise ValueError(
            f"Invalid calibration {calibration_path}: temperature and threshold must be numeric"
        )

    try:
        temperature = float(payload["temperature"])
        threshold = float(payload["threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid calibration {calibration_path}: temperature and threshold must be numeric"
        ) from exc

    temp_low, temp_high = DEFAULT_TEMPERATURE_BOUNDS
    if not np.isfinite(temperature) or not (temp_low <= temperature <= temp_high):
        raise ValueError(
            f"Invalid calibration {calibration_path}: temperature must be in [{temp_low}, {temp_high}], got {temperature}"
        )
    thresh_low, thresh_high = DEFAULT_THRESHOLD_BOUNDS
    if not np.isfinite(threshold) or not (thresh_low <= threshold <= thresh_high):
        raise ValueError(
            f"Invalid calibration {calibration_path}: threshold must be in [{thresh_low}, {thresh_high}], got {threshold}"
        )

    result = dict(payload)
    result["model_name"] = model_name
    result["temperature"] = temperature
    result["threshold"] = threshold
    return result


def _load_model_outputs(project_root: Path, model_name: str) -> dict[str, np.ndarray]:
    if model_name == "finetuned_resnet50":
        output_path = project_root / "artifacts" / "metrics" / "finetuned_logits.npz"
    else:
        output_path = (
            project_root / "artifacts" / "checkpoints" / f"{model_name}_outputs.npz"
        )

    if not output_path.is_file():
        raise FileNotFoundError(
            f"Missing model outputs for {model_name}: {output_path}"
        )

    try:
        with output_path.open("rb") as handle:
            archive = np.load(handle)
            try:
                if not hasattr(archive, "files"):
                    raise ValueError(
                        f"Invalid model outputs {output_path}: expected .npz archive"
                    )
                missing_keys = [
                    key for key in REQUIRED_OUTPUT_KEYS if key not in archive.files
                ]
                if missing_keys:
                    raise ValueError(
                        f"Invalid model outputs {output_path}: missing keys {missing_keys}"
                    )
                raw = {key: np.asarray(archive[key]) for key in REQUIRED_OUTPUT_KEYS}
            finally:
                close = getattr(archive, "close", None)
                if callable(close):
                    close()
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        if str(output_path) in str(exc):
            raise
        raise ValueError(
            f"Invalid model outputs {output_path}: {exc}"
        ) from exc

    parsed: dict[str, np.ndarray] = {}
    for split in ("val", "test"):
        logits = _validate_2d_float_array(
            raw[f"{split}_logits"], f"{split}_logits", output_path
        )
        n_rows = logits.shape[0]
        probs = _validate_2d_float_array(
            raw[f"{split}_probs"], f"{split}_probs", output_path, expected_rows=n_rows
        )
        labels = _validate_1d_index_array(
            raw[f"{split}_labels"], f"{split}_labels", output_path, expected_rows=n_rows
        )
        preds = _validate_1d_index_array(
            raw[f"{split}_preds"], f"{split}_preds", output_path, expected_rows=n_rows
        )
        paths = _validate_1d_path_array(
            raw[f"{split}_paths"], f"{split}_paths", output_path, expected_rows=n_rows
        )
        parsed[f"{split}_logits"] = logits
        parsed[f"{split}_probs"] = probs
        parsed[f"{split}_labels"] = labels
        parsed[f"{split}_preds"] = preds
        parsed[f"{split}_paths"] = paths

    return parsed


def _compute_per_class_f1(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    per_class: dict[str, float] = {}
    for insect_class in CLASSES:
        class_idx = insect_class.idx
        tp = int(np.count_nonzero((y_true == class_idx) & (y_pred == class_idx)))
        fp = int(np.count_nonzero((y_true != class_idx) & (y_pred == class_idx)))
        fn = int(np.count_nonzero((y_true == class_idx) & (y_pred != class_idx)))
        denominator = 2 * tp + fp + fn
        per_class[insect_class.slug] = (
            (2.0 * tp / denominator) if denominator > 0 else 0.0
        )
    return per_class


def _atomic_write_text(output_path: Path, content: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _save_figure_atomic(output_path: Path, fig: Any, dpi: int = 300) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=".tmp.png",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            fig.savefig(tmp_file, format="png", dpi=dpi, bbox_inches="tight")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _plot_model_comparison(
    models_summary: dict[str, dict[str, Any]], output_path: Path
) -> Path:
    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    short_labels = [
        "kNN\n(Color)",
        "kNN\n(ResNet50)",
        "Linear\n(EffNet-B0)",
        "Linear\n(ResNet50)",
        "Fine-Tuned\n(ResNet50)",
    ]

    val_acc = [models_summary[m]["val_top1_acc"] for m in MODEL_ORDER]
    test_acc = [models_summary[m]["test_top1_acc"] for m in MODEL_ORDER]
    val_f1 = [models_summary[m]["val_macro_f1"] for m in MODEL_ORDER]
    test_f1 = [models_summary[m]["test_macro_f1"] for m in MODEL_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    try:
        panels = (
            (axes[0], "Top-1 Accuracy", val_acc, test_acc),
            (axes[1], "Macro-F1 Score", val_f1, test_f1),
        )
        for ax, title, val_vals, test_vals in panels:
            bars_val = ax.bar(
                x - width / 2, val_vals, width, label="Validation", color="#4c72b0"
            )
            bars_test = ax.bar(
                x + width / 2, test_vals, width, label="Test", color="#dd8452"
            )
            ax.set_title(title, fontsize=11)
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, fontsize=9)
            ax.set_ylim(0.0, 1.12)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for bar in (*bars_val, *bars_test):
                height = bar.get_height()
                ax.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

        axes[0].set_ylabel("Score", fontsize=10)
        axes[1].legend(loc="upper left", frameon=True)
        fig.suptitle(
            "Validation vs. Test Performance Across Classifier Progression",
            fontsize=13,
        )
        fig.tight_layout()
        return _save_figure_atomic(output_path, fig, dpi=300)
    finally:
        plt.close(fig)


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    best_model_name: str,
    output_path: Path,
) -> Path:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    display_names = [c.display_name for c in CLASSES]
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    try:
        im = ax.imshow(
            cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Row-Normalized Proportion", fontsize=9)

        ax.set_xticks(np.arange(NUM_CLASSES))
        ax.set_yticks(np.arange(NUM_CLASSES))
        ax.set_xticklabels(display_names, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticklabels(display_names, fontsize=8.5)
        ax.set_xlabel("Predicted Class", fontsize=10)
        ax.set_ylabel("True Class", fontsize=10)
        ax.set_title(
            f"Normalized Test Confusion Matrix ({best_model_name})", fontsize=12
        )

        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                val = cm_norm[i, j]
                color = "white" if val > 0.5 else "black"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}\n({cm[i, j]})",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7,
                )

        fig.tight_layout()
        return _save_figure_atomic(output_path, fig, dpi=300)
    finally:
        plt.close(fig)


def _accuracy_coverage_curve(
    logits: np.ndarray, labels: np.ndarray, temperature: float
) -> tuple[np.ndarray, np.ndarray]:
    probs = softmax_with_temperature(logits, temperature)
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    taus = np.linspace(0.0, 0.99, 100)
    coverages: list[float] = []
    accuracies: list[float] = []
    for tau in taus:
        accepted = confidences >= tau
        if np.any(accepted):
            coverages.append(float(np.mean(accepted)))
            accuracies.append(float(np.mean(preds[accepted] == labels[accepted])))
    return np.asarray(coverages, dtype=np.float64), np.asarray(
        accuracies, dtype=np.float64
    )


def _plot_accuracy_coverage(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    calibrated_best_model: dict[str, Any],
    output_path: Path,
) -> Path:
    temperature = float(calibrated_best_model["temperature"])
    threshold = float(calibrated_best_model["threshold"])
    best_model_name = calibrated_best_model["model_name"]

    val_cov, val_acc = _accuracy_coverage_curve(val_logits, val_labels, temperature)
    test_cov, test_acc = _accuracy_coverage_curve(
        test_logits, test_labels, temperature
    )

    fig, ax = plt.subplots(figsize=(8, 5.5))
    try:
        ax.plot(
            val_cov,
            val_acc,
            label="Validation (calibrated)",
            color="#4c72b0",
            linewidth=2.0,
        )
        ax.plot(
            test_cov,
            test_acc,
            label="Test (calibrated)",
            color="#dd8452",
            linewidth=2.0,
        )
        ax.axhline(
            0.90,
            color="#55a868",
            linestyle="--",
            linewidth=1.5,
            label="90% Accuracy Target",
        )

        val_pt_cov = float(calibrated_best_model["val_coverage_at_tau"])
        val_pt_acc = float(calibrated_best_model["val_acc_at_tau"])
        test_pt_cov = float(calibrated_best_model["test_coverage_at_tau"])
        test_pt_acc = float(calibrated_best_model["test_acc_at_tau"])

        ax.scatter(
            [val_pt_cov],
            [val_pt_acc],
            color="#4c72b0",
            edgecolor="black",
            s=80,
            zorder=5,
            label=f"Val @ tau*={threshold:.2f} ({val_pt_cov:.0%}, {val_pt_acc:.1%})",
        )
        ax.scatter(
            [test_pt_cov],
            [test_pt_acc],
            color="#dd8452",
            edgecolor="black",
            marker="D",
            s=75,
            zorder=5,
            label=f"Test @ tau*={threshold:.2f} ({test_pt_cov:.0%}, {test_pt_acc:.1%})",
        )

        ax.set_xlim(0.0, 1.05)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Coverage (Fraction Retained)", fontsize=10)
        ax.set_ylabel("Selective Accuracy", fontsize=10)
        ax.set_title(
            f"Accuracy-vs-Coverage Tradeoff ({best_model_name}, T={temperature:.2f})",
            fontsize=12,
        )
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", fontsize=8.5, frameon=True)
        fig.tight_layout()
        return _save_figure_atomic(output_path, fig, dpi=300)
    finally:
        plt.close(fig)


def _select_sample_indices(
    labels: np.ndarray, preds: np.ndarray, confidences: np.ndarray, max_panels: int = 10
) -> list[int]:
    misclassified = [
        int(idx) for idx in np.argsort(-confidences) if preds[idx] != labels[idx]
    ]
    correct_sorted = [
        int(idx) for idx in np.argsort(-confidences) if preds[idx] == labels[idx]
    ]

    num_total = min(max_panels, len(labels))
    num_errors = min(len(misclassified), min(5, num_total))
    selected_errors = misclassified[:num_errors]
    remaining_slots = num_total - len(selected_errors)

    selected_correct: list[int] = []
    seen_classes: set[int] = set()
    for idx in correct_sorted:
        if len(selected_correct) >= remaining_slots:
            break
        cls_idx = int(labels[idx])
        if cls_idx not in seen_classes:
            seen_classes.add(cls_idx)
            selected_correct.append(idx)

    if len(selected_correct) < remaining_slots:
        selected_set = set(selected_correct)
        for idx in correct_sorted:
            if len(selected_correct) >= remaining_slots:
                break
            if idx not in selected_set:
                selected_correct.append(idx)
                selected_set.add(idx)

    return selected_correct + selected_errors


def _plot_sample_predictions(
    image_paths: Sequence[Path],
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    best_model_name: str,
    temperature: float,
    output_path: Path,
) -> Path:
    probs = softmax_with_temperature(test_logits, temperature)
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)

    selected_indices = _select_sample_indices(
        test_labels, preds, confidences, max_panels=10
    )

    fig, axes = plt.subplots(2, 5, figsize=(14, 6.2))
    try:
        flat_axes = axes.ravel()
        for panel_idx, ax in enumerate(flat_axes):
            if panel_idx >= len(selected_indices):
                ax.axis("off")
                continue

            sample_idx = selected_indices[panel_idx]
            with Image.open(image_paths[sample_idx]) as img:
                rgb_img = img.convert("RGB")
                ax.imshow(rgb_img)

            true_name = CLASSES[int(test_labels[sample_idx])].display_name
            pred_name = CLASSES[int(preds[sample_idx])].display_name
            conf = float(confidences[sample_idx])
            is_correct = int(preds[sample_idx]) == int(test_labels[sample_idx])
            title_color = "#1b7837" if is_correct else "#b2182b"
            status_tag = "OK" if is_correct else "ERR"

            ax.set_title(
                f"[{status_tag}] True: {true_name}\nPred: {pred_name} ({conf:.1%})",
                fontsize=8,
                color=title_color,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(
            f"Verified Test Sample Predictions ({best_model_name}, T={temperature:.2f})",
            fontsize=13,
        )
        fig.tight_layout()
        return _save_figure_atomic(output_path, fig, dpi=300)
    finally:
        plt.close(fig)


def _format_p_value(p_value: float) -> str:
    if p_value >= 1e-4:
        return f"{p_value:.4f}"
    return f"{p_value:.3e}"


def _build_report_markdown(summary: dict[str, Any]) -> str:
    best_model_name = summary["best_model_name"]
    mcnemar_proposed_model = summary.get("mcnemar_proposed_model", best_model_name)
    models_summary = summary["models"]
    cal = summary["calibrated_best_model"]
    mcnemar = summary["mcnemar_tests"]

    lines: list[str] = [
        "# Evaluation Report Tables",
        "",
        f"Selected model (chosen strictly on validation): `{best_model_name}`",
        "",
        "## Model Comparison",
        "",
        "| Model | Val Top-1 Acc | Val Top-3 Acc | Val Macro-F1 | Test Top-1 Acc | Test Top-3 Acc | Test Macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name in MODEL_ORDER:
        m = models_summary[model_name]
        lines.append(
            f"| `{model_name}` | {m['val_top1_acc']:.4f} | {m['val_top3_acc']:.4f} | "
            f"{m['val_macro_f1']:.4f} | {m['test_top1_acc']:.4f} | "
            f"{m['test_top3_acc']:.4f} | {m['test_macro_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Class Test F1",
            "",
            "| Class Slug | Display Name | "
            + " | ".join(f"`{name}`" for name in MODEL_ORDER)
            + " |",
            "| --- | --- | " + " | ".join("---:" for _ in MODEL_ORDER) + " |",
        ]
    )
    for insect_class in CLASSES:
        slug = insect_class.slug
        row_scores = " | ".join(
            f"{models_summary[name]['test_per_class_f1'][slug]:.4f}"
            for name in MODEL_ORDER
        )
        lines.append(
            f"| `{slug}` | {insect_class.display_name} | {row_scores} |"
        )

    lines.extend(
        [
            "",
            "## Calibration & Abstention Summary",
            "",
            f"- Calibrated model: `{cal['model_name']}`",
            f"- Temperature `T`: `{cal['temperature']:.4f}`",
            f"- Abstention threshold `tau*`: `{cal['threshold']:.4f}`",
            "",
            "| Split | ECE Before | ECE After | NLL Before | NLL After | Acc @ tau* | Coverage @ tau* |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| Validation | {cal['val_ece_before']:.4f} | {cal['val_ece_after']:.4f} | "
                f"{cal['val_nll_before']:.4f} | {cal['val_nll_after']:.4f} | "
                f"{cal['val_acc_at_tau']:.4f} | {cal['val_coverage_at_tau']:.4f} |"
            ),
            (
                f"| Test | {cal['test_ece_before']:.4f} | {cal['test_ece_after']:.4f} | "
                f"{cal['test_nll_before']:.4f} | {cal['test_nll_after']:.4f} | "
                f"{cal['test_acc_at_tau']:.4f} | {cal['test_coverage_at_tau']:.4f} |"
            ),
            "",
            "## McNemar Significance Tests",
            "",
            f"- Proposed model (`mcnemar_proposed_model`): `{mcnemar_proposed_model}`",
            "",
            "| Comparison | Baseline | n01 (Proposed Wrong, Baseline Right) | n10 (Proposed Right, Baseline Wrong) | Discordant | Two-Sided Exact p-value |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )

    comparisons = (
        ("vs_knn_resnet50", "knn_resnet50"),
        ("vs_knn_color", "knn_color"),
    )
    for comparison_key, baseline_name in comparisons:
        res = mcnemar[comparison_key]
        lines.append(
            f"| `{comparison_key}` | `{baseline_name}` | {res['n01']} | "
            f"{res['n10']} | {res['discordant']} | {_format_p_value(res['p_value'])} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(project_root: Path | str = ".") -> dict[str, Any]:
    root = Path(project_root)

    calibration_path = root / "artifacts" / "checkpoints" / "calibration.json"
    calibration_data = _load_calibration(calibration_path)
    best_model_name = calibration_data["model_name"]
    temperature = float(calibration_data["temperature"])
    threshold = float(calibration_data["threshold"])

    models_data: dict[str, dict[str, np.ndarray]] = {}
    reference_val_labels: np.ndarray | None = None
    reference_val_paths: np.ndarray | None = None
    reference_test_labels: np.ndarray | None = None

    for model_name in MODEL_ORDER:
        model_outputs = _load_model_outputs(root, model_name)
        if reference_val_labels is None:
            reference_val_labels = model_outputs["val_labels"]
        elif not np.array_equal(model_outputs["val_labels"], reference_val_labels):
            raise ValueError(
                f"Validation labels mismatch for model {model_name}"
            )

        if reference_val_paths is None:
            reference_val_paths = model_outputs["val_paths"]
        elif [
            _canonicalize_manifest_path(p, root) for p in model_outputs["val_paths"]
        ] != [
            _canonicalize_manifest_path(p, root) for p in reference_val_paths
        ]:
            raise ValueError(
                f"Validation paths mismatch for model {model_name}"
            )

        if reference_test_labels is None:
            reference_test_labels = model_outputs["test_labels"]
        elif not np.array_equal(model_outputs["test_labels"], reference_test_labels):
            raise ValueError(
                f"Test labels mismatch for model {model_name}"
            )
        models_data[model_name] = model_outputs

    assert reference_test_labels is not None

    test_manifest_path = root / "data" / "manifests" / "test_verified.csv"
    test_image_paths, manifest_labels, manifest_rel_paths = load_manifest(
        test_manifest_path, project_root=root
    )
    if len(test_image_paths) != len(reference_test_labels):
        raise ValueError(
            f"test_verified.csv row count ({len(test_image_paths)}) does not match "
            f"saved test_labels length ({len(reference_test_labels)})"
        )
    if not np.array_equal(manifest_labels, reference_test_labels):
        raise ValueError(
            "test_verified.csv labels do not match saved test_labels"
        )
    expected_test_paths = [
        _canonicalize_manifest_path(p, root) for p in manifest_rel_paths
    ]
    for model_name in MODEL_ORDER:
        if [
            _canonicalize_manifest_path(p, root)
            for p in models_data[model_name]["test_paths"]
        ] != expected_test_paths:
            raise ValueError(
                f"Test paths mismatch for model {model_name}: "
                "saved test_paths do not match test_verified.csv manifest order"
            )

    for image_path in test_image_paths:
        with Image.open(image_path) as img:
            img.load()

    models_summary: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        data = models_data[model_name]
        val_labels = data["val_labels"]
        val_preds = data["val_preds"]
        val_logits = data["val_logits"]
        test_labels = data["test_labels"]
        test_preds = data["test_preds"]
        test_logits = data["test_logits"]

        val_per_class = _compute_per_class_f1(val_labels, val_preds)
        test_per_class = _compute_per_class_f1(test_labels, test_preds)

        models_summary[model_name] = {
            "val_top1_acc": float(np.mean(val_preds == val_labels)),
            "val_top3_acc": compute_top_k_accuracy(val_logits, val_labels, k=3),
            "val_macro_f1": float(np.mean(list(val_per_class.values()))),
            "test_top1_acc": float(np.mean(test_preds == test_labels)),
            "test_top3_acc": compute_top_k_accuracy(test_logits, test_labels, k=3),
            "test_macro_f1": float(np.mean(list(test_per_class.values()))),
            "test_per_class_f1": test_per_class,
        }

    best_data = models_data[best_model_name]
    calibrated_best_model: dict[str, Any] = {
        "model_name": best_model_name,
        "temperature": temperature,
        "threshold": threshold,
    }
    for split in ("val", "test"):
        split_logits = best_data[f"{split}_logits"]
        split_labels = best_data[f"{split}_labels"]
        before = softmax_with_temperature(split_logits, 1.0)
        after = softmax_with_temperature(split_logits, temperature)
        confidence = np.max(after, axis=1)
        accepted = confidence >= threshold
        preds = np.argmax(after, axis=1)

        calibrated_best_model[f"{split}_acc_at_tau"] = (
            float(np.mean(preds[accepted] == split_labels[accepted]))
            if np.any(accepted)
            else 0.0
        )
        calibrated_best_model[f"{split}_coverage_at_tau"] = float(
            np.mean(accepted)
        )
        calibrated_best_model[f"{split}_ece_before"] = float(
            compute_ece(before, split_labels, n_bins=10)
        )
        calibrated_best_model[f"{split}_ece_after"] = float(
            compute_ece(after, split_labels, n_bins=10)
        )
        calibrated_best_model[f"{split}_nll_before"] = float(
            compute_nll(split_logits, split_labels)
        )
        calibrated_best_model[f"{split}_nll_after"] = float(
            compute_nll(split_logits / temperature, split_labels)
        )

    best_test_preds = best_data["test_preds"]
    if best_model_name in PROPOSED_MODELS:
        proposed_model_name = best_model_name
    else:
        proposed_model_name = max(
            PROPOSED_MODELS,
            key=lambda name: (
                models_summary[name]["val_macro_f1"],
                models_summary[name]["val_top1_acc"],
            ),
        )
    proposed_test_preds = models_data[proposed_model_name]["test_preds"]
    mcnemar_tests = {
        "vs_knn_resnet50": compute_mcnemar_test(
            reference_test_labels,
            proposed_test_preds,
            models_data["knn_resnet50"]["test_preds"],
        ),
        "vs_knn_color": compute_mcnemar_test(
            reference_test_labels,
            proposed_test_preds,
            models_data["knn_color"]["test_preds"],
        ),
    }

    figures_dir = root / "artifacts" / "figures"
    figures_paths = {
        "model_comparison.png": _plot_model_comparison(
            models_summary, figures_dir / "model_comparison.png"
        ),
        "confusion_matrix.png": _plot_confusion_matrix(
            best_data["test_labels"],
            best_test_preds,
            best_model_name,
            figures_dir / "confusion_matrix.png",
        ),
        "accuracy_coverage.png": _plot_accuracy_coverage(
            best_data["val_logits"],
            best_data["val_labels"],
            best_data["test_logits"],
            best_data["test_labels"],
            calibrated_best_model,
            figures_dir / "accuracy_coverage.png",
        ),
        "sample_predictions.png": _plot_sample_predictions(
            test_image_paths,
            best_data["test_logits"],
            best_data["test_labels"],
            best_model_name,
            temperature,
            figures_dir / "sample_predictions.png",
        ),
    }

    summary: dict[str, Any] = {
        "best_model_name": best_model_name,
        "mcnemar_proposed_model": proposed_model_name,
        "calibration": calibration_data,
        "models": models_summary,
        "calibrated_best_model": calibrated_best_model,
        "mcnemar_tests": mcnemar_tests,
        "figures": {name: str(path) for name, path in figures_paths.items()},
    }

    metrics_dir = root / "artifacts" / "metrics"
    _atomic_write_text(
        metrics_dir / "summary.json",
        json.dumps(summary, indent=2) + "\n",
    )
    _atomic_write_text(
        metrics_dir / "report_tables.md",
        _build_report_markdown(summary),
    )

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate all trained classifiers, calibration, and statistical significance."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Path to project root directory (default: .).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_evaluation(args.project_root)
    best_model = summary["best_model_name"]
    best_metrics = summary["models"][best_model]
    logger.info(
        "Evaluation complete | best_model=%s | test_top1_acc=%.4f | test_top3_acc=%.4f | test_macro_f1=%.4f",
        best_model,
        best_metrics["test_top1_acc"],
        best_metrics["test_top3_acc"],
        best_metrics["test_macro_f1"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
