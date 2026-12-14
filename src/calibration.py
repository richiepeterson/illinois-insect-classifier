from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
import zipfile
import zlib

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score

logger = logging.getLogger(__name__)

DEFAULT_TEMPERATURE_BOUNDS: tuple[float, float] = (0.2, 5.0)
DEFAULT_THRESHOLD_BOUNDS: tuple[float, float] = (0.0, 0.99)
DEFAULT_TARGET_ACCURACY: float = 0.90
DEFAULT_N_BINS: int = 10

PROPOSED_MODELS: tuple[str, ...] = (
    "linear_probe_efficientnet_b0",
    "linear_probe_resnet50",
    "finetuned_resnet50",
)

MODEL_OUTPUT_PATHS: dict[str, Path] = {
    "knn_color": Path("artifacts") / "checkpoints" / "knn_color_outputs.npz",
    "knn_resnet50": Path("artifacts") / "checkpoints" / "knn_resnet50_outputs.npz",
    "linear_probe_efficientnet_b0": (
        Path("artifacts") / "checkpoints" / "linear_probe_efficientnet_b0_outputs.npz"
    ),
    "linear_probe_resnet50": (
        Path("artifacts") / "checkpoints" / "linear_probe_resnet50_outputs.npz"
    ),
    "finetuned_resnet50": Path("artifacts") / "metrics" / "finetuned_logits.npz",
}


def _validate_2d_numeric(array: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(array)
    if not (
        np.issubdtype(arr.dtype, np.integer)
        or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"{name} must have numeric dtype, got {arr.dtype}")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(
            f"{name} must be a 2D array with shape (N >= 1, C >= 2), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    out = arr.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} overflows float64 range")
    return out


def _validate_labels(
    labels: np.ndarray, n_samples: int, n_classes: int, name: str = "labels"
) -> np.ndarray:
    arr = np.asarray(labels)
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {arr.dtype}")
    if arr.ndim != 1 or arr.shape[0] != n_samples:
        raise ValueError(
            f"{name} must be 1D with length {n_samples}, got shape {arr.shape}"
        )
    if np.any((arr < 0) | (arr >= n_classes)):
        raise ValueError(
            f"{name} values must be in [0, {n_classes - 1}]"
        )
    return arr.astype(np.int64, copy=False)


def _validate_temperature(temperature: float) -> float:
    if isinstance(temperature, bool) or not isinstance(
        temperature, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"temperature must be a finite positive number, got {temperature!r}"
        )
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(
            f"temperature must be finite and > 0, got {temperature!r}"
        )
    return temp


def _validate_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    if (
        isinstance(bounds, (str, bytes))
        or not hasattr(bounds, "__len__")
        or len(bounds) != 2
    ):
        raise ValueError(f"bounds must be a 2-tuple (low, high), got {bounds!r}")
    low_raw, high_raw = bounds
    if (
        isinstance(low_raw, bool)
        or isinstance(high_raw, bool)
        or not isinstance(low_raw, (int, float, np.integer, np.floating))
        or not isinstance(high_raw, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"bounds entries must be finite numbers, got {bounds!r}")
    low = float(low_raw)
    high = float(high_raw)
    if (
        not math.isfinite(low)
        or not math.isfinite(high)
        or low <= 0.0
        or low >= high
    ):
        raise ValueError(
            f"bounds must be finite and satisfy 0 < low < high, got {bounds!r}"
        )
    return (low, high)


def _validate_target_accuracy(target_accuracy: float) -> float:
    if isinstance(target_accuracy, bool) or not isinstance(
        target_accuracy, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"target_accuracy must be a finite number in (0, 1], got {target_accuracy!r}"
        )
    target_acc = float(target_accuracy)
    if not math.isfinite(target_acc) or target_acc <= 0.0 or target_acc > 1.0:
        raise ValueError(
            f"target_accuracy must satisfy 0.0 < target_accuracy <= 1.0, got {target_accuracy!r}"
        )
    return target_acc


def softmax_with_temperature(
    logits: np.ndarray, temperature: float = 1.0
) -> np.ndarray:
    logits_f64 = _validate_2d_numeric(logits, "logits")
    temp = _validate_temperature(temperature)
    scaled = logits_f64 / temp
    if not np.isfinite(scaled).all():
        raise ValueError("Scaled logits overflowed float64 range")
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def compute_nll(
    logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0
) -> float:
    logits_f64 = _validate_2d_numeric(logits, "logits")
    labels_int = _validate_labels(
        labels, logits_f64.shape[0], logits_f64.shape[1], "labels"
    )
    temp = _validate_temperature(temperature)
    scaled = logits_f64 / temp
    if not np.isfinite(scaled).all():
        raise ValueError("Scaled logits overflowed float64 range")
    row_max = np.max(scaled, axis=1, keepdims=True)
    log_sum_exp = row_max[:, 0] + np.log(np.sum(np.exp(scaled - row_max), axis=1))
    target_logits = scaled[np.arange(logits_f64.shape[0]), labels_int]
    return float(np.mean(log_sum_exp - target_logits))


def compute_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = DEFAULT_N_BINS
) -> float:
    probs_f64 = _validate_2d_numeric(probs, "probs")
    labels_int = _validate_labels(
        labels, probs_f64.shape[0], probs_f64.shape[1], "labels"
    )
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, (int, np.integer))
        or int(n_bins) < 1
    ):
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")
    n_bins_int = int(n_bins)

    confidences = np.max(probs_f64, axis=1)
    predictions = np.argmax(probs_f64, axis=1)
    ece = 0.0
    for bin_index in range(n_bins_int):
        lower = bin_index / n_bins_int
        upper = (bin_index + 1) / n_bins_int
        in_bin = (confidences > lower) & (confidences <= upper)
        if bin_index == 0:
            in_bin |= confidences == 0.0
        if bin_index == n_bins_int - 1:
            in_bin |= confidences == 1.0
        if np.any(in_bin):
            bin_accuracy = float(np.mean(predictions[in_bin] == labels_int[in_bin]))
            bin_confidence = float(np.mean(confidences[in_bin]))
            ece += float(np.mean(in_bin)) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def fit_temperature(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    bounds: tuple[float, float] = DEFAULT_TEMPERATURE_BOUNDS,
) -> float:
    logits_f64 = _validate_2d_numeric(val_logits, "val_logits")
    labels_int = _validate_labels(
        val_labels, logits_f64.shape[0], logits_f64.shape[1], "val_labels"
    )
    low, high = _validate_bounds(bounds)

    result = minimize_scalar(
        lambda t: compute_nll(logits_f64, labels_int, float(t)),
        bounds=(low, high),
        method="bounded",
        options={"xatol": 1e-12},
    )
    temperature = float(result.x)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Fitted temperature is invalid: {temperature!r}")
    return temperature


def select_abstention_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    target_accuracy: float = DEFAULT_TARGET_ACCURACY,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    probs_f64 = _validate_2d_numeric(probs, "probs")
    labels_int = _validate_labels(
        labels, probs_f64.shape[0], probs_f64.shape[1], "labels"
    )
    target_acc = _validate_target_accuracy(target_accuracy)

    if thresholds is None:
        threshold_grid = np.linspace(
            DEFAULT_THRESHOLD_BOUNDS[0], DEFAULT_THRESHOLD_BOUNDS[1], 100
        )
    else:
        threshold_arr = np.asarray(thresholds)
        if not (
            np.issubdtype(threshold_arr.dtype, np.integer)
            or np.issubdtype(threshold_arr.dtype, np.floating)
        ):
            raise ValueError(
                f"thresholds must have numeric dtype, got {threshold_arr.dtype}"
            )
        if threshold_arr.ndim != 1 or threshold_arr.size < 1:
            raise ValueError(
                f"thresholds must be a non-empty 1D array, got shape {threshold_arr.shape}"
            )
        if not np.isfinite(threshold_arr).all():
            raise ValueError("thresholds contains non-finite values")
        threshold_grid = threshold_arr.astype(np.float64, copy=False)
        if not np.isfinite(threshold_grid).all():
            raise ValueError("thresholds overflows float64 range")
        low_tau, high_tau = DEFAULT_THRESHOLD_BOUNDS
        if np.any((threshold_grid < low_tau) | (threshold_grid > high_tau)):
            raise ValueError(
                f"thresholds values must lie inside [{low_tau}, {high_tau}]"
            )

    confidences = np.max(probs_f64, axis=1)
    predictions = np.argmax(probs_f64, axis=1)

    candidates: list[tuple[float, float, float]] = []
    for tau in threshold_grid:
        tau_f = float(tau)
        accepted = confidences >= tau_f
        if not np.any(accepted):
            continue
        coverage = float(np.mean(accepted))
        accuracy = float(np.mean(predictions[accepted] == labels_int[accepted]))
        candidates.append((tau_f, accuracy, coverage))

    if not candidates:
        raise ValueError(
            "Threshold grid accepted zero samples; no in-range threshold covers any sample"
        )

    feasible = [c for c in candidates if c[1] >= target_acc]
    if feasible:
        selected = max(feasible, key=lambda item: (item[2], item[0]))
        target_met = True
    else:
        selected = max(candidates, key=lambda item: (item[1], item[2], item[0]))
        target_met = False

    return {
        "threshold": float(selected[0]),
        "accuracy": float(selected[1]),
        "coverage": float(selected[2]),
        "target_met": bool(target_met),
    }


def _load_validation_archive(archive_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not archive_path.is_file():
        raise FileNotFoundError(f"Validation archive not found: {archive_path}")

    try:
        with archive_path.open("rb") as handle:
            data = np.load(handle)
            try:
                if (
                    not hasattr(data, "files")
                    or "val_logits" not in data.files
                    or "val_labels" not in data.files
                ):
                    raise ValueError(
                        f"Invalid validation archive {archive_path}: expected keys 'val_logits' and 'val_labels'"
                    )
                raw_logits = np.asarray(data["val_logits"])
                raw_labels = np.asarray(data["val_labels"])
            finally:
                close = getattr(data, "close", None)
                if callable(close):
                    close()
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        if str(archive_path) in str(exc):
            raise
        raise ValueError(f"Invalid validation archive {archive_path}: {exc}") from exc

    try:
        val_logits = _validate_2d_numeric(raw_logits, "val_logits")
        val_labels = _validate_labels(
            raw_labels, val_logits.shape[0], val_logits.shape[1], "val_labels"
        )
    except ValueError as exc:
        raise ValueError(f"Invalid validation archive {archive_path}: {exc}") from exc

    return val_logits, val_labels


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".json.tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def calibrate_validation_outputs(
    project_root: Path | str = ".",
    *,
    model_name: str | None = None,
    target_accuracy: float = DEFAULT_TARGET_ACCURACY,
) -> dict[str, Any]:
    target_acc = _validate_target_accuracy(target_accuracy)
    root = Path(project_root)

    if model_name is not None:
        if model_name not in MODEL_OUTPUT_PATHS:
            raise ValueError(
                f"Unknown model_name {model_name!r}; expected one of {tuple(MODEL_OUTPUT_PATHS)}"
            )
        archive_path = root / MODEL_OUTPUT_PATHS[model_name]
        selected_model_name = model_name
        val_logits, val_labels = _load_validation_archive(archive_path)
    else:
        best_score: tuple[float, float] | None = None
        selected_model_name = ""
        selected_outputs: tuple[np.ndarray, np.ndarray] | None = None

        for candidate_name in PROPOSED_MODELS:
            archive_path = root / MODEL_OUTPUT_PATHS[candidate_name]
            if not archive_path.is_file():
                continue
            cand_logits, cand_labels = _load_validation_archive(archive_path)
            cand_preds = np.argmax(cand_logits, axis=1)
            cand_acc = float(accuracy_score(cand_labels, cand_preds))
            cand_f1 = float(
                f1_score(cand_labels, cand_preds, average="macro", zero_division=0)
            )
            score = (cand_f1, cand_acc)
            if best_score is None or score > best_score:
                best_score = score
                selected_model_name = candidate_name
                selected_outputs = (cand_logits, cand_labels)

        if selected_outputs is None:
            raise FileNotFoundError(
                f"No proposed model validation output archives found under {root / 'artifacts'}"
            )
        val_logits, val_labels = selected_outputs

    temperature = fit_temperature(val_logits, val_labels)
    val_probs_before = softmax_with_temperature(val_logits, temperature=1.0)
    val_probs_after = softmax_with_temperature(val_logits, temperature=temperature)
    val_nll_before = compute_nll(val_logits, val_labels, temperature=1.0)
    val_nll_after = compute_nll(val_logits, val_labels, temperature=temperature)
    val_ece_before = compute_ece(val_probs_before, val_labels)
    val_ece_after = compute_ece(val_probs_after, val_labels)

    threshold_result = select_abstention_threshold(
        val_probs_after, val_labels, target_accuracy=target_acc
    )

    result: dict[str, Any] = {
        "model_name": selected_model_name,
        "temperature": float(temperature),
        "threshold": float(threshold_result["threshold"]),
        "val_acc_at_tau": float(threshold_result["accuracy"]),
        "val_coverage_at_tau": float(threshold_result["coverage"]),
        "target_accuracy": float(target_acc),
        "target_met": bool(threshold_result["target_met"]),
        "val_ece_before": float(val_ece_before),
        "val_ece_after": float(val_ece_after),
        "val_nll_before": float(val_nll_before),
        "val_nll_after": float(val_nll_after),
    }

    output_path = root / "artifacts" / "checkpoints" / "calibration.json"
    _atomic_write_json(output_path, result)
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling and abstention threshold on validation outputs."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Path to project root directory (default: .).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=tuple(MODEL_OUTPUT_PATHS),
        help="Model name to calibrate (default: auto-select best validation model).",
    )
    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=DEFAULT_TARGET_ACCURACY,
        help="Target validation accuracy for abstention threshold selection (default: 0.90).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    summary = calibrate_validation_outputs(
        args.project_root,
        model_name=args.model,
        target_accuracy=args.target_accuracy,
    )
    logger.info(
        "Calibration complete | model=%s | T=%.4f | tau=%.2f | val_acc=%.4f | coverage=%.4f | target_met=%s | ece=%.4f->%.4f | nll=%.4f->%.4f",
        summary["model_name"],
        summary["temperature"],
        summary["threshold"],
        summary["val_acc_at_tau"],
        summary["val_coverage_at_tau"],
        summary["target_met"],
        summary["val_ece_before"],
        summary["val_ece_after"],
        summary["val_nll_before"],
        summary["val_nll_after"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
