from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Sequence
from urllib.parse import unquote, urlsplit

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    import src  # noqa: F401
except ModuleNotFoundError:
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
)

from src.taxonomy import CLASSES, IDX_TO_CLASS, NUM_CLASSES, SLUG_TO_IDX
import src.train_baselines as train_baselines
import src.train_finetune as train_finetune

logger = logging.getLogger(__name__)

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8000
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
MAX_SAMPLE_COUNT: int = 3

_SAMPLE_PATH_RE = re.compile(r"^/api/sample/([0-9]+)$")


@dataclass
class DemoPredictor:
    project_root: Path
    model_name: str
    temperature: float
    threshold: float
    model: Any
    eval_transform: Any
    use_tta: bool = False
    samples: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    is_finetuned: bool = True
    backbone: str = "resnet50"
    feature_extractor: Any | None = None
    scaler: Any | None = None
    normalize: bool = False
    is_linear: bool = False


def _load_calibration_config(root: Path) -> tuple[str, float, float]:
    cal_path = root / "artifacts" / "checkpoints" / "calibration.json"
    model_name = "finetuned_resnet50"
    temperature = 1.0
    threshold = 0.5
    if cal_path.is_file():
        payload = json.loads(cal_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_name = payload.get("model_name")
            if isinstance(raw_name, str) and raw_name.strip():
                model_name = raw_name.strip()
            if "temperature" in payload:
                temperature = float(payload["temperature"])
            if "threshold" in payload:
                threshold = float(payload["threshold"])
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Invalid calibrated temperature: {temperature!r}")
    if not math.isfinite(threshold):
        raise ValueError(f"Invalid calibrated threshold: {threshold!r}")
    return model_name, temperature, threshold


def _resolve_verified_samples(
    root: Path, max_samples: int = MAX_SAMPLE_COUNT
) -> list[dict[str, Any]]:
    manifest_path = root / "data" / "manifests" / "test_verified.csv"
    if not manifest_path.is_file():
        return []

    resolved_root = root.resolve()
    candidates: list[dict[str, Any]] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        for row in reader:
            raw_image_path = (row.get("image_path") or "").strip()
            if not raw_image_path:
                continue

            candidate_path = Path(raw_image_path)
            if candidate_path.is_absolute():
                resolved_path = candidate_path.resolve()
            else:
                resolved_path = (resolved_root / candidate_path).resolve()

            if (
                resolved_path == resolved_root
                or not resolved_path.is_relative_to(resolved_root)
                or not resolved_path.is_file()
            ):
                continue

            insect_class = None
            raw_label_idx = (row.get("label_idx") or "").strip()
            if raw_label_idx:
                try:
                    label_idx = int(raw_label_idx)
                except ValueError:
                    label_idx = -1
                insect_class = IDX_TO_CLASS.get(label_idx)
            if insect_class is None:
                raw_slug = (row.get("label_slug") or "").strip()
                if raw_slug in SLUG_TO_IDX:
                    insect_class = IDX_TO_CLASS[SLUG_TO_IDX[raw_slug]]
            if insect_class is None:
                continue

            candidates.append(
                {
                    "path": resolved_path,
                    "label_idx": insect_class.idx,
                    "slug": insect_class.slug,
                    "display_name": insect_class.display_name,
                    "scientific_name": insect_class.scientific_name,
                    "attribution": (row.get("attribution") or "").strip(),
                }
            )

    selected: list[dict[str, Any]] = []
    seen_classes: set[int] = set()
    used_paths: set[Path] = set()

    for entry in candidates:
        if entry["label_idx"] in seen_classes:
            continue
        seen_classes.add(entry["label_idx"])
        used_paths.add(entry["path"])
        selected.append({"idx": len(selected), **entry})
        if len(selected) >= max_samples:
            return selected

    for entry in candidates:
        if entry["path"] in used_paths:
            continue
        used_paths.add(entry["path"])
        selected.append({"idx": len(selected), **entry})
        if len(selected) >= max_samples:
            break

    return selected


def _build_baseline_feature_extractor(
    backbone: str,
) -> tuple[Any | None, Any | None]:
    if backbone == "color":
        return None, None
    if backbone == "resnet50":
        weights = ResNet50_Weights.DEFAULT
        extractor = train_finetune.resnet50(weights=weights)
        extractor.fc = nn.Identity()
        extractor.eval()
        return extractor, weights.transforms()
    if backbone == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT
        extractor = efficientnet_b0(weights=weights)
        extractor.classifier = nn.Identity()
        extractor.eval()
        return extractor, weights.transforms()
    raise ValueError(f"Unsupported baseline backbone: {backbone!r}")


def load_demo_predictor(project_root: Path | str = ".") -> DemoPredictor:
    root = Path(project_root).resolve()
    model_name, temperature, threshold = _load_calibration_config(root)
    samples = _resolve_verified_samples(root)

    if model_name.startswith("linear_probe_") or model_name.startswith("knn_"):
        ckpt_path = root / "artifacts" / "checkpoints" / f"{model_name}.joblib"
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Baseline checkpoint not found for {model_name}: {ckpt_path}"
            )
        loaded = joblib.load(ckpt_path)
        if isinstance(loaded, dict):
            estimator = loaded["model"]
            scaler = loaded.get("scaler")
            normalize = bool(loaded.get("normalize", False))
            backbone = str(loaded.get("backbone") or "")
        else:
            estimator = loaded
            scaler = None
            normalize = False
            backbone = ""

        if not backbone:
            if model_name == "knn_color":
                backbone = "color"
            elif model_name.endswith("efficientnet_b0"):
                backbone = "efficientnet_b0"
            else:
                backbone = "resnet50"

        feature_extractor, eval_transform = _build_baseline_feature_extractor(
            backbone
        )
        return DemoPredictor(
            project_root=root,
            model_name=model_name,
            temperature=temperature,
            threshold=threshold,
            model=estimator,
            eval_transform=eval_transform,
            use_tta=False,
            samples=samples,
            is_finetuned=False,
            backbone=backbone,
            feature_extractor=feature_extractor,
            scaler=scaler,
            normalize=normalize,
            is_linear=model_name.startswith("linear_probe_"),
        )

    ckpt_path = root / "artifacts" / "checkpoints" / "resnet50_finetuned.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    num_classes = int(ckpt.get("num_classes", NUM_CLASSES))
    model = train_finetune.build_resnet50_finetune_model(
        num_classes=num_classes, pretrained=False
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    use_tta = bool(ckpt.get("use_tta", False))
    eval_transform = train_finetune.get_eval_transforms()

    return DemoPredictor(
        project_root=root,
        model_name=model_name,
        temperature=temperature,
        threshold=threshold,
        model=model,
        eval_transform=eval_transform,
        use_tta=use_tta,
        samples=samples,
        is_finetuned=True,
        backbone="resnet50",
    )


def _extract_color_feature_vector(rgb: Image.Image) -> np.ndarray:
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.uint8)
    hists: list[np.ndarray] = []
    for channel in (0, 1, 2):
        hist, _ = np.histogram(hsv[:, :, channel], bins=16, range=(0, 256))
        total = float(hist.sum())
        if total <= 0.0:
            raise ValueError("Empty color histogram for uploaded image")
        hists.append(hist.astype(np.float32) / total)
    small = rgb.resize((8, 8), Image.Resampling.BILINEAR)
    rgb_flat = (np.asarray(small, dtype=np.float32) / 255.0).reshape(-1)
    return np.concatenate([*hists, rgb_flat]).astype(np.float32, copy=False)[None, :]


def _stable_temperature_softmax(
    logits: np.ndarray, temperature: float
) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Invalid temperature: {temperature!r}")
    logits_f64 = np.asarray(logits, dtype=np.float64)
    scaled = logits_f64 / float(temperature)
    shifted = scaled - np.max(scaled)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials)


def predict_image(
    predictor: DemoPredictor, image: Image.Image
) -> dict[str, Any]:
    start = time.perf_counter()
    rgb = image.convert("RGB")
    temperature = float(predictor.temperature)
    threshold = float(predictor.threshold)

    if predictor.is_finetuned:
        tensor = predictor.eval_transform(rgb)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        with predictor.lock:
            with torch.inference_mode():
                logits_tensor = predictor.model(tensor)
                if predictor.use_tta:
                    flipped_logits_tensor = predictor.model(
                        torch.flip(tensor, dims=(3,))
                    )
                    logits_tensor = 0.5 * (logits_tensor + flipped_logits_tensor)
                logits = logits_tensor[0].detach().cpu().numpy().astype(np.float64)
    else:
        with predictor.lock:
            if predictor.backbone == "color":
                features = _extract_color_feature_vector(rgb)
            else:
                if predictor.feature_extractor is None or predictor.eval_transform is None:
                    raise RuntimeError("Baseline feature extractor is not initialized")
                tensor = predictor.eval_transform(rgb)
                if tensor.ndim == 3:
                    tensor = tensor.unsqueeze(0)
                with torch.inference_mode():
                    features = (
                        predictor.feature_extractor(tensor)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=False)
                    )
            if predictor.scaler is not None:
                features = predictor.scaler.transform(features)
            if predictor.normalize:
                features = train_baselines.l2_normalize(features)
            logits_batch, _, _ = train_baselines.extract_logits_and_probs(
                predictor.model,
                features,
                num_classes=NUM_CLASSES,
                is_linear=predictor.is_linear,
            )
            logits = logits_batch[0].astype(np.float64)

    probs = _stable_temperature_softmax(logits, temperature)
    ranked_indices = np.argsort(-probs, kind="stable")[:3]
    top3: list[dict[str, Any]] = []
    for idx in ranked_indices:
        idx_int = int(idx)
        insect_class = CLASSES[idx_int]
        top3.append(
            {
                "label_idx": insect_class.idx,
                "slug": insect_class.slug,
                "display_name": insect_class.display_name,
                "scientific_name": insect_class.scientific_name,
                "confidence": float(probs[idx_int]),
                "wikipedia_url": insect_class.wikipedia_url,
            }
        )

    top1 = top3[0]
    abstain = bool(top1["confidence"] < threshold)
    abstention_message = (
        f"Low confidence (< {threshold * 100:.0f}%) — top candidates below"
        if abstain
        else ""
    )
    latency_ms = float((time.perf_counter() - start) * 1000.0)

    return {
        "model_name": predictor.model_name,
        "temperature": temperature,
        "threshold": threshold,
        "abstain": abstain,
        "abstention_message": abstention_message,
        "top1": top1,
        "top3": top3,
        "probabilities": [float(p) for p in probs],
        "latency_ms": latency_ms,
    }


def _parse_header_params(header_value: str) -> tuple[str, dict[str, str]]:
    msg = Message()
    msg["content-type"] = header_value
    main_type = msg.get_content_type().lower()
    raw_params = msg.get_params(failobj=[])
    params: dict[str, str] = {}
    for key, value in raw_params[1:]:
        params[key.lower()] = value
    return main_type, params


def _extract_multipart_file(body: bytes, content_type_header: str) -> bytes:
    _, params = _parse_header_params(content_type_header)
    boundary = params.get("boundary")
    if not boundary:
        raise ValueError("Missing multipart boundary parameter")

    try:
        boundary_bytes = boundary.encode("latin-1")
    except UnicodeEncodeError as exc:
        raise ValueError("Invalid multipart boundary encoding") from exc

    delim = b"--" + boundary_bytes
    start_marker = delim + b"\r\n"
    if body.startswith(start_marker):
        rest = body[len(start_marker) :]
    else:
        prefixed_start = b"\r\n" + start_marker
        if prefixed_start not in body:
            raise ValueError("Malformed multipart payload: missing opening boundary")
        rest = body.split(prefixed_start, 1)[1]

    close_marker = b"\r\n" + delim + b"--"
    if close_marker not in rest:
        raise ValueError("Malformed multipart payload: missing closing boundary")

    parts_blob, epilogue = rest.rsplit(close_marker, 1)
    if epilogue and (
        not epilogue.startswith((b"\r\n", b"\n"))
        or epilogue.strip(b" \t\r\n")
    ):
        raise ValueError("Malformed multipart payload: invalid closing boundary")
    raw_parts = parts_blob.split(b"\r\n" + start_marker)

    selected_file_body: bytes | None = None
    for raw_part in raw_parts:
        if b"\r\n\r\n" not in raw_part:
            raise ValueError("Malformed multipart part: missing header separator")
        raw_headers, part_body = raw_part.split(b"\r\n\r\n", 1)
        disposition_value: str | None = None
        for line in raw_headers.split(b"\r\n"):
            if b":" not in line:
                raise ValueError("Malformed multipart part header")
            header_name, header_val = line.split(b":", 1)
            if not header_name.strip():
                raise ValueError("Malformed multipart part header name")
            if header_name.strip().lower() == b"content-disposition":
                disposition_value = header_val.decode("latin-1").strip()
        if disposition_value is None:
            raise ValueError("Malformed multipart part: missing Content-Disposition header")

        msg = Message()
        msg["content-disposition"] = disposition_value
        disp_params = {
            k.lower(): v for k, v in msg.get_params(header="content-disposition", failobj=[])
        }
        if msg.get_content_disposition() != "form-data" or not disp_params.get("name"):
            raise ValueError(
                "Malformed multipart part: invalid Content-Disposition form-data name"
            )
        if disp_params.get("name") == "file":
            if not part_body:
                raise ValueError("Uploaded 'file' field is empty")
            if selected_file_body is None:
                selected_file_body = part_body

    if selected_file_body is None:
        raise ValueError("Missing 'file' field in multipart/form-data payload")
    return selected_file_body


def _render_html(predictor: DemoPredictor, max_upload_bytes: int) -> str:
    model_name_esc = html.escape(predictor.model_name, quote=True)
    threshold_pct = f"{float(predictor.threshold) * 100:.0f}%"
    temp_text = f"{float(predictor.temperature):.2f}"
    max_mb = f"{max_upload_bytes / (1024 * 1024):.1f} MB"

    sample_buttons_html: list[str] = []
    for slot in range(MAX_SAMPLE_COUNT):
        if slot < len(predictor.samples):
            sample = predictor.samples[slot]
            label = html.escape(
                f"Sample {slot + 1}: {sample['display_name']}", quote=True
            )
            sci = html.escape(sample["scientific_name"], quote=True)
            sample_buttons_html.append(
                f'<button type="button" class="sample-btn" data-sample-idx="{slot}" '
                f'title="{sci}">{label} <span class="sample-sci">({sci})</span></button>'
            )
        else:
            sample_buttons_html.append(
                f'<button type="button" class="sample-btn" data-sample-idx="{slot}" '
                f'disabled>Sample {slot + 1}: Unavailable</button>'
            )

    samples_markup = "\n            ".join(sample_buttons_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Illinois Insect Classifier — Field Guide Demo</title>
<style>
:root {{
  --bg: #f3f6f1;
  --surface: #ffffff;
  --surface-alt: #f8faf6;
  --border: #d5dfd1;
  --text: #19241b;
  --muted: #566659;
  --accent: #246a47;
  --accent-soft: #e6f2eb;
  --accent-hover: #1b5236;
  --warn-bg: #fff5e5;
  --warn-border: #d9822b;
  --warn-text: #7c4209;
  --error: #b43c32;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}}
header {{
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 1rem 1.5rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}}
.brand h1 {{
  margin: 0;
  font-size: 1.25rem;
  letter-spacing: -0.01em;
}}
.brand p {{
  margin: 0.15rem 0 0;
  color: var(--muted);
  font-size: 0.88rem;
}}
.model-badges {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  font-size: 0.82rem;
}}
.badge {{
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 0.25rem 0.65rem;
  color: var(--muted);
  font-weight: 600;
}}
main {{
  max-width: 1120px;
  margin: 0 auto;
  padding: 1.25rem 1.5rem 2.5rem;
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
  gap: 1.25rem;
  align-items: start;
}}
@media (max-width: 860px) {{
  main {{
    grid-template-columns: 1fr;
  }}
}}
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.15rem;
  box-shadow: 0 1px 3px rgba(20, 35, 22, 0.04);
}}
.card h2 {{
  margin: 0 0 0.75rem;
  font-size: 1.02rem;
}}
.dropzone {{
  border: 2px dashed var(--border);
  border-radius: 10px;
  background: var(--surface-alt);
  padding: 1.25rem;
  text-align: center;
  transition: border-color 0.15s ease, background 0.15s ease;
}}
.dropzone.drag-active {{
  border-color: var(--accent);
  background: var(--accent-soft);
}}
.dropzone p {{
  margin: 0 0 0.75rem;
  color: var(--muted);
  font-size: 0.94rem;
}}
.file-label {{
  display: inline-block;
  background: var(--accent);
  color: #fff;
  padding: 0.52rem 1rem;
  border-radius: 8px;
  font-weight: 600;
  font-size: 0.9rem;
  cursor: pointer;
}}
.file-label:hover {{
  background: var(--accent-hover);
}}
#fileInput {{
  position: absolute;
  width: 1px;
  height: 1px;
  opacity: 0;
  overflow: hidden;
}}
.upload-hint {{
  margin-top: 0.55rem;
  font-size: 0.8rem;
  color: var(--muted);
}}
.preview-stage {{
  margin-top: 1rem;
  background: #141a15;
  border-radius: 10px;
  min-height: 260px;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  padding: 0.5rem;
  position: relative;
}}
#previewImg {{
  max-width: 100%;
  max-height: 360px;
  object-fit: contain;
  display: none;
  border-radius: 6px;
}}
#previewImg.visible {{
  display: block;
}}
.preview-placeholder {{
  color: #a6b4a8;
  font-size: 0.9rem;
  text-align: center;
  padding: 1rem;
}}
.samples-block {{
  margin-top: 1rem;
}}
.samples-block h3 {{
  margin: 0 0 0.5rem;
  font-size: 0.9rem;
  color: var(--muted);
}}
.sample-buttons {{
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}}
button.sample-btn {{
  width: 100%;
  text-align: left;
  font: inherit;
  font-size: 0.88rem;
  font-weight: 600;
  padding: 0.55rem 0.75rem;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  cursor: pointer;
}}
button.sample-btn:hover:not(:disabled) {{
  border-color: var(--accent);
  background: var(--accent-soft);
}}
button.sample-btn:disabled {{
  opacity: 0.5;
  cursor: not-allowed;
}}
.sample-sci {{
  font-style: italic;
  font-weight: 400;
  color: var(--muted);
}}
.results-header {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.75rem;
}}
.results-header h2 {{
  margin: 0;
}}
.latency-badge {{
  font-size: 0.8rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  color: var(--muted);
}}
.abstain-banner {{
  display: none;
  margin-bottom: 0.9rem;
  padding: 0.7rem 0.85rem;
  border-radius: 8px;
  border: 1px solid var(--warn-border);
  background: var(--warn-bg);
  color: var(--warn-text);
  font-size: 0.9rem;
  font-weight: 600;
}}
.abstain-banner.visible {{
  display: block;
}}
.top1-banner {{
  padding: 0.95rem;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  margin-bottom: 1rem;
}}
.top1-label {{
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  font-weight: 700;
}}
.top1-name {{
  margin: 0.2rem 0 0.1rem;
  font-size: 1.35rem;
  font-weight: 700;
}}
.top1-scientific {{
  font-style: italic;
  color: var(--muted);
  font-size: 0.98rem;
  margin-bottom: 0.65rem;
}}
.conf-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.86rem;
  font-weight: 600;
  margin-bottom: 0.3rem;
}}
.bar-track {{
  width: 100%;
  height: 10px;
  background: #e1e8df;
  border-radius: 999px;
  overflow: hidden;
}}
.bar-fill {{
  height: 100%;
  width: 0%;
  background: var(--accent);
  border-radius: 999px;
  transition: width 0.2s ease;
}}
.top3-section h3 {{
  margin: 0 0 0.55rem;
  font-size: 0.95rem;
}}
.top3-list {{
  display: flex;
  flex-direction: column;
  gap: 0.65rem;
}}
.candidate-card {{
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.65rem 0.75rem;
  background: var(--surface);
}}
.candidate-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.35rem;
}}
.candidate-title {{
  font-weight: 600;
  font-size: 0.94rem;
}}
.candidate-sci {{
  font-style: italic;
  color: var(--muted);
  font-size: 0.84rem;
  margin-left: 0.35rem;
}}
.candidate-pct {{
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  font-size: 0.88rem;
}}
.candidate-links {{
  margin-top: 0.4rem;
  font-size: 0.82rem;
}}
.candidate-links a {{
  color: var(--accent);
  font-weight: 600;
  text-decoration: none;
}}
.candidate-links a:hover {{
  text-decoration: underline;
}}
.status-text {{
  margin-top: 0.75rem;
  font-size: 0.85rem;
  color: var(--muted);
}}
.status-text.error {{
  color: var(--error);
  font-weight: 600;
}}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Illinois Insect Classifier</h1>
    <p>Calibrated 10-group taxonomic guide with confidence-based abstention</p>
  </div>
  <div class="model-badges">
    <span class="badge">Model: {model_name_esc}</span>
    <span class="badge">T = {temp_text}</span>
    <span class="badge">Abstain &lt; {threshold_pct}</span>
  </div>
</header>

<main>
  <section class="card">
    <h2>Input Specimen Image</h2>
    <div id="dropzone" class="dropzone">
      <p>Drag and drop an insect photo here, or choose an image file</p>
      <label for="fileInput" class="file-label">Choose Image</label>
      <input id="fileInput" type="file" accept="image/*">
      <div class="upload-hint">JPEG, PNG, or WebP up to {max_mb}</div>
    </div>

    <div class="preview-stage">
      <img id="previewImg" alt="Specimen preview">
      <div id="previewPlaceholder" class="preview-placeholder">Image preview will appear here</div>
    </div>

    <div class="samples-block">
      <h3>Verified Field Samples</h3>
      <div class="sample-buttons">
        {samples_markup}
      </div>
    </div>
  </section>

  <section class="card">
    <div class="results-header">
      <h2>Classification Result</h2>
      <span id="latencyBadge" class="latency-badge">Latency: —</span>
    </div>

    <div id="abstainBanner" class="abstain-banner" role="alert"></div>

    <div class="top1-banner">
      <div class="top1-label">Top-1 Prediction</div>
      <div id="top1Name" class="top1-name">Awaiting image</div>
      <div id="top1Scientific" class="top1-scientific">Scientific name</div>
      <div class="conf-row">
        <span>Calibrated confidence</span>
        <span id="top1Conf">—</span>
      </div>
      <div class="bar-track">
        <div id="top1Bar" class="bar-fill"></div>
      </div>
    </div>

    <div class="top3-section">
      <h3>Top-3 Candidates</h3>
      <div id="top3List" class="top3-list"></div>
    </div>

    <div id="statusText" class="status-text">Upload an image or pick a verified sample to classify.</div>
  </section>
</main>

<script>
(() => {{
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");
  const previewPlaceholder = document.getElementById("previewPlaceholder");
  const abstainBanner = document.getElementById("abstainBanner");
  const top1Name = document.getElementById("top1Name");
  const top1Scientific = document.getElementById("top1Scientific");
  const top1Conf = document.getElementById("top1Conf");
  const top1Bar = document.getElementById("top1Bar");
  const top3List = document.getElementById("top3List");
  const latencyBadge = document.getElementById("latencyBadge");
  const statusText = document.getElementById("statusText");
  let activeObjectUrl = null;
  let activeRequestId = 0;
  let activeController = null;

  function setStatus(message, isError = false) {{
    statusText.textContent = message;
    statusText.className = isError ? "status-text error" : "status-text";
  }}

  function showPreviewUrl(url) {{
    if (activeObjectUrl) {{
      URL.revokeObjectURL(activeObjectUrl);
      activeObjectUrl = null;
    }}
    previewImg.src = url;
    previewImg.classList.add("visible");
    previewPlaceholder.style.display = "none";
  }}

  function showPreviewFile(file) {{
    if (activeObjectUrl) {{
      URL.revokeObjectURL(activeObjectUrl);
    }}
    activeObjectUrl = URL.createObjectURL(file);
    previewImg.src = activeObjectUrl;
    previewImg.classList.add("visible");
    previewPlaceholder.style.display = "none";
  }}

  function clearPrediction() {{
    top1Name.textContent = "—";
    top1Scientific.textContent = "";
    top1Conf.textContent = "0.0%";
    top1Bar.style.width = "0%";
    abstainBanner.textContent = "";
    abstainBanner.classList.remove("visible");
    latencyBadge.textContent = "Ready";
    top3List.innerHTML = "";
  }}

  function renderPrediction(data) {{
    const top1 = data.top1 || {{}};
    const pct = typeof top1.confidence === "number" ? (top1.confidence * 100) : 0;
    top1Name.textContent = top1.display_name || "Unknown";
    top1Scientific.textContent = top1.scientific_name || "";
    top1Conf.textContent = pct.toFixed(1) + "%";
    top1Bar.style.width = Math.max(0, Math.min(100, pct)).toFixed(1) + "%";

    if (data.abstain) {{
      abstainBanner.textContent = data.abstention_message || "Low confidence — abstaining";
      abstainBanner.classList.add("visible");
    }} else {{
      abstainBanner.textContent = "";
      abstainBanner.classList.remove("visible");
    }}

    if (typeof data.latency_ms === "number") {{
      latencyBadge.textContent = "Latency: " + data.latency_ms.toFixed(1) + " ms";
    }}

    top3List.innerHTML = "";
    const candidates = Array.isArray(data.top3) ? data.top3 : [];
    for (const candidate of candidates) {{
      const card = document.createElement("div");
      card.className = "candidate-card";

      const head = document.createElement("div");
      head.className = "candidate-head";

      const titleWrap = document.createElement("div");
      const title = document.createElement("span");
      title.className = "candidate-title";
      title.textContent = candidate.display_name || "";
      const sci = document.createElement("span");
      sci.className = "candidate-sci";
      sci.textContent = candidate.scientific_name || "";
      titleWrap.appendChild(title);
      titleWrap.appendChild(sci);

      const confVal = typeof candidate.confidence === "number" ? (candidate.confidence * 100) : 0;
      const pctEl = document.createElement("span");
      pctEl.className = "candidate-pct";
      pctEl.textContent = confVal.toFixed(1) + "%";

      head.appendChild(titleWrap);
      head.appendChild(pctEl);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = Math.max(0, Math.min(100, confVal)).toFixed(1) + "%";
      track.appendChild(fill);

      card.appendChild(head);
      card.appendChild(track);

      if (candidate.wikipedia_url && /^https?:\\/\\//i.test(candidate.wikipedia_url)) {{
        const links = document.createElement("div");
        links.className = "candidate-links";
        const anchor = document.createElement("a");
        anchor.href = candidate.wikipedia_url;
        anchor.target = "_blank";
        anchor.rel = "noopener noreferrer";
        anchor.textContent = "Read on Wikipedia";
        links.appendChild(anchor);
        card.appendChild(links);
      }}

      top3List.appendChild(card);
    }}
    setStatus("Classification complete.");
  }}

  async function predictFile(file) {{
    if (!file) {{
      return;
    }}
    const requestId = ++activeRequestId;
    if (activeController) {{
      activeController.abort();
    }}
    const controller = new AbortController();
    activeController = controller;

    showPreviewFile(file);
    clearPrediction();
    setStatus("Classifying uploaded image...");
    const formData = new FormData();
    formData.append("file", file, file.name || "upload.jpg");
    try {{
      const response = await fetch("/api/predict", {{
        method: "POST",
        body: formData,
        signal: controller.signal,
      }});
      if (requestId !== activeRequestId) {{
        return;
      }}
      const payload = await response.json();
      if (requestId !== activeRequestId) {{
        return;
      }}
      if (!response.ok) {{
        setStatus(payload.error || ("Error " + response.status), true);
        return;
      }}
      renderPrediction(payload);
    }} catch (err) {{
      if (requestId !== activeRequestId || (err && err.name === "AbortError")) {{
        return;
      }}
      setStatus(String(err), true);
    }} finally {{
      if (activeController === controller) {{
        activeController = null;
      }}
    }}
  }}

  async function predictSample(sampleIdx) {{
    const requestId = ++activeRequestId;
    if (activeController) {{
      activeController.abort();
    }}
    const controller = new AbortController();
    activeController = controller;

    showPreviewUrl("/api/sample/" + sampleIdx);
    clearPrediction();
    setStatus("Classifying sample " + (sampleIdx + 1) + "...");
    try {{
      const response = await fetch("/api/predict", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ sample_idx: sampleIdx }}),
        signal: controller.signal,
      }});
      if (requestId !== activeRequestId) {{
        return;
      }}
      const payload = await response.json();
      if (requestId !== activeRequestId) {{
        return;
      }}
      if (!response.ok) {{
        setStatus(payload.error || ("Error " + response.status), true);
        return;
      }}
      renderPrediction(payload);
    }} catch (err) {{
      if (requestId !== activeRequestId || (err && err.name === "AbortError")) {{
        return;
      }}
      setStatus(String(err), true);
    }} finally {{
      if (activeController === controller) {{
        activeController = null;
      }}
    }}
  }}

  fileInput.addEventListener("change", () => {{
    if (fileInput.files && fileInput.files[0]) {{
      predictFile(fileInput.files[0]);
    }}
  }});

  dropzone.addEventListener("dragover", (event) => {{
    event.preventDefault();
    dropzone.classList.add("drag-active");
  }});
  dropzone.addEventListener("dragleave", () => {{
    dropzone.classList.remove("drag-active");
  }});
  dropzone.addEventListener("drop", (event) => {{
    event.preventDefault();
    dropzone.classList.remove("drag-active");
    if (event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0]) {{
      predictFile(event.dataTransfer.files[0]);
    }}
  }});

  document.querySelectorAll(".sample-btn").forEach((button) => {{
    button.addEventListener("click", () => {{
      const rawIdx = button.getAttribute("data-sample-idx");
      const idx = Number(rawIdx);
      if (Number.isInteger(idx) && idx >= 0) {{
        predictSample(idx);
      }}
    }});
  }});
}})();
</script>
</body>
</html>
"""


class _DemoHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        predictor: DemoPredictor,
        max_upload_bytes: int,
    ) -> None:
        self.predictor = predictor
        self.max_upload_bytes = max_upload_bytes
        super().__init__(server_address, RequestHandlerClass)


class _DemoRequestHandler(BaseHTTPRequestHandler):
    server: _DemoHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(
        self, status: int, content_type: str, body: bytes
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:  # noqa: N802
        raw_path = self.path.split("?", 1)[0]
        if raw_path == "/":
            page = _render_html(
                self.server.predictor, self.server.max_upload_bytes
            ).encode("utf-8")
            self._send_bytes(200, "text/html; charset=utf-8", page)
            return

        if raw_path == "/api/health":
            predictor = self.server.predictor
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model_name": predictor.model_name,
                    "temperature": float(predictor.temperature),
                    "threshold": float(predictor.threshold),
                    "max_upload_bytes": int(self.server.max_upload_bytes),
                    "samples": [
                        {
                            "idx": s["idx"],
                            "label_idx": s["label_idx"],
                            "slug": s["slug"],
                            "display_name": s["display_name"],
                            "scientific_name": s["scientific_name"],
                            "attribution": s["attribution"],
                        }
                        for s in predictor.samples
                    ],
                },
            )
            return

        if raw_path.startswith("/api/sample/"):
            self._handle_sample_get(raw_path)
            return

        self._send_json(404, {"error": "Not found"})

    def _handle_sample_get(self, raw_path: str) -> None:
        unquoted = unquote(raw_path)
        if (
            ".." in raw_path
            or ".." in unquoted
            or "\\" in raw_path
            or "\\" in unquoted
            or "\x00" in raw_path
            or "\x00" in unquoted
            or raw_path != unquoted
        ):
            self._send_json(400, {"error": "Invalid sample path"})
            return

        match = _SAMPLE_PATH_RE.fullmatch(raw_path)
        if match is None:
            self._send_json(400, {"error": "Invalid sample path"})
            return

        idx = int(match.group(1))
        predictor = self.server.predictor
        if idx < 0 or idx >= len(predictor.samples):
            self._send_json(404, {"error": "Sample not found"})
            return

        sample_path = Path(predictor.samples[idx]["path"]).resolve()
        root = predictor.project_root.resolve()
        if (
            sample_path == root
            or not sample_path.is_relative_to(root)
            or not sample_path.is_file()
        ):
            self._send_json(404, {"error": "Sample not found"})
            return

        self._send_bytes(200, "image/jpeg", sample_path.read_bytes())

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path != "/api/predict":
            self._send_json(404, {"error": "Not found"})
            return

        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._send_json(400, {"error": "Missing Content-Length header"})
            return
        try:
            content_length = int(raw_length)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return

        if content_length <= 0:
            self._send_json(400, {"error": "Empty request body"})
            return
        if content_length > self.server.max_upload_bytes:
            self.close_connection = True
            self._send_json(
                413,
                {
                    "error": (
                        f"Payload too large ({content_length} bytes > "
                        f"{self.server.max_upload_bytes} bytes)"
                    )
                },
            )
            return

        raw_body = self.rfile.read(content_length)
        if not raw_body:
            self._send_json(400, {"error": "Empty request body"})
            return
        if len(raw_body) > self.server.max_upload_bytes:
            self.close_connection = True
            self._send_json(413, {"error": "Payload exceeds maximum upload size"})
            return

        content_type_header = self.headers.get("Content-Type", "")
        main_type, _ = _parse_header_params(content_type_header)
        predictor = self.server.predictor

        if main_type == "multipart/form-data":
            try:
                image_bytes = _extract_multipart_file(raw_body, content_type_header)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
        elif main_type == "application/json":
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return
            sample_idx = payload.get("sample_idx")
            if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
                self._send_json(400, {"error": "sample_idx must be an integer"})
                return
            if sample_idx < 0 or sample_idx >= len(predictor.samples):
                self._send_json(404, {"error": "Sample not found"})
                return
            sample_path = Path(predictor.samples[sample_idx]["path"]).resolve()
            root = predictor.project_root.resolve()
            if (
                sample_path == root
                or not sample_path.is_relative_to(root)
                or not sample_path.is_file()
            ):
                self._send_json(404, {"error": "Sample not found"})
                return
            image_bytes = sample_path.read_bytes()
        elif main_type == "application/octet-stream" or main_type.startswith("image/"):
            image_bytes = raw_body
        else:
            self._send_json(
                400, {"error": f"Unsupported Content-Type: {main_type or 'missing'}"}
            )
            return

        try:
            with Image.open(BytesIO(image_bytes)) as opened:
                opened.load()
                image = opened.convert("RGB")
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as exc:
            self._send_json(400, {"error": f"Invalid image payload: {exc}"})
            return

        result = predict_image(predictor, image)
        self._send_json(200, result)


def create_demo_server(
    project_root: Path | str = ".",
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    predictor: DemoPredictor | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[ThreadingHTTPServer, DemoPredictor]:
    if max_upload_bytes <= 0:
        raise ValueError(f"max_upload_bytes must be > 0, got {max_upload_bytes}")
    active_predictor = (
        predictor if predictor is not None else load_demo_predictor(project_root)
    )
    server = _DemoHTTPServer(
        (host, port),
        _DemoRequestHandler,
        active_predictor,
        max_upload_bytes,
    )
    return server, active_predictor


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Illinois Insect Classifier local drag-and-drop demo server."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Path to project root containing artifacts/ and data/ (default: .).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Host address to bind (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port to listen on (default: {DEFAULT_PORT}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    server, predictor = create_demo_server(
        args.project_root,
        host=args.host,
        port=args.port,
    )
    bound_host, bound_port = server.server_address[:2]
    logger.info(
        "Demo server listening at http://%s:%s (model=%s, T=%.4f, tau=%.2f, samples=%d)",
        bound_host,
        bound_port,
        predictor.model_name,
        predictor.temperature,
        predictor.threshold,
        len(predictor.samples),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
