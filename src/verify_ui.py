from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import threading
from typing import Any
from urllib.parse import quote, unquote, urlsplit

try:
    from src.taxonomy import CLASSES, IDX_TO_CLASS
except ModuleNotFoundError:  # pragma: no cover
    from taxonomy import CLASSES, IDX_TO_CLASS

VERIFIED_COLUMNS: list[str] = [
    "image_path",
    "label_idx",
    "label_slug",
    "source",
    "source_url",
    "license",
    "attribution",
    "verified_at",
]

REJECTED_COLUMNS: list[str] = [
    "image_path",
    "reason",
    "rejected_at",
]

VALID_ACTIONS: frozenset[str] = frozenset({"approve", "reject", "undo"})


class StaleCandidateError(ValueError):
    """Raised when a decision targets a candidate that is no longer current."""


def _parse_iso_timestamp(value: str) -> datetime | None:
    text = value.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_rel_path(raw_path: str) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return PurePosixPath(cleaned).as_posix()


def _build_image_url(image_path: str) -> str:
    rel = PurePosixPath(_normalize_rel_path(image_path))
    data_images_prefix = PurePosixPath("data/images")
    try:
        rel_to_images = rel.relative_to(data_images_prefix).as_posix()
    except ValueError:
        rel_to_images = rel.as_posix().lstrip("/")
    return f"/images/{quote(rel_to_images, safe='/')}"


def _atomic_write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


class VerificationState:
    """Thread-safe verification queue backed by CSV manifests."""

    def __init__(self, project_root: Path) -> None:
        self._lock = threading.RLock()
        self.project_root = Path(project_root).resolve()
        self.manifests_dir = self.project_root / "data" / "manifests"
        self.images_root = (self.project_root / "data" / "images").resolve()
        self.candidates_path = self.manifests_dir / "test_candidates.csv"
        self.verified_path = self.manifests_dir / "test_verified.csv"
        self.rejected_path = self.manifests_dir / "test_rejected.csv"

        if not self.candidates_path.is_file():
            raise FileNotFoundError(
                f"Candidates manifest not found: {self.candidates_path}"
            )

        self._candidates: list[dict[str, Any]] = []
        for raw in _read_csv_rows(self.candidates_path):
            label_idx = int(raw["label_idx"])
            if label_idx not in IDX_TO_CLASS:
                raise ValueError(f"Unknown label_idx in candidates: {label_idx}")
            cls = IDX_TO_CLASS[label_idx]
            norm_path = _normalize_rel_path(raw["image_path"])
            self._candidates.append(
                {
                    "image_path": norm_path,
                    "label_idx": label_idx,
                    "label_slug": (raw.get("label_slug") or cls.slug).strip(),
                    "display_name": cls.display_name,
                    "title": raw.get("title") or "",
                    "description": raw.get("description") or "",
                    "categories": raw.get("categories") or "",
                    "source": raw.get("source") or "",
                    "source_url": raw.get("source_url") or "",
                    "license": raw.get("license") or "",
                    "attribution": raw.get("attribution") or "",
                    "image_url": _build_image_url(norm_path),
                }
            )

        self._verified_rows: list[dict[str, str]] = []
        if self.verified_path.is_file():
            for raw in _read_csv_rows(self.verified_path):
                row = {col: raw.get(col, "") for col in VERIFIED_COLUMNS}
                row["image_path"] = _normalize_rel_path(row["image_path"])
                self._verified_rows.append(row)

        self._rejected_rows: list[dict[str, str]] = []
        if self.rejected_path.is_file():
            for raw in _read_csv_rows(self.rejected_path):
                row = {col: raw.get(col, "") for col in REJECTED_COLUMNS}
                row["image_path"] = _normalize_rel_path(row["image_path"])
                self._rejected_rows.append(row)

        merged_entries: list[tuple[str, str, str, int]] = []
        seq = 0
        for row in self._verified_rows:
            merged_entries.append(
                ("verified", row["image_path"], row.get("verified_at", ""), seq)
            )
            seq += 1
        for row in self._rejected_rows:
            merged_entries.append(
                ("rejected", row["image_path"], row.get("rejected_at", ""), seq)
            )
            seq += 1

        min_dt = datetime.min.replace(tzinfo=timezone.utc)
        merged_entries.sort(
            key=lambda item: (
                (0, parsed, item[3])
                if (parsed := _parse_iso_timestamp(item[2])) is not None
                else (1, min_dt, item[3])
            )
        )
        self._undo_stack: list[tuple[str, str]] = [
            (kind, image_path) for kind, image_path, _, _ in merged_entries
        ]

    def _reviewed_paths_locked(self) -> set[str]:
        reviewed = {row["image_path"] for row in self._verified_rows}
        reviewed.update(row["image_path"] for row in self._rejected_rows)
        return reviewed

    def _current_candidate_locked(
        self, reviewed_paths: set[str]
    ) -> dict[str, Any] | None:
        for candidate in self._candidates:
            if candidate["image_path"] not in reviewed_paths:
                return dict(candidate)
        return None

    def _status_locked(self) -> dict[str, Any]:
        reviewed_paths = self._reviewed_paths_locked()
        approved_counts: dict[str, int] = {cls.slug: 0 for cls in CLASSES}
        for row in self._verified_rows:
            slug = row.get("label_slug", "")
            if slug in approved_counts:
                approved_counts[slug] += 1
            else:
                idx_text = row.get("label_idx", "")
                if idx_text.isdigit():
                    idx = int(idx_text)
                    if idx in IDX_TO_CLASS:
                        approved_counts[IDX_TO_CLASS[idx].slug] += 1

        total_candidates = len(self._candidates)
        reviewed_count = sum(
            1 for c in self._candidates if c["image_path"] in reviewed_paths
        )
        remaining_count = total_candidates - reviewed_count
        total_approved = sum(approved_counts.values())
        current = self._current_candidate_locked(reviewed_paths)
        return {
            "total_candidates": total_candidates,
            "reviewed_count": reviewed_count,
            "remaining_count": remaining_count,
            "approved_counts": approved_counts,
            "total_approved": total_approved,
            "can_undo": bool(self._undo_stack),
            "current": current,
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    def record_decision(
        self,
        action: str,
        label_idx: int | None = None,
        reason: str = "",
        expected_image_path: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(action, str) or action not in VALID_ACTIONS:
            raise ValueError(f"Unsupported action: {action!r}")

        with self._lock:
            reviewed_paths = self._reviewed_paths_locked()
            current = self._current_candidate_locked(reviewed_paths)

            if action in {"approve", "reject"} and expected_image_path is not None:
                if not isinstance(expected_image_path, str):
                    raise ValueError("expected_image_path must be a string")
                expected = _normalize_rel_path(expected_image_path)
                current_path = current["image_path"] if current is not None else None
                if expected != current_path:
                    raise StaleCandidateError(
                        f"Candidate changed: expected {expected}, current is {current_path}"
                    )

            if action == "approve":
                if current is None:
                    raise ValueError("No remaining candidates to approve")
                if label_idx is not None:
                    if type(label_idx) is not int or not (0 <= label_idx < len(CLASSES)):
                        raise ValueError(f"Invalid label_idx: {label_idx!r}")
                    effective_idx = label_idx
                else:
                    effective_idx = int(current["label_idx"])
                cls = IDX_TO_CLASS[effective_idx]
                new_row = {
                    "image_path": current["image_path"],
                    "label_idx": str(effective_idx),
                    "label_slug": cls.slug,
                    "source": current["source"],
                    "source_url": current["source_url"],
                    "license": current["license"],
                    "attribution": current["attribution"],
                    "verified_at": datetime.now(timezone.utc).isoformat(),
                }
                updated_rows = [*self._verified_rows, new_row]
                _atomic_write_csv(self.verified_path, VERIFIED_COLUMNS, updated_rows)
                self._verified_rows = updated_rows
                self._undo_stack.append(("verified", current["image_path"]))

            elif action == "reject":
                if current is None:
                    raise ValueError("No remaining candidates to reject")
                if not isinstance(reason, str):
                    raise ValueError("Rejection reason must be a string")
                new_row = {
                    "image_path": current["image_path"],
                    "reason": reason,
                    "rejected_at": datetime.now(timezone.utc).isoformat(),
                }
                updated_rows = [*self._rejected_rows, new_row]
                _atomic_write_csv(self.rejected_path, REJECTED_COLUMNS, updated_rows)
                self._rejected_rows = updated_rows
                self._undo_stack.append(("rejected", current["image_path"]))

            elif action == "undo":
                if not self._undo_stack:
                    raise ValueError("Undo stack is empty")
                kind, target_path = self._undo_stack[-1]
                if kind == "verified":
                    updated_rows = [
                        row
                        for row in self._verified_rows
                        if row["image_path"] != target_path
                    ]
                    _atomic_write_csv(
                        self.verified_path, VERIFIED_COLUMNS, updated_rows
                    )
                    self._verified_rows = updated_rows
                elif kind == "rejected":
                    updated_rows = [
                        row
                        for row in self._rejected_rows
                        if row["image_path"] != target_path
                    ]
                    _atomic_write_csv(
                        self.rejected_path, REJECTED_COLUMNS, updated_rows
                    )
                    self._rejected_rows = updated_rows
                else:
                    raise ValueError(f"Unknown undo entry kind: {kind!r}")
                self._undo_stack.pop()

            return self._status_locked()


def _render_html() -> str:
    classes_payload = json.dumps(
        [
            {
                "idx": cls.idx,
                "slug": cls.slug,
                "display_name": cls.display_name,
                "scientific_name": cls.scientific_name,
            }
            for cls in CLASSES
        ]
    )
    sidebar_rows = "\n".join(
        f"""
        <button type="button" class="class-item" data-idx="{cls.idx}" onclick="decide('approve', {cls.idx})" disabled>
          <span class="class-key">{cls.idx}</span>
          <span class="class-name">{html.escape(cls.display_name)}</span>
          <span class="class-count" id="count-{html.escape(cls.slug)}">0 / 20</span>
        </button>"""
        for cls in CLASSES
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Illinois Insect Classifier — Test Set Verification</title>
  <style>
    :root {{
      --bg: #f4f6f4;
      --surface: #ffffff;
      --border: #d8e0d8;
      --text: #1c241e;
      --muted: #5a685d;
      --accent: #246a47;
      --accent-hover: #1b5236;
      --danger: #b43c32;
      --danger-hover: #8f2d25;
      --warn: #6b5b2a;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    header {{
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 0.75rem 1.25rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
    }}
    header h1 {{
      font-size: 1.1rem;
      margin: 0;
    }}
    .progress-summary {{
      font-size: 0.92rem;
      color: var(--muted);
      font-weight: 600;
    }}
    .layout {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 1rem 1.25rem 2rem;
      display: grid;
      grid-template-columns: minmax(0, 1fr) 310px;
      gap: 1.25rem;
      align-items: start;
    }}
    @media (max-width: 880px) {{
      .layout {{
        grid-template-columns: 1fr;
      }}
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem;
    }}
    .image-stage {{
      display: flex;
      align-items: center;
      justify-content: center;
      background: #141915;
      border-radius: 8px;
      min-height: 320px;
      padding: 0.5rem;
      overflow: hidden;
    }}
    .image-stage img {{
      max-width: 100%;
      max-height: 70vh;
      object-fit: contain;
      display: block;
    }}
    .controls {{
      margin-top: 1rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
      align-items: center;
    }}
    button {{
      font: inherit;
      cursor: pointer;
      border-radius: 7px;
      border: 1px solid var(--border);
      padding: 0.55rem 0.95rem;
      font-weight: 600;
      background: var(--surface);
      color: var(--text);
    }}
    button.approve-btn {{
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }}
    button.approve-btn:hover {{ background: var(--accent-hover); }}
    button.reject-btn {{
      background: var(--danger);
      border-color: var(--danger);
      color: #fff;
    }}
    button.reject-btn:hover {{ background: var(--danger-hover); }}
    button.undo-btn {{
      color: var(--warn);
    }}
    button:disabled {{
      opacity: 0.45;
      cursor: not-allowed;
    }}
    .reason-input {{
      flex: 1 1 200px;
      min-width: 160px;
      padding: 0.55rem 0.75rem;
      border: 1px solid var(--border);
      border-radius: 7px;
      font: inherit;
    }}
    .meta-grid {{
      margin-top: 1rem;
      display: grid;
      grid-template-columns: 130px minmax(0, 1fr);
      gap: 0.4rem 0.75rem;
      font-size: 0.92rem;
    }}
    .meta-label {{
      color: var(--muted);
      font-weight: 600;
    }}
    .meta-value {{
      word-break: break-word;
    }}
    .sidebar {{
      position: sticky;
      top: 1rem;
    }}
    .sidebar h2 {{
      margin: 0 0 0.35rem;
      font-size: 1rem;
    }}
    .sidebar-hint {{
      margin: 0 0 0.75rem;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .class-list {{
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
    }}
    .class-item {{
      display: flex;
      align-items: center;
      gap: 0.55rem;
      width: 100%;
      text-align: left;
      padding: 0.45rem 0.65rem;
      font-size: 0.9rem;
    }}
    .class-item.active-class {{
      border-color: var(--accent);
      background: #eaf4ee;
    }}
    .class-key {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 1.45rem;
      height: 1.45rem;
      border-radius: 4px;
      background: #eef2ee;
      font-size: 0.8rem;
      font-weight: 700;
      flex-shrink: 0;
    }}
    .class-name {{
      flex: 1;
      font-weight: 600;
    }}
    .class-count {{
      font-variant-numeric: tabular-nums;
      color: var(--muted);
      font-size: 0.85rem;
    }}
    .status-banner {{
      margin-top: 0.75rem;
      font-size: 0.88rem;
      color: var(--danger);
      min-height: 1.2em;
    }}
    .empty-state {{
      text-align: center;
      padding: 3rem 1rem;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <header>
    <h1>Illinois Insect Classifier — Verification UI</h1>
    <div class="progress-summary" id="progress-summary">Loading...</div>
  </header>

  <main class="layout">
    <section class="card">
      <div class="image-stage" id="image-stage">
        <img id="candidate-img" alt="Current candidate insect">
      </div>
      <div class="empty-state" id="empty-state" style="display: none;">
        All candidates have been reviewed. Use Undo (Z) to revisit the last decision.
      </div>

      <div class="controls">
        <button type="button" class="approve-btn" id="btn-approve" onclick="decide('approve')" disabled>Approve (A)</button>
        <button type="button" class="reject-btn" id="btn-reject" onclick="decide('reject')" disabled>Reject (R)</button>
        <input type="text" class="reason-input" id="reject-reason" placeholder="Optional rejection reason (e.g., pinned specimen, larva)">
        <button type="button" class="undo-btn" id="btn-undo" onclick="decide('undo')" disabled>Undo (Z)</button>
      </div>
      <div class="status-banner" id="error-banner"></div>

      <div class="meta-grid" id="meta-grid">
        <div class="meta-label">Class</div><div class="meta-value" id="meta-class"></div>
        <div class="meta-label">Title</div><div class="meta-value" id="meta-title"></div>
        <div class="meta-label">Description</div><div class="meta-value" id="meta-description"></div>
        <div class="meta-label">Categories</div><div class="meta-value" id="meta-categories"></div>
        <div class="meta-label">Source</div><div class="meta-value" id="meta-source"></div>
        <div class="meta-label">License</div><div class="meta-value" id="meta-license"></div>
        <div class="meta-label">Attribution</div><div class="meta-value" id="meta-attribution"></div>
        <div class="meta-label">Image Path</div><div class="meta-value" id="meta-path"></div>
      </div>
    </section>

    <aside class="card sidebar">
      <h2>Class Counts</h2>
      <p class="sidebar-hint">Press 0-9 or click a class to relabel &amp; approve.</p>
      <div class="class-list" id="class-list">
        {sidebar_rows}
      </div>
    </aside>
  </main>

  <script>
    const CLASSES = {classes_payload};
    let currentState = null;
    let inFlight = false;

    function renderState(state) {{
      currentState = state;
      const summary = document.getElementById("progress-summary");
      summary.textContent =
        "Reviewed: " + state.reviewed_count + " / " + state.total_candidates +
        " | Remaining: " + state.remaining_count +
        " | Approved: " + state.total_approved;

      const counts = state.approved_counts || {{}};
      for (const cls of CLASSES) {{
        const el = document.getElementById("count-" + cls.slug);
        if (el) {{
          el.textContent = (counts[cls.slug] ?? 0) + " / 20";
        }}
      }}

      const cur = state.current;
      const stage = document.getElementById("image-stage");
      const emptyState = document.getElementById("empty-state");
      const metaGrid = document.getElementById("meta-grid");
      const approveBtn = document.getElementById("btn-approve");
      const rejectBtn = document.getElementById("btn-reject");
      const undoBtn = document.getElementById("btn-undo");

      undoBtn.disabled = !state.can_undo;

      document.querySelectorAll(".class-item").forEach((btn) => {{
        const idx = Number(btn.dataset.idx);
        btn.classList.toggle("active-class", Boolean(cur && cur.label_idx === idx));
        btn.disabled = !cur;
      }});

      if (!cur) {{
        stage.style.display = "none";
        emptyState.style.display = "block";
        metaGrid.style.display = "none";
        approveBtn.disabled = true;
        rejectBtn.disabled = true;
        return;
      }}

      stage.style.display = "flex";
      emptyState.style.display = "none";
      metaGrid.style.display = "grid";
      approveBtn.disabled = false;
      rejectBtn.disabled = false;

      const img = document.getElementById("candidate-img");
      img.src = cur.image_url;
      img.alt = cur.title || cur.display_name;

      document.getElementById("meta-class").textContent =
        "[" + cur.label_idx + "] " + cur.display_name + " (" + cur.label_slug + ")";
      document.getElementById("meta-title").textContent = cur.title || "-";
      document.getElementById("meta-description").textContent = cur.description || "-";
      document.getElementById("meta-categories").textContent = cur.categories || "-";

      const sourceEl = document.getElementById("meta-source");
      if (cur.source_url && new RegExp("^https?://", "i").test(cur.source_url)) {{
        sourceEl.innerHTML = "";
        const span = document.createElement("span");
        span.textContent = (cur.source || "link") + " — ";
        const link = document.createElement("a");
        link.href = cur.source_url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = cur.source_url;
        sourceEl.appendChild(span);
        sourceEl.appendChild(link);
      }} else if (cur.source_url) {{
        sourceEl.textContent = (cur.source || "source") + " — " + cur.source_url;
      }} else {{
        sourceEl.textContent = cur.source || "-";
      }}

      document.getElementById("meta-license").textContent = cur.license || "-";
      document.getElementById("meta-attribution").textContent = cur.attribution || "-";
      document.getElementById("meta-path").textContent = cur.image_path || "-";
    }}

    async function loadState() {{
      const res = await fetch("/api/state");
      if (!res.ok) {{
        throw new Error("Failed to load state: " + res.status);
      }}
      const data = await res.json();
      renderState(data);
    }}

    async function decide(action, labelIdx = null) {{
      if (inFlight) {{
        return;
      }}
      if (action !== "undo" && !(currentState && currentState.current && currentState.current.image_path)) {{
        return;
      }}
      const errorEl = document.getElementById("error-banner");
      errorEl.textContent = "";
      const body = {{ action: action }};
      if (labelIdx !== null) {{
        body.label_idx = labelIdx;
      }}
      if (action === "approve" || action === "reject") {{
        body.image_path = currentState.current.image_path;
      }}
      if (action === "reject") {{
        body.reason = document.getElementById("reject-reason").value || "";
      }}
      inFlight = true;
      try {{
        const res = await fetch("/api/decision", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(body),
        }});
        const payload = await res.json();
        if (!res.ok) {{
          if (res.status === 409 && payload && payload.state) {{
            renderState(payload.state);
          }}
          errorEl.textContent = (payload && payload.error) || "Request failed";
          return;
        }}
        if (action === "reject") {{
          document.getElementById("reject-reason").value = "";
        }}
        renderState(payload);
      }} catch (err) {{
        errorEl.textContent = String(err);
      }} finally {{
        inFlight = false;
      }}
    }}

    document.addEventListener("keydown", (event) => {{
      if (event.repeat || inFlight) {{
        return;
      }}
      const tag = event.target && event.target.tagName ? event.target.tagName.toLowerCase() : "";
      if (tag === "input" || tag === "textarea") {{
        return;
      }}
      if (event.ctrlKey || event.metaKey || event.altKey) {{
        return;
      }}
      const key = event.key.toLowerCase();
      if (event.code === "KeyA" || key === "a") {{
        event.preventDefault();
        decide("approve");
      }} else if (event.code === "KeyR" || key === "r") {{
        event.preventDefault();
        decide("reject");
      }} else if (event.code === "KeyZ" || key === "z") {{
        event.preventDefault();
        decide("undo");
      }} else if (["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"].includes(event.key)) {{
        event.preventDefault();
        decide("approve", Number(event.key));
      }}
    }});

    loadState().catch((err) => {{
      document.getElementById("error-banner").textContent = String(err);
    }});
  </script>
</body>
</html>
"""


_CONTENT_TYPES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


class _VerificationHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        state: VerificationState,
    ) -> None:
        self.state = state
        super().__init__(server_address, RequestHandlerClass)


class _VerificationRequestHandler(BaseHTTPRequestHandler):
    server: _VerificationHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", data)

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path

        if path == "/":
            page = _render_html().encode("utf-8")
            self._send_bytes(200, "text/html; charset=utf-8", page)
            return

        if path == "/api/state":
            self._send_json(200, self.server.state.get_status())
            return

        if path.startswith("/images/"):
            self._handle_image(path[len("/images/") :])
            return

        self._send_json(404, {"error": "Not found"})

    def _handle_image(self, raw_rel: str) -> None:
        unquoted = unquote(raw_rel)
        if (
            not unquoted
            or "\x00" in unquoted
            or unquoted.startswith("/")
            or "\\" in unquoted
        ):
            self._send_json(403, {"error": "Forbidden"})
            return

        rel_parts = PurePosixPath(unquoted).parts
        if not rel_parts or any(part in (".", "..") for part in rel_parts):
            self._send_json(403, {"error": "Forbidden"})
            return

        images_root = self.server.state.images_root
        target = (images_root / unquoted).resolve()
        if target == images_root or not target.is_relative_to(images_root):
            self._send_json(403, {"error": "Forbidden"})
            return

        if not target.is_file():
            self._send_json(404, {"error": "Image not found"})
            return

        content_type = _CONTENT_TYPES.get(
            target.suffix.lower(), "application/octet-stream"
        )
        self._send_bytes(200, content_type, target.read_bytes())

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path != "/api/decision":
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
        if content_length < 0:
            self._send_json(400, {"error": "Negative Content-Length header"})
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        action = payload.get("action")
        if not isinstance(action, str):
            self._send_json(400, {"error": "action must be a string"})
            return
        label_idx = payload.get("label_idx")
        reason = payload.get("reason", "")
        if reason is None:
            reason = ""
        image_path = payload.get("image_path")
        if action in {"approve", "reject"}:
            if not (isinstance(image_path, str) and bool(image_path.strip())):
                self._send_json(
                    400, {"error": "Missing image_path for approve/reject"}
                )
                return
        elif image_path is not None and not isinstance(image_path, str):
            self._send_json(400, {"error": "image_path must be a string"})
            return

        try:
            status = self.server.state.record_decision(
                action=action,
                label_idx=label_idx,
                reason=reason,
                expected_image_path=image_path,
            )
        except StaleCandidateError as exc:
            self._send_json(
                409,
                {"error": str(exc), "state": self.server.state.get_status()},
            )
            return
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        self._send_json(200, status)


def create_server(
    project_root: Path, host: str = "127.0.0.1", port: int = 0
) -> ThreadingHTTPServer:
    state = VerificationState(project_root)
    return _VerificationHTTPServer((host, port), _VerificationRequestHandler, state)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local web UI for verifying held-out insect test candidates."
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = create_server(Path(args.project_root), host=args.host, port=args.port)
    bound_host, bound_port = server.server_address[:2]
    print(f"http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
