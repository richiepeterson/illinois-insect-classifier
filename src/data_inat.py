from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from io import BytesIO
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
from uuid import uuid4

from PIL import Image
import requests
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from src.taxonomy import CLASSES, InsectClass

logger = logging.getLogger(__name__)

MANIFEST_COLUMNS: list[str] = [
    "image_path",
    "label_idx",
    "label_slug",
    "obs_id",
    "observer_id",
    "species_name",
    "license",
    "photo_url",
    "attribution",
]

INAT_API_URL = "https://api.inaturalist.org/v1/observations"
ILLINOIS_PLACE_ID = 35
OPEN_PHOTO_LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"
OPEN_LICENSE_SET: set[str] = set(OPEN_PHOTO_LICENSES.split(","))
USER_AGENT = "CS441-Illinois-Insect-Classifier/1.0 (rpete@illinois.edu)"
DEFAULT_MIN_DIM = 128
DEFAULT_BUFFER_CANDIDATES = 40
DEFAULT_MAX_WORKERS = 12

_SIZE_SEGMENT_RE = re.compile(r"/(square|thumb)\.")
_THREAD_LOCAL = threading.local()


def to_medium_url(url: str) -> str:
    if not url:
        return ""
    return _SIZE_SEGMENT_RE.sub("/medium.", url)


def select_observations(
    observations: list[dict[str, Any]],
    target_count: int = 250,
    max_per_observer: int | None = 2,
    allowed_licenses: set[str] | None = None,
    skip_photo_keys: set[tuple[int, str]] | None = None,
) -> list[dict[str, Any]]:
    if target_count <= 0 or (max_per_observer is not None and max_per_observer <= 0):
        return []

    normalized_allowed = (
        {lic.lower() for lic in allowed_licenses}
        if allowed_licenses is not None
        else None
    )

    selected: list[dict[str, Any]] = []
    seen_obs_ids: set[int] = set()
    observer_counts: dict[int, int] = defaultdict(int)

    for obs in observations:
        if not isinstance(obs, dict):
            continue
        raw_obs_id = obs.get("id")
        if raw_obs_id is None:
            continue
        obs_id = int(raw_obs_id)
        if obs_id in seen_obs_ids:
            continue

        user = obs.get("user")
        if not isinstance(user, dict) or user.get("id") is None:
            continue
        observer_id = int(user["id"])
        if max_per_observer is not None and observer_counts[observer_id] >= max_per_observer:
            continue

        photos = obs.get("photos")
        if not isinstance(photos, list) or not photos:
            continue

        chosen_photo: dict[str, Any] | None = None
        chosen_url = ""
        for candidate_photo in photos:
            if not isinstance(candidate_photo, dict):
                continue
            url = candidate_photo.get("url")
            if not url or not isinstance(url, str):
                continue
            if normalized_allowed is not None:
                license_code = str(
                    candidate_photo.get("license_code") or ""
                ).lower()
                if license_code not in normalized_allowed:
                    continue
            medium_url = to_medium_url(url)
            if skip_photo_keys is not None and (obs_id, medium_url) in skip_photo_keys:
                continue
            chosen_photo = candidate_photo
            chosen_url = medium_url
            break

        if chosen_photo is None:
            continue

        seen_obs_ids.add(obs_id)
        observer_counts[observer_id] += 1

        taxon = obs.get("taxon")
        species_name = (
            str(taxon.get("name") or "") if isinstance(taxon, dict) else ""
        )
        selected.append(
            {
                "obs_id": obs_id,
                "observer_id": observer_id,
                "photo_url": chosen_url,
                "license": str(chosen_photo.get("license_code") or ""),
                "species_name": species_name,
                "attribution": str(
                    chosen_photo.get("attribution") or user.get("login") or ""
                ),
            }
        )
        if len(selected) >= target_count:
            break

    return selected


def observer_grouped_split(
    records: list[dict[str, Any]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not records:
        raise ValueError("records must not be empty")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    y = [record["label_idx"] for record in records]
    groups = [record["observer_id"] for record in records]
    unique_groups = set(groups)
    if len(unique_groups) < 2:
        raise ValueError(
            "At least 2 distinct observer_ids are required to create an observer-disjoint split"
        )

    observers_per_class: dict[Any, set[Any]] = defaultdict(set)
    for label, observer_id in zip(y, groups):
        observers_per_class[label].add(observer_id)
    single_observer_classes = sorted(
        label
        for label, obs_set in observers_per_class.items()
        if len(obs_set) < 2
    )
    if single_observer_classes:
        raise ValueError(
            "Cannot preserve all classes in both train and val splits; "
            f"class(es) with fewer than 2 distinct observers: {single_observer_classes}"
        )

    all_classes = set(y)
    n_splits = min(max(2, round(1.0 / val_ratio)), len(unique_groups))

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )

    class_totals = Counter(y)
    target_total = val_ratio * len(records)

    best_indices: tuple[Any, Any] | None = None
    best_score: tuple[float, int] | None = None
    best_rejected_missing: tuple[int, set[Any], set[Any]] | None = None

    for fold_idx, (train_idx, val_idx) in enumerate(
        sgkf.split([0] * len(records), y, groups)
    ):
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue

        train_groups = {groups[int(i)] for i in train_idx}
        val_groups = {groups[int(i)] for i in val_idx}
        if train_groups & val_groups:
            continue

        train_classes = {y[int(i)] for i in train_idx}
        val_classes = {y[int(i)] for i in val_idx}
        missing_in_train = all_classes - train_classes
        missing_in_val = all_classes - val_classes
        if missing_in_train or missing_in_val:
            missing_count = len(missing_in_train) + len(missing_in_val)
            if (
                best_rejected_missing is None
                or missing_count < best_rejected_missing[0]
            ):
                best_rejected_missing = (
                    missing_count,
                    missing_in_train,
                    missing_in_val,
                )
            continue

        val_counts = Counter(y[int(i)] for i in val_idx)
        class_err = sum(
            abs(val_counts.get(label, 0) - val_ratio * count)
            / max(1.0, val_ratio * count)
            for label, count in class_totals.items()
        ) / max(1, len(class_totals))
        total_err = abs(len(val_idx) - target_total) / max(1.0, target_total)
        score = (class_err + total_err, fold_idx)
        if best_score is None or score < best_score:
            best_score = score
            best_indices = (train_idx, val_idx)

    if best_indices is None:
        if best_rejected_missing is not None:
            _, missing_in_train, missing_in_val = best_rejected_missing
            raise ValueError(
                "No valid observer-disjoint split preserves all classes in both train and val; "
                f"missing from train={sorted(missing_in_train)}, "
                f"missing from val={sorted(missing_in_val)}"
            )
        raise ValueError(
            "No valid non-empty observer-disjoint split exists for the given records"
        )

    train_idx, val_idx = best_indices
    train_records = [records[int(i)] for i in train_idx]
    val_records = [records[int(i)] for i in val_idx]
    return train_records, val_records


def validate_and_save_image(
    raw_bytes: bytes, dest_path: Path, min_dim: int = DEFAULT_MIN_DIM
) -> bool:
    dest_path = Path(dest_path)
    tmp_path: Path | None = None
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
            if min(width, height) < min_dim:
                return False
            rgb_img = img.convert("RGB")
            try:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = dest_path.with_name(
                    f".{dest_path.name}.{uuid4().hex}.tmp"
                )
                rgb_img.save(tmp_path, format="JPEG", quality=92)
                os.replace(tmp_path, dest_path)
                tmp_path = None
            finally:
                rgb_img.close()
        return True
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return False


def _create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def _get_thread_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = _create_session()
        _THREAD_LOCAL.session = session
    return session


def _parse_retry_after(header_value: str | None, fallback: float) -> float:
    if not header_value:
        return fallback
    try:
        return max(0.0, float(header_value))
    except ValueError:
        return fallback


def _request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float = 30.0,
    max_retries: int = 5,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
            delay = min(30.0, 1.5 * (2**attempt))
            logger.warning(
                "Request error for %s (%s); retrying in %.1fs",
                url,
                exc,
                delay,
            )
            time.sleep(delay)
            continue

        if response.status_code == 429:
            delay = _parse_retry_after(
                response.headers.get("Retry-After"),
                min(60.0, 2.0**attempt),
            )
            logger.warning(
                "HTTP 429 for %s; sleeping %.1fs before retry", url, delay
            )
            if attempt == max_retries - 1:
                response.raise_for_status()
            time.sleep(delay)
            continue

        if 500 <= response.status_code < 600:
            delay = min(30.0, 1.5 * (2**attempt))
            logger.warning(
                "HTTP %d for %s; sleeping %.1fs before retry",
                response.status_code,
                url,
                delay,
            )
            if attempt == max_retries - 1:
                response.raise_for_status()
            time.sleep(delay)
            continue

        response.raise_for_status()
        return response

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed request for {url} after {max_retries} attempts")


def _query_observation_pages(
    cls: InsectClass,
    session: requests.Session,
    candidate_target: int,
    max_per_observer: int,
    photo_license: str | None,
    allowed_licenses: set[str] | None,
    api_delay: float,
) -> list[dict[str, Any]]:
    raw_observations: list[dict[str, Any]] = []
    per_page = 200
    max_api_results = 10000
    page = 1

    while True:
        params: dict[str, Any] = {
            "place_id": ILLINOIS_PLACE_ID,
            "taxon_id": cls.inat_taxon_id,
            "quality_grade": "research",
            "photos": "true",
            "term_id": 1,
            "term_value_id": 2,
            "per_page": per_page,
            "page": page,
        }
        if photo_license:
            params["photo_license"] = photo_license

        response = _request_with_retry(session, INAT_API_URL, params=params)
        payload = response.json()
        results = payload.get("results") or []
        total_results = int(payload.get("total_results") or 0)

        if not results:
            break

        raw_observations.extend(results)
        selected = select_observations(
            raw_observations,
            target_count=candidate_target,
            max_per_observer=max_per_observer,
            allowed_licenses=allowed_licenses,
        )
        if len(selected) >= candidate_target:
            break
        if len(results) < per_page or page * per_page >= min(
            total_results, max_api_results
        ):
            break

        page += 1
        if api_delay > 0:
            time.sleep(api_delay)

    return raw_observations


def fetch_inat_class(
    cls: InsectClass,
    target_per_class: int = 250,
    buffer_count: int = DEFAULT_BUFFER_CANDIDATES,
    max_per_observer: int = 2,
    session: requests.Session | None = None,
    api_delay: float = 1.0,
) -> list[dict[str, Any]]:
    if target_per_class <= 0:
        raise ValueError(
            f"target_per_class must be positive, got {target_per_class}"
        )

    own_session = session is None
    if session is None:
        session = _create_session()

    candidate_target = target_per_class + buffer_count
    try:
        raw_open = _query_observation_pages(
            cls=cls,
            session=session,
            candidate_target=candidate_target,
            max_per_observer=max_per_observer,
            photo_license=OPEN_PHOTO_LICENSES,
            allowed_licenses=OPEN_LICENSE_SET,
            api_delay=api_delay,
        )
        selected = select_observations(
            raw_open,
            target_count=candidate_target,
            max_per_observer=max_per_observer,
            allowed_licenses=OPEN_LICENSE_SET,
        )

        if len(selected) < target_per_class:
            logger.info(
                "Class %s open-licensed pool yielded %d/%d candidates; relaxing photo_license filter",
                cls.slug,
                len(selected),
                target_per_class,
            )
            if api_delay > 0:
                time.sleep(api_delay)
            raw_relaxed = _query_observation_pages(
                cls=cls,
                session=session,
                candidate_target=candidate_target,
                max_per_observer=max_per_observer,
                photo_license=None,
                allowed_licenses=None,
                api_delay=api_delay,
            )
            seen_obs_ids = {rec["obs_id"] for rec in selected}
            observer_counts: dict[int, int] = defaultdict(int)
            for rec in selected:
                observer_counts[rec["observer_id"]] += 1

            extra_candidates = select_observations(
                raw_relaxed,
                target_count=len(raw_relaxed),
                max_per_observer=max_per_observer,
                allowed_licenses=None,
            )
            for rec in extra_candidates:
                if len(selected) >= candidate_target:
                    break
                if rec["obs_id"] in seen_obs_ids:
                    continue
                if observer_counts[rec["observer_id"]] >= max_per_observer:
                    continue
                seen_obs_ids.add(rec["obs_id"])
                observer_counts[rec["observer_id"]] += 1
                selected.append(rec)

        license_counts = Counter(
            record["license"] or "unlicensed" for record in selected
        )
        logger.info(
            "Class %s selected %d candidate observations; license breakdown: %s",
            cls.slug,
            len(selected),
            dict(sorted(license_counts.items())),
        )
        return selected
    finally:
        if own_session:
            session.close()


def _image_filename(obs_id: int, photo_url: str) -> str:
    url_hash8 = hashlib.sha256(photo_url.encode("utf-8")).hexdigest()[:8]
    return f"{obs_id}_{url_hash8}.jpg"


def _is_valid_existing_image(
    path: Path, min_dim: int = DEFAULT_MIN_DIM
) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            img.load()
            return (
                img.format == "JPEG"
                and img.mode == "RGB"
                and min(img.size) >= min_dim
            )
    except Exception:
        return False


def _download_and_validate_candidate(
    candidate: dict[str, Any],
    dest_path: Path,
    min_dim: int = DEFAULT_MIN_DIM,
) -> bool:
    if _is_valid_existing_image(dest_path, min_dim=min_dim):
        return True

    session = _get_thread_session()
    try:
        response = _request_with_retry(
            session, candidate["photo_url"], timeout=30.0
        )
    except Exception as exc:
        logger.debug(
            "Download failed for obs_id=%s (%s): %s",
            candidate.get("obs_id"),
            candidate.get("photo_url"),
            exc,
        )
        return False

    return validate_and_save_image(
        response.content, dest_path, min_dim=min_dim
    )


def _run_validated_pass(
    cls: InsectClass,
    project_root: Path,
    target_per_class: int,
    api_session: requests.Session,
    executor: ThreadPoolExecutor,
    retained_records: list[dict[str, Any]],
    retained_obs_ids: set[int],
    attempted_photo_keys: set[tuple[int, str]],
    retained_observer_counts: dict[int, int],
    photo_license: str | None,
    allowed_licenses: set[str] | None,
    max_per_observer: int = 2,
    buffer_count: int = DEFAULT_BUFFER_CANDIDATES,
    api_delay: float = 1.0,
) -> None:
    per_page = 200
    max_api_results = 10000
    page = 1
    deferred_pool: list[dict[str, Any]] = []

    while len(retained_records) < target_per_class:
        params: dict[str, Any] = {
            "place_id": ILLINOIS_PLACE_ID,
            "taxon_id": cls.inat_taxon_id,
            "quality_grade": "research",
            "photos": "true",
            "term_id": 1,
            "term_value_id": 2,
            "per_page": per_page,
            "page": page,
        }
        if photo_license:
            params["photo_license"] = photo_license

        response = _request_with_retry(api_session, INAT_API_URL, params=params)
        payload = response.json()
        results = payload.get("results") or []
        total_results = int(payload.get("total_results") or 0)

        if not results:
            break

        page_candidates = select_observations(
            results,
            target_count=len(results),
            max_per_observer=None,
            allowed_licenses=allowed_licenses,
            skip_photo_keys=attempted_photo_keys,
        )

        queued_keys = {
            (cand["obs_id"], cand["photo_url"]) for cand in deferred_pool
        }
        candidate_queue = list(deferred_pool)
        for cand in page_candidates:
            photo_key = (cand["obs_id"], cand["photo_url"])
            if (
                cand["obs_id"] in retained_obs_ids
                or photo_key in attempted_photo_keys
                or photo_key in queued_keys
            ):
                continue
            queued_keys.add(photo_key)
            candidate_queue.append(cand)
        deferred_pool = []

        while candidate_queue and len(retained_records) < target_per_class:
            remaining_needed = target_per_class - len(retained_records)
            chunk_limit = remaining_needed + min(buffer_count, remaining_needed)
            chunk: list[dict[str, Any]] = []
            next_deferred: list[dict[str, Any]] = []
            in_flight_observer_counts: dict[int, int] = defaultdict(int)
            in_flight_obs_ids: set[int] = set()

            for idx, cand in enumerate(candidate_queue):
                obs_id = cand["obs_id"]
                photo_key = (obs_id, cand["photo_url"])
                observer_id = cand["observer_id"]

                if obs_id in retained_obs_ids or photo_key in attempted_photo_keys:
                    continue
                if obs_id in in_flight_obs_ids:
                    next_deferred.append(cand)
                    continue
                if (
                    retained_observer_counts[observer_id]
                    + in_flight_observer_counts[observer_id]
                    >= max_per_observer
                ):
                    next_deferred.append(cand)
                    continue

                if len(chunk) >= chunk_limit:
                    next_deferred.extend(candidate_queue[idx:])
                    break

                attempted_photo_keys.add(photo_key)
                in_flight_obs_ids.add(obs_id)
                in_flight_observer_counts[observer_id] += 1
                chunk.append(cand)

            if not chunk:
                deferred_pool = [
                    cand
                    for cand in next_deferred
                    if cand["obs_id"] not in retained_obs_ids
                    and (cand["obs_id"], cand["photo_url"])
                    not in attempted_photo_keys
                    and retained_observer_counts[cand["observer_id"]]
                    < max_per_observer
                ]
                break

            rel_paths = [
                Path("data")
                / "images"
                / "inat"
                / cls.slug
                / _image_filename(cand["obs_id"], cand["photo_url"])
                for cand in chunk
            ]
            dest_paths = [project_root / rel_path for rel_path in rel_paths]
            valid_flags = [False] * len(chunk)

            future_to_idx = {
                executor.submit(
                    _download_and_validate_candidate,
                    cand,
                    dest_path,
                ): idx
                for idx, (cand, dest_path) in enumerate(
                    zip(chunk, dest_paths)
                )
            }
            for future in tqdm(
                as_completed(future_to_idx),
                total=len(future_to_idx),
                desc=f"Downloading {cls.slug} (p{page})",
                unit="img",
            ):
                idx = future_to_idx[future]
                try:
                    valid_flags[idx] = future.result()
                except Exception as exc:
                    logger.warning(
                        "Unexpected error downloading %s obs_id=%s: %s",
                        cls.slug,
                        chunk[idx].get("obs_id"),
                        exc,
                    )
                    valid_flags[idx] = False

            for cand, rel_path, is_valid in zip(chunk, rel_paths, valid_flags):
                if not is_valid:
                    continue
                obs_id = cand["obs_id"]
                observer_id = cand["observer_id"]
                if obs_id in retained_obs_ids:
                    continue
                if retained_observer_counts[observer_id] >= max_per_observer:
                    continue
                retained_obs_ids.add(obs_id)
                retained_observer_counts[observer_id] += 1
                retained_records.append(
                    {
                        "image_path": rel_path.as_posix(),
                        "label_idx": cls.idx,
                        "label_slug": cls.slug,
                        "obs_id": obs_id,
                        "observer_id": observer_id,
                        "species_name": cand["species_name"],
                        "license": cand["license"],
                        "photo_url": cand["photo_url"],
                        "attribution": cand["attribution"],
                    }
                )
                if len(retained_records) >= target_per_class:
                    break

            candidate_queue = [
                cand
                for cand in next_deferred
                if cand["obs_id"] not in retained_obs_ids
                and (cand["obs_id"], cand["photo_url"])
                not in attempted_photo_keys
            ]

        if len(retained_records) >= target_per_class:
            break
        if len(results) < per_page or page * per_page >= min(
            total_results, max_api_results
        ):
            break

        page += 1
        if api_delay > 0:
            time.sleep(api_delay)


def _collect_validated_class_records(
    cls: InsectClass,
    project_root: Path,
    target_per_class: int,
    api_session: requests.Session,
    executor: ThreadPoolExecutor,
    max_per_observer: int = 2,
    buffer_count: int = DEFAULT_BUFFER_CANDIDATES,
    api_delay: float = 1.0,
) -> list[dict[str, Any]]:
    retained_records: list[dict[str, Any]] = []
    retained_obs_ids: set[int] = set()
    attempted_photo_keys: set[tuple[int, str]] = set()
    retained_observer_counts: dict[int, int] = defaultdict(int)

    _run_validated_pass(
        cls=cls,
        project_root=project_root,
        target_per_class=target_per_class,
        api_session=api_session,
        executor=executor,
        retained_records=retained_records,
        retained_obs_ids=retained_obs_ids,
        attempted_photo_keys=attempted_photo_keys,
        retained_observer_counts=retained_observer_counts,
        photo_license=OPEN_PHOTO_LICENSES,
        allowed_licenses=OPEN_LICENSE_SET,
        max_per_observer=max_per_observer,
        buffer_count=buffer_count,
        api_delay=api_delay,
    )

    if len(retained_records) < target_per_class:
        logger.info(
            "Class %s open-licensed pass retained %d/%d validated images; relaxing photo_license filter",
            cls.slug,
            len(retained_records),
            target_per_class,
        )
        if api_delay > 0:
            time.sleep(api_delay)
        _run_validated_pass(
            cls=cls,
            project_root=project_root,
            target_per_class=target_per_class,
            api_session=api_session,
            executor=executor,
            retained_records=retained_records,
            retained_obs_ids=retained_obs_ids,
            attempted_photo_keys=attempted_photo_keys,
            retained_observer_counts=retained_observer_counts,
            photo_license=None,
            allowed_licenses=None,
            max_per_observer=max_per_observer,
            buffer_count=buffer_count,
            api_delay=api_delay,
        )

    license_counts = Counter(
        record["license"] or "unlicensed" for record in retained_records
    )
    logger.info(
        "Class %s retained %d/%d validated images; license breakdown: %s",
        cls.slug,
        len(retained_records),
        target_per_class,
        dict(sorted(license_counts.items())),
    )
    if len(retained_records) < target_per_class:
        logger.warning(
            "Shortfall for class %s: retained %d/%d validated images after exhausting open and relaxed pools",
            cls.slug,
            len(retained_records),
            target_per_class,
        )

    return retained_records


def _write_manifest(csv_path: Path, records: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def run_inat_pipeline(
    project_root: Path,
    target_per_class: int = 250,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if target_per_class <= 0:
        raise ValueError(
            f"target_per_class must be positive, got {target_per_class}"
        )
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    project_root = Path(project_root)
    api_session = _create_session()
    all_records: list[dict[str, Any]] = []

    try:
        with ThreadPoolExecutor(max_workers=DEFAULT_MAX_WORKERS) as executor:
            for class_idx, cls in enumerate(CLASSES):
                if class_idx > 0:
                    time.sleep(1.0)

                class_records = _collect_validated_class_records(
                    cls=cls,
                    project_root=project_root,
                    target_per_class=target_per_class,
                    api_session=api_session,
                    executor=executor,
                )
                all_records.extend(class_records)
    finally:
        api_session.close()

    train_records, val_records = observer_grouped_split(
        all_records, val_ratio=val_ratio, seed=seed
    )

    manifests_dir = project_root / "data" / "manifests"
    _write_manifest(manifests_dir / "train.csv", train_records)
    _write_manifest(manifests_dir / "val.csv", val_records)
    logger.info(
        "Wrote manifests: train=%d (%s), val=%d (%s)",
        len(train_records),
        manifests_dir / "train.csv",
        len(val_records),
        manifests_dir / "val.csv",
    )
    return train_records, val_records


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Illinois insect observations from iNaturalist and build train/val manifests."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Project root directory (default: .)",
    )
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=250,
        help="Target number of valid images per class (default: 250)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio (default: 0.2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for StratifiedGroupKFold (default: 42)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    run_inat_pipeline(
        project_root=args.project_root,
        target_per_class=args.target_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
