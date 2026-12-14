from __future__ import annotations

import argparse
import csv
import hashlib
import html
import logging
import os
from pathlib import Path
import re
import time
from typing import Any
from uuid import uuid4

from PIL import Image
import requests

from src.data_inat import validate_and_save_image
from src.taxonomy import CLASSES, InsectClass

logger = logging.getLogger(__name__)

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "CS441-Illinois-Insect-Classifier/1.0 (rpete@illinois.edu)"
BLOCKED_METADATA_KEYWORDS = (
    "inaturalist",
    "diagram",
    "illustration",
    "drawing",
    "map",
    "pinned",
    "specimen",
)
TEST_CANDIDATE_COLUMNS = [
    "image_path",
    "label_idx",
    "label_slug",
    "source",
    "source_url",
    "title",
    "description",
    "categories",
    "license",
    "attribution",
    "dhash",
]

DEFAULT_MIN_DIM = 128
DEFAULT_COMMONS_MIN_WIDTH = 224
DEFAULT_COMMONS_MIN_HEIGHT = 128
DEFAULT_API_DELAY = 0.5

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def compute_dhash(image: Image.Image | Path | str) -> int:
    if isinstance(image, Image.Image):
        gray = image.convert("L")
        try:
            resized = gray.resize((9, 8), Image.Resampling.LANCZOS)
        finally:
            gray.close()
        try:
            pixels = resized.load()
            hash_value = 0
            for y in range(8):
                for x in range(8):
                    hash_value = (hash_value << 1) | int(
                        pixels[x + 1, y] > pixels[x, y]
                    )
            return hash_value
        finally:
            resized.close()

    with Image.open(image) as opened:
        return compute_dhash(opened)


def hamming_distance(h1: int, h2: int) -> int:
    return (int(h1) ^ int(h2)).bit_count()


def is_blocked_metadata(
    title: str,
    categories: str,
    credit: str,
    artist: str,
    description: str,
) -> bool:
    parts: list[str] = []
    for value in (title, categories, credit, artist, description):
        raw = "" if value is None else str(value)
        unescaped_raw = html.unescape(raw)
        stripped_compact = html.unescape(_HTML_TAG_RE.sub("", unescaped_raw))
        stripped_spaced = html.unescape(_HTML_TAG_RE.sub(" ", unescaped_raw))
        stripped_raw_compact = html.unescape(_HTML_TAG_RE.sub("", raw))
        stripped_raw_spaced = html.unescape(_HTML_TAG_RE.sub(" ", raw))
        parts.extend(
            (
                raw,
                unescaped_raw,
                stripped_compact,
                stripped_spaced,
                stripped_raw_compact,
                stripped_raw_spaced,
            )
        )
    combined = " ".join(parts).casefold()
    return any(keyword in combined for keyword in BLOCKED_METADATA_KEYWORDS)


def _extract_extmetadata_value(extmetadata: Any, key: str) -> str:
    if not isinstance(extmetadata, dict):
        return ""
    entry = extmetadata.get(key)
    if isinstance(entry, dict):
        value = entry.get("value")
        return "" if value is None else str(value)
    if entry is None:
        return ""
    return str(entry)


def _extract_categories_text(page_info: dict[str, Any], extmetadata: Any) -> str:
    top_categories: list[str] = []
    raw_categories = page_info.get("categories")
    if isinstance(raw_categories, list):
        for cat in raw_categories:
            if isinstance(cat, dict):
                cat_title = cat.get("title")
                if cat_title:
                    top_categories.append(str(cat_title))
    ext_categories = _extract_extmetadata_value(extmetadata, "Categories")
    items = [*top_categories]
    if ext_categories:
        items.append(ext_categories)
    return "|".join(items)


def is_valid_commons_candidate(
    page_info: dict[str, Any], min_width: int = DEFAULT_COMMONS_MIN_WIDTH
) -> bool:
    if not isinstance(page_info, dict):
        return False

    imageinfo = page_info.get("imageinfo")
    if not isinstance(imageinfo, list) or not imageinfo:
        return False
    info = imageinfo[0]
    if not isinstance(info, dict):
        return False

    mime = str(info.get("mime") or "").strip().lower()
    if mime not in {"image/jpeg", "image/png"}:
        return False

    try:
        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
    except (TypeError, ValueError):
        return False
    if width < min_width or height < DEFAULT_COMMONS_MIN_HEIGHT:
        return False

    thumburl = info.get("thumburl")
    url = info.get("url")
    has_thumburl = isinstance(thumburl, str) and bool(thumburl.strip())
    has_url = isinstance(url, str) and bool(url.strip())
    if width > 640:
        if not has_thumburl:
            return False
    elif not (has_thumburl or has_url):
        return False

    extmetadata = info.get("extmetadata")
    title = str(page_info.get("title") or "")
    categories = _extract_categories_text(page_info, extmetadata)
    credit = _extract_extmetadata_value(extmetadata, "Credit")
    artist = _extract_extmetadata_value(extmetadata, "Artist")
    description = _extract_extmetadata_value(extmetadata, "ImageDescription")

    return not is_blocked_metadata(title, categories, credit, artist, description)


def _coerce_dhash(value: int | str) -> int:
    if isinstance(value, int):
        return value
    return int(str(value), 16)


def deduplicate_candidates(
    candidates: list[dict[str, Any]],
    reference_hashes: list[int],
    max_hamming: int = 8,
) -> list[dict[str, Any]]:
    retained: list[dict[str, Any]] = []
    seen_hashes: list[int] = [int(h) for h in reference_hashes]

    for candidate in candidates:
        cand_hash = _coerce_dhash(candidate["dhash"])
        if any(
            hamming_distance(cand_hash, ref_hash) <= max_hamming
            for ref_hash in seen_hashes
        ):
            continue
        retained.append(candidate)
        seen_hashes.append(cand_hash)

    return retained


def _clean_metadata_text(value: str) -> str:
    if not value:
        return ""
    unescaped = html.unescape(value)
    stripped = html.unescape(_HTML_TAG_RE.sub(" ", unescaped))
    return _WHITESPACE_RE.sub(" ", stripped).strip()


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
            headers = getattr(response, "headers", {}) or {}
            delay = _parse_retry_after(
                headers.get("Retry-After"),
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


def _load_reference_hashes(project_root: Path) -> list[int]:
    reference_hashes: list[int] = []
    manifests_dir = project_root / "data" / "manifests"
    for manifest_name in ("train.csv", "val.csv"):
        manifest_path = manifests_dir / manifest_name
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Required reference manifest missing: {manifest_path}"
            )
        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rel_path = (row.get("image_path") or "").strip()
                if not rel_path:
                    raise ValueError(f"Blank image_path in {manifest_path}")
                image_path = project_root / rel_path
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Missing reference image {image_path} listed in {manifest_path}"
                    )
                try:
                    reference_hashes.append(compute_dhash(image_path))
                except Exception as exc:
                    raise ValueError(
                        f"Unreadable reference image {image_path} listed in {manifest_path}: {exc}"
                    ) from exc
    return reference_hashes


def _save_if_unique(
    raw_bytes: bytes,
    dest_path: Path,
    seen_hashes: list[int],
    max_hamming: int,
    min_dim: int = DEFAULT_MIN_DIM,
) -> int | None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid4().hex}.tmp")
    if not validate_and_save_image(raw_bytes, tmp_path, min_dim=min_dim):
        return None
    try:
        cand_hash = compute_dhash(tmp_path)
        if any(
            hamming_distance(cand_hash, ref_hash) <= max_hamming
            for ref_hash in seen_hashes
        ):
            tmp_path.unlink(missing_ok=True)
            return None
        os.replace(tmp_path, dest_path)
        return cand_hash
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return None


def _collect_personal_candidates(
    cls: InsectClass,
    project_root: Path,
    target_per_class: int,
    seen_hashes: list[int],
    max_hamming: int,
) -> list[dict[str, Any]]:
    personal_dir = project_root / "data" / "raw_test_personal" / cls.slug
    if not personal_dir.is_dir():
        return []

    records: list[dict[str, Any]] = []
    source_paths = sorted(p for p in personal_dir.iterdir() if p.is_file())
    for source_path in source_paths:
        if len(records) >= target_per_class:
            break
        try:
            raw_bytes = source_path.read_bytes()
        except OSError as exc:
            logger.warning("Could not read personal image %s: %s", source_path, exc)
            continue

        digest8 = hashlib.sha256(source_path.name.encode("utf-8")).hexdigest()[:8]
        safe_stem = _SAFE_STEM_RE.sub("_", source_path.stem).strip("._") or "personal"
        rel_path = (
            Path("data")
            / "images"
            / "test_candidates"
            / cls.slug
            / f"{safe_stem}_{digest8}.jpg"
        )
        cand_hash = _save_if_unique(
            raw_bytes=raw_bytes,
            dest_path=project_root / rel_path,
            seen_hashes=seen_hashes,
            max_hamming=max_hamming,
            min_dim=DEFAULT_MIN_DIM,
        )
        if cand_hash is None:
            continue

        seen_hashes.append(cand_hash)
        records.append(
            {
                "image_path": rel_path.as_posix(),
                "label_idx": cls.idx,
                "label_slug": cls.slug,
                "source": "personal",
                "source_url": "",
                "title": source_path.name,
                "description": "",
                "categories": "",
                "license": "personal",
                "attribution": "personal",
                "dhash": f"{cand_hash:016x}",
            }
        )

    return records


def _extract_pages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    query = payload.get("query")
    if not isinstance(query, dict):
        return []
    pages = query.get("pages")
    if isinstance(pages, dict):
        return [p for p in pages.values() if isinstance(p, dict)]
    if isinstance(pages, list):
        return [p for p in pages if isinstance(p, dict)]
    return []


def _query_commons_category(
    cls: InsectClass,
    category: str,
    project_root: Path,
    target_per_class: int,
    session: requests.Session,
    class_records: list[dict[str, Any]],
    seen_hashes: list[int],
    attempted_urls: set[str],
    max_hamming: int,
    has_made_api_request: list[bool],
) -> None:
    continue_params: dict[str, Any] = {}

    while len(class_records) < target_per_class:
        if has_made_api_request[0]:
            time.sleep(DEFAULT_API_DELAY)
        has_made_api_request[0] = True

        params: dict[str, Any] = {
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": 50,
            "prop": "imageinfo|categories",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 640,
            "cllimit": "max",
        }
        params.update(continue_params)

        response = _request_with_retry(
            session, COMMONS_API_URL, params=params, timeout=30.0
        )
        payload = response.json()
        if not isinstance(payload, dict):
            break

        for page_info in _extract_pages(payload):
            if len(class_records) >= target_per_class:
                break
            if not is_valid_commons_candidate(
                page_info, min_width=DEFAULT_COMMONS_MIN_WIDTH
            ):
                continue

            info = page_info["imageinfo"][0]
            thumburl = str(info.get("thumburl") or "").strip()
            orig_url = str(info.get("url") or "").strip()
            download_url = thumburl if thumburl else orig_url
            source_url = orig_url or thumburl
            if not download_url or download_url in attempted_urls:
                continue
            attempted_urls.add(download_url)

            try:
                image_resp = _request_with_retry(
                    session, download_url, timeout=30.0
                )
            except Exception as exc:
                logger.debug(
                    "Failed downloading Commons image %s: %s", download_url, exc
                )
                continue

            url_hash12 = hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:12]
            rel_path = (
                Path("data")
                / "images"
                / "test_candidates"
                / cls.slug
                / f"commons_{url_hash12}.jpg"
            )
            cand_hash = _save_if_unique(
                raw_bytes=image_resp.content,
                dest_path=project_root / rel_path,
                seen_hashes=seen_hashes,
                max_hamming=max_hamming,
                min_dim=DEFAULT_MIN_DIM,
            )
            if cand_hash is None:
                continue

            extmetadata = info.get("extmetadata")
            description = _clean_metadata_text(
                _extract_extmetadata_value(extmetadata, "ImageDescription")
            )
            categories_str = _clean_metadata_text(
                _extract_categories_text(page_info, extmetadata)
            )
            license_str = _clean_metadata_text(
                _extract_extmetadata_value(extmetadata, "LicenseShortName")
            )
            attribution = _clean_metadata_text(
                _extract_extmetadata_value(extmetadata, "Attribution")
                or _extract_extmetadata_value(extmetadata, "Artist")
            )

            seen_hashes.append(cand_hash)
            class_records.append(
                {
                    "image_path": rel_path.as_posix(),
                    "label_idx": cls.idx,
                    "label_slug": cls.slug,
                    "source": "wikimedia",
                    "source_url": source_url,
                    "title": str(page_info.get("title") or ""),
                    "description": description,
                    "categories": categories_str,
                    "license": license_str,
                    "attribution": attribution,
                    "dhash": f"{cand_hash:016x}",
                }
            )

        if len(class_records) >= target_per_class:
            break

        cont = payload.get("continue")
        if isinstance(cont, dict) and cont:
            continue_params = dict(cont)
        else:
            break


def _fetch_subcategories(
    category: str,
    session: requests.Session,
    has_made_api_request: list[bool],
) -> list[str]:
    subcats: list[str] = []
    continue_params: dict[str, Any] = {}

    while True:
        if has_made_api_request[0]:
            time.sleep(DEFAULT_API_DELAY)
        has_made_api_request[0] = True

        params: dict[str, Any] = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "subcat",
            "cmlimit": 50,
        }
        params.update(continue_params)

        response = _request_with_retry(
            session, COMMONS_API_URL, params=params, timeout=30.0
        )
        payload = response.json()
        if not isinstance(payload, dict):
            break
        query = payload.get("query")
        if not isinstance(query, dict):
            break
        members = query.get("categorymembers")
        if not isinstance(members, list):
            break
        for member in members:
            if isinstance(member, dict):
                title = member.get("title")
                if isinstance(title, str) and title.startswith("Category:"):
                    subcats.append(title)

        cont = payload.get("continue")
        if isinstance(cont, dict) and cont:
            continue_params = dict(cont)
        else:
            break

    return subcats


def _write_test_candidates_manifest(
    csv_path: Path, records: list[dict[str, Any]]
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=TEST_CANDIDATE_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def run_test_candidate_pipeline(
    project_root: Path,
    target_per_class: int = 35,
    max_hamming: int = 8,
) -> list[dict[str, Any]]:
    if target_per_class <= 0:
        raise ValueError(
            f"target_per_class must be positive, got {target_per_class}"
        )
    if max_hamming < 0:
        raise ValueError(f"max_hamming must be non-negative, got {max_hamming}")

    project_root = Path(project_root)
    seen_hashes = _load_reference_hashes(project_root)
    logger.info("Loaded %d reference image dHashes from train/val", len(seen_hashes))

    records_by_slug: dict[str, list[dict[str, Any]]] = {}
    for cls in CLASSES:
        records_by_slug[cls.slug] = _collect_personal_candidates(
            cls=cls,
            project_root=project_root,
            target_per_class=target_per_class,
            seen_hashes=seen_hashes,
            max_hamming=max_hamming,
        )

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    all_records: list[dict[str, Any]] = []
    attempted_urls: set[str] = set()
    has_made_api_request = [False]

    try:
        for cls in CLASSES:
            class_records = records_by_slug[cls.slug]

            queried_categories: set[str] = set()
            for category in cls.wikimedia_categories:
                if len(class_records) >= target_per_class:
                    break
                if category in queried_categories:
                    continue
                queried_categories.add(category)
                _query_commons_category(
                    cls=cls,
                    category=category,
                    project_root=project_root,
                    target_per_class=target_per_class,
                    session=session,
                    class_records=class_records,
                    seen_hashes=seen_hashes,
                    attempted_urls=attempted_urls,
                    max_hamming=max_hamming,
                    has_made_api_request=has_made_api_request,
                )

            if len(class_records) < target_per_class:
                for parent_cat in cls.wikimedia_categories:
                    if len(class_records) >= target_per_class:
                        break
                    try:
                        subcategories = _fetch_subcategories(
                            parent_cat, session, has_made_api_request
                        )
                    except Exception as exc:
                        logger.warning(
                            "Failed fetching subcategories for %s: %s",
                            parent_cat,
                            exc,
                        )
                        continue
                    for subcat in subcategories:
                        if len(class_records) >= target_per_class:
                            break
                        if subcat in queried_categories:
                            continue
                        queried_categories.add(subcat)
                        _query_commons_category(
                            cls=cls,
                            category=subcat,
                            project_root=project_root,
                            target_per_class=target_per_class,
                            session=session,
                            class_records=class_records,
                            seen_hashes=seen_hashes,
                            attempted_urls=attempted_urls,
                            max_hamming=max_hamming,
                            has_made_api_request=has_made_api_request,
                        )

            logger.info(
                "Class %s collected %d/%d test candidates",
                cls.slug,
                len(class_records),
                target_per_class,
            )
            all_records.extend(class_records)
    finally:
        session.close()

    manifest_path = project_root / "data" / "manifests" / "test_candidates.csv"
    _write_test_candidates_manifest(manifest_path, all_records)
    logger.info(
        "Wrote %d test candidate records to %s", len(all_records), manifest_path
    )
    return all_records


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect and deduplicate held-out test candidates from personal photos and Wikimedia Commons."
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
        default=35,
        help="Target number of test candidates per class (default: 35)",
    )
    parser.add_argument(
        "--max-hamming",
        type=int,
        default=8,
        help="Maximum dHash Hamming distance treated as duplicate (default: 8)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    run_test_candidate_pipeline(
        project_root=args.project_root,
        target_per_class=args.target_per_class,
        max_hamming=args.max_hamming,
    )


if __name__ == "__main__":
    main()
