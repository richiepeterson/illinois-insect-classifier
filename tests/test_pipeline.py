import unittest

import csv
from datetime import datetime
import http.client
import json
import math
import numpy as np
from io import BytesIO
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

import app.demo_server as demo_server
import src.data_inat as data_inat
import src.data_test as data_test
import src.verify_ui as verify_ui
import src.features as features
import src.train_baselines as train_baselines
import src.train_finetune as train_finetune
import src.calibration as calibration
import src.evaluate as evaluate
from src.data_inat import (
    MANIFEST_COLUMNS,
    observer_grouped_split,
    select_observations,
    to_medium_url,
    validate_and_save_image,
)
from src.taxonomy import CLASSES, IDX_TO_CLASS, NUM_CLASSES, SLUG_TO_IDX


class TestTaxonomyIntegrity(unittest.TestCase):
    def test_taxonomy_integrity(self):
        expected = (
            (
                0,
                "beetles",
                "Beetles",
                "Coleoptera",
                47208,
                "https://en.wikipedia.org/wiki/Beetle",
            ),
            (
                1,
                "butterflies_moths",
                "Butterflies & Moths",
                "Lepidoptera",
                47157,
                "https://en.wikipedia.org/wiki/Lepidoptera",
            ),
            (
                2,
                "bees",
                "Bees",
                "Anthophila",
                630955,
                "https://en.wikipedia.org/wiki/Bee",
            ),
            (
                3,
                "wasps",
                "Wasps",
                "Vespidae",
                52747,
                "https://en.wikipedia.org/wiki/Vespidae",
            ),
            (
                4,
                "ants",
                "Ants",
                "Formicidae",
                47336,
                "https://en.wikipedia.org/wiki/Ant",
            ),
            (
                5,
                "flies",
                "Flies",
                "Diptera",
                47822,
                "https://en.wikipedia.org/wiki/Fly",
            ),
            (
                6,
                "true_bugs",
                "True Bugs",
                "Hemiptera",
                47744,
                "https://en.wikipedia.org/wiki/Hemiptera",
            ),
            (
                7,
                "dragonflies_damselflies",
                "Dragonflies & Damselflies",
                "Odonata",
                47792,
                "https://en.wikipedia.org/wiki/Odonata",
            ),
            (
                8,
                "grasshoppers_crickets",
                "Grasshoppers & Crickets",
                "Orthoptera",
                47651,
                "https://en.wikipedia.org/wiki/Orthoptera",
            ),
            (
                9,
                "mantises",
                "Mantises",
                "Mantodea",
                48112,
                "https://en.wikipedia.org/wiki/Mantis",
            ),
        )
        expected_primary_categories = (
            "Category:Coleoptera of Illinois",
            "Category:Lepidoptera of Illinois",
            "Category:Anthophila of United States",
            "Category:Vespidae of United States",
            "Category:Formicidae of United States",
            "Category:Diptera of Illinois",
            "Category:Hemiptera of Illinois",
            "Category:Odonata of Illinois",
            "Category:Orthoptera of Illinois",
            "Category:Mantodea of Illinois",
        )

        self.assertEqual(NUM_CLASSES, 10)
        self.assertEqual(len(CLASSES), 10)
        self.assertEqual([insect_class.idx for insect_class in CLASSES], list(range(10)))
        self.assertEqual(
            [
                (
                    insect_class.idx,
                    insect_class.slug,
                    insect_class.display_name,
                    insect_class.scientific_name,
                    insect_class.inat_taxon_id,
                    insect_class.wikipedia_url,
                )
                for insect_class in CLASSES
            ],
            list(expected),
        )

        indices = [insect_class.idx for insect_class in CLASSES]
        slugs = [insect_class.slug for insect_class in CLASSES]
        display_names = [insect_class.display_name for insect_class in CLASSES]
        scientific_names = [insect_class.scientific_name for insect_class in CLASSES]
        taxon_ids = [insect_class.inat_taxon_id for insect_class in CLASSES]

        self.assertEqual(len(indices), len(set(indices)))
        self.assertTrue(all(isinstance(slug, str) and slug for slug in slugs))
        self.assertEqual(len(slugs), len(set(slugs)))
        self.assertTrue(
            all(isinstance(name, str) and name for name in display_names)
        )
        self.assertEqual(len(display_names), len(set(display_names)))
        self.assertTrue(
            all(isinstance(name, str) and name for name in scientific_names)
        )
        self.assertEqual(len(scientific_names), len(set(scientific_names)))
        self.assertTrue(all(type(taxon_id) is int and taxon_id > 0 for taxon_id in taxon_ids))
        self.assertEqual(len(taxon_ids), len(set(taxon_ids)))

        for insect_class, primary_category in zip(
            CLASSES, expected_primary_categories
        ):
            self.assertIsInstance(insect_class.wikimedia_categories, tuple)
            self.assertTrue(insect_class.wikimedia_categories)
            self.assertTrue(
                all(
                    isinstance(category, str) and category
                    for category in insect_class.wikimedia_categories
                )
            )
            self.assertEqual(
                len(insect_class.wikimedia_categories),
                len(set(insect_class.wikimedia_categories)),
            )
            self.assertEqual(insect_class.wikimedia_categories[0], primary_category)
            self.assertTrue(
                insect_class.wikipedia_url.startswith("https://en.wikipedia.org/")
            )

        self.assertEqual(
            SLUG_TO_IDX, {insect_class.slug: insect_class.idx for insect_class in CLASSES}
        )
        self.assertEqual(
            IDX_TO_CLASS, {insect_class.idx: insect_class for insect_class in CLASSES}
        )


class TestInatPipeline(unittest.TestCase):
    def test_to_medium_url(self):
        self.assertEqual(
            to_medium_url("https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg"),
            "https://inaturalist-open-data.s3.amazonaws.com/photos/1/medium.jpg",
        )
        self.assertEqual(
            to_medium_url("https://inaturalist-open-data.s3.amazonaws.com/photos/2/thumb.jpeg"),
            "https://inaturalist-open-data.s3.amazonaws.com/photos/2/medium.jpeg",
        )
        self.assertEqual(
            to_medium_url("https://inaturalist-open-data.s3.amazonaws.com/photos/3/medium.jpg"),
            "https://inaturalist-open-data.s3.amazonaws.com/photos/3/medium.jpg",
        )
        self.assertEqual("https://example.com/image.jpg", to_medium_url("https://example.com/image.jpg"))
        self.assertEqual("", to_medium_url(""))

    def test_select_observations_caps_per_observer_and_one_photo(self):
        def observation(obs_id, observer_id, photos=None, *, include_user=True):
            record = {
                "id": obs_id,
                "photos": photos if photos is not None else [
                    {
                        "url": f"https://example.test/{obs_id}/square.jpg",
                        "license_code": "cc-by",
                        "attribution": f"Photo author {obs_id}",
                    }
                ],
                "taxon": {"name": f"Species {obs_id}"},
            }
            if include_user:
                record["user"] = {"id": observer_id, "login": f"user{observer_id}"}
            return record

        class_a = [
            observation(
                100,
                101,
                [
                    {
                        "url": "https://example.test/100/square.jpg",
                        "license_code": "cc-by",
                        "attribution": "First photo author",
                    },
                    {
                        "url": "https://example.test/100/alternate.jpg",
                        "license_code": "cc0",
                        "attribution": "Second photo author",
                    },
                ],
            ),
            observation(100, 101),  # Repeated observation ID must not be selected twice.
            observation(101, 101),
            observation(102, 101),
            observation(103, 101),
            observation(110, None, include_user=False),
            {"id": 111, "user": {}, "photos": [{"url": "https://example.test/111/square.jpg"}]},
            observation(112, 112, photos=[]),
            observation(113, 113, photos=[{"url": "", "license_code": "cc-by"}]),
            {"user": {"id": 113, "login": "user113"}, "photos": [{"url": "https://example.test/missing-id/square.jpg"}]},
            observation(120, 201),
            observation(130, 202),
            observation(140, 203),
            observation(150, 204),
        ]
        class_b = [
            observation(200, 101),
            observation(201, 101),
            observation(202, 101),
            observation(210, 301),
            observation(220, 302),
            observation(230, 303),
        ]

        selected_a = select_observations(class_a, target_count=5, max_per_observer=2)
        selected_b = select_observations(class_b, target_count=5, max_per_observer=2)

        self.assertEqual(len(selected_a), 5)
        self.assertEqual(len(selected_b), 5)
        self.assertEqual(
            sum(record["observer_id"] == 101 for record in selected_a), 2
        )
        self.assertEqual(
            sum(record["observer_id"] == 101 for record in selected_b), 2
        )
        self.assertEqual(
            {record["obs_id"] for record in selected_a}, {100, 101, 120, 130, 140}
        )
        self.assertEqual(
            {record["obs_id"] for record in selected_b}, {200, 201, 210, 220, 230}
        )
        self.assertEqual(
            len({record["obs_id"] for record in selected_a}), len(selected_a)
        )
        self.assertEqual(
            len({record["obs_id"] for record in selected_b}), len(selected_b)
        )
        self.assertEqual(
            selected_a[0],
            {
                "obs_id": 100,
                "observer_id": 101,
                "photo_url": "https://example.test/100/medium.jpg",
                "license": "cc-by",
                "species_name": "Species 100",
                "attribution": "First photo author",
            },
        )

    def test_observer_grouped_split_no_leakage(self):
        records = []
        for label_idx in range(4):
            for observer_num in range(25):
                # The first five observer IDs are shared across class pairs.
                if label_idx in (0, 1) and observer_num < 5:
                    observer_id = 1000 + observer_num
                elif label_idx in (2, 3) and observer_num < 5:
                    observer_id = 2000 + observer_num
                else:
                    observer_id = label_idx * 100 + observer_num
                for observation_num in range(2):
                    records.append(
                        {
                            "obs_id": label_idx * 10000 + observer_num * 2 + observation_num,
                            "observer_id": observer_id,
                            "label_idx": label_idx,
                        }
                    )

        train, val = observer_grouped_split(records, val_ratio=0.2, seed=42)
        repeated_train, repeated_val = observer_grouped_split(
            records, val_ratio=0.2, seed=42
        )

        train_observers = {record["observer_id"] for record in train}
        val_observers = {record["observer_id"] for record in val}
        self.assertEqual(train_observers & val_observers, set())
        self.assertEqual(len(train) + len(val), len(records))
        self.assertEqual(len(train) + len(val), 200)
        input_obs_ids = [record["obs_id"] for record in records]
        split_obs_ids = [record["obs_id"] for record in train + val]
        self.assertEqual(len(split_obs_ids), len(set(split_obs_ids)))
        self.assertEqual(set(split_obs_ids), set(input_obs_ids))

        validation_counts = {
            label_idx: sum(record["label_idx"] == label_idx for record in val)
            for label_idx in range(4)
        }
        self.assertTrue(
            all(6 <= count <= 14 for count in validation_counts.values()),
            validation_counts,
        )
        self.assertTrue(32 <= len(val) <= 48, len(val))

        self.assertEqual(
            {record["obs_id"] for record in train},
            {record["obs_id"] for record in repeated_train},
        )
        self.assertEqual(
            {record["obs_id"] for record in val},
            {record["obs_id"] for record in repeated_val},
        )

    def test_validate_and_save_image(self):
        def image_bytes(size, image_format):
            mode = "RGB" if image_format == "JPEG" else "RGBA"
            color = (20, 80, 140) if mode == "RGB" else (20, 80, 140, 180)
            image = Image.new(mode, size, color=color)
            buffer = BytesIO()
            image.save(buffer, format=image_format)
            return buffer.getvalue()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            undersized_width_path = root / "undersized_width.jpg"
            self.assertFalse(
                validate_and_save_image(
                    image_bytes((127, 128), "PNG"), undersized_width_path
                )
            )
            self.assertFalse(undersized_width_path.exists())

            undersized_height_path = root / "undersized_height.jpg"
            self.assertFalse(
                validate_and_save_image(
                    image_bytes((128, 127), "JPEG"), undersized_height_path
                )
            )
            self.assertFalse(undersized_height_path.exists())

            corrupt_path = root / "corrupt.jpg"
            self.assertFalse(
                validate_and_save_image(b"not an image", corrupt_path)
            )
            self.assertFalse(corrupt_path.exists())

            valid_path = root / "sub" / "ok.jpg"
            self.assertTrue(
                validate_and_save_image(image_bytes((128, 128), "PNG"), valid_path)
            )
            self.assertTrue(valid_path.exists())
            with Image.open(valid_path) as saved_image:
                self.assertEqual(saved_image.format, "JPEG")
                self.assertEqual(saved_image.mode, "RGB")
                self.assertEqual(saved_image.size, (128, 128))

    def test_manifest_columns_contract(self):
        self.assertEqual(
            list(MANIFEST_COLUMNS),
            [
                "image_path",
                "label_idx",
                "label_slug",
                "obs_id",
                "observer_id",
                "species_name",
                "license",
                "photo_url",
                "attribution",
            ],
        )

    def test_select_observations_filters_photo_license(self):
        observations = [
            {
                "id": 501,
                "user": {"id": 51, "login": "observer51"},
                "photos": [
                    {
                        "url": "https://example.test/501/square.jpg",
                        "license_code": "all-rights-reserved",
                        "attribution": "Unlicensed author",
                    },
                    {
                        "url": "https://example.test/501/thumb.jpeg",
                        "license_code": "cc-by",
                        "attribution": "Open-license author",
                    },
                ],
                "taxon": {"name": "Species 501"},
            },
            {
                "id": 502,
                "user": {"id": 52, "login": "observer52"},
                "photos": [
                    {
                        "url": "https://example.test/502/square.jpg",
                        "license_code": "all-rights-reserved",
                        "attribution": "Restricted author",
                    }
                ],
                "taxon": {"name": "Species 502"},
            },
        ]

        selected = select_observations(
            observations,
            target_count=10,
            max_per_observer=2,
            allowed_licenses={"cc0", "cc-by"},
        )

        self.assertEqual(
            selected,
            [
                {
                    "obs_id": 501,
                    "observer_id": 51,
                    "photo_url": "https://example.test/501/medium.jpeg",
                    "license": "cc-by",
                    "species_name": "Species 501",
                    "attribution": "Open-license author",
                }
            ],
        )

    def test_observer_grouped_split_rejects_infeasible_inputs(self):
        with self.assertRaises(ValueError):
            observer_grouped_split([])

        single_observer_records = [
            {"obs_id": 1, "observer_id": 99, "label_idx": 0},
            {"obs_id": 2, "observer_id": 99, "label_idx": 1},
        ]
        with self.assertRaises(ValueError):
            observer_grouped_split(single_observer_records)

        class_with_infeasible_label = [
            {"obs_id": 10, "observer_id": 1, "label_idx": 0},
            {"obs_id": 11, "observer_id": 2, "label_idx": 0},
            {"obs_id": 12, "observer_id": 3, "label_idx": 0},
            {"obs_id": 13, "observer_id": 99, "label_idx": 1},
            {"obs_id": 14, "observer_id": 99, "label_idx": 1},
        ]
        with self.assertRaisesRegex(ValueError, r"1|split|observer-disjoint"):
            observer_grouped_split(class_with_infeasible_label)

    def test_validate_and_save_image_preserves_existing_and_cache_checks(self):
        def image_file(path, mode, image_format):
            path.parent.mkdir(parents=True, exist_ok=True)
            color = 0 if mode == "L" else (0, 0, 0)
            Image.new(mode, (128, 128), color=color).save(path, format=image_format)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dest_path = root / "existing.jpg"
            dest_path.write_bytes(b"keep-existing")

            self.assertFalse(validate_and_save_image(b"corrupt", dest_path))
            self.assertEqual(dest_path.read_bytes(), b"keep-existing")
            self.assertEqual(
                [path for path in dest_path.parent.iterdir() if path.suffix == ".tmp"],
                [],
            )

            grayscale_jpeg = root / "grayscale.jpg"
            image_file(grayscale_jpeg, "L", "JPEG")
            self.assertFalse(data_inat._is_valid_existing_image(grayscale_jpeg))

            png_with_jpg_extension = root / "png-disguised-as-jpg.jpg"
            image_file(png_with_jpg_extension, "RGB", "PNG")
            self.assertFalse(
                data_inat._is_valid_existing_image(png_with_jpg_extension)
            )

            valid_jpeg = root / "valid.jpg"
            image_file(valid_jpeg, "RGB", "JPEG")
            self.assertTrue(data_inat._is_valid_existing_image(valid_jpeg))

        self.assertNotEqual(
            data_inat._image_filename(
                123, "https://example.test/a/medium.jpg"
            ),
            data_inat._image_filename(
                123, "https://example.test/b/medium.jpg"
            ),
        )

    def test_run_inat_pipeline_rejects_nonpositive_target(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            with patch("src.data_inat._create_session") as create_session:
                for target_per_class in (0, -1):
                    with self.subTest(target_per_class=target_per_class):
                        with self.assertRaises(ValueError):
                            data_inat.run_inat_pipeline(
                                project_root,
                                target_per_class=target_per_class,
                            )
                create_session.assert_not_called()

    def test_run_inat_pipeline_end_to_end_mocked(self):
        class FakeResponse:
            def __init__(self, payload=None, content=b""):
                self._payload = payload
                self.content = content

            def json(self):
                return self._payload

        image_buffer = BytesIO()
        Image.new("RGB", (128, 128), color=(30, 90, 150)).save(
            image_buffer, format="JPEG"
        )
        valid_jpeg_bytes = image_buffer.getvalue()

        classes = CLASSES[:2]
        class_index_by_taxon = {
            insect_class.inat_taxon_id: idx
            for idx, insect_class in enumerate(classes)
        }
        api_calls = []

        def mocked_request_with_retry(session, url, params=None, **kwargs):
            if params is None:
                content = b"not an image" if "/bad/" in url else valid_jpeg_bytes
                return FakeResponse(content=content)

            api_calls.append((url, dict(params)))
            class_index = class_index_by_taxon[params["taxon_id"]]
            if "photo_license" in params:
                observations = []
                for observation_index in range(5):
                    obs_id = class_index * 100 + observation_index + 1
                    photo_kind = "good" if observation_index < 3 else "bad"
                    observations.append(
                        {
                            "id": obs_id,
                            "user": {
                                "id": class_index * 1000 + observation_index + 1,
                                "login": f"observer-{class_index}-{observation_index}",
                            },
                            "photos": [
                                {
                                    "url": f"https://example.test/{photo_kind}/{obs_id}/square.jpg",
                                    "license_code": "cc-by",
                                    "attribution": f"Open author {obs_id}",
                                }
                            ],
                            "taxon": {"name": f"Species {class_index}"},
                        }
                    )
            else:
                observations = []
                for observation_index in range(2):
                    obs_id = 50000 + class_index * 10 + observation_index
                    observations.append(
                        {
                            "id": obs_id,
                            "user": {
                                "id": 5000 + class_index * 10 + observation_index,
                                "login": f"relaxed-observer-{class_index}-{observation_index}",
                            },
                            "photos": [
                                {
                                    "url": f"https://example.test/relaxed/{obs_id}/square.jpg",
                                    "license_code": "all-rights-reserved",
                                    "attribution": f"Relaxed author {obs_id}",
                                }
                            ],
                            "taxon": {"name": f"Species {class_index}"},
                        }
                    )
            return FakeResponse(
                payload={"results": observations, "total_results": len(observations)}
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            with (
                patch("src.data_inat.CLASSES", classes),
                patch("src.data_inat.time.sleep"),
                patch(
                    "src.data_inat._request_with_retry",
                    side_effect=mocked_request_with_retry,
                ),
            ):
                with self.assertLogs("src.data_inat", level="INFO") as log_capture:
                    data_inat.run_inat_pipeline(
                        project_root,
                        target_per_class=5,
                        val_ratio=0.2,
                        seed=42,
                    )

            self.assertEqual(len(api_calls), 4)
            for url, params in api_calls:
                self.assertEqual(url, data_inat.INAT_API_URL)
                self.assertEqual(params["place_id"], 35)
                self.assertEqual(params["quality_grade"], "research")
                self.assertEqual(params["photos"], "true")
                self.assertEqual(params["term_id"], 1)
                self.assertEqual(params["term_value_id"], 2)
                self.assertEqual(params["per_page"], 200)
            restricted_calls = [
                (url, params)
                for url, params in api_calls
                if "photo_license" in params
            ]
            relaxed_calls = [
                (url, params)
                for url, params in api_calls
                if "photo_license" not in params
            ]
            self.assertEqual(len(restricted_calls), 2)
            self.assertEqual(len(relaxed_calls), 2)
            restricted_query_by_taxon = {}
            for url, params in restricted_calls:
                self.assertEqual(url, data_inat.INAT_API_URL)
                self.assertEqual(
                    params["photo_license"], data_inat.OPEN_PHOTO_LICENSES
                )
                restricted_query_by_taxon[params["taxon_id"]] = {
                    key: value for key, value in params.items() if key != "photo_license"
                }
            for url, params in relaxed_calls:
                self.assertEqual(url, data_inat.INAT_API_URL)
                self.assertNotIn("photo_license", params)
                self.assertIn(params["taxon_id"], restricted_query_by_taxon)
                self.assertEqual(
                    params, restricted_query_by_taxon[params["taxon_id"]]
                )

            log_output = "\n".join(log_capture.output)
            self.assertIn("license breakdown", log_output)
            self.assertIn("'cc-by': 3", log_output)
            self.assertIn("'all-rights-reserved': 2", log_output)

            manifests_dir = project_root / "data" / "manifests"
            train_path = manifests_dir / "train.csv"
            val_path = manifests_dir / "val.csv"
            self.assertTrue(train_path.is_file())
            self.assertTrue(val_path.is_file())

            def read_manifest(path):
                with path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames, MANIFEST_COLUMNS)
                    return list(reader)

            train_rows = read_manifest(train_path)
            val_rows = read_manifest(val_path)
            all_rows = train_rows + val_rows
            self.assertEqual(len(all_rows), 10)
            for insect_class in classes:
                class_rows = [
                    row
                    for row in all_rows
                    if int(row["label_idx"]) == insect_class.idx
                ]
                self.assertEqual(
                    len(class_rows), 5
                )
                self.assertEqual(
                    sum(row["license"] == "cc-by" for row in class_rows), 3
                )
                self.assertEqual(
                    sum(
                        row["license"] == "all-rights-reserved"
                        for row in class_rows
                    ),
                    2,
                )
            train_observers = {row["observer_id"] for row in train_rows}
            val_observers = {row["observer_id"] for row in val_rows}
            self.assertEqual(train_observers & val_observers, set())

            for row in all_rows:
                image_path = (project_root / row["image_path"]).resolve()
                self.assertIn(project_root.resolve(), image_path.parents)
                self.assertTrue(image_path.is_file())
                with Image.open(image_path) as image:
                    self.assertEqual(image.format, "JPEG")
                    self.assertEqual(image.mode, "RGB")
                    self.assertEqual(image.size, (128, 128))

    def test_run_inat_pipeline_defers_observer_cap_and_retries_alternate_photo(self):
        class FakeResponse:
            def __init__(self, payload=None, content=b""):
                self._payload = payload
                self.content = content

            def json(self):
                return self._payload

        image_buffer = BytesIO()
        Image.new("RGB", (128, 128), color=(40, 100, 160)).save(
            image_buffer, format="JPEG"
        )
        valid_jpeg_bytes = image_buffer.getvalue()
        classes = CLASSES[:2]
        class_index_by_taxon = {
            insect_class.inat_taxon_id: idx
            for idx, insect_class in enumerate(classes)
        }

        def observation(obs_id, observer_id, photo_specs, label):
            return {
                "id": obs_id,
                "user": {"id": observer_id, "login": f"observer-{observer_id}"},
                "photos": [
                    {
                        "url": url,
                        "license_code": license_code,
                        "attribution": attribution,
                    }
                    for url, license_code, attribution in photo_specs
                ],
                "taxon": {"name": label},
            }

        # Scenario 1: defer the third photo from observer 101 while its first
        # two downloads fail. Page 2 supplies the final record for each class.
        first_scenario_calls = []

        def first_scenario_request(session, url, params=None, **kwargs):
            if params is None:
                content = b"not image" if "/fail/" in url else valid_jpeg_bytes
                return FakeResponse(content=content)

            first_scenario_calls.append((url, dict(params)))
            class_index = class_index_by_taxon[params["taxon_id"]]
            class_base = class_index * 10000
            label = f"Species {class_index}"
            if params["page"] == 1:
                same_observer_records = [
                    observation(
                        class_base + offset,
                        101 + class_index * 1000,
                        [
                            (
                                f"https://example.test/{kind}/{class_base + offset}/square.jpg",
                                "cc-by",
                                f"Author {class_base + offset}",
                            )
                        ],
                        label,
                    )
                    for offset, kind in ((1, "fail"), (2, "fail"), (3, "good"))
                ]
                distinct_records = [
                    observation(
                        class_base + 10 + offset,
                        200 + class_index * 1000 + offset,
                        [
                            (
                                f"https://example.test/good/{class_base + 10 + offset}/square.jpg",
                                "cc-by",
                                f"Author {class_base + 10 + offset}",
                            )
                        ],
                        label,
                    )
                    for offset in range(4)
                ]
                results = same_observer_records + distinct_records
                results.extend(
                    {"id": class_base + 100 + idx, "user": {}, "photos": []}
                    for idx in range(193)
                )
                self.assertEqual(len(results), 200)
                total_results = 400
            else:
                results = [
                    observation(
                        class_base + 20,
                        300 + class_index * 1000,
                        [
                            (
                                f"https://example.test/good/{class_base + 20}/square.jpg",
                                "cc-by",
                                f"Author {class_base + 20}",
                            )
                        ],
                        label,
                    )
                ]
                total_results = 400
            return FakeResponse(
                payload={"results": results, "total_results": total_results}
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            first_root = Path(temp_dir) / "deferred"
            with (
                patch("src.data_inat.CLASSES", classes),
                patch("src.data_inat.time.sleep"),
                patch(
                    "src.data_inat._request_with_retry",
                    side_effect=first_scenario_request,
                ),
            ):
                data_inat.run_inat_pipeline(
                    first_root,
                    target_per_class=6,
                    val_ratio=0.2,
                    seed=42,
                )

            self.assertEqual(len(first_scenario_calls), 4)
            for insect_class in classes:
                class_calls = [
                    params
                    for url, params in first_scenario_calls
                    if params["taxon_id"] == insect_class.inat_taxon_id
                ]
                self.assertEqual([params["page"] for params in class_calls], [1, 2])
                self.assertTrue(
                    all("photo_license" in params for params in class_calls)
                )
            with (first_root / "data" / "manifests" / "train.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                first_train = list(csv.DictReader(handle))
            with (first_root / "data" / "manifests" / "val.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                first_val = list(csv.DictReader(handle))
            first_rows = first_train + first_val
            self.assertEqual(len(first_rows), 12)
            for class_index in range(2):
                class_obs_ids = {
                    int(row["obs_id"])
                    for row in first_rows
                    if int(row["label_idx"]) == classes[class_index].idx
                }
                class_base = class_index * 10000
                self.assertIn(class_base + 3, class_obs_ids)
                self.assertNotIn(class_base + 1, class_obs_ids)
                self.assertNotIn(class_base + 2, class_obs_ids)

        # Scenario 2: retry the same observation with its alternate photo
        # after the open-license photo fails validation.
        second_scenario_calls = []

        def second_scenario_request(session, url, params=None, **kwargs):
            if params is None:
                content = b"not an image" if "/bad/" in url else valid_jpeg_bytes
                return FakeResponse(content=content)

            second_scenario_calls.append((url, dict(params)))
            class_index = class_index_by_taxon[params["taxon_id"]]
            class_base = class_index * 10000
            label = f"Species {class_index}"
            alternate_obs_id = 901 + class_index * 1000
            results = [
                observation(
                    alternate_obs_id,
                    900 + class_index * 1000,
                    [
                        (
                            f"https://example.test/bad/{alternate_obs_id}/square.jpg",
                            "cc-by",
                            f"Open author {alternate_obs_id}",
                        ),
                        (
                            f"https://example.test/good_alt/{alternate_obs_id}/square.jpg",
                            "all-rights-reserved",
                            f"Alternate author {alternate_obs_id}",
                        ),
                    ],
                    label,
                )
            ]
            results.extend(
                observation(
                    class_base + 30 + offset,
                    9100 + class_index * 10 + offset,
                    [
                        (
                            f"https://example.test/good/{class_base + 30 + offset}/square.jpg",
                            "cc-by",
                            f"Author {class_base + 30 + offset}",
                        )
                    ],
                    label,
                )
                for offset in range(4)
            )
            return FakeResponse(
                payload={"results": results, "total_results": len(results)}
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            second_root = Path(temp_dir) / "alternate"
            with (
                patch("src.data_inat.CLASSES", classes),
                patch("src.data_inat.time.sleep"),
                patch(
                    "src.data_inat._request_with_retry",
                    side_effect=second_scenario_request,
                ),
            ):
                data_inat.run_inat_pipeline(
                    second_root,
                    target_per_class=5,
                    val_ratio=0.2,
                    seed=42,
                )

            self.assertEqual(len(second_scenario_calls), 4)
            for insect_class in classes:
                class_calls = [
                    params
                    for url, params in second_scenario_calls
                    if params["taxon_id"] == insect_class.inat_taxon_id
                ]
                self.assertEqual(len(class_calls), 2)
                self.assertEqual(
                    sum("photo_license" in params for params in class_calls), 1
                )
                self.assertEqual(
                    sum("photo_license" not in params for params in class_calls), 1
                )

            with (second_root / "data" / "manifests" / "train.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                second_train = list(csv.DictReader(handle))
            with (second_root / "data" / "manifests" / "val.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                second_val = list(csv.DictReader(handle))
            second_rows = second_train + second_val
            self.assertEqual(len(second_rows), 10)
            for class_index in range(2):
                alternate_obs_id = 901 + class_index * 1000
                retained_alternate = [
                    row
                    for row in second_rows
                    if int(row["obs_id"]) == alternate_obs_id
                ]
                self.assertEqual(len(retained_alternate), 1)
                self.assertEqual(
                    retained_alternate[0]["photo_url"],
                    f"https://example.test/good_alt/{alternate_obs_id}/medium.jpg",
                )
                self.assertEqual(
                    retained_alternate[0]["license"], "all-rights-reserved"
                )
                self.assertEqual(
                    sum(
                        int(row["label_idx"]) == classes[class_index].idx
                        for row in second_rows
                    ),
                    5,
                )


class TestWikimediaAndDhash(unittest.TestCase):
    def test_compute_dhash_and_hamming_distance(self):
        def make_insect_like_image():
            image = Image.new("RGB", (224, 224))
            pixels = image.load()
            for y in range(224):
                for x in range(224):
                    value = (
                        18
                        + 0.82 * x
                        + 0.12 * y
                        + 3 * math.sin(x / 14)
                        + 2 * math.cos(y / 17)
                        + 2 * math.sin((x + y) / 19)
                    )
                    # Low-contrast geometric regions suggest a body and wings.
                    body = 92 <= x <= 132 and 57 <= y <= 174
                    left_wing = ((x - 79) / 39) ** 2 + ((y - 96) / 29) ** 2 <= 1
                    right_wing = ((x - 145) / 39) ** 2 + ((y - 96) / 29) ** 2 <= 1
                    if body or left_wing or right_wing:
                        value += 4
                    gray = round(value)
                    pixels[x, y] = (gray, gray, gray)
            return image

        uniform_image = Image.new("RGB", (64, 64), color=(127, 127, 127))
        uniform_hash = data_test.compute_dhash(uniform_image)
        self.assertIsInstance(uniform_hash, int)
        self.assertGreaterEqual(uniform_hash, 0)
        self.assertLessEqual(uniform_hash, (1 << 64) - 1)
        self.assertEqual(uniform_hash, 0)

        # Independently calculated from the 9x8 RGB pixels below: each row's
        # horizontal luma-comparison bits are packed MSB-first.
        color_palette = (
            (200, 0, 0),
            (0, 200, 0),
            (0, 0, 255),
            (200, 150, 0),
        )
        color_image = Image.new("RGB", (9, 8))
        color_pixels = color_image.load()
        for y in range(8):
            for x in range(9):
                color_pixels[x, y] = color_palette[
                    (x * x + 3 * x * y + 5 * y * y + 2 * x + y) % 4
                ]
        self.assertEqual(data_test.compute_dhash(color_image), 0xAA88AA11AA88AA11)

        source = make_insect_like_image()
        source_hash = data_test.compute_dhash(source)
        self.assertIsInstance(source_hash, int)
        self.assertGreaterEqual(source_hash, 0)
        self.assertLessEqual(source_hash, (1 << 64) - 1)

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "insect.png"
            source.save(image_path, format="PNG")
            path_hash = data_test.compute_dhash(image_path)
        self.assertEqual(path_hash, source_hash)

        hamming_distance = data_test.hamming_distance
        self.assertEqual(hamming_distance(source_hash, source_hash), 0)
        self.assertEqual(hamming_distance(0, (1 << 64) - 1), 64)
        self.assertEqual(hamming_distance(0b1010, 0b0011), 2)

        identical_copy = source.copy()
        self.assertLessEqual(
            hamming_distance(source_hash, data_test.compute_dhash(identical_copy)), 8
        )

        jpeg_buffer = BytesIO()
        source.save(jpeg_buffer, format="JPEG", quality=75)
        jpeg_buffer.seek(0)
        with Image.open(jpeg_buffer) as recompressed:
            jpeg_copy = recompressed.copy()
        self.assertLessEqual(
            hamming_distance(source_hash, data_test.compute_dhash(jpeg_copy)), 8
        )

        resized_copy = source.resize((200, 200))
        self.assertLessEqual(
            hamming_distance(source_hash, data_test.compute_dhash(resized_copy)), 8
        )

        inverted_copy = source.convert("L").point(lambda value: 255 - value)
        self.assertGreater(
            hamming_distance(source_hash, data_test.compute_dhash(inverted_copy)), 8
        )

    def test_metadata_and_commons_candidate_filtering(self):
        clean_fields = {
            "title": "Apis mellifera Illinois",
            "categories": "Anthophila of United States|Honeybees",
            "credit": "Own work",
            "artist": "Jane Doe",
            "description": "Bee on goldenrod in Illinois",
        }
        self.assertFalse(
            data_test.is_blocked_metadata(
                clean_fields["title"],
                clean_fields["categories"],
                clean_fields["credit"],
                clean_fields["artist"],
                clean_fields["description"],
            )
        )

        blocked_keywords = (
            "iNaturalist",
            "Diagram",
            "ILLUSTRATION",
            "Drawing",
            "MaP",
            "Pinned",
            "Specimen",
        )
        for field in clean_fields:
            for keyword in blocked_keywords:
                with self.subTest(field=field, keyword=keyword):
                    isolated_fields = dict(clean_fields)
                    isolated_fields[field] = f"Only this field contains {keyword}"
                    self.assertTrue(
                        data_test.is_blocked_metadata(
                            isolated_fields["title"],
                            isolated_fields["categories"],
                            isolated_fields["credit"],
                            isolated_fields["artist"],
                            isolated_fields["description"],
                        )
                    )

        def make_page_info(
            *, mime="image/jpeg", width=224, height=128, title=None,
            categories=None, extmetadata=None,
        ):
            image_extension = "png" if mime == "image/png" else "jpg"
            metadata = {
                "Categories": {"value": "Anthophila of United States|Honeybees"},
                "Credit": {
                    "value": '<span class="int-own-work">Own work</span>'
                },
                "Artist": {"value": "Jane Doe"},
                "ImageDescription": {
                    "value": "Bee on goldenrod in Illinois"
                },
                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                "Attribution": {"value": "Jane Doe"},
            }
            if extmetadata:
                metadata.update(extmetadata)
            return {
                "title": title or "File:Apis mellifera Illinois.jpg",
                "categories": categories
                if categories is not None
                else [{"title": "Category:Anthophila of United States"}],
                "imageinfo": [
                    {
                        "url": f"https://upload.wikimedia.org/example/image.{image_extension}",
                        "thumburl": (
                            "https://upload.wikimedia.org/example/640px-"
                            f"image.{image_extension}"
                        ),
                        "mime": mime,
                        "width": width,
                        "height": height,
                        "extmetadata": metadata,
                    }
                ],
            }

        for mime in ("image/jpeg", "image/png"):
            with self.subTest(accepted_mime=mime):
                self.assertTrue(
                    data_test.is_valid_commons_candidate(
                        make_page_info(mime=mime, width=224, height=128),
                        min_width=224,
                    )
                )

        for width, height in ((223, 128), (224, 127)):
            with self.subTest(rejected_dimensions=(width, height)):
                self.assertFalse(
                    data_test.is_valid_commons_candidate(
                        make_page_info(width=width, height=height), min_width=224
                    )
                )

        for mime in ("image/svg+xml", "application/pdf", "image/gif"):
            with self.subTest(rejected_mime=mime):
                self.assertFalse(
                    data_test.is_valid_commons_candidate(
                        make_page_info(mime=mime), min_width=224
                    )
                )

        blocked_page_infos = (
            (
                "top-level title",
                make_page_info(title="File:Apis mellifera iNaturalist.jpg"),
            ),
            (
                "top-level categories",
                make_page_info(
                    categories=[{"title": "Category:pinned bee images"}]
                ),
            ),
            (
                "Credit",
                make_page_info(
                    extmetadata={"Credit": {"value": "Pinned collection"}}
                ),
            ),
            (
                "Artist",
                make_page_info(extmetadata={"Artist": {"value": "iNaturalist"}}),
            ),
            (
                "ImageDescription",
                make_page_info(
                    extmetadata={
                        "ImageDescription": {"value": "iNaturalist bee photo"}
                    }
                ),
            ),
            (
                "extmetadata Categories with HTML",
                make_page_info(
                    extmetadata={
                        "Categories": {
                            "value": '<a href="/wiki/Category:iNaturalist">'
                            "iNaturalist</a>"
                        }
                    }
                ),
            ),
        )
        for location, page_info in blocked_page_infos:
            with self.subTest(blocked_location=location):
                self.assertFalse(
                    data_test.is_valid_commons_candidate(page_info, min_width=224)
                )

        entity_encoded_markup = "iNatural&lt;b&gt;ist&lt;/b&gt; observation"
        with self.subTest(blocked_location="entity-encoded description"):
            self.assertTrue(
                data_test.is_blocked_metadata(
                    "Apis mellifera",
                    "Anthophila",
                    "Own work",
                    "Jane Doe",
                    entity_encoded_markup,
                )
            )
            self.assertFalse(
                data_test.is_valid_commons_candidate(
                    make_page_info(
                        extmetadata={
                            "ImageDescription": {"value": entity_encoded_markup}
                        }
                    ),
                    min_width=224,
                )
            )

        missing_thumbnail = make_page_info(width=900, height=800)
        missing_thumbnail["imageinfo"][0]["thumburl"] = ""
        with self.subTest(blocked_location="missing thumbnail URL"):
            self.assertFalse(
                data_test.is_valid_commons_candidate(
                    missing_thumbnail, min_width=224
                )
            )

    def test_deduplicate_candidates_drops_reference_and_self_collisions(self):
        candidate_1 = {"name": "reference-boundary", "dhash": 0xFF}
        candidate_2 = {"name": "retained-reference-distance-nine", "dhash": 0x1FF0000}
        candidate_3 = {"name": "self-collision-boundary", "dhash": 0x1FF00FF}
        candidate_4 = {"name": "close-only-to-rejected-candidate", "dhash": 0x1FF}

        candidates = [candidate_1, candidate_2, candidate_3, candidate_4]
        retained = data_test.deduplicate_candidates(
            candidates, reference_hashes=[0], max_hamming=8
        )

        self.assertEqual(retained, [candidate_2, candidate_4])

    def test_run_test_candidate_pipeline_mocked(self):
        class FakeResponse:
            def __init__(self, *, payload=None, content=b""):
                self._payload = payload
                self.content = content
                self.status_code = 200

            def json(self):
                return self._payload

            def raise_for_status(self):
                return None

        def image_with_transition(boundary):
            image = Image.new("RGB", (900, 800))
            pixels = image.load()
            for x in range(900):
                value = 0 if x < boundary * 100 else 255
                for y in range(800):
                    pixels[x, y] = (value, value, value)
            return image

        def jpeg_bytes(image):
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=95)
            return buffer.getvalue()

        def write_manifest(path, row):
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                writer.writerow(row)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifests_dir = project_root / "data" / "manifests"
            image_dir = project_root / "data" / "images"
            personal_dir = (
                project_root / "data" / "raw_test_personal" / "beetles"
            )
            manifests_dir.mkdir(parents=True)
            image_dir.mkdir(parents=True)
            personal_dir.mkdir(parents=True)

            train_path = image_dir / "train_ref.jpg"
            val_path = image_dir / "val_ref.jpg"
            train_path.write_bytes(jpeg_bytes(image_with_transition(1)))
            val_path.write_bytes(jpeg_bytes(image_with_transition(3)))
            write_manifest(
                manifests_dir / "train.csv",
                {
                    "image_path": str(train_path.relative_to(project_root)),
                    "label_idx": 0,
                    "label_slug": "beetles",
                },
            )
            write_manifest(
                manifests_dir / "val.csv",
                {
                    "image_path": str(val_path.relative_to(project_root)),
                    "label_idx": 1,
                    "label_slug": "butterflies_moths",
                },
            )

            personal_image = image_with_transition(5)
            personal_path = personal_dir / "my_beetle.png"
            personal_image.save(personal_path, format="PNG")

            # Each transition boundary gives a distinct, stable dHash. The
            # personal Commons copy uses the same pixels as the local image.
            image_contents = {
                "https://upload.wikimedia.org/test/640px-image-personal-copy.jpg": jpeg_bytes(
                    personal_image
                ),
                "https://upload.wikimedia.org/test/640px-image-train-copy.jpg": train_path.read_bytes(),
                "https://upload.wikimedia.org/test/640px-image-val-copy.jpg": val_path.read_bytes(),
                "https://upload.wikimedia.org/test/640px-image-blocked.jpg": jpeg_bytes(
                    image_with_transition(4)
                ),
                "https://upload.wikimedia.org/test/640px-image-beetle-clean.jpg": jpeg_bytes(
                    image_with_transition(7)
                ),
                "https://upload.wikimedia.org/test/640px-image-butterfly-primary.jpg": jpeg_bytes(
                    image_with_transition(2)
                ),
                "https://upload.wikimedia.org/test/640px-image-butterfly-fallback.jpg": jpeg_bytes(
                    image_with_transition(8)
                ),
            }

            def commons_page(title, image_url, category, *, blocked=False):
                metadata = {
                    "Categories": {"value": category.removeprefix("Category:")},
                    "Credit": {"value": "Own work"},
                    "Artist": {"value": "Jane Doe"},
                    "ImageDescription": {
                        "value": "Bee on a flower in Illinois"
                    },
                    "LicenseShortName": {"value": "CC BY-SA 4.0"},
                    "Attribution": {"value": "Jane Doe"},
                }
                page_title = title
                if blocked:
                    page_title = "File:iNaturalist reference image.jpg"
                extension = "png" if image_url.endswith(".png") else "jpg"
                return {
                    "title": page_title,
                    "categories": [{"title": category}],
                    "imageinfo": [
                        {
                            "url": image_url,
                            "thumburl": (
                                "https://upload.wikimedia.org/test/640px-"
                                f"image-{Path(image_url).name}"
                            ),
                            "mime": "image/png" if extension == "png" else "image/jpeg",
                            "width": 900,
                            "height": 800,
                            "extmetadata": metadata,
                        }
                    ],
                }

            page_sets = {
                "Category:Coleoptera of Illinois": [
                    commons_page(
                        "File:Personal duplicate.jpg",
                        "https://upload.wikimedia.org/test/personal-copy.jpg",
                        "Category:Coleoptera of Illinois",
                    ),
                    commons_page(
                        "File:Train duplicate.jpg",
                        "https://upload.wikimedia.org/test/train-copy.jpg",
                        "Category:Coleoptera of Illinois",
                    ),
                    commons_page(
                        "File:Validation duplicate.jpg",
                        "https://upload.wikimedia.org/test/val-copy.jpg",
                        "Category:Coleoptera of Illinois",
                    ),
                    commons_page(
                        "File:Blocked illustration.jpg",
                        "https://upload.wikimedia.org/test/blocked.jpg",
                        "Category:Coleoptera of Illinois",
                        blocked=True,
                    ),
                    commons_page(
                        "File:Clean beetle.jpg",
                        "https://upload.wikimedia.org/test/beetle-clean.jpg",
                        "Category:Coleoptera of Illinois",
                    ),
                ],
                "Category:Lepidoptera of Illinois": [
                    commons_page(
                        "File:Primary butterfly.jpg",
                        "https://upload.wikimedia.org/test/butterfly-primary.jpg",
                        "Category:Lepidoptera of Illinois",
                    )
                ],
                "Category:Lepidoptera of the United States": [
                    commons_page(
                        "File:Fallback butterfly.jpg",
                        "https://upload.wikimedia.org/test/butterfly-fallback.jpg",
                        "Category:Lepidoptera of the United States",
                    )
                ],
            }
            api_url = "https://commons.wikimedia.org/w/api.php"
            api_calls = []
            download_urls = []

            def mocked_get(session, url, *args, **kwargs):
                if url == api_url:
                    params = kwargs.get("params", args[0] if args else {})
                    params = dict(params or {})
                    api_calls.append(
                        {
                            "url": url,
                            "params": params,
                            "user_agent": session.headers["User-Agent"],
                        }
                    )
                    category = params.get("gcmtitle", params.get("cmtitle"))
                    pages = page_sets.get(category, [])
                    return FakeResponse(
                        payload={
                            "query": {
                                "pages": {
                                    str(index + 1): page
                                    for index, page in enumerate(pages)
                                }
                            }
                        }
                    )
                if url in image_contents:
                    download_urls.append(url)
                    return FakeResponse(content=image_contents[url])
                raise AssertionError(f"Unexpected HTTP GET URL: {url}")

            with (
                patch("src.data_test.CLASSES", CLASSES[:2]),
                patch("src.data_test.time.sleep"),
                patch(
                    "requests.Session.get",
                    autospec=True,
                    side_effect=mocked_get,
                ),
            ):
                candidates = data_test.run_test_candidate_pipeline(
                    project_root, target_per_class=2, max_hamming=8
                )

            expected_categories = [
                "Category:Coleoptera of Illinois",
                "Category:Lepidoptera of Illinois",
                "Category:Lepidoptera of the United States",
            ]
            self.assertEqual([call["url"] for call in api_calls], [api_url] * 3)
            self.assertEqual(
                [
                    call["params"].get("gcmtitle", call["params"].get("cmtitle"))
                    for call in api_calls
                ],
                expected_categories,
            )
            for call in api_calls:
                params = call["params"]
                self.assertIn("CS441-Illinois-Insect-Classifier", call["user_agent"])
                self.assertEqual(params.get("generator"), "categorymembers")
                self.assertEqual(params.get("gcmtype"), "file")
                self.assertEqual(params.get("prop"), "imageinfo|categories")
                self.assertEqual(
                    set(params.get("iiprop", "").split("|")),
                    {"url", "size", "mime", "extmetadata"},
                )
                self.assertEqual(params.get("iiurlwidth"), 640)

            expected_thumb_urls = {
                "https://upload.wikimedia.org/test/640px-image-personal-copy.jpg",
                "https://upload.wikimedia.org/test/640px-image-train-copy.jpg",
                "https://upload.wikimedia.org/test/640px-image-val-copy.jpg",
                "https://upload.wikimedia.org/test/640px-image-blocked.jpg",
                "https://upload.wikimedia.org/test/640px-image-beetle-clean.jpg",
                "https://upload.wikimedia.org/test/640px-image-butterfly-primary.jpg",
                "https://upload.wikimedia.org/test/640px-image-butterfly-fallback.jpg",
            }
            self.assertTrue(download_urls)
            self.assertTrue(set(download_urls).issubset(expected_thumb_urls))

            self.assertEqual(len(candidates), 4)
            candidates_path = manifests_dir / "test_candidates.csv"
            self.assertTrue(candidates_path.is_file())
            with candidates_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertEqual(
                    reader.fieldnames,
                    [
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
                    ],
                )
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                {row["label_slug"] for row in rows},
                {"beetles", "butterflies_moths"},
            )
            self.assertEqual(
                sum(row["label_slug"] == "beetles" for row in rows), 2
            )
            self.assertEqual(
                sum(row["label_slug"] == "butterflies_moths" for row in rows), 2
            )
            beetle_rows = [row for row in rows if row["label_slug"] == "beetles"]
            self.assertIn("personal", {row["source"] for row in beetle_rows})
            self.assertNotIn(
                "File:Personal duplicate.jpg", {row["title"] for row in beetle_rows}
            )
            self.assertFalse(
                any(
                    "inaturalist" in " ".join(row.values()).casefold()
                    for row in rows
                )
            )

            reference_hashes = [
                data_test.compute_dhash(train_path),
                data_test.compute_dhash(val_path),
            ]
            retained_hashes = []
            for row in rows:
                resolved_image_path = (project_root / row["image_path"]).resolve()
                self.assertIn(project_root.resolve(), resolved_image_path.parents)
                self.assertTrue(resolved_image_path.is_file())
                with Image.open(resolved_image_path) as saved_image:
                    self.assertEqual(saved_image.format, "JPEG")
                    self.assertEqual(saved_image.mode, "RGB")
                image_hash = data_test.compute_dhash(resolved_image_path)
                self.assertTrue(
                    row["image_path"].startswith(
                        f"data/images/test_candidates/{row['label_slug']}/"
                    )
                )
                self.assertEqual(row["dhash"], f"{image_hash:016x}")
                for reference_hash in reference_hashes:
                    self.assertGreater(
                        data_test.hamming_distance(image_hash, reference_hash), 8
                    )
                for retained_hash in retained_hashes:
                    self.assertGreater(
                        data_test.hamming_distance(image_hash, retained_hash), 8
                    )
                retained_hashes.append(image_hash)

    def test_run_test_candidate_pipeline_edge_cases(self):
        class FakeResponse:
            def __init__(self, *, payload=None, content=b""):
                self._payload = payload
                self.content = content
                self.status_code = 200

            def json(self):
                return self._payload

            def raise_for_status(self):
                return None

        def jpeg_bytes(image):
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=95)
            return buffer.getvalue()

        def pattern(boundary, *, size=(300, 240)):
            image = Image.new("RGB", size)
            pixels = image.load()
            for x in range(size[0]):
                value = 0 if x < boundary * (size[0] // 10) else 255
                for y in range(size[1]):
                    pixels[x, y] = (value, value, value)
            return image

        def write_manifest(path, rows=()):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

        def commons_page(title, thumburl, category):
            return {
                "title": title,
                "categories": [{"title": category}],
                "imageinfo": [
                    {
                        "url": "https://upload.wikimedia.org/test/original-"
                        + Path(thumburl).name,
                        "thumburl": thumburl,
                        "mime": "image/jpeg",
                        "width": 300,
                        "height": 240,
                        "extmetadata": {
                            "Categories": {
                                "value": category.removeprefix("Category:")
                            },
                            "Credit": {"value": "Own work"},
                            "Artist": {"value": "Jane Doe"},
                            "ImageDescription": {"value": "Insect on a flower"},
                            "LicenseShortName": {"value": "CC BY-SA 4.0"},
                            "Attribution": {"value": "Jane Doe"},
                        },
                    }
                ],
            }

        api_url = "https://commons.wikimedia.org/w/api.php"

        # Missing manifests and missing reference images must fail before any
        # Commons or image-download request can occur.
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifests_dir = project_root / "data" / "manifests"
            write_manifest(manifests_dir / "train.csv")
            missing_val_get = patch(
                "requests.Session.get",
                autospec=True,
                side_effect=AssertionError("HTTP request before reference validation"),
            )
            with (
                patch("src.data_test.CLASSES", CLASSES[:1]),
                patch("src.data_test.time.sleep"),
                missing_val_get as mocked_get,
            ):
                with self.assertRaises(FileNotFoundError):
                    data_test.run_test_candidate_pipeline(project_root)
            mocked_get.assert_not_called()

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifests_dir = project_root / "data" / "manifests"
            write_manifest(
                manifests_dir / "train.csv",
                [
                    {
                        "image_path": "data/images/missing-reference.jpg",
                        "label_idx": 0,
                        "label_slug": "beetles",
                    }
                ],
            )
            write_manifest(manifests_dir / "val.csv")
            missing_image_get = patch(
                "requests.Session.get",
                autospec=True,
                side_effect=AssertionError("HTTP request before reference validation"),
            )
            with (
                patch("src.data_test.CLASSES", CLASSES[:1]),
                patch("src.data_test.time.sleep"),
                missing_image_get as mocked_get,
            ):
                with self.assertRaises(FileNotFoundError):
                    data_test.run_test_candidate_pipeline(project_root)
            mocked_get.assert_not_called()

        # Personal images from all classes take priority over Commons images,
        # even when the duplicate Commons result is seen in an earlier class.
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifests_dir = project_root / "data" / "manifests"
            write_manifest(manifests_dir / "train.csv")
            write_manifest(manifests_dir / "val.csv")
            moth_personal_dir = (
                project_root / "data" / "raw_test_personal" / "butterflies_moths"
            )
            moth_personal_dir.mkdir(parents=True)
            cross_class_image = pattern(5)
            cross_class_image.save(moth_personal_dir / "my_moth.png", format="PNG")

            duplicate_thumb = "https://upload.wikimedia.org/test/640px-cross-class.jpg"
            clean_thumb = "https://upload.wikimedia.org/test/640px-clean-beetle.jpg"
            clean_image = pattern(8)

            primary_category = CLASSES[0].wikimedia_categories[0]
            page_by_category = {
                primary_category: [
                    commons_page(
                        "File:Cross-class duplicate.jpg",
                        duplicate_thumb,
                        primary_category,
                    ),
                    commons_page("File:Clean beetle.jpg", clean_thumb, primary_category),
                ]
            }
            downloads = {
                duplicate_thumb: jpeg_bytes(cross_class_image),
                clean_thumb: jpeg_bytes(clean_image),
            }

            def cross_class_get(session, url, *args, **kwargs):
                if url == api_url:
                    params = dict(kwargs.get("params", args[0] if args else {}) or {})
                    category = params.get("gcmtitle", params.get("cmtitle"))
                    pages = page_by_category.get(category, [])
                    return FakeResponse(
                        payload={
                            "query": {
                                "pages": {
                                    str(index + 1): result
                                    for index, result in enumerate(pages)
                                }
                            }
                        }
                    )
                if url in downloads:
                    return FakeResponse(content=downloads[url])
                raise AssertionError(f"Unexpected HTTP GET URL: {url}")

            with (
                patch("src.data_test.CLASSES", CLASSES[:2]),
                patch("src.data_test.time.sleep"),
                patch(
                    "requests.Session.get",
                    autospec=True,
                    side_effect=cross_class_get,
                ),
            ):
                data_test.run_test_candidate_pipeline(
                    project_root, target_per_class=1, max_hamming=8
                )

            with (manifests_dir / "test_candidates.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                cross_class_rows = list(csv.DictReader(handle))
            self.assertEqual(len(cross_class_rows), 2)
            beetle_rows = [
                row for row in cross_class_rows if row["label_slug"] == "beetles"
            ]
            moth_rows = [
                row
                for row in cross_class_rows
                if row["label_slug"] == "butterflies_moths"
            ]
            self.assertEqual(len(beetle_rows), 1)
            self.assertEqual(len(moth_rows), 1)
            self.assertEqual(beetle_rows[0]["title"], "File:Clean beetle.jpg")
            self.assertEqual(moth_rows[0]["source"], "personal")
            self.assertNotIn(
                "File:Cross-class duplicate.jpg",
                {row["title"] for row in cross_class_rows},
            )

        # File-query and subcategory-query continuation tokens both need to be
        # followed so the target can be met from a later subcategory page.
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifests_dir = project_root / "data" / "manifests"
            write_manifest(manifests_dir / "train.csv")
            write_manifest(manifests_dir / "val.csv")

            primary_category = CLASSES[0].wikimedia_categories[0]
            class_categories = CLASSES[0].wikimedia_categories
            fallback_category = (
                class_categories[1]
                if len(class_categories) > 1
                else primary_category.replace("Illinois", "United States")
            )
            first_thumb = "https://upload.wikimedia.org/test/640px-primary-page1.jpg"
            second_thumb = "https://upload.wikimedia.org/test/640px-subcategory-page2.jpg"
            file_downloads = {
                first_thumb: jpeg_bytes(pattern(2)),
                second_thumb: jpeg_bytes(pattern(7)),
            }
            first_candidate = commons_page(
                "File:Primary page one.jpg", first_thumb, primary_category
            )
            second_candidate = commons_page(
                "File:Second subcategory candidate.jpg",
                second_thumb,
                "Category:Yielding subcategory",
            )
            requests_seen = []

            def pagination_get(session, url, *args, **kwargs):
                if url != api_url:
                    if url in file_downloads:
                        return FakeResponse(content=file_downloads[url])
                    raise AssertionError(f"Unexpected HTTP GET URL: {url}")

                params = dict(kwargs.get("params", args[0] if args else {}) or {})
                requests_seen.append(params)

                if params.get("generator") == "categorymembers":
                    category = params.get("gcmtitle")
                    if category == primary_category:
                        if params.get("gcmcontinue") == "file|page2":
                            return FakeResponse(
                                payload={"query": {"pages": {}}, "batchcomplete": True}
                            )
                        return FakeResponse(
                            payload={
                                "query": {
                                    "pages": {"1": first_candidate}
                                },
                                "continue": {
                                    "continue": "||",
                                    "gcmcontinue": "file|page2",
                                },
                            }
                        )
                    if category == fallback_category:
                        return FakeResponse(
                            payload={"query": {"pages": {}}, "batchcomplete": True}
                        )
                    if category == "Category:Non-yielding subcategory":
                        return FakeResponse(
                            payload={"query": {"pages": {}}, "batchcomplete": True}
                        )
                    if category == "Category:Yielding subcategory":
                        return FakeResponse(
                            payload={"query": {"pages": {"2": second_candidate}}}
                        )

                if params.get("list") == "categorymembers" and params.get("cmtype") == "subcat":
                    if params.get("cmcontinue") == "subcat|page2":
                        return FakeResponse(
                            payload={
                                "query": {
                                    "categorymembers": [
                                        {
                                            "pageid": 12,
                                            "ns": 14,
                                            "title": "Category:Yielding subcategory",
                                        }
                                    ]
                                },
                                "batchcomplete": True,
                            }
                        )
                    return FakeResponse(
                        payload={
                            "query": {
                                "categorymembers": [
                                    {
                                        "pageid": 11,
                                        "ns": 14,
                                        "title": "Category:Non-yielding subcategory",
                                    }
                                ]
                            },
                            "continue": {
                                "continue": "||",
                                "cmcontinue": "subcat|page2",
                            },
                        }
                    )

                raise AssertionError(f"Unexpected Commons parameters: {params}")

            with (
                patch("src.data_test.CLASSES", CLASSES[:1]),
                patch("src.data_test.time.sleep"),
                patch(
                    "requests.Session.get",
                    autospec=True,
                    side_effect=pagination_get,
                ),
            ):
                data_test.run_test_candidate_pipeline(
                    project_root, target_per_class=2, max_hamming=8
                )

            self.assertTrue(
                any(params.get("gcmcontinue") == "file|page2" for params in requests_seen)
            )
            self.assertTrue(
                any(params.get("cmcontinue") == "subcat|page2" for params in requests_seen)
            )
            self.assertTrue(
                any(
                    params.get("generator") == "categorymembers"
                    and params.get("gcmtitle") == fallback_category
                    for params in requests_seen
                )
            )
            with (manifests_dir / "test_candidates.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                paginated_rows = list(csv.DictReader(handle))
            self.assertEqual(len(paginated_rows), 2)
            self.assertEqual(
                {row["title"] for row in paginated_rows},
                {"File:Primary page one.jpg", "File:Second subcategory candidate.jpg"},
            )


class TestVerifyUI(unittest.TestCase):
    def test_verification_state_approve_relabel_reject_undo_and_resume(self):
        def jpeg_bytes(color):
            buffer = BytesIO()
            Image.new("RGB", (32, 32), color=color).save(buffer, format="JPEG")
            return buffer.getvalue()

        candidate_columns = [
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
        expected_verified_columns = [
            "image_path",
            "label_idx",
            "label_slug",
            "source",
            "source_url",
            "license",
            "attribution",
            "verified_at",
        ]
        expected_rejected_columns = ["image_path", "reason", "rejected_at"]

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifest_dir = project_root / "data" / "manifests"
            image_root = project_root / "data" / "images" / "test_candidates"
            manifest_dir.mkdir(parents=True)

            candidates = []
            for index, insect_class in enumerate(CLASSES[:3]):
                image_path = (
                    image_root / insect_class.slug / f"candidate-{index}.jpg"
                )
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(
                    jpeg_bytes((40 + index * 50, 90 + index * 30, 140))
                )
                candidates.append(
                    {
                        "image_path": str(image_path.relative_to(project_root)),
                        "label_idx": str(insect_class.idx),
                        "label_slug": insect_class.slug,
                        "source": "personal" if index == 0 else "wikimedia",
                        "source_url": f"https://example.test/source-{index}",
                        "title": f"Candidate {index}",
                        "description": f"Description {index}",
                        "categories": f"Category {index}",
                        "license": "CC BY-SA 4.0",
                        "attribution": f"Author {index}",
                        "dhash": f"{index:016x}",
                    }
                )

            candidates_path = manifest_dir / "test_candidates.csv"
            with candidates_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=candidate_columns)
                writer.writeheader()
                writer.writerows(candidates)

            state = verify_ui.VerificationState(project_root)
            initial_status = state.get_status()
            self.assertEqual(initial_status["total_candidates"], 3)
            self.assertEqual(initial_status["reviewed_count"], 0)
            self.assertEqual(initial_status["remaining_count"], 3)
            self.assertEqual(initial_status["total_approved"], 0)
            self.assertEqual(
                initial_status["approved_counts"],
                {insect_class.slug: 0 for insect_class in CLASSES},
            )
            current = initial_status["current"]
            self.assertIsNotNone(current)
            for field in (
                "image_path",
                "label_idx",
                "label_slug",
                "display_name",
                "title",
                "description",
                "categories",
                "source",
                "license",
                "attribution",
                "image_url",
            ):
                with self.subTest(current_field=field):
                    self.assertIn(field, current)
            self.assertEqual(current["image_path"], candidates[0]["image_path"])
            self.assertEqual(current["label_idx"], CLASSES[0].idx)
            self.assertEqual(current["label_slug"], CLASSES[0].slug)
            self.assertEqual(current["display_name"], CLASSES[0].display_name)

            state.record_decision("approve")
            verified_path = manifest_dir / "test_verified.csv"

            def read_rows(path, expected_columns):
                with path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames, expected_columns)
                    return list(reader)

            verified_rows = read_rows(verified_path, expected_verified_columns)
            self.assertEqual(len(verified_rows), 1)
            self.assertEqual(verified_rows[0]["image_path"], candidates[0]["image_path"])
            self.assertEqual(verified_rows[0]["label_idx"], str(CLASSES[0].idx))
            self.assertEqual(verified_rows[0]["label_slug"], CLASSES[0].slug)
            for field in ("source", "source_url", "license", "attribution"):
                self.assertEqual(verified_rows[0][field], candidates[0][field])
            self.assertTrue(verified_rows[0]["verified_at"])
            datetime.fromisoformat(verified_rows[0]["verified_at"])

            relabeled_status = state.get_status()
            self.assertEqual(
                relabeled_status["current"]["image_path"], candidates[1]["image_path"]
            )
            state.record_decision("approve", label_idx=3)
            verified_rows = read_rows(verified_path, expected_verified_columns)
            self.assertEqual(len(verified_rows), 2)
            self.assertEqual(verified_rows[1]["image_path"], candidates[1]["image_path"])
            self.assertEqual(verified_rows[1]["label_idx"], "3")
            self.assertEqual(verified_rows[1]["label_slug"], CLASSES[3].slug)
            for field in ("source", "source_url", "license", "attribution"):
                self.assertEqual(verified_rows[1][field], candidates[1][field])
            approved_status = state.get_status()
            self.assertEqual(
                approved_status["approved_counts"][CLASSES[3].slug], 1
            )
            self.assertEqual(
                approved_status["approved_counts"][CLASSES[1].slug], 0
            )

            current = state.get_status()["current"]
            self.assertEqual(current["image_path"], candidates[2]["image_path"])
            rejected_path = manifest_dir / "test_rejected.csv"

            def decision_files_snapshot():
                return {
                    path.name: (path.exists(), path.read_bytes() if path.exists() else None)
                    for path in (verified_path, rejected_path)
                }

            stale_status = state.get_status()
            stale_files = decision_files_snapshot()
            with self.assertRaises(ValueError):
                state.record_decision(
                    "approve", expected_image_path="wrong/path.jpg"
                )
            self.assertEqual(state.get_status(), stale_status)
            self.assertEqual(decision_files_snapshot(), stale_files)

            state.record_decision("reject", reason="pinned specimen")
            rejected_rows = read_rows(rejected_path, expected_rejected_columns)
            self.assertEqual(len(rejected_rows), 1)
            self.assertEqual(rejected_rows[0]["image_path"], candidates[2]["image_path"])
            self.assertEqual(rejected_rows[0]["reason"], "pinned specimen")
            self.assertTrue(rejected_rows[0]["rejected_at"])
            datetime.fromisoformat(rejected_rows[0]["rejected_at"])

            # Reopen from persisted decisions while approvals and rejection
            # coexist. The newest timestamp is the rejection, so undo restores
            # that candidate even though the original process is gone.
            restart_root = project_root / "restart"
            restart_manifest_dir = restart_root / "data" / "manifests"
            restart_image_root = restart_root / "data" / "images" / "test_candidates"
            restart_manifest_dir.mkdir(parents=True)
            restart_candidates = []
            for index, insect_class in enumerate(CLASSES[:4]):
                image_path = restart_image_root / insect_class.slug / f"candidate-{index}.jpg"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(jpeg_bytes((30 + 40 * index, 80 + 20 * index, 150)))
                restart_candidates.append(
                    {
                        "image_path": str(image_path.relative_to(restart_root)),
                        "label_idx": str(insect_class.idx),
                        "label_slug": insect_class.slug,
                        "source": "wikimedia",
                        "source_url": f"https://example.test/restart-{index}",
                        "title": f"Restart candidate {index}",
                        "description": f"Restart description {index}",
                        "categories": f"Restart category {index}",
                        "license": "CC BY-SA 4.0",
                        "attribution": f"Restart author {index}",
                        "dhash": f"{index:016x}",
                    }
                )
            with (restart_manifest_dir / "test_candidates.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=candidate_columns)
                writer.writeheader()
                writer.writerows(restart_candidates)
            restart_verified_rows = [
                {
                    "image_path": restart_candidates[index]["image_path"],
                    "label_idx": restart_candidates[index]["label_idx"],
                    "label_slug": restart_candidates[index]["label_slug"],
                    "source": restart_candidates[index]["source"],
                    "source_url": restart_candidates[index]["source_url"],
                    "license": restart_candidates[index]["license"],
                    "attribution": restart_candidates[index]["attribution"],
                    "verified_at": timestamp,
                }
                for index, timestamp in (
                    (0, "2025-01-01T00:00:00"),
                    (2, "2025-01-03T00:00:00"),
                )
            ]
            with (restart_manifest_dir / "test_verified.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=expected_verified_columns)
                writer.writeheader()
                writer.writerows(restart_verified_rows)
            restart_rejected_path = restart_manifest_dir / "test_rejected.csv"
            with restart_rejected_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=expected_rejected_columns)
                writer.writeheader()
                writer.writerow(
                    {
                        "image_path": restart_candidates[1]["image_path"],
                        "reason": "pinned specimen",
                        "rejected_at": "2025-01-02T00:00:00",
                    }
                )

            restarted_with_pending = verify_ui.VerificationState(restart_root)
            restart_status = restarted_with_pending.get_status()
            self.assertEqual(restart_status["reviewed_count"], 3)
            self.assertEqual(restart_status["remaining_count"], 1)
            self.assertEqual(restart_status["total_approved"], 2)
            self.assertTrue(restart_status["can_undo"])
            self.assertEqual(
                restart_status["current"]["image_path"],
                restart_candidates[3]["image_path"],
            )
            restarted_with_pending.record_decision("undo")
            remaining_restart_verified = read_rows(
                restart_manifest_dir / "test_verified.csv",
                expected_verified_columns,
            )
            self.assertEqual(len(remaining_restart_verified), 1)
            self.assertEqual(
                remaining_restart_verified[0]["image_path"],
                restart_candidates[0]["image_path"],
            )
            self.assertEqual(
                restarted_with_pending.get_status()["current"]["image_path"],
                restart_candidates[2]["image_path"],
            )
            restarted_with_pending.record_decision("undo")
            self.assertEqual(
                read_rows(restart_manifest_dir / "test_verified.csv", expected_verified_columns),
                remaining_restart_verified,
            )
            self.assertEqual(
                read_rows(restart_rejected_path, expected_rejected_columns), []
            )
            self.assertEqual(
                restarted_with_pending.get_status()["current"]["image_path"],
                restart_candidates[1]["image_path"],
            )

            rejected_status = state.get_status()
            self.assertEqual(rejected_status["remaining_count"], 0)
            self.assertIsNone(rejected_status["current"])

            state.record_decision("undo")
            self.assertEqual(read_rows(rejected_path, expected_rejected_columns), [])
            self.assertEqual(
                read_rows(verified_path, expected_verified_columns), verified_rows
            )
            undo_reject_status = state.get_status()
            self.assertEqual(undo_reject_status["current"]["image_path"], candidates[2]["image_path"])

            state.record_decision("undo")
            remaining_verified_rows = read_rows(
                verified_path, expected_verified_columns
            )
            self.assertEqual(len(remaining_verified_rows), 1)
            self.assertEqual(
                remaining_verified_rows[0]["image_path"], candidates[0]["image_path"]
            )
            undo_approve_status = state.get_status()
            self.assertEqual(undo_approve_status["current"]["image_path"], candidates[1]["image_path"])

            resumed_state = verify_ui.VerificationState(project_root)
            resumed_status = resumed_state.get_status()
            self.assertEqual(resumed_status["reviewed_count"], 1)
            self.assertEqual(resumed_status["remaining_count"], 2)
            self.assertEqual(resumed_status["total_approved"], 1)
            self.assertEqual(
                resumed_status["current"]["image_path"], candidates[1]["image_path"]
            )

    def test_http_server_serves_ui_state_decisions_and_images(self):
        def jpeg_bytes(color):
            buffer = BytesIO()
            Image.new("RGB", (40, 30), color=color).save(buffer, format="JPEG")
            return buffer.getvalue()

        candidate_columns = [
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

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifest_dir = project_root / "data" / "manifests"
            image_dir = project_root / "data" / "images" / "test_candidates" / CLASSES[0].slug
            manifest_dir.mkdir(parents=True)
            image_dir.mkdir(parents=True)

            image_bytes = jpeg_bytes((45, 115, 185))
            candidate_image_path = image_dir / "candidate-0.jpg"
            candidate_image_path.write_bytes(image_bytes)
            candidates = [
                {
                    "image_path": str(candidate_image_path.relative_to(project_root)),
                    "label_idx": str(CLASSES[0].idx),
                    "label_slug": CLASSES[0].slug,
                    "source": "wikimedia",
                    "source_url": "https://commons.wikimedia.org/wiki/File:Candidate.jpg",
                    "title": "Candidate image",
                    "description": "A test insect",
                    "categories": "Test insects",
                    "license": "CC BY-SA 4.0",
                    "attribution": "Test photographer",
                    "dhash": "0000000000000000",
                },
                {
                    "image_path": str(
                        (image_dir / "candidate-1.jpg").relative_to(project_root)
                    ),
                    "label_idx": str(CLASSES[1].idx),
                    "label_slug": CLASSES[1].slug,
                    "source": "personal",
                    "source_url": "",
                    "title": "Second candidate",
                    "description": "Another test insect",
                    "categories": "Other test insects",
                    "license": "CC BY-SA 4.0",
                    "attribution": "Another photographer",
                    "dhash": "0000000000000001",
                },
            ]
            Image.new("RGB", (40, 30), color=(150, 100, 50)).save(
                image_dir / "candidate-1.jpg", format="JPEG"
            )
            with (manifest_dir / "test_candidates.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=candidate_columns)
                writer.writeheader()
                writer.writerows(candidates)

            server = verify_ui.create_server(project_root, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            host, port = server.server_address[:2]
            base_url = f"http://{host}:{port}"
            try:
                with urlopen(f"{base_url}/") as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn("text/html", response.headers.get("Content-Type", ""))
                    page = response.read().decode("utf-8")

                for shortcut in ('"KeyA"', '"a"', '"KeyR"', '"r"', '"KeyZ"', '"z"'):
                    with self.subTest(shortcut=shortcut):
                        self.assertIn(shortcut, page)
                for digit in "0123456789":
                    with self.subTest(relabel_digit=digit):
                        self.assertIn(digit, page)
                self.assertIn("/api/decision", page)
                self.assertIn("approve", page)
                self.assertIn("reject", page)
                self.assertIn("undo", page)
                self.assertIn("label_idx", page)
                self.assertIn("approved_counts", page)
                self.assertIn("event.repeat", page)
                self.assertIn("^https?:", page)
                self.assertIn("JSON.stringify", page)
                self.assertRegex(
                    page,
                    r"(?:body\.image_path\s*=|JSON\.stringify\(\s*\{[^}]*image_path)",
                )
                for insect_class in CLASSES:
                    with self.subTest(rendered_class=insect_class.slug):
                        self.assertIn(insect_class.display_name, page)

                with urlopen(f"{base_url}/api/state") as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn(
                        "application/json",
                        response.headers.get("Content-Type", ""),
                    )
                    initial_status = json.loads(response.read().decode("utf-8"))
                self.assertEqual(initial_status["total_candidates"], 2)
                self.assertEqual(initial_status["reviewed_count"], 0)
                self.assertEqual(initial_status["remaining_count"], 2)
                self.assertEqual(initial_status["total_approved"], 0)
                self.assertEqual(
                    initial_status["approved_counts"],
                    {insect_class.slug: 0 for insect_class in CLASSES},
                )
                current = initial_status["current"]
                self.assertEqual(current["image_path"], candidates[0]["image_path"])
                self.assertTrue(current["image_url"].startswith("/images/"))

                with urlopen(f"{base_url}{current['image_url']}") as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn(
                        "image/jpeg", response.headers.get("Content-Type", "")
                    )
                    self.assertEqual(response.read(), candidate_image_path.read_bytes())

                request = Request(
                    f"{base_url}/api/decision",
                    data=json.dumps(
                        {
                            "action": "approve",
                            "label_idx": 2,
                            "image_path": current["image_path"],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request) as response:
                    self.assertEqual(response.status, 200)
                    approved_status = json.loads(response.read().decode("utf-8"))
                self.assertEqual(approved_status["total_approved"], 1)
                self.assertEqual(
                    approved_status["approved_counts"][CLASSES[2].slug], 1
                )

                with urlopen(f"{base_url}/api/state") as response:
                    updated_status = json.loads(response.read().decode("utf-8"))
                self.assertEqual(updated_status["total_approved"], 1)
                self.assertEqual(
                    updated_status["current"]["image_path"], candidates[1]["image_path"]
                )

                verified_path = manifest_dir / "test_verified.csv"
                rejected_path = manifest_dir / "test_rejected.csv"

                def decision_file_bytes():
                    return {
                        path.name: path.read_bytes() if path.exists() else None
                        for path in (verified_path, rejected_path)
                    }

                before_missing_path_posts = decision_file_bytes()
                for payload in (
                    {"action": "approve"},
                    {"action": "reject", "image_path": None},
                    {"action": "approve", "image_path": "   "},
                ):
                    request = Request(
                        f"{base_url}/api/decision",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.subTest(missing_image_path_payload=payload):
                        try:
                            urlopen(request)
                        except HTTPError as error:
                            self.assertEqual(error.code, 400)
                            error.read()
                        else:
                            self.fail("Expected missing image_path to be rejected")
                        with urlopen(f"{base_url}/api/state") as response:
                            missing_path_status = json.loads(
                                response.read().decode("utf-8")
                            )
                        self.assertEqual(missing_path_status, updated_status)
                        self.assertEqual(
                            decision_file_bytes(), before_missing_path_posts
                        )

                stale_request = Request(
                    f"{base_url}/api/decision",
                    data=json.dumps(
                        {
                            "action": "approve",
                            "image_path": candidates[0]["image_path"],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urlopen(stale_request)
                except HTTPError as error:
                    self.assertEqual(error.code, 409)
                    stale_payload = json.loads(error.read().decode("utf-8"))
                else:
                    self.fail("Expected stale decision to be rejected")
                self.assertIn("state", stale_payload)
                self.assertEqual(stale_payload["state"]["total_approved"], 1)
                self.assertEqual(
                    stale_payload["state"]["current"]["image_path"],
                    candidates[1]["image_path"],
                )

                with urlopen(f"{base_url}/api/state") as response:
                    after_stale_status = json.loads(response.read().decode("utf-8"))
                self.assertEqual(after_stale_status["total_approved"], 1)
                self.assertEqual(
                    after_stale_status["current"]["image_path"],
                    candidates[1]["image_path"],
                )

                self.assertEqual(decision_file_bytes(), before_missing_path_posts)
                with verified_path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    verified_rows = list(reader)
                    self.assertEqual(
                        reader.fieldnames,
                        [
                            "image_path",
                            "label_idx",
                            "label_slug",
                            "source",
                            "source_url",
                            "license",
                            "attribution",
                            "verified_at",
                        ],
                    )
                self.assertEqual(len(verified_rows), 1)
                self.assertEqual(verified_rows[0]["label_idx"], "2")
                self.assertEqual(verified_rows[0]["label_slug"], CLASSES[2].slug)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


    def test_http_server_blocks_path_traversal_and_invalid_decisions(self):
        candidate_columns = [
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

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifest_dir = project_root / "data" / "manifests"
            image_dir = (
                project_root / "data" / "images" / "test_candidates" / CLASSES[0].slug
            )
            manifest_dir.mkdir(parents=True)
            image_dir.mkdir(parents=True)

            secret_path = project_root / "secret.txt"
            secret_path.write_text("TOP-SECRET-SENTINEL", encoding="utf-8")
            candidate_path = image_dir / "candidate.jpg"
            Image.new("RGB", (40, 30), color=(70, 120, 170)).save(
                candidate_path, format="JPEG"
            )
            candidate = {
                "image_path": str(candidate_path.relative_to(project_root)),
                "label_idx": str(CLASSES[0].idx),
                "label_slug": CLASSES[0].slug,
                "source": "wikimedia",
                "source_url": "https://example.test/source",
                "title": "Candidate",
                "description": "Test image",
                "categories": "Test category",
                "license": "CC BY-SA 4.0",
                "attribution": "Test author",
                "dhash": "0000000000000000",
            }
            candidates_path = manifest_dir / "test_candidates.csv"
            with candidates_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=candidate_columns)
                writer.writeheader()
                writer.writerow(candidate)

            server = verify_ui.create_server(project_root, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_address[1]
            try:
                traversal_paths = (
                    "/images/../../secret.txt",
                    "/images/%2e%2e/%2e%2e/secret.txt",
                    "/images/../manifests/test_candidates.csv",
                )
                for path in traversal_paths:
                    with self.subTest(path=path):
                        connection = http.client.HTTPConnection(
                            "127.0.0.1", port, timeout=5
                        )
                        try:
                            connection.request("GET", path)
                            response = connection.getresponse()
                            body = response.read().decode("utf-8", errors="replace")
                            self.assertIn(response.status, {403, 404})
                            self.assertNotIn("TOP-SECRET-SENTINEL", body)
                        finally:
                            connection.close()

                def get_state():
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", port, timeout=5
                    )
                    try:
                        connection.request("GET", "/api/state")
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        return json.loads(response.read().decode("utf-8"))
                    finally:
                        connection.close()

                def csv_snapshot():
                    return {
                        path.name: path.read_bytes()
                        for path in manifest_dir.glob("*.csv")
                    }

                initial_state = get_state()
                initial_csvs = csv_snapshot()
                invalid_requests = (
                    ("malformed JSON", b"{bad"),
                    ("unknown action", b'{"action":"delete"}'),
                    ("list action", b'{"action":[]}'),
                    ("object action", b'{"action":{"bad":1}}'),
                    (
                        "out-of-range relabel",
                        b'{"action":"approve","label_idx":99}',
                    ),
                    (
                        "non-integer relabel",
                        b'{"action":"approve","label_idx":"abc"}',
                    ),
                    ("undo with empty stack", b'{"action":"undo"}'),
                )
                for name, body in invalid_requests:
                    with self.subTest(invalid_request=name):
                        connection = http.client.HTTPConnection(
                            "127.0.0.1", port, timeout=5
                        )
                        try:
                            connection.request(
                                "POST",
                                "/api/decision",
                                body=body,
                                headers={"Content-Type": "application/json"},
                            )
                            response = connection.getresponse()
                            response.read()
                            self.assertEqual(response.status, 400)
                        finally:
                            connection.close()
                        self.assertEqual(get_state(), initial_state)
                        self.assertEqual(csv_snapshot(), initial_csvs)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


class TestFeatureExtraction(unittest.TestCase):
    def test_extract_color_features_shape_values_and_determinism(self):
        manifest_columns = ["image_path", "label_idx"]

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            image_dir = project_root / "data" / "images"
            manifest_dir = project_root / "data" / "manifests"
            image_dir.mkdir(parents=True)
            manifest_dir.mkdir(parents=True)

            red_path = image_dir / "pure-red.png"
            green_blue_path = image_dir / "green-top-blue-bottom.png"
            Image.new("RGB", (32, 32), color=(255, 0, 0)).save(red_path)
            split_image = Image.new("RGB", (32, 32))
            split_pixels = split_image.load()
            for y in range(32):
                for x in range(32):
                    split_pixels[x, y] = (0, 255, 0) if y < 16 else (0, 0, 255)
            split_image.save(green_blue_path)

            manifest_path = manifest_dir / "train.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=manifest_columns)
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "image_path": str(red_path.relative_to(project_root)),
                            "label_idx": 0,
                        },
                        {
                            "image_path": str(
                                green_blue_path.relative_to(project_root)
                            ),
                            "label_idx": 1,
                        },
                    )
                )

            features_array, labels, paths = features.extract_color_features(
                manifest_path, project_root=project_root
            )
            repeated_features, repeated_labels, repeated_paths = (
                features.extract_color_features(
                    manifest_path, project_root=project_root
                )
            )

            self.assertEqual(features_array.shape, (2, 240))
            self.assertEqual(features_array.dtype, np.float32)
            self.assertEqual(labels.tolist(), [0, 1])
            self.assertEqual(labels.dtype, np.int64)
            self.assertEqual(
                paths,
                [
                    str(red_path),
                    str(green_blue_path),
                ],
            )
            self.assertTrue(np.isfinite(features_array).all())
            for row in features_array:
                for start in (0, 16, 32):
                    self.assertAlmostEqual(
                        float(row[start : start + 16].sum()), 1.0, places=5
                    )
                self.assertAlmostEqual(float(row[:48].sum()), 3.0, places=5)

            self.assertEqual(float(features_array[0, 0]), 1.0)
            self.assertEqual(float(features_array[0, 31]), 1.0)
            self.assertEqual(float(features_array[0, 47]), 1.0)
            np.testing.assert_array_equal(
                features_array[0, 48:],
                np.array([1.0, 0.0, 0.0] * 64, dtype=np.float32),
            )

            green_blue_hue = features_array[1, :16]
            self.assertAlmostEqual(float(green_blue_hue[5]), 0.5, places=5)
            self.assertAlmostEqual(float(green_blue_hue[10]), 0.5, places=5)
            rgb_blocks = features_array[1, 48:].reshape(8, 8, 3)
            np.testing.assert_array_equal(
                rgb_blocks[:, :, 0], np.zeros((8, 8), dtype=np.float32)
            )
            np.testing.assert_array_equal(
                rgb_blocks[:3],
                np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (3, 8, 1)),
            )
            np.testing.assert_array_equal(
                rgb_blocks[5:],
                np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (3, 8, 1)),
            )
            self.assertTrue(np.all(rgb_blocks[3, :, 1] > 0.8))
            self.assertTrue(np.all(rgb_blocks[3, :, 2] < 0.2))
            self.assertTrue(np.all(rgb_blocks[4, :, 2] > 0.8))
            self.assertTrue(np.all(rgb_blocks[4, :, 1] < 0.2))

            np.testing.assert_array_equal(repeated_features, features_array)
            np.testing.assert_array_equal(repeated_labels, labels)
            self.assertEqual(repeated_paths, paths)

    def test_extract_cnn_embeddings_resnet50_and_efficientnet_shapes_and_cache(self):
        import torch
        from torch import nn

        class FakeResNet50(nn.Module):
            def __init__(self, batch_sizes):
                super().__init__()
                self.fc = nn.Linear(2048, 1000)
                self.batch_sizes = batch_sizes

            def forward(self, tensor_batch):
                self.assert_inference_ready(self, tensor_batch)
                feature_values = tensor_batch[:, 0, 0, 0]
                self.batch_sizes.append(tensor_batch.shape[0])
                features_batch = feature_values[:, None].expand(-1, 2048)
                return self.fc(features_batch)

            @staticmethod
            def assert_inference_ready(model, tensor_batch):
                if model.training:
                    raise AssertionError("Expected model in evaluation mode")
                if not torch.is_inference_mode_enabled():
                    raise AssertionError("Expected inference mode")

        class FakeEfficientNetB0(nn.Module):
            def __init__(self, batch_sizes):
                super().__init__()
                self.classifier = nn.Sequential(
                    nn.Dropout(0.2), nn.Linear(1280, 1000)
                )
                self.batch_sizes = batch_sizes

            def forward(self, tensor_batch):
                self.assert_inference_ready(self, tensor_batch)
                feature_values = tensor_batch[:, 0, 0, 0]
                self.batch_sizes.append(tensor_batch.shape[0])
                features_batch = feature_values[:, None].expand(-1, 1280)
                return self.classifier(features_batch)

            @staticmethod
            def assert_inference_ready(model, tensor_batch):
                if model.training:
                    raise AssertionError("Expected model in evaluation mode")
                if not torch.is_inference_mode_enabled():
                    raise AssertionError("Expected inference mode")

        class TransformSpy:
            def __init__(self, transform_calls):
                self.transform_calls = transform_calls

            def __call__(self, image):
                self.transform_calls.append(image.getpixel((0, 0))[0])
                tensor = torch.zeros((3, 16, 16), dtype=torch.float32)
                tensor[0].fill_(image.getpixel((0, 0))[0] / 255.0)
                return tensor

        class FakeWeights:
            def __init__(self, transform):
                self._transform = transform

            def transforms(self):
                return self._transform

        class FakeWeightsEnum:
            def __init__(self, transform):
                self.DEFAULT = FakeWeights(transform)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            image_dir = project_root / "data" / "images" / "val"
            manifest_dir = project_root / "data" / "manifests"
            image_dir.mkdir(parents=True)
            manifest_dir.mkdir(parents=True)

            intensities = (20, 60, 100, 140, 180)
            labels_expected = [0, 3, 1, 9, 4]
            image_paths = []
            rows = []
            for index, (intensity, label_idx) in enumerate(
                zip(intensities, labels_expected)
            ):
                image_path = image_dir / f"image-{index}.png"
                Image.new("RGB", (20, 20), color=(intensity, index * 10, 255 - index)).save(
                    image_path
                )
                image_paths.append(str(image_path))
                rows.append(
                    {
                        "image_path": str(image_path.relative_to(project_root)),
                        "label_idx": label_idx,
                    }
                )

            manifest_path = manifest_dir / "val.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_path", "label_idx"])
                writer.writeheader()
                writer.writerows(rows)

            resnet_batches = []
            resnet_transform_calls = []
            resnet_transform = TransformSpy(resnet_transform_calls)
            resnet_weights = FakeWeightsEnum(resnet_transform)

            def make_resnet50(*args, **kwargs):
                return FakeResNet50(resnet_batches)

            with (
                patch.object(features, "resnet50", side_effect=make_resnet50),
                patch.object(features, "ResNet50_Weights", resnet_weights),
            ):
                resnet_embeddings, resnet_labels, resnet_paths = (
                    features.extract_cnn_embeddings(
                        manifest_path,
                        "resnet50",
                        project_root=project_root,
                        batch_size=2,
                        num_workers=0,
                    )
                )

            self.assertEqual(resnet_batches, [2, 2, 1])
            self.assertEqual(len(resnet_transform_calls), 5)
            self.assertEqual(resnet_embeddings.shape, (5, 2048))
            self.assertEqual(resnet_embeddings.dtype, np.float32)
            self.assertTrue(np.isfinite(resnet_embeddings).all())
            self.assertEqual(resnet_labels.tolist(), labels_expected)
            self.assertEqual(resnet_paths, image_paths)
            encoded_values = resnet_embeddings[:, 0]
            expected_values = np.array(intensities, dtype=np.float32) / 255.0
            np.testing.assert_allclose(encoded_values, expected_values, rtol=0, atol=1e-7)
            self.assertTrue(np.all(np.diff(encoded_values) > 0))

            efficientnet_batches = []
            efficientnet_transform_calls = []
            efficientnet_transform = TransformSpy(efficientnet_transform_calls)
            efficientnet_weights = FakeWeightsEnum(efficientnet_transform)

            def make_efficientnet(*args, **kwargs):
                return FakeEfficientNetB0(efficientnet_batches)

            npz_path = project_root / "artifacts" / "efficientnet-val.npz"
            with (
                patch.object(
                    features,
                    "efficientnet_b0",
                    side_effect=make_efficientnet,
                ),
                patch.object(
                    features,
                    "EfficientNet_B0_Weights",
                    efficientnet_weights,
                ),
            ):
                efficientnet_embeddings, efficientnet_labels, efficientnet_paths = (
                    features.extract_cnn_embeddings(
                        manifest_path,
                        "efficientnet_b0",
                        project_root=project_root,
                        output_path=npz_path,
                        batch_size=2,
                        num_workers=0,
                    )
                )

            self.assertEqual(efficientnet_batches, [2, 2, 1])
            self.assertEqual(len(efficientnet_transform_calls), 5)
            self.assertEqual(efficientnet_embeddings.shape, (5, 1280))
            self.assertEqual(efficientnet_embeddings.dtype, np.float32)
            self.assertTrue(np.isfinite(efficientnet_embeddings).all())
            self.assertEqual(efficientnet_labels.tolist(), labels_expected)
            self.assertEqual(efficientnet_paths, image_paths)
            self.assertTrue(np.all(np.diff(efficientnet_embeddings[:, 0]) > 0))
            self.assertTrue(npz_path.is_file())
            with np.load(npz_path) as cache:
                self.assertEqual(
                    set(cache.files), {"embeddings", "labels", "paths"}
                )
                np.testing.assert_array_equal(cache["embeddings"], efficientnet_embeddings)
                np.testing.assert_array_equal(cache["labels"], efficientnet_labels)
                np.testing.assert_array_equal(cache["paths"], efficientnet_paths)

    def test_cache_split_features_and_invalid_inputs(self):
        manifest_columns = ["image_path", "label_idx"]

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifest_dir = project_root / "data" / "manifests"
            image_dir = project_root / "data" / "images"
            manifest_dir.mkdir(parents=True)
            image_dir.mkdir(parents=True)

            split_manifests = {
                "train": "train.csv",
                "val": "val.csv",
                "test": "test_verified.csv",
            }
            for split, filename in split_manifests.items():
                image_path = image_dir / f"{split}.jpg"
                Image.new("RGB", (24, 24), color=(30, 60, 90)).save(
                    image_path, format="JPEG"
                )
                with (manifest_dir / filename).open(
                    "w", newline="", encoding="utf-8"
                ) as handle:
                    writer = csv.DictWriter(handle, fieldnames=manifest_columns)
                    writer.writeheader()
                    writer.writerow(
                        {
                            "image_path": str(image_path.relative_to(project_root)),
                            "label_idx": 2,
                        }
                    )

            embeddings_dir = project_root / "artifacts" / "embeddings"
            embeddings_dir.mkdir(parents=True)
            train_cache = embeddings_dir / "color_train.npz"
            sentinel_embeddings = np.full((1, 240), 9.25, dtype=np.float32)
            sentinel_labels = np.array([7], dtype=np.int64)
            sentinel_paths = np.array(["sentinel.jpg"])
            np.savez_compressed(
                train_cache,
                embeddings=sentinel_embeddings,
                labels=sentinel_labels,
                paths=sentinel_paths,
            )

            with patch.object(
                features,
                "extract_color_features",
                side_effect=AssertionError("should not recompute on cache hit"),
            ) as extract_color:
                cached_paths = features.cache_split_features(
                    project_root, "train", backbones=("color",), force=False
                )
            self.assertEqual(
                cached_paths,
                {"color": project_root / "artifacts" / "embeddings" / "color_train.npz"},
            )
            extract_color.assert_not_called()
            with np.load(train_cache) as cache:
                np.testing.assert_array_equal(cache["embeddings"], sentinel_embeddings)
                np.testing.assert_array_equal(cache["labels"], sentinel_labels)
                np.testing.assert_array_equal(cache["paths"], sentinel_paths)

            refreshed_embeddings = np.full((1, 240), -1.5, dtype=np.float32)
            refreshed_labels = np.array([2], dtype=np.int64)
            refreshed_paths = np.array([str(image_dir / "train.jpg")])
            with patch.object(
                features,
                "extract_color_features",
                return_value=(
                    refreshed_embeddings,
                    refreshed_labels,
                    refreshed_paths,
                ),
            ) as extract_color:
                forced_paths = features.cache_split_features(
                    project_root, "train", backbones=("color",), force=True
                )
            extract_color.assert_called_once()
            self.assertEqual(forced_paths["color"], train_cache)
            with np.load(train_cache) as cache:
                np.testing.assert_array_equal(cache["embeddings"], refreshed_embeddings)
                np.testing.assert_array_equal(cache["labels"], refreshed_labels)
                np.testing.assert_array_equal(cache["paths"], refreshed_paths)
                self.assertFalse(np.all(cache["embeddings"] == 9.25))

            cnn_embeddings = np.arange(4, dtype=np.float32).reshape(1, 4)
            cnn_labels = np.array([2], dtype=np.int64)
            expected_manifest_paths = {
                "resnet50": manifest_dir / "val.csv",
                "efficientnet_b0": manifest_dir / "test_verified.csv",
            }

            def mocked_extract_cnn(manifest_path, backbone_name, **kwargs):
                self.assertEqual(
                    Path(manifest_path), expected_manifest_paths[backbone_name]
                )
                return cnn_embeddings, cnn_labels, np.array(["mock-image.jpg"])

            with patch.object(
                features,
                "extract_cnn_embeddings",
                side_effect=mocked_extract_cnn,
            ) as extract_cnn:
                val_paths = features.cache_split_features(
                    project_root, "val", backbones=("resnet50",)
                )
                test_paths = features.cache_split_features(
                    project_root, "test", backbones=("efficientnet_b0",)
                )
            self.assertEqual(extract_cnn.call_count, 2)
            expected_val_cache = embeddings_dir / "resnet50_val.npz"
            expected_test_cache = embeddings_dir / "efficientnet_b0_test.npz"
            self.assertEqual(val_paths["resnet50"], expected_val_cache)
            self.assertEqual(test_paths["efficientnet_b0"], expected_test_cache)
            self.assertTrue(expected_val_cache.is_file())
            self.assertTrue(expected_test_cache.is_file())

            with self.assertRaises(ValueError):
                features.cache_split_features(
                    project_root, "train", backbones=("vgg16",), force=True
                )
            with self.assertRaises(ValueError):
                features.cache_split_features(
                    project_root, "dev", backbones=("color",), force=True
                )

            empty_manifest = manifest_dir / "empty.csv"
            with empty_manifest.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(manifest_columns)
            with self.assertRaises(ValueError):
                features.extract_color_features(
                    empty_manifest, project_root=project_root
                )

            with self.assertRaises(FileNotFoundError):
                features.cache_split_features(
                    project_root / "missing-project",
                    "train",
                    backbones=("color",),
                    force=True,
                )


class TestBaselineTraining(unittest.TestCase):
    def test_l2_normalize_and_scaler_train_only_no_leakage(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler

        vectors = np.array(
            [
                [3.0, 4.0, 0.0],
                [0.0, 0.0, 0.0],
                [-5.0, 0.0, 12.0],
            ],
            dtype=np.float64,
        )
        normalized_vectors = train_baselines.l2_normalize(vectors)
        self.assertTrue(np.isfinite(normalized_vectors).all())
        for row_idx in (0, 2):
            self.assertAlmostEqual(
                float(np.linalg.norm(normalized_vectors[row_idx])), 1.0, places=7
            )
        np.testing.assert_array_equal(normalized_vectors[1], np.zeros(3))

        x_train = np.array(
            [
                [0.0, 1.0],
                [1.0, 2.0],
                [2.0, 3.0],
                [3.0, 4.0],
                [4.0, 5.0],
                [5.0, 6.0],
            ],
            dtype=np.float64,
        )
        y_train = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        x_val = np.array([[5000.0, 10000.0], [5500.0, 12000.0]])
        y_val = np.array([0, 1], dtype=np.int64)

        color_bundle = train_baselines.sweep_knn_color(
            x_train,
            y_train,
            x_val,
            y_val,
            ks=(1, 3),
            weights=("uniform",),
        )
        expected_train_scaler = StandardScaler().fit(x_train)
        np.testing.assert_allclose(
            color_bundle["scaler"].mean_, expected_train_scaler.mean_
        )
        np.testing.assert_allclose(
            color_bundle["scaler"].scale_, expected_train_scaler.scale_
        )
        self.assertFalse(color_bundle["normalize"])

        cosine_x_train = np.array(
            [
                [3.0, 4.0],
                [12.0, 16.0],
                [0.0, 0.0],
                [-5.0, 0.0],
                [-15.0, 0.0],
            ],
            dtype=np.float64,
        )
        cosine_y_train = np.array([0, 0, 1, 1, 1], dtype=np.int64)
        cosine_x_val = np.array([[20.0, 0.0], [0.0, 25.0]], dtype=np.float64)
        cosine_y_val = np.array([0, 1], dtype=np.int64)
        cosine_bundle = train_baselines.sweep_knn_cosine(
            cosine_x_train,
            cosine_y_train,
            cosine_x_val,
            cosine_y_val,
            ks=(1, 3),
            weights=("uniform",),
        )
        self.assertTrue(cosine_bundle["normalize"])
        self.assertIsNone(cosine_bundle["scaler"])
        self.assertIsInstance(cosine_bundle["model"], KNeighborsClassifier)
        self.assertEqual(cosine_bundle["model"].metric, "cosine")
        cosine_fit_rows = cosine_bundle["model"]._fit_X
        nonzero_fit_rows = cosine_fit_rows[
            np.linalg.norm(cosine_fit_rows, axis=1) > 0
        ]
        np.testing.assert_allclose(
            np.linalg.norm(nonzero_fit_rows, axis=1), 1.0, atol=1e-7
        )

        linear_x_train = np.array(
            [
                [3.0, 4.0, 0.0],
                [12.0, 16.0, 0.0],
                [0.0, 0.0, 0.0],
                [-5.0, 0.0, 0.0],
                [-15.0, 0.0, 0.0],
                [0.0, 20.0, 0.0],
            ],
            dtype=np.float64,
        )
        linear_y_train = np.array([0, 0, 1, 1, 1, 2], dtype=np.int64)
        linear_x_val = np.array(
            [[20.0, 0.0, 0.0], [0.0, 25.0, 0.0], [-9.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        linear_y_val = np.array([0, 2, 1], dtype=np.int64)
        fit_inputs = []
        original_fit = LogisticRegression.fit

        def capture_fit(model, x_values, y_values, *args, **kwargs):
            fit_inputs.append(np.array(x_values, copy=True))
            return original_fit(model, x_values, y_values, *args, **kwargs)

        with patch.object(LogisticRegression, "fit", new=capture_fit):
            linear_bundle = train_baselines.sweep_linear_probe(
                linear_x_train,
                linear_y_train,
                linear_x_val,
                linear_y_val,
                backbone_name="resnet50",
                cs=(0.1, 1.0),
            )
        self.assertTrue(linear_bundle["normalize"])
        self.assertIsNone(linear_bundle["scaler"])
        self.assertIsInstance(linear_bundle["model"], LogisticRegression)
        self.assertTrue(fit_inputs)
        for fit_values in fit_inputs:
            nonzero_rows = fit_values[np.linalg.norm(fit_values, axis=1) > 0]
            np.testing.assert_allclose(
                np.linalg.norm(nonzero_rows, axis=1), 1.0, atol=1e-7
            )

    def test_sweeps_select_best_models_and_write_val_sweeps_csv(self):
        import joblib
        from sklearn.metrics import accuracy_score, f1_score

        rng = np.random.default_rng(123)
        embedding_dimensions = {
            "color": 240,
            "resnet50": 2048,
            "efficientnet_b0": 1280,
        }

        def make_split(
            backbone,
            prototypes,
            samples_per_class,
            *,
            corrupt_train=False,
            noise_basis=None,
        ):
            dimension = embedding_dimensions[backbone]
            self.assertEqual(prototypes.shape, (10, dimension))
            if backbone == "color":
                noise_scale = 2.0
            else:
                noise_scale = 0.05

            embeddings = []
            labels = []
            for class_idx in range(10):
                if backbone == "color":
                    noise = rng.normal(
                        scale=noise_scale,
                        size=(samples_per_class, dimension),
                    ).astype(np.float32)
                else:
                    noise = (
                        rng.normal(
                            scale=noise_scale,
                            size=(samples_per_class, 10),
                        ).astype(np.float32)
                        @ noise_basis.T
                    )
                class_features = (
                    prototypes[class_idx]
                    + noise
                )
                if corrupt_train:
                    class_features[:3] = prototypes[class_idx] + rng.normal(
                        scale=0.00001, size=(3, dimension)
                    ).astype(np.float32)
                embeddings.append(class_features)
                labels.extend([class_idx] * samples_per_class)
            embeddings = np.concatenate(embeddings).astype(np.float32)
            labels = np.asarray(labels, dtype=np.int64)

            if corrupt_train:
                # Put three incorrect labels per class nearest each prototype.
                # These local label outliers hurt 1-NN but have little impact
                # on larger neighborhoods and linear decision boundaries.
                for class_idx in range(10):
                    start = class_idx * samples_per_class
                    for offset in range(3):
                        labels[start + offset] = (class_idx + 1) % 10
            return embeddings, labels

        def write_cache(cache_path, embeddings, labels, split):
            paths = np.array(
                [f"data/images/{split}/sample-{index}.jpg" for index in range(len(labels))]
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path, embeddings=embeddings, labels=labels, paths=paths
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            embeddings_dir = project_root / "artifacts" / "embeddings"
            split_data = {}
            for backbone in embedding_dimensions:
                dimension = embedding_dimensions[backbone]
                noise_basis = None
                if backbone == "color":
                    prototypes = rng.normal(size=(10, dimension)).astype(np.float32)
                    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
                    prototypes *= 10.0
                else:
                    base = rng.normal(size=dimension).astype(np.float32)
                    base /= np.linalg.norm(base)
                    basis_candidates = rng.normal(size=(dimension, 10)).astype(
                        np.float32
                    )
                    basis_candidates -= np.outer(
                        base, base @ basis_candidates
                    ).astype(np.float32)
                    noise_basis, _ = np.linalg.qr(basis_candidates)
                    offset_scales = np.array(
                        [1.2, 0.25, 0.6, 0.7, 0.5, 0.8, 0.4, 0.65, 0.35, 0.75],
                        dtype=np.float32,
                    )
                    class_offsets = noise_basis.T[:10] * offset_scales[:, None]
                    prototypes = base[None, :] * 10.0 + class_offsets
                train_data = make_split(
                    backbone,
                    prototypes,
                    20,
                    corrupt_train=True,
                    noise_basis=noise_basis,
                )
                val_data = make_split(
                    backbone, prototypes, 6, noise_basis=noise_basis
                )
                split_data[(backbone, "train")] = train_data
                split_data[(backbone, "val")] = val_data
                write_cache(
                    embeddings_dir / f"{backbone}_train.npz",
                    *train_data,
                    "train",
                )
                write_cache(
                    embeddings_dir / f"{backbone}_val.npz",
                    *val_data,
                    "val",
                )

            summary = train_baselines.run_baseline_training(project_root)
            sweep_path = project_root / "artifacts" / "metrics" / "val_sweeps.csv"
            self.assertTrue(sweep_path.is_file())
            with sweep_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(
                    reader.fieldnames,
                    [
                        "model_name",
                        "backbone",
                        "hyperparams",
                        "val_top1_acc",
                        "val_macro_f1",
                        "is_best",
                    ],
                )
                sweep_rows = list(reader)

            model_names = (
                "knn_color",
                "knn_resnet50",
                "linear_probe_resnet50",
                "linear_probe_efficientnet_b0",
            )
            self.assertEqual(len(sweep_rows), 34)
            for model_name in model_names:
                with self.subTest(model_name=model_name):
                    model_rows = [
                        row
                        for row in sweep_rows
                        if row["model_name"] == model_name
                    ]
                    expected_count = 12 if model_name.startswith("knn_") else 5
                    self.assertEqual(len(model_rows), expected_count)
                    best_rows = [row for row in model_rows if row["is_best"] == "True"]
                    self.assertEqual(len(best_rows), 1)
                    best_row = best_rows[0]
                    max_metric = max(
                        (
                            float(row["val_macro_f1"]),
                            float(row["val_top1_acc"]),
                        )
                        for row in model_rows
                    )
                    self.assertEqual(
                        (
                            float(best_row["val_macro_f1"]),
                            float(best_row["val_top1_acc"]),
                        ),
                        max_metric,
                    )

                    output_path = (
                        project_root
                        / "artifacts"
                        / "checkpoints"
                        / f"{model_name}_outputs.npz"
                    )
                    self.assertTrue(output_path.is_file())
                    with np.load(output_path) as outputs:
                        y_true = outputs["y_true"]
                        y_pred = outputs["y_pred"]
                    recomputed_acc = accuracy_score(y_true, y_pred)
                    recomputed_f1 = f1_score(
                        y_true,
                        y_pred,
                        average="macro",
                        zero_division=0,
                    )
                    self.assertAlmostEqual(
                        float(best_row["val_top1_acc"]), recomputed_acc, places=12
                    )
                    self.assertAlmostEqual(
                        float(best_row["val_macro_f1"]), recomputed_f1, places=12
                    )

                    summary_model = summary["models"][model_name]
                    self.assertAlmostEqual(
                        float(summary_model["val_top1_acc"]), recomputed_acc, places=12
                    )
                    self.assertAlmostEqual(
                        float(summary_model["val_macro_f1"]), recomputed_f1, places=12
                    )

                    if model_name.startswith("knn_"):
                        self.assertEqual(
                            {
                                (
                                    row["hyperparams"].split(",")[0],
                                    row["hyperparams"].split(",")[-1],
                                )
                                for row in model_rows
                            },
                            {
                                (f"k={k}", f"weights={weights}")
                                for k in (1, 3, 5, 7, 11, 15)
                                for weights in ("uniform", "distance")
                            },
                        )
                        best_k = int(best_row["hyperparams"].split(",")[0].split("=")[1])
                        best_weights = best_row["hyperparams"].split(",")[-1].split("=")[1]
                        winning_bundle = joblib.load(
                            project_root
                            / "artifacts"
                            / "checkpoints"
                            / f"{model_name}.joblib"
                        )
                        self.assertEqual(winning_bundle["model"].n_neighbors, best_k)
                        self.assertEqual(winning_bundle["model"].weights, best_weights)
                        if model_name == "knn_resnet50":
                            self.assertEqual(winning_bundle["model"].metric, "cosine")
                        self.assertGreater(best_k, 1)
                        best_k1_metric = max(
                            (
                                float(row["val_macro_f1"]),
                                float(row["val_top1_acc"]),
                            )
                            for row in model_rows
                            if row["hyperparams"].startswith("k=1,")
                        )
                        best_k5plus_metric = max(
                            (
                                float(row["val_macro_f1"]),
                                float(row["val_top1_acc"]),
                            )
                            for row in model_rows
                            if int(row["hyperparams"].split(",")[0].split("=")[1]) >= 5
                        )
                        self.assertLess(best_k1_metric, best_k5plus_metric)
                    else:
                        best_c = float(best_row["hyperparams"].split("=")[-1])
                        winning_bundle = joblib.load(
                            project_root
                            / "artifacts"
                            / "checkpoints"
                            / f"{model_name}.joblib"
                        )
                        self.assertEqual(winning_bundle["model"].C, best_c)
                        self.assertEqual(winning_bundle["model"].max_iter, 1000)
                        self.assertEqual(
                            {
                                float(row["hyperparams"].split("=")[-1])
                                for row in model_rows
                            },
                            {0.01, 0.1, 1.0, 10.0, 100.0},
                        )
                        c_values = {
                            float(row["hyperparams"].split("=")[-1]): (
                                float(row["val_macro_f1"]),
                                float(row["val_top1_acc"]),
                            )
                            for row in model_rows
                        }
                        self.assertLess(c_values[0.01], max(c_values[c] for c in (1.0, 10.0, 100.0)))

            best_color = max(
                float(row["val_macro_f1"])
                for row in sweep_rows
                if row["model_name"] == "knn_color"
            )
            best_resnet = max(
                float(row["val_macro_f1"])
                for row in sweep_rows
                if row["model_name"] == "knn_resnet50"
            )
            self.assertGreater(best_resnet, best_color)

    def test_serialized_checkpoints_and_outputs_reload_cleanly(self):
        import joblib

        model_names = (
            "knn_color",
            "knn_resnet50",
            "linear_probe_resnet50",
            "linear_probe_efficientnet_b0",
        )
        dimensions = {"color": 240, "resnet50": 2048, "efficientnet_b0": 1280}
        rng = np.random.default_rng(991)

        def make_split(backbone, labels, prototypes, noise_scale):
            dimension = dimensions[backbone]
            feature_rows = []
            for label in labels:
                feature_rows.append(
                    prototypes[label]
                    + rng.normal(size=dimension).astype(np.float32) * noise_scale
                )
            return np.asarray(feature_rows, dtype=np.float32), np.asarray(
                labels, dtype=np.int64
            )

        def write_cache(path, embeddings, labels, split):
            path.parent.mkdir(parents=True, exist_ok=True)
            paths = np.array(
                [f"data/images/{split}/sample-{index}.jpg" for index in range(len(labels))]
            )
            np.savez_compressed(
                path, embeddings=embeddings, labels=labels, paths=paths
            )
            return paths

        def expected_model_outputs(bundle, embeddings, *, linear):
            model = bundle["model"]
            scaler = bundle["scaler"]
            model_input = scaler.transform(embeddings) if scaler is not None else embeddings
            if bundle["normalize"]:
                model_input = train_baselines.l2_normalize(model_input)

            raw_probabilities = model.predict_proba(model_input)
            probabilities = np.zeros((len(embeddings), 10), dtype=np.float64)
            probabilities[:, np.asarray(model.classes_, dtype=np.int64)] = raw_probabilities

            if linear:
                raw_logits = np.asarray(model.decision_function(model_input))
                logits = np.full(
                    (len(embeddings), 10),
                    train_baselines.ABSENT_CLASS_LOGIT,
                    dtype=np.float64,
                )
                if raw_logits.ndim == 1:
                    classes = np.asarray(model.classes_, dtype=np.int64)
                    logits[:, classes[0]] = -raw_logits
                    logits[:, classes[1]] = raw_logits
                else:
                    logits[:, np.asarray(model.classes_, dtype=np.int64)] = raw_logits
            else:
                logits = np.log(np.clip(probabilities, 1e-12, 1.0))
            return probabilities, logits

        def assert_outputs_match_bundle(
            test_case, output_path, bundle_path, split, split_data
        ):
            bundle = joblib.load(bundle_path)
            with np.load(output_path) as outputs:
                for key in (f"{split}_logits", f"{split}_probs", f"{split}_labels", f"{split}_preds"):
                    test_case.assertIn(key, outputs.files)
                embeddings, labels = split_data
                probs, logits = expected_model_outputs(
                    bundle,
                    embeddings,
                    linear="linear_probe" in bundle_path.stem,
                )
                saved_probs = outputs[f"{split}_probs"]
                saved_logits = outputs[f"{split}_logits"]
                saved_labels = outputs[f"{split}_labels"]
                saved_preds = outputs[f"{split}_preds"]
                test_case.assertEqual(saved_probs.shape, (len(labels), 10))
                test_case.assertEqual(saved_logits.shape, (len(labels), 10))
                np.testing.assert_allclose(saved_probs, probs, rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(saved_logits, logits, rtol=1e-6, atol=1e-7)
                np.testing.assert_array_equal(saved_labels, labels)
                np.testing.assert_array_equal(saved_preds, np.argmax(probs, axis=1))
                np.testing.assert_allclose(saved_probs.sum(axis=1), 1.0, atol=1e-7)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            embeddings_dir = project_root / "artifacts" / "embeddings"
            train_labels = np.repeat(np.arange(10), 8)
            val_labels = np.repeat(np.arange(10), 3)
            test_labels = np.repeat(np.arange(10), 2)
            split_data = {}

            for backbone, dimension in dimensions.items():
                prototypes = np.zeros((10, dimension), dtype=np.float32)
                for class_idx in range(10):
                    prototypes[class_idx, class_idx] = 8.0
                train_data = make_split(backbone, train_labels, prototypes, 0.02)
                val_data = make_split(backbone, val_labels, prototypes, 0.02)
                test_data = make_split(backbone, test_labels, prototypes, 0.04)
                split_data[(backbone, "train")] = train_data
                split_data[(backbone, "val")] = val_data
                split_data[(backbone, "test")] = test_data
                for split, data in (
                    ("train", train_data),
                    ("val", val_data),
                    ("test", test_data),
                ):
                    write_cache(
                        embeddings_dir / f"{backbone}_{split}.npz",
                        data[0],
                        data[1],
                        split,
                    )

            train_baselines.run_baseline_training(project_root, include_test=False)
            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            for model_name in model_names:
                bundle_path = checkpoints_dir / f"{model_name}.joblib"
                output_path = checkpoints_dir / f"{model_name}_outputs.npz"
                self.assertTrue(bundle_path.is_file())
                self.assertTrue(output_path.is_file())
                with np.load(output_path) as outputs:
                    for key in ("val_logits", "val_probs", "val_labels", "val_preds"):
                        self.assertIn(key, outputs.files)
                    self.assertFalse(
                        any(key.startswith("test_") for key in outputs.files)
                    )
                backbone = (
                    "color"
                    if model_name == "knn_color"
                    else "resnet50"
                    if model_name in ("knn_resnet50", "linear_probe_resnet50")
                    else "efficientnet_b0"
                )
                assert_outputs_match_bundle(
                    self,
                    output_path,
                    bundle_path,
                    "val",
                    split_data[(backbone, "val")],
                )

            train_baselines.run_baseline_training(project_root, include_test=True)
            for model_name in model_names:
                bundle_path = checkpoints_dir / f"{model_name}.joblib"
                output_path = checkpoints_dir / f"{model_name}_outputs.npz"
                backbone = (
                    "color"
                    if model_name == "knn_color"
                    else "resnet50"
                    if model_name in ("knn_resnet50", "linear_probe_resnet50")
                    else "efficientnet_b0"
                )
                with np.load(output_path) as outputs:
                    for key in ("test_logits", "test_probs", "test_labels", "test_preds"):
                        self.assertIn(key, outputs.files)
                    self.assertEqual(len(outputs["test_labels"]), len(test_labels))
                    np.testing.assert_array_equal(
                        outputs["test_labels"], split_data[(backbone, "test")][1]
                    )
                self.assertNotEqual(len(test_labels), len(val_labels))
                assert_outputs_match_bundle(
                    self,
                    output_path,
                    bundle_path,
                    "test",
                    split_data[(backbone, "test")],
                )

        # A non-contiguous class subset must retain the full ten-column output
        # convention and place scores in their original class-index columns.
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            embeddings_dir = project_root / "artifacts" / "embeddings"
            present_classes = np.array([0, 2, 5, 9], dtype=np.int64)
            train_labels = np.repeat(present_classes, 6)
            val_labels = np.repeat(present_classes, 2)
            for backbone, dimension in dimensions.items():
                prototypes = np.zeros((10, dimension), dtype=np.float32)
                for class_idx in present_classes:
                    prototypes[class_idx, class_idx] = 8.0
                for split, labels, noise in (
                    ("train", train_labels, 0.02),
                    ("val", val_labels, 0.02),
                ):
                    data = make_split(backbone, labels, prototypes, noise)
                    write_cache(
                        embeddings_dir / f"{backbone}_{split}.npz",
                        data[0],
                        data[1],
                        split,
                    )

            train_baselines.run_baseline_training(project_root)
            absent_classes = [1, 3, 4, 6, 7, 8]
            for model_name in model_names:
                output_path = (
                    project_root
                    / "artifacts"
                    / "checkpoints"
                    / f"{model_name}_outputs.npz"
                )
                with np.load(output_path) as outputs:
                    probabilities = outputs["val_probs"]
                    logits = outputs["val_logits"]
                self.assertEqual(probabilities.shape, (len(val_labels), 10))
                self.assertEqual(logits.shape, (len(val_labels), 10))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-7)
                np.testing.assert_array_equal(
                    probabilities[:, absent_classes],
                    np.zeros((len(val_labels), len(absent_classes))),
                )
                expected_absent_logit = (
                    train_baselines.ABSENT_CLASS_LOGIT
                    if model_name.startswith("linear_probe_")
                    else float(np.log(1e-12))
                )
                np.testing.assert_allclose(
                    logits[:, absent_classes],
                    np.full(
                        (len(val_labels), len(absent_classes)),
                        expected_absent_logit,
                    ),
                    rtol=1e-12,
                    atol=1e-12,
                )
                self.assertTrue(
                    set(np.argmax(logits, axis=1).tolist()).issubset(
                        set(present_classes.tolist())
                    )
                )

        for missing_split in ("train", "val"):
            with tempfile.TemporaryDirectory() as temp_dir:
                project_root = Path(temp_dir)
                embeddings_dir = project_root / "artifacts" / "embeddings"
                existing_split = "val" if missing_split == "train" else "train"
                dimension = dimensions["color"]
                embeddings = np.ones((10, dimension), dtype=np.float32)
                labels = np.repeat(np.arange(10), 1).astype(np.int64)
                write_cache(
                    embeddings_dir / f"color_{existing_split}.npz",
                    embeddings,
                    labels,
                    existing_split,
                )
                with self.subTest(missing_required_split=missing_split):
                    with self.assertRaises(FileNotFoundError):
                        train_baselines.run_baseline_training(project_root)

    # Shared cache setup for focused malformed-cache and write-failure tests.
    def _write_baseline_training_fixture(self, project_root):
        dimensions = {"color": 240, "resnet50": 2048, "efficientnet_b0": 1280}
        embeddings_dir = project_root / "artifacts" / "embeddings"
        train_labels = np.repeat(np.arange(10, dtype=np.int64), 2)
        val_labels = np.arange(10, dtype=np.int64)

        def features_for(labels, dimension):
            embeddings = np.zeros((len(labels), dimension), dtype=np.float32)
            embeddings[np.arange(len(labels)), labels] = 8.0
            return embeddings

        for backbone, dimension in dimensions.items():
            for split, labels in (("train", train_labels), ("val", val_labels)):
                cache_path = embeddings_dir / f"{backbone}_{split}.npz"
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_path,
                    embeddings=features_for(labels, dimension),
                    labels=labels,
                    paths=np.asarray([f"{split}-{index}.jpg" for index in range(len(labels))]),
                )

    # Catches absent-class zero logits winning when all present scores are negative.
    def test_extract_logits_and_probs_does_not_select_absent_classes_for_negative_scores(self):
        from unittest.mock import Mock

        model = Mock()
        model.classes_ = np.array([2, 5, 9])
        model.predict_proba.return_value = np.array([[0.1, 0.7, 0.2]])
        model.decision_function.return_value = np.array([[-5.0, -1.0, -3.0]])

        logits, probs, _ = train_baselines.extract_logits_and_probs(
            model, np.zeros((1, 2)), is_linear=True
        )

        absent_classes = [0, 1, 3, 4, 6, 7, 8]
        np.testing.assert_array_equal(
            logits[:, absent_classes],
            np.full(
                (1, len(absent_classes)), train_baselines.ABSENT_CLASS_LOGIT
            ),
        )
        np.testing.assert_array_equal(
            probs[:, absent_classes], np.zeros((1, len(absent_classes)))
        )
        self.assertEqual(np.argmax(logits, axis=1).tolist(), [5])

    # Catches malformed cache contents accepted without a path-specific error.
    def test_malformed_embedding_caches_raise_value_error_with_cache_path(self):
        malformed_cases = (
            "missing_embeddings",
            "missing_labels",
            "truncated_archive",
            "non_numeric_embeddings",
            "non_numeric_labels",
            "malformed_embedding_dims",
            "malformed_label_dims",
            "row_count_mismatch",
            "non_finite_embedding",
            "fractional_label",
            "negative_label",
            "out_of_range_label",
        )
        for malformed_case in malformed_cases:
            with self.subTest(malformed_case=malformed_case):
                with tempfile.TemporaryDirectory() as temp_dir:
                    project_root = Path(temp_dir)
                    self._write_baseline_training_fixture(project_root)
                    cache_path = (
                        project_root
                        / "artifacts"
                        / "embeddings"
                        / "color_train.npz"
                    )
                    with np.load(cache_path) as cache:
                        embeddings = cache["embeddings"].copy()
                        labels = cache["labels"].copy()
                        paths = cache["paths"].copy()

                    if malformed_case == "truncated_archive":
                        raw = cache_path.read_bytes()
                        cache_path.write_bytes(
                            raw[: max(16, len(raw) // 2)]
                        )
                    elif malformed_case == "missing_embeddings":
                        np.savez_compressed(cache_path, labels=labels, paths=paths)
                    elif malformed_case == "missing_labels":
                        np.savez_compressed(
                            cache_path, embeddings=embeddings, paths=paths
                        )
                    elif malformed_case == "non_numeric_embeddings":
                        embeddings = np.full(
                            (len(labels), 240), "bad", dtype=str
                        )
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )
                    elif malformed_case == "non_numeric_labels":
                        labels = np.full(len(labels), "bad", dtype=str)
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )
                    elif malformed_case == "malformed_embedding_dims":
                        embeddings = np.ones((len(labels),), dtype=np.float32)
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )
                    elif malformed_case == "malformed_label_dims":
                        labels = labels[:, None]
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )
                    elif malformed_case == "row_count_mismatch":
                        labels = labels[:-1]
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )
                    elif malformed_case == "non_finite_embedding":
                        embeddings[0, 0] = np.nan
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )
                    elif malformed_case == "fractional_label":
                        labels = labels.astype(np.float64)
                        labels[0] = 1.5
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )
                    else:
                        labels = labels.copy()
                        labels[0] = -1 if malformed_case == "negative_label" else 10
                        np.savez_compressed(
                            cache_path,
                            embeddings=embeddings,
                            labels=labels,
                            paths=paths,
                        )

                    with self.assertRaises(ValueError) as ctx:
                        train_baselines.run_baseline_training(project_root)
                    self.assertIn(str(cache_path), str(ctx.exception))

    # Catches partial serialization overwriting a valid model or leaving temp files.
    def test_joblib_write_failure_preserves_existing_checkpoint(self):
        import joblib

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            self._write_baseline_training_fixture(project_root)
            train_baselines.run_baseline_training(project_root)

            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            checkpoint_path = checkpoints_dir / "knn_color.joblib"
            original_bytes = checkpoint_path.read_bytes()

            def write_partial_then_fail(_bundle, target_path):
                Path(target_path).write_bytes(b"partial checkpoint data")
                raise RuntimeError("disk full")

            with patch.object(joblib, "dump", side_effect=write_partial_then_fail):
                with self.assertRaisesRegex(RuntimeError, "disk full"):
                    train_baselines.run_baseline_training(project_root)

            self.assertEqual(checkpoint_path.read_bytes(), original_bytes)
            self.assertEqual(list(checkpoints_dir.glob("*.tmp")), [])

    # Catches partial serialization overwriting valid outputs or leaving temp files.
    def test_outputs_write_failure_preserves_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            self._write_baseline_training_fixture(project_root)
            train_baselines.run_baseline_training(project_root)

            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            output_path = checkpoints_dir / "knn_color_outputs.npz"
            original_bytes = output_path.read_bytes()

            def write_partial_then_fail(handle, **_arrays):
                handle.write(b"partial output data")
                raise RuntimeError("disk full")

            with patch("src.train_baselines.np.savez_compressed", side_effect=write_partial_then_fail):
                with self.assertRaisesRegex(RuntimeError, "disk full"):
                    train_baselines.run_baseline_training(project_root)

            self.assertEqual(output_path.read_bytes(), original_bytes)
            self.assertEqual(list(checkpoints_dir.glob("*.tmp")), [])


class TestFinetuneResNet50(unittest.TestCase):
    # Catches incorrect pretrained-weight loading, layer freezing, classifier
    # replacement, or discriminative optimizer groups and hyperparameters.
    def test_build_model_freezes_early_layers_and_configures_discriminative_optimizer(
        self,
    ):
        import torch
        from torch import nn

        class DummyComponent(nn.Module):
            def __init__(self, value):
                super().__init__()
                self.weight = nn.Parameter(torch.full((value,), float(value)))

        class DummyResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = DummyComponent(1)
                self.bn1 = DummyComponent(2)
                self.layer1 = DummyComponent(3)
                self.layer2 = DummyComponent(4)
                self.layer3 = DummyComponent(5)
                self.layer4 = DummyComponent(6)
                self.fc = nn.Linear(2048, 1000)

        captured_weights = []

        def make_resnet50(*, weights):
            captured_weights.append(weights)
            return DummyResNet()

        expected_weights = train_finetune.ResNet50_Weights.DEFAULT
        with patch.object(
            train_finetune, "resnet50", side_effect=make_resnet50
        ) as resnet50:
            model = train_finetune.build_resnet50_finetune_model(
                num_classes=10, pretrained=True
            )
            resnet50.assert_called_once_with(weights=expected_weights)

            resnet50.reset_mock()
            unpretrained_model = train_finetune.build_resnet50_finetune_model(
                num_classes=10, pretrained=False
            )
            resnet50.assert_called_once_with(weights=None)

        self.assertEqual(captured_weights, [expected_weights, None])
        self.assertIsInstance(unpretrained_model, nn.Module)

        for layer_name in ("conv1", "bn1", "layer1", "layer2", "layer3"):
            with self.subTest(frozen_layer=layer_name):
                parameters = list(getattr(model, layer_name).parameters())
                self.assertTrue(parameters)
                self.assertTrue(
                    all(parameter.requires_grad is False for parameter in parameters)
                )

        layer4_parameters = list(model.layer4.parameters())
        self.assertTrue(layer4_parameters)
        self.assertTrue(
            all(parameter.requires_grad is True for parameter in layer4_parameters)
        )

        self.assertIsInstance(model.fc, nn.Sequential)
        self.assertEqual(len(model.fc), 2)
        self.assertIsInstance(model.fc[0], nn.Dropout)
        self.assertEqual(model.fc[0].p, 0.2)
        self.assertIsInstance(model.fc[1], nn.Linear)
        self.assertEqual(model.fc[1].in_features, 2048)
        self.assertEqual(model.fc[1].out_features, 10)
        fc_parameters = list(model.fc.parameters())
        self.assertTrue(fc_parameters)
        self.assertTrue(
            all(parameter.requires_grad is True for parameter in fc_parameters)
        )

        optimizer, scheduler, criterion = train_finetune.build_optimizer(
            model, epochs=7
        )
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(len(optimizer.param_groups), 2)
        group0_parameters = {
            id(parameter) for parameter in optimizer.param_groups[0]["params"]
        }
        group1_parameters = {
            id(parameter) for parameter in optimizer.param_groups[1]["params"]
        }
        self.assertEqual(
            group0_parameters, {id(parameter) for parameter in model.layer4.parameters()}
        )
        self.assertEqual(
            group1_parameters, {id(parameter) for parameter in model.fc.parameters()}
        )
        self.assertTrue(group0_parameters.isdisjoint(group1_parameters))
        self.assertTrue(
            all(
                parameter.requires_grad
                for group in optimizer.param_groups
                for parameter in group["params"]
            )
        )
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-4)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 1e-2)
        self.assertEqual(optimizer.param_groups[1]["lr"], 1e-3)
        self.assertEqual(optimizer.param_groups[1]["weight_decay"], 1e-2)

        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        self.assertIs(scheduler.optimizer, optimizer)
        self.assertEqual(scheduler.T_max, 7)
        self.assertIsInstance(criterion, nn.CrossEntropyLoss)
        self.assertTrue(math.isclose(criterion.label_smoothing, 0.1))

    # Catches selecting the final epoch instead of the best validation tuple,
    # incorrect history/checkpoint outputs, frozen/trainable weight mistakes,
    # or enabling flip TTA when it does not improve macro F1.
    def test_train_finetune_selects_best_checkpoint_writes_history_and_gates_tta(
        self,
    ):
        import inspect
        import os
        import torch
        from torch import nn
        from torch.nn import functional as torch_functional
        from torchvision import transforms as vision_transforms
        from unittest.mock import Mock

        train_signature = inspect.signature(train_finetune.train_finetune)
        self.assertEqual(train_signature.parameters["epochs"].default, 7)
        self.assertEqual(train_signature.parameters["batch_size"].default, 32)
        self.assertEqual(train_signature.parameters["num_workers"].default, 8)

        expected_train_transform_types = (
            vision_transforms.RandomResizedCrop,
            vision_transforms.RandomHorizontalFlip,
            vision_transforms.ColorJitter,
        )
        train_transforms = train_finetune.get_train_transforms()
        self.assertIsInstance(train_transforms, vision_transforms.Compose)
        transform_indices = []
        for transform_type in expected_train_transform_types:
            matching_indices = [
                index
                for index, item in enumerate(train_transforms.transforms)
                if isinstance(item, transform_type)
            ]
            self.assertEqual(len(matching_indices), 1)
            transform_indices.append(matching_indices[0])
        self.assertEqual(transform_indices, sorted(transform_indices))
        random_crop = next(
            item
            for item in train_transforms.transforms
            if isinstance(item, vision_transforms.RandomResizedCrop)
        )
        self.assertEqual(tuple(random_crop.size), (224, 224))
        self.assertEqual(tuple(random_crop.scale), (0.6, 1.0))
        color_jitter = next(
            item
            for item in train_transforms.transforms
            if isinstance(item, vision_transforms.ColorJitter)
        )
        self.assertEqual(color_jitter.brightness, (0.8, 1.2))
        self.assertEqual(color_jitter.contrast, (0.8, 1.2))
        self.assertEqual(color_jitter.saturation, (0.8, 1.2))
        self.assertEqual(color_jitter.hue, (-0.05, 0.05))
        train_normalize = next(
            item
            for item in train_transforms.transforms
            if isinstance(item, vision_transforms.Normalize)
        )
        self.assertEqual(tuple(train_normalize.mean), (0.485, 0.456, 0.406))
        self.assertEqual(tuple(train_normalize.std), (0.229, 0.224, 0.225))

        eval_transforms = train_finetune.get_eval_transforms()
        expected_eval_transforms = (
            train_finetune.ResNet50_Weights.DEFAULT.transforms()
        )

        def as_tuple(value):
            if isinstance(value, (tuple, list)):
                return tuple(value)
            return (value,)

        for attribute in (
            "crop_size",
            "resize_size",
            "mean",
            "std",
            "interpolation",
            "antialias",
        ):
            if hasattr(expected_eval_transforms, attribute) and hasattr(eval_transforms, attribute):
                with self.subTest(eval_transform_attribute=attribute):
                    self.assertEqual(
                        as_tuple(getattr(eval_transforms, attribute)),
                        as_tuple(getattr(expected_eval_transforms, attribute)),
                    )

        def find_transform(transform, transform_type):
            if isinstance(transform, transform_type):
                return transform
            for child in getattr(transform, "transforms", ()):
                found = find_transform(child, transform_type)
                if found is not None:
                    return found
            return None

        if hasattr(expected_eval_transforms, "crop_size") and not hasattr(
            eval_transforms, "crop_size"
        ):
            crop = find_transform(eval_transforms, vision_transforms.CenterCrop)
            resize = find_transform(eval_transforms, vision_transforms.Resize)
            normalize = find_transform(eval_transforms, vision_transforms.Normalize)
            self.assertIsNotNone(crop)
            self.assertIsNotNone(resize)
            self.assertIsNotNone(normalize)
            self.assertEqual(
                as_tuple(crop.size),
                as_tuple(expected_eval_transforms.crop_size),
            )
            self.assertEqual(
                as_tuple(resize.size),
                as_tuple(expected_eval_transforms.resize_size),
            )
            self.assertEqual(
                tuple(normalize.mean), tuple(expected_eval_transforms.mean)
            )
            self.assertEqual(
                tuple(normalize.std), tuple(expected_eval_transforms.std)
            )

        class ScaleStage(nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.scale = nn.Parameter(torch.ones(channels))

            def forward(self, tensor):
                return tensor * self.scale.view(1, -1, 1, 1)

        class TinyResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 4, kernel_size=1, bias=False)
                self.bn1 = nn.BatchNorm2d(4)
                self.layer1 = ScaleStage(4)
                self.layer2 = ScaleStage(4)
                self.layer3 = ScaleStage(4)
                self.layer4 = nn.Linear(4, 2048)
                self.fc = nn.Linear(2048, 1000)
                self.register_buffer("_epoch_marker", torch.tensor(0, dtype=torch.int64))
                self.validation_state_snapshots = {}

            def forward(self, images):
                if not self.training:
                    epoch = int(self._epoch_marker.item())
                    if epoch >= 1 and epoch not in self.validation_state_snapshots:
                        self.validation_state_snapshots[epoch] = {
                            name: value.detach().clone()
                            for name, value in self.state_dict().items()
                        }
                    if epoch == 2:
                        # Labels are [0, 0, 0, 0, 1, 2]. This produces 3/6
                        # correct and macro-F1 0.6, above the 4/15 score of
                        # the all-class-0 predictions in epochs one and three.
                        predicted_classes = (0, 1, 1, 1, 1, 2)
                    else:
                        # This also makes two-view TTA no better than the
                        # selected single-view validation predictions.
                        predicted_classes = (0, 0, 0, 0, 0, 0)
                    logits = images.new_full((len(images), 10), -8.0)
                    for row in range(len(images)):
                        class_idx = predicted_classes[row % len(predicted_classes)]
                        logits[row, class_idx] = 8.0
                    return logits

                self._epoch_marker.add_(1)
                features = self.conv1(images)
                features = self.bn1(features)
                features = self.layer1(features)
                features = self.layer2(features)
                features = self.layer3(features)
                features = torch_functional.adaptive_avg_pool2d(
                    features, output_size=(1, 1)
                ).flatten(1)
                features = self.layer4(features)
                return self.fc(features)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            manifests_dir = project_root / "data" / "manifests"
            images_dir = project_root / "data" / "images"
            manifests_dir.mkdir(parents=True)

            def write_split(split, labels):
                split_dir = images_dir / split
                split_dir.mkdir(parents=True)
                rows = []
                for index, label_idx in enumerate(labels):
                    image_path = split_dir / f"{split}-{index}.jpg"
                    color = (
                        (35 + 31 * index) % 256,
                        (70 + 23 * label_idx) % 256,
                        (210 - 17 * index) % 256,
                    )
                    Image.new("RGB", (32, 32), color=color).save(
                        image_path, format="JPEG"
                    )
                    rows.append(
                        {
                            "image_path": str(image_path.relative_to(project_root)),
                            "label_idx": label_idx,
                            "label_slug": f"class_{label_idx}",
                        }
                    )

                manifest_path = manifests_dir / f"{split}.csv"
                with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(
                        handle, fieldnames=["image_path", "label_idx", "label_slug"]
                    )
                    writer.writeheader()
                    writer.writerows(rows)

            train_labels = (0, 0, 1, 1, 2, 2)
            val_labels = (0, 0, 0, 0, 1, 2)
            write_split("train", train_labels)
            write_split("val", val_labels)

            torch.manual_seed(41)
            np.random.seed(41)
            created_models = []

            def make_resnet50(*, weights):
                self.assertIsNone(weights)
                model = TinyResNet()
                created_models.append(model)
                return model

            real_build_optimizer = train_finetune.build_optimizer
            scheduler_step_spies = []
            initial_post_build_states = []

            def build_optimizer_with_step_spy(*args, **kwargs):
                initial_post_build_states.append(
                    {
                        name: value.detach().clone()
                        for name, value in args[0].state_dict().items()
                    }
                )
                optimizer, scheduler, criterion = real_build_optimizer(
                    *args, **kwargs
                )
                scheduler_step = Mock(wraps=scheduler.step)
                scheduler.step = scheduler_step
                scheduler_step_spies.append(scheduler_step)
                return optimizer, scheduler, criterion

            real_set_num_threads = torch.set_num_threads
            previous_thread_count = torch.get_num_threads()
            thread_counts = []

            def record_set_num_threads(thread_count):
                thread_counts.append(thread_count)
                return real_set_num_threads(thread_count)

            try:
                with (
                    patch.object(train_finetune, "resnet50", side_effect=make_resnet50),
                    patch.object(
                        train_finetune,
                        "build_optimizer",
                        side_effect=build_optimizer_with_step_spy,
                    ),
                    patch.object(
                        torch, "set_num_threads", side_effect=record_set_num_threads
                    ),
                ):
                    train_finetune.train_finetune(
                        project_root,
                        epochs=3,
                        batch_size=6,
                        num_workers=0,
                        pretrained=False,
                    )
            finally:
                real_set_num_threads(previous_thread_count)

            self.assertEqual(thread_counts, [min(24, os.cpu_count() or 24)])
            self.assertEqual(len(scheduler_step_spies), 1)
            self.assertEqual(scheduler_step_spies[0].call_count, 3)
            self.assertEqual(len(created_models), 1)
            model = created_models[0]
            self.assertEqual(set(model.validation_state_snapshots), {1, 2, 3})
            self.assertEqual(len(initial_post_build_states), 1)
            initial_post_build_state = initial_post_build_states[0]

            frozen_layers = ("conv1", "bn1", "layer1", "layer2", "layer3")
            for layer_name in frozen_layers:
                with self.subTest(frozen_layer=layer_name):
                    frozen_layer = getattr(model, layer_name)
                    for parameter_kind, named_values in (
                        ("parameter", frozen_layer.named_parameters()),
                        ("buffer", frozen_layer.named_buffers()),
                    ):
                        for name, value in named_values:
                            state_name = f"{layer_name}.{name}"
                            with self.subTest(
                                frozen_layer=layer_name,
                                parameter_kind=parameter_kind,
                                name=name,
                            ):
                                self.assertTrue(
                                    torch.equal(
                                        initial_post_build_state[state_name],
                                        value.detach(),
                                    )
                                )
                    frozen_layer_state = frozen_layer.state_dict()
                    self.assertTrue(frozen_layer_state)
                    for name, value in frozen_layer_state.items():
                        state_name = f"{layer_name}.{name}"
                        with self.subTest(
                            frozen_layer=layer_name,
                            state_value=name,
                        ):
                            self.assertTrue(
                                torch.equal(
                                    initial_post_build_state[state_name],
                                    value.detach(),
                                )
                            )

            for layer_name in ("layer4", "fc"):
                with self.subTest(updated_layer=layer_name):
                    self.assertTrue(
                        any(
                            not torch.equal(
                                initial_post_build_state[
                                    f"{layer_name}.{parameter_name}"
                                ],
                                parameter.detach(),
                            )
                            for parameter_name, parameter in getattr(
                                model, layer_name
                            ).named_parameters()
                        )
                    )

            history_path = (
                project_root / "artifacts" / "metrics" / "finetune_history.csv"
            )
            with history_path.open(newline="", encoding="utf-8") as handle:
                history_reader = csv.DictReader(handle)
                self.assertEqual(
                    history_reader.fieldnames,
                    [
                        "epoch",
                        "train_loss",
                        "val_top1_acc",
                        "val_macro_f1",
                        "epoch_seconds",
                        "is_best",
                    ],
                )
                history_rows = list(history_reader)
                self.assertEqual(len(history_rows), 3)
            self.assertEqual([row["epoch"] for row in history_rows], ["1", "2", "3"])
            best_rows = [row for row in history_rows if row["is_best"] == "True"]
            self.assertEqual([row["epoch"] for row in best_rows], ["2"])

            self.assertTrue(
                math.isclose(float(history_rows[0]["val_top1_acc"]), 4 / 6)
            )
            self.assertTrue(
                math.isclose(float(history_rows[2]["val_top1_acc"]), 4 / 6)
            )
            self.assertTrue(
                math.isclose(float(history_rows[1]["val_top1_acc"]), 3 / 6)
            )
            self.assertTrue(
                math.isclose(float(history_rows[0]["val_macro_f1"]), 4 / 15)
            )
            self.assertTrue(
                math.isclose(float(history_rows[2]["val_macro_f1"]), 4 / 15)
            )
            self.assertTrue(
                math.isclose(float(history_rows[1]["val_macro_f1"]), 0.6)
            )
            self.assertGreater(
                float(history_rows[1]["val_macro_f1"]),
                float(history_rows[0]["val_macro_f1"]),
            )
            self.assertGreater(
                float(history_rows[1]["val_macro_f1"]),
                float(history_rows[2]["val_macro_f1"]),
            )
            self.assertLess(
                float(history_rows[1]["val_top1_acc"]),
                float(history_rows[0]["val_top1_acc"]),
            )

            checkpoint_path = (
                project_root
                / "artifacts"
                / "checkpoints"
                / "resnet50_finetuned.pt"
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            self.assertEqual(checkpoint["best_epoch"], 2)
            epoch_two_state = model.validation_state_snapshots[2]
            self.assertEqual(
                set(checkpoint["model_state_dict"]), set(epoch_two_state)
            )
            for name, expected_value in epoch_two_state.items():
                with self.subTest(checkpoint_parameter=name):
                    self.assertTrue(
                        torch.equal(checkpoint["model_state_dict"][name], expected_value)
                    )
            self.assertFalse(
                all(
                    torch.equal(
                        checkpoint["model_state_dict"][name],
                        model.validation_state_snapshots[3][name],
                    )
                    for name in checkpoint["model_state_dict"]
                )
            )

            logits_path = (
                project_root / "artifacts" / "metrics" / "finetuned_logits.npz"
            )
            with np.load(logits_path) as outputs:
                self.assertFalse(bool(outputs["use_tta"].item()))

    # Catches malformed validation logits output, test-data leakage when the
    # test gate is closed, incorrect evaluation mode, or missing-input handling.
    def test_finetuned_logits_npz_and_eval_only_include_test_gating(self):
        import inspect
        import torch
        from torch import nn
        from sklearn.metrics import f1_score

        self.assertIs(
            inspect.signature(
                train_finetune.evaluate_finetuned_checkpoint
            ).parameters["include_test"].default,
            False,
        )

        class AsymmetricResNet(nn.Module):
            def __init__(self, *, single_view_errors):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 4, kernel_size=1, bias=False)
                self.bn1 = nn.BatchNorm2d(4)
                self.layer1 = nn.Identity()
                self.layer2 = nn.Identity()
                self.layer3 = nn.Identity()
                self.layer4 = nn.Linear(4, 2048)
                self.fc = nn.Linear(2048, 1000)
                self.register_buffer("_checkpoint_bias", torch.zeros(10))
                self.single_view_errors = single_view_errors
                self.forward_observations = []

            def forward(self, images):
                self.forward_observations.append(
                    (self.training, torch.is_inference_mode_enabled())
                )
                left_mean = images[:, 0, :, :112].mean(dim=(1, 2))
                right_mean = images[:, 0, :, 112:].mean(dim=(1, 2))
                delta = left_mean - right_mean
                if self.single_view_errors:
                    class_zero = 1.0 + delta
                    class_one = 0.5 - delta
                else:
                    class_zero = 5.0 + delta
                    class_one = -5.0 - delta
                classifier = self.fc[1] if isinstance(self.fc, nn.Sequential) else self.fc
                logits = images.new_zeros((len(images), 10))
                logits[:, 0] = class_zero
                logits[:, 1] = class_one
                logits = logits + 0.0 * (
                    classifier.weight.sum() + classifier.bias.sum()
                )
                return logits + self._checkpoint_bias.unsqueeze(0)

        probe_model = AsymmetricResNet(single_view_errors=True).eval()
        probe_images = torch.zeros((2, 3, 224, 224), dtype=torch.float32)
        probe_images[:, 0, :, :112] = 0.0
        probe_images[:, 0, :, 112:] = 1.0
        with torch.inference_mode():
            probe_single = train_finetune.compute_logits(
                probe_model, probe_images, use_tta=False
            )
            probe_original = probe_model(probe_images)
            probe_flipped = probe_model(torch.flip(probe_images, dims=[3]))
            probe_tta = train_finetune.compute_logits(
                probe_model, probe_images, use_tta=True
            )
        probe_single = torch.as_tensor(probe_single)
        probe_tta = torch.as_tensor(probe_tta)
        torch.testing.assert_close(probe_single, probe_original)
        self.assertFalse(torch.equal(probe_original, probe_flipped))
        torch.testing.assert_close(
            probe_tta, 0.5 * (probe_original + probe_flipped), rtol=0, atol=0
        )
        probability_average = 0.5 * (
            torch.softmax(probe_original, dim=1)
            + torch.softmax(probe_flipped, dim=1)
        )
        self.assertFalse(
            torch.allclose(torch.softmax(probe_tta, dim=1), probability_average)
        )

        expected_npz_keys = {
            "val_logits",
            "val_probs",
            "val_labels",
            "val_preds",
            "val_paths",
            "use_tta",
        }

        def image_array(image, transform):
            return transform(image.convert("RGB"))

        def expected_logits(model, project_root, manifest_name):
            manifest_path = project_root / "data" / "manifests" / manifest_name
            with manifest_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            transform = train_finetune.get_eval_transforms()
            tensors = []
            labels = []
            for row in rows:
                with Image.open(project_root / row["image_path"]) as image:
                    tensors.append(image_array(image, transform))
                labels.append(int(row["label_idx"]))
            batches = torch.stack(tensors)
            model.eval()
            with torch.inference_mode():
                original_logits = model(batches)
                flipped_logits = model(torch.flip(batches, dims=[3]))
            return original_logits.cpu().numpy(), flipped_logits.cpu().numpy(), np.asarray(labels)

        def write_split(project_root, split, records):
            manifest_path = project_root / "data" / "manifests" / f"{split}.csv"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for index, (label, orientation) in enumerate(records):
                image_path = (
                    project_root / "data" / "images" / split / f"{split}-{index}.jpg"
                )
                image_path.parent.mkdir(parents=True, exist_ok=True)
                left_value, right_value = (
                    (35, 220) if orientation == "left-low" else (220, 35)
                )
                image = Image.new("RGB", (224, 224))
                pixels = image.load()
                for y in range(224):
                    for x in range(224):
                        value = left_value if x < 112 else right_value
                        pixels[x, y] = (value, 90 + index, 180 - index)
                image.save(image_path, format="JPEG")
                rows.append(
                    {
                        "image_path": str(image_path.relative_to(project_root)),
                        "label_idx": label,
                        "label_slug": f"class_{label}",
                    }
                )

            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["image_path", "label_idx", "label_slug"]
                )
                writer.writeheader()
                writer.writerows(rows)
            return rows

        def probabilities_from_logits(logits):
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(shifted)
            return exp_logits / exp_logits.sum(axis=1, keepdims=True)

        def train_case(project_root, *, single_view_errors):
            write_split(
                project_root,
                "train",
                ((0, "left-low"), (1, "right-low"), (2, "left-low"), (0, "right-low")),
            )
            # Every validation label is class 0. The left-low pattern makes
            # single-view logits predict class 1 when that mode is enabled;
            # horizontal flip averaging cancels the asymmetry and predicts 0.
            write_split(
                project_root,
                "val",
                ((0, "left-low"), (0, "left-low"), (0, "left-low"), (0, "left-low")),
            )

            created_models = []

            def make_resnet50(*, weights):
                self.assertIsNone(weights)
                model = AsymmetricResNet(single_view_errors=single_view_errors)
                created_models.append(model)
                return model

            with patch.object(
                train_finetune, "resnet50", side_effect=make_resnet50
            ):
                train_finetune.train_finetune(
                    project_root,
                    epochs=1,
                    batch_size=2,
                    num_workers=0,
                    pretrained=False,
                    include_test=False,
                )
            self.assertTrue(created_models)
            return created_models

        def assert_saved_split(outputs, prefix, model, project_root, manifest_name, *, use_tta):
            original, flipped, expected_labels = expected_logits(
                model, project_root, manifest_name
            )
            expected = 0.5 * (original + flipped) if use_tta else original
            np.testing.assert_allclose(outputs[f"{prefix}_logits"], expected, rtol=0, atol=0)
            expected_probs = probabilities_from_logits(expected)
            np.testing.assert_allclose(
                outputs[f"{prefix}_probs"], expected_probs, rtol=1e-6, atol=1e-7
            )
            np.testing.assert_array_equal(outputs[f"{prefix}_labels"], expected_labels)
            np.testing.assert_array_equal(
                outputs[f"{prefix}_preds"], np.argmax(expected, axis=1)
            )
            with (project_root / "data" / "manifests" / manifest_name).open(
                newline="", encoding="utf-8"
            ) as handle:
                expected_paths = np.asarray(
                    [row["image_path"] for row in csv.DictReader(handle)]
                )
            np.testing.assert_array_equal(outputs[f"{prefix}_paths"], expected_paths)
            np.testing.assert_allclose(
                outputs[f"{prefix}_probs"].sum(axis=1),
                np.ones(len(expected_labels)),
                rtol=0,
                atol=1e-7,
            )
            return expected

        # TTA improves macro-F1. No test manifest exists during training, so
        # include_test=False must complete without accessing the test split.
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            case_a_models = train_case(project_root, single_view_errors=True)
            case_a_logits_path = (
                project_root / "artifacts" / "metrics" / "finetuned_logits.npz"
            )
            with np.load(case_a_logits_path) as outputs:
                self.assertTrue(expected_npz_keys.issubset(outputs.files))
                self.assertFalse(any(key.startswith("test_") for key in outputs.files))
                self.assertTrue(bool(outputs["use_tta"].item()))
                case_a_val_outputs = {
                    key: outputs[key].copy() for key in expected_npz_keys
                }
                case_a_val_logits = case_a_val_outputs["val_logits"]
                self.assertEqual(case_a_val_logits.shape, (4, 10))
                self.assertEqual(outputs["val_labels"].tolist(), [0, 0, 0, 0])
                self.assertEqual(outputs["val_preds"].tolist(), [0, 0, 0, 0])
                single_logits, flipped_logits, validation_labels = expected_logits(
                    case_a_models[0], project_root, "val.csv"
                )
                single_macro_f1 = f1_score(
                    validation_labels,
                    np.argmax(single_logits, axis=1),
                    average="macro",
                    labels=list(range(10)),
                    zero_division=0,
                )
                tta_macro_f1 = f1_score(
                    validation_labels,
                    np.argmax(0.5 * (single_logits + flipped_logits), axis=1),
                    average="macro",
                    labels=list(range(10)),
                    zero_division=0,
                )
                self.assertGreater(tta_macro_f1, single_macro_f1)
                assert_saved_split(
                    outputs,
                    "val",
                    case_a_models[0],
                    project_root,
                    "val.csv",
                    use_tta=True,
                )

            case_a_checkpoint_path = (
                project_root
                / "artifacts"
                / "checkpoints"
                / "resnet50_finetuned.pt"
            )
            case_a_checkpoint = torch.load(case_a_checkpoint_path, map_location="cpu")
            self.assertTrue(bool(case_a_checkpoint["use_tta"]))
            case_a_checkpoint_bias = torch.tensor(
                [0.31, -0.17, 0.09, -0.04, 0.02, 0.01, -0.03, 0.06, -0.08, 0.12],
                dtype=torch.float32,
            )
            case_a_checkpoint["model_state_dict"]["_checkpoint_bias"] = (
                case_a_checkpoint_bias
            )
            torch.save(case_a_checkpoint, case_a_checkpoint_path)

            reference_models = []

            def make_reference_backbone(*, weights):
                self.assertIsNone(weights)
                model = AsymmetricResNet(single_view_errors=True)
                reference_models.append(model)
                return model

            with patch.object(
                train_finetune,
                "resnet50",
                side_effect=make_reference_backbone,
            ):
                reference_model = train_finetune.build_resnet50_finetune_model(
                    num_classes=10, pretrained=False
                )
            self.assertTrue(
                torch.equal(
                    reference_model._checkpoint_bias,
                    torch.zeros(10, dtype=torch.float32),
                )
            )
            reference_model.load_state_dict(case_a_checkpoint["model_state_dict"])
            self.assertTrue(
                torch.equal(reference_model._checkpoint_bias, case_a_checkpoint_bias)
            )

            def evaluate_without_test(include_test_argument):
                loaded_models = []

                def make_evaluation_model(*, weights):
                    self.assertIsNone(weights)
                    model = AsymmetricResNet(single_view_errors=True)
                    loaded_models.append(model)
                    return model

                with patch.object(
                    train_finetune,
                    "resnet50",
                    side_effect=make_evaluation_model,
                ):
                    if include_test_argument is None:
                        train_finetune.evaluate_finetuned_checkpoint(
                            project_root, batch_size=2, num_workers=0
                        )
                    else:
                        train_finetune.evaluate_finetuned_checkpoint(
                            project_root,
                            batch_size=2,
                            num_workers=0,
                            include_test=include_test_argument,
                        )
                self.assertTrue(loaded_models)
                self.assertTrue(
                    torch.equal(
                        loaded_models[0]._checkpoint_bias, case_a_checkpoint_bias
                    )
                )

            self.assertFalse(
                (project_root / "data" / "manifests" / "test_verified.csv").exists()
            )
            evaluate_without_test(include_test_argument=None)
            with np.load(case_a_logits_path) as outputs:
                self.assertFalse(any(key.startswith("test_") for key in outputs.files))
                assert_saved_split(
                    outputs,
                    "val",
                    reference_model,
                    project_root,
                    "val.csv",
                    use_tta=True,
                )
            evaluate_without_test(include_test_argument=False)
            with np.load(case_a_logits_path) as outputs:
                self.assertFalse(any(key.startswith("test_") for key in outputs.files))
                self.assertFalse(
                    np.array_equal(outputs["val_logits"], case_a_val_logits)
                )
                assert_saved_split(
                    outputs,
                    "val",
                    reference_model,
                    project_root,
                    "val.csv",
                    use_tta=True,
                )
                case_a_val_outputs = {
                    key: outputs[key].copy() for key in expected_npz_keys
                }

            test_rows = write_split(
                project_root,
                "test_verified",
                ((2, "right-low"), (1, "left-low"), (0, "right-low")),
            )
            models_before_eval = len(case_a_models)
            with patch.object(
                train_finetune,
                "resnet50",
                side_effect=lambda *, weights: case_a_models.append(
                    AsymmetricResNet(single_view_errors=True)
                ) or case_a_models[-1],
            ):
                train_finetune.evaluate_finetuned_checkpoint(
                    project_root, batch_size=2, num_workers=0, include_test=True
                )
            self.assertGreater(len(case_a_models), models_before_eval)
            case_a_eval_model = case_a_models[-1]
            self.assertIs(case_a_eval_model.training, False)
            self.assertTrue(case_a_eval_model.forward_observations)
            self.assertTrue(
                all(
                    training is False and inference_mode is True
                    for training, inference_mode in case_a_eval_model.forward_observations
                )
            )
            with np.load(case_a_logits_path) as outputs:
                expected_test_keys = {
                    "test_logits",
                    "test_probs",
                    "test_labels",
                    "test_preds",
                    "test_paths",
                }
                self.assertTrue(
                    (expected_npz_keys | expected_test_keys).issubset(outputs.files)
                )
                for key, expected_value in case_a_val_outputs.items():
                    with self.subTest(preserved_validation_output=key):
                        np.testing.assert_array_equal(outputs[key], expected_value)
                self.assertEqual(outputs["test_logits"].shape, (len(test_rows), 10))
                self.assertNotEqual(len(test_rows), len(outputs["val_labels"]))
                assert_saved_split(
                    outputs,
                    "test",
                    reference_model,
                    project_root,
                    "test_verified.csv",
                    use_tta=True,
                )

        # With class-zero logits dominant for either view, TTA does not improve
        # validation macro-F1. Evaluation must then save single-view test logits.
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            case_b_models = train_case(project_root, single_view_errors=False)
            case_b_logits_path = (
                project_root / "artifacts" / "metrics" / "finetuned_logits.npz"
            )
            with np.load(case_b_logits_path) as outputs:
                self.assertTrue(expected_npz_keys.issubset(outputs.files))
                self.assertFalse(bool(outputs["use_tta"].item()))
                self.assertFalse(any(key.startswith("test_") for key in outputs.files))
                case_b_val_logits = outputs["val_logits"].copy()
                case_b_single, case_b_flipped, case_b_labels = expected_logits(
                    case_b_models[0], project_root, "val.csv"
                )
                single_f1 = f1_score(
                    case_b_labels,
                    np.argmax(case_b_single, axis=1),
                    average="macro",
                    labels=list(range(10)),
                    zero_division=0,
                )
                tta_f1 = f1_score(
                    case_b_labels,
                    np.argmax(0.5 * (case_b_single + case_b_flipped), axis=1),
                    average="macro",
                    labels=list(range(10)),
                    zero_division=0,
                )
                self.assertLessEqual(tta_f1, single_f1)
                self.assertEqual(case_b_val_logits.shape, (4, 10))

            case_b_checkpoint_path = (
                project_root
                / "artifacts"
                / "checkpoints"
                / "resnet50_finetuned.pt"
            )
            case_b_checkpoint = torch.load(case_b_checkpoint_path, map_location="cpu")
            self.assertFalse(bool(case_b_checkpoint["use_tta"]))
            write_split(
                project_root,
                "test_verified",
                ((0, "right-low"), (0, "left-low")),
            )
            with patch.object(
                train_finetune,
                "resnet50",
                side_effect=lambda *, weights: case_b_models.append(
                    AsymmetricResNet(single_view_errors=False)
                ) or case_b_models[-1],
            ):
                train_finetune.evaluate_finetuned_checkpoint(
                    project_root, batch_size=2, num_workers=0, include_test=True
                )
            case_b_eval_model = case_b_models[-1]
            with np.load(case_b_logits_path) as outputs:
                self.assertFalse(bool(outputs["use_tta"].item()))
                np.testing.assert_array_equal(outputs["val_logits"], case_b_val_logits)
                assert_saved_split(
                    outputs,
                    "test",
                    case_b_eval_model,
                    project_root,
                    "test_verified.csv",
                    use_tta=False,
                )

        # Missing training manifests and missing evaluation inputs must fail
        # before model construction or checkpoint loading.
        for missing_training_manifest in ("train.csv", "val.csv"):
            with tempfile.TemporaryDirectory() as temp_dir:
                project_root = Path(temp_dir)
                manifests_dir = project_root / "data" / "manifests"
                manifests_dir.mkdir(parents=True)
                present_manifest = "val.csv" if missing_training_manifest == "train.csv" else "train.csv"
                with (manifests_dir / present_manifest).open(
                    "w", newline="", encoding="utf-8"
                ) as handle:
                    writer = csv.DictWriter(handle, fieldnames=["image_path", "label_idx"])
                    writer.writeheader()
                with self.subTest(missing_training_manifest=missing_training_manifest):
                    with self.assertRaises(FileNotFoundError):
                        train_finetune.train_finetune(
                            project_root, epochs=1, num_workers=0, pretrained=False
                        )

        def write_valid_manifest(project_root, split):
            manifest_path = project_root / "data" / "manifests" / f"{split}.csv"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            image_path = project_root / "data" / "images" / split / "one.jpg"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (224, 224), color=(100, 110, 120)).save(
                image_path, format="JPEG"
            )
            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["image_path", "label_idx", "label_slug"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "image_path": str(image_path.relative_to(project_root)),
                        "label_idx": 0,
                        "label_slug": "class_0",
                    }
                )

        for missing_evaluation_input in ("val.csv", "test_verified.csv", "checkpoint"):
            with tempfile.TemporaryDirectory() as temp_dir:
                project_root = Path(temp_dir)
                manifests_dir = project_root / "data" / "manifests"
                manifests_dir.mkdir(parents=True)
                checkpoint_path = (
                    project_root
                    / "artifacts"
                    / "checkpoints"
                    / "resnet50_finetuned.pt"
                )
                checkpoint_path.parent.mkdir(parents=True)
                if missing_evaluation_input != "val.csv":
                    write_valid_manifest(project_root, "val")
                if missing_evaluation_input != "test_verified.csv":
                    write_valid_manifest(project_root, "test_verified")
                if missing_evaluation_input != "checkpoint":
                    with patch.object(
                        train_finetune,
                        "resnet50",
                        side_effect=lambda *, weights: AsymmetricResNet(
                            single_view_errors=False
                        ),
                    ):
                        valid_checkpoint_model = train_finetune.build_resnet50_finetune_model(
                            num_classes=10, pretrained=False
                        )
                    torch.save(
                        {
                            "model_state_dict": valid_checkpoint_model.state_dict(),
                            "use_tta": False,
                        },
                        checkpoint_path,
                    )
                with self.subTest(missing_evaluation_input=missing_evaluation_input):
                    with self.assertRaises(FileNotFoundError):
                        with patch.object(
                            train_finetune,
                            "resnet50",
                            side_effect=lambda *, weights: AsymmetricResNet(
                                single_view_errors=False
                            ),
                        ):
                            train_finetune.evaluate_finetuned_checkpoint(
                                project_root,
                                batch_size=2,
                                num_workers=0,
                                include_test=True,
                            )

    def test_train_finetune_rejects_non_finite_loss_and_logits(self):
        import torch
        from torch import nn
        from unittest.mock import Mock

        class TinyResNet(nn.Module):
            def __init__(
                self, *, non_finite_logits=False, non_finite_after_validation=False
            ):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 2, kernel_size=1, bias=False)
                self.bn1 = nn.BatchNorm2d(2)
                self.layer1 = nn.Identity()
                self.layer2 = nn.Identity()
                self.layer3 = nn.Identity()
                self.layer4 = nn.Linear(2, 2048)
                self.fc = nn.Linear(2048, 1000)
                self.non_finite_logits = non_finite_logits
                self.non_finite_after_validation = non_finite_after_validation
                self.eval_forward_calls = 0

            def forward(self, images):
                if not self.training:
                    self.eval_forward_calls += 1
                    if self.non_finite_logits or (
                        self.non_finite_after_validation
                        and self.eval_forward_calls >= 2
                    ):
                        return images.new_full((len(images), 10), float("nan"))
                features = self.conv1(images)
                features = self.bn1(features)
                features = self.layer1(features)
                features = self.layer2(features)
                features = self.layer3(features)
                features = torch.nn.functional.adaptive_avg_pool2d(
                    features, (1, 1)
                ).flatten(1)
                return self.fc(self.layer4(features))

        def write_split(root, split, samples):
            manifests_dir = root / "data" / "manifests"
            manifests_dir.mkdir(parents=True, exist_ok=True)
            images_dir = root / "data" / "images"
            split_dir = images_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)
            rows = []
            for index, (label, intensity) in enumerate(samples):
                image_path = split_dir / f"{split}-{index}.jpg"
                Image.new(
                    "RGB", (32, 32), color=(intensity, 100, 160)
                ).save(image_path, format="JPEG")
                rows.append(
                    {
                        "image_path": str(image_path.relative_to(root)),
                        "label_idx": label,
                        "label_slug": f"class_{label}",
                    }
                )
            manifest_name = (
                "test_verified.csv" if split == "test_verified" else f"{split}.csv"
            )
            with (manifests_dir / manifest_name).open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["image_path", "label_idx", "label_slug"]
                )
                writer.writeheader()
                writer.writerows(rows)

        def make_project(root):
            write_split(root, "train", ((0, 40), (1, 90)))
            write_split(root, "val", ((0, 60), (1, 120)))

        def assert_no_model_outputs(root):
            self.assertFalse(
                (
                    root
                    / "artifacts"
                    / "checkpoints"
                    / "resnet50_finetuned.pt"
                ).exists()
            )
            self.assertFalse(
                (root / "artifacts" / "metrics" / "finetuned_logits.npz").exists()
            )

        for failure_case in ("non_finite_loss", "non_finite_logits"):
            with tempfile.TemporaryDirectory() as temp_dir:
                project_root = Path(temp_dir)
                make_project(project_root)
                model = TinyResNet(
                    non_finite_logits=failure_case == "non_finite_logits"
                )

                def make_resnet50(*, weights):
                    self.assertIsNone(weights)
                    return model

                with self.subTest(failure_case=failure_case):
                    with patch.object(
                        train_finetune, "resnet50", side_effect=make_resnet50
                    ):
                        if failure_case == "non_finite_loss":
                            with patch.object(
                                train_finetune,
                                "build_optimizer",
                                side_effect=lambda model, epochs: (
                                    torch.optim.SGD(
                                        [
                                            parameter
                                            for parameter in model.parameters()
                                            if parameter.requires_grad
                                        ],
                                        lr=0.01,
                                    ),
                                    Mock(),
                                    lambda logits, labels: logits.sum()
                                    * float("nan"),
                                ),
                            ):
                                with self.assertRaises(ValueError):
                                    train_finetune.train_finetune(
                                        project_root,
                                        epochs=1,
                                        batch_size=2,
                                        num_workers=0,
                                        pretrained=False,
                                        include_test=False,
                                    )
                        else:
                            with self.assertRaises(ValueError):
                                train_finetune.train_finetune(
                                    project_root,
                                    epochs=1,
                                    batch_size=2,
                                    num_workers=0,
                                    pretrained=False,
                                    include_test=False,
                                )
                    assert_no_model_outputs(project_root)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            make_project(project_root)
            model = TinyResNet()
            with patch.object(
                train_finetune, "resnet50", return_value=model
            ):
                trained_model = train_finetune.build_resnet50_finetune_model(
                    num_classes=10, pretrained=False
                )
            checkpoint_path = (
                project_root
                / "artifacts"
                / "checkpoints"
                / "resnet50_finetuned.pt"
            )
            checkpoint_path.parent.mkdir(parents=True)
            torch.save(
                {
                    "model_state_dict": trained_model.state_dict(),
                    "use_tta": False,
                },
                checkpoint_path,
            )
            original_checkpoint_bytes = checkpoint_path.read_bytes()
            with patch.object(
                train_finetune,
                "resnet50",
                side_effect=lambda *, weights: TinyResNet(non_finite_logits=True),
            ):
                with self.assertRaises(ValueError):
                    train_finetune.evaluate_finetuned_checkpoint(
                        project_root,
                        batch_size=2,
                        num_workers=0,
                        include_test=False,
                    )
            self.assertTrue(checkpoint_path.is_file())
            self.assertEqual(checkpoint_path.read_bytes(), original_checkpoint_bytes)
            self.assertFalse(
                (project_root / "artifacts" / "metrics" / "finetuned_logits.npz").exists()
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            make_project(project_root)
            write_split(project_root, "test_verified", ((0, 180), (1, 220)))

            checkpoint_path = (
                project_root
                / "artifacts"
                / "checkpoints"
                / "resnet50_finetuned.pt"
            )
            logits_path = (
                project_root / "artifacts" / "metrics" / "finetuned_logits.npz"
            )
            checkpoint_path.parent.mkdir(parents=True)
            logits_path.parent.mkdir(parents=True)
            checkpoint_sentinel = b"existing-finetuned-checkpoint"
            logits_sentinel = b"existing-finetuned-logits"
            checkpoint_path.write_bytes(checkpoint_sentinel)
            logits_path.write_bytes(logits_sentinel)

            model = TinyResNet(non_finite_after_validation=True)
            with patch.object(train_finetune, "resnet50", return_value=model):
                with self.assertRaises(ValueError):
                    train_finetune.train_finetune(
                        project_root,
                        epochs=1,
                        batch_size=2,
                        num_workers=0,
                        pretrained=False,
                        include_test=True,
                    )

            self.assertEqual(checkpoint_path.read_bytes(), checkpoint_sentinel)
            self.assertEqual(logits_path.read_bytes(), logits_sentinel)


class TestCalibrationAndEvaluation(unittest.TestCase):
    # Catches incorrect bounded temperature fitting, calibration metrics, and input validation.
    def test_temperature_scaling_improves_overconfident_nll_and_ece(self):
        from scipy.optimize import minimize_scalar

        rng = np.random.default_rng(20261214)
        base_logits = rng.normal(loc=0.0, scale=1.25, size=(5000, 10))

        def softmax(logits):
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exponentials = np.exp(shifted)
            return exponentials / exponentials.sum(axis=1, keepdims=True)

        true_probabilities = softmax(base_logits)
        val_labels = np.asarray(
            [rng.choice(10, p=probabilities) for probabilities in true_probabilities],
            dtype=np.int64,
        )
        val_logits = 3.0 * base_logits

        def reference_nll(logits, labels, temperature):
            scaled_logits = logits / temperature
            row_maxima = np.max(scaled_logits, axis=1)
            log_normalizers = row_maxima + np.log(
                np.exp(scaled_logits - row_maxima[:, None]).sum(axis=1)
            )
            return float(
                np.mean(
                    log_normalizers
                    - scaled_logits[np.arange(len(labels)), labels]
                )
            )

        reference_fit = minimize_scalar(
            lambda temperature: reference_nll(val_logits, val_labels, temperature),
            bounds=(0.2, 5.0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        expected_temperature = float(reference_fit.x)
        self.assertGreater(expected_temperature, 2.5)
        self.assertLess(expected_temperature, 3.5)

        temperature = calibration.fit_temperature(val_logits, val_labels)
        self.assertTrue(math.isfinite(temperature))
        self.assertGreaterEqual(temperature, 0.2)
        self.assertLessEqual(temperature, 5.0)
        self.assertAlmostEqual(temperature, expected_temperature, delta=1e-4)

        probabilities_before = softmax(val_logits)
        probabilities_after = softmax(val_logits / temperature)
        self.assertLess(
            reference_nll(val_logits / temperature, val_labels, 1.0),
            reference_nll(val_logits, val_labels, 1.0),
        )
        self.assertLess(
            calibration.compute_ece(probabilities_after, val_labels, n_bins=10),
            calibration.compute_ece(probabilities_before, val_labels, n_bins=10),
        )

        self.assertAlmostEqual(
            calibration.fit_temperature(0.05 * base_logits, val_labels),
            0.2,
            delta=1e-4,
        )
        self.assertAlmostEqual(
            calibration.fit_temperature(20.0 * base_logits, val_labels),
            5.0,
            delta=1e-4,
        )

        hand_probabilities = np.empty((5, 20), dtype=np.float64)
        hand_probabilities[0] = 0.05
        hand_probabilities[1] = 0.9 / 19.0
        hand_probabilities[1, 0] = 0.10
        hand_probabilities[2] = 0.45 / 19.0
        hand_probabilities[2, 0] = 0.55
        hand_probabilities[3] = 0.08 / 19.0
        hand_probabilities[3, 0] = 0.92
        hand_probabilities[4] = 0.0
        hand_probabilities[4, 0] = 1.0
        hand_labels = np.asarray([0, 1, 1, 0, 0], dtype=np.int64)
        expected_ece = (
            (2.0 / 5.0) * abs(0.5 - ((0.05 + 0.10) / 2.0))
            + (1.0 / 5.0) * abs(0.0 - 0.55)
            + (2.0 / 5.0) * abs(1.0 - ((0.92 + 1.00) / 2.0))
        )
        self.assertAlmostEqual(
            calibration.compute_ece(hand_probabilities, hand_labels, n_bins=10),
            expected_ece,
            places=7,
        )

        invalid_logits = []
        nan_logits = val_logits[:2].copy()
        nan_logits[0, 0] = np.nan
        invalid_logits.append(nan_logits)
        inf_logits = val_logits[:2].copy()
        inf_logits[0, 0] = np.inf
        invalid_logits.append(inf_logits)
        for bad_logits in invalid_logits:
            with self.subTest(invalid_logits=bad_logits[0, 0]):
                with self.assertRaises(ValueError):
                    calibration.fit_temperature(bad_logits, val_labels[:2])

        with self.assertRaises(ValueError):
            calibration.fit_temperature(val_logits[:2], val_labels[:1])
        with self.assertRaises(ValueError):
            calibration.fit_temperature(
                np.empty((0, 10), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
            )
        for invalid_label in (-1, 10):
            with self.subTest(invalid_label=invalid_label):
                with self.assertRaises(ValueError):
                    calibration.fit_temperature(
                        val_logits[:1], np.asarray([invalid_label], dtype=np.int64)
                    )

    def test_select_abstention_threshold_meets_target_or_falls_back_cleanly(self):
        from scipy.optimize import minimize_scalar

        threshold_grid = np.linspace(0.0, 0.99, 100)

        def probabilities_with_confidences(confidences, correct):
            probabilities = np.empty((len(confidences), 10), dtype=np.float64)
            for row, (confidence, is_correct) in enumerate(zip(confidences, correct)):
                probabilities[row] = (1.0 - confidence) / 9.0
                probabilities[row, 0] = confidence
            labels = np.asarray(
                [0 if is_correct else 1 for is_correct in correct], dtype=np.int64
            )
            return probabilities, labels

        feasible_confidences = (
            [threshold_grid[95]] * 5
            + [threshold_grid[70]] * 15
            + [threshold_grid[50]] * 5
        )
        feasible_correct = [True] * 5 + [True] * 13 + [False] * 2 + [False] * 5
        feasible_probabilities, feasible_labels = probabilities_with_confidences(
            feasible_confidences, feasible_correct
        )

        def threshold_metrics(probabilities, labels, threshold):
            confidences = np.max(probabilities, axis=1)
            predictions = np.argmax(probabilities, axis=1)
            accepted = confidences >= threshold
            coverage = float(np.mean(accepted))
            accuracy = float(np.mean(predictions[accepted] == labels[accepted]))
            return accuracy, coverage

        self.assertEqual(
            threshold_metrics(feasible_probabilities, feasible_labels, threshold_grid[95]),
            (1.0, 0.2),
        )
        self.assertEqual(
            threshold_metrics(feasible_probabilities, feasible_labels, threshold_grid[70]),
            (0.9, 0.8),
        )
        self.assertEqual(
            threshold_metrics(feasible_probabilities, feasible_labels, threshold_grid[50]),
            (0.72, 1.0),
        )
        feasible_result = calibration.select_abstention_threshold(
            feasible_probabilities, feasible_labels, target_accuracy=0.90
        )
        self.assertIs(feasible_result["target_met"], True)
        self.assertTrue(math.isclose(feasible_result["threshold"], 0.70, abs_tol=1e-9))
        self.assertTrue(math.isclose(feasible_result["accuracy"], 0.90, abs_tol=1e-9))
        self.assertTrue(math.isclose(feasible_result["coverage"], 0.80, abs_tol=1e-9))

        for invalid_thresholds in (
            np.asarray([-0.1, 0.5]),
            np.asarray([0.5, 1.0]),
        ):
            with self.subTest(invalid_thresholds=invalid_thresholds):
                with self.assertRaises(ValueError):
                    calibration.select_abstention_threshold(
                        feasible_probabilities,
                        feasible_labels,
                        target_accuracy=0.90,
                        thresholds=invalid_thresholds,
                    )

        low_confidence_probabilities = np.asarray(
            [[0.60, *([0.40 / 9.0] * 9)]], dtype=np.float64
        )
        with self.assertRaises(ValueError):
            calibration.select_abstention_threshold(
                low_confidence_probabilities,
                np.asarray([0], dtype=np.int64),
                target_accuracy=0.90,
                thresholds=np.asarray([0.95, 0.99]),
            )

        fallback_confidences = (
            [threshold_grid[95]] * 2
            + [threshold_grid[80]] * 2
            + [threshold_grid[60]] * 4
        )
        fallback_correct = (
            [True, False] + [True, True] + [True, True, True, False]
        )
        fallback_probabilities, fallback_labels = probabilities_with_confidences(
            fallback_confidences, fallback_correct
        )
        self.assertEqual(
            threshold_metrics(fallback_probabilities, fallback_labels, threshold_grid[95]),
            (0.5, 0.25),
        )
        self.assertEqual(
            threshold_metrics(fallback_probabilities, fallback_labels, threshold_grid[80]),
            (0.75, 0.5),
        )
        self.assertEqual(
            threshold_metrics(fallback_probabilities, fallback_labels, threshold_grid[60]),
            (0.75, 1.0),
        )
        fallback_result = calibration.select_abstention_threshold(
            fallback_probabilities, fallback_labels, target_accuracy=0.90
        )
        self.assertIs(fallback_result["target_met"], False)
        self.assertTrue(math.isclose(fallback_result["threshold"], 0.60, abs_tol=1e-9))
        self.assertTrue(math.isclose(fallback_result["accuracy"], 0.75, abs_tol=1e-9))
        self.assertTrue(math.isclose(fallback_result["coverage"], 1.00, abs_tol=1e-9))

        rng = np.random.default_rng(87012)
        base_logits = rng.normal(loc=0.0, scale=1.25, size=(500, 10))

        def softmax(logits):
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exponentials = np.exp(shifted)
            return exponentials / exponentials.sum(axis=1, keepdims=True)

        labels_distribution = softmax(base_logits)
        val_labels = np.asarray(
            [rng.choice(10, p=row) for row in labels_distribution], dtype=np.int64
        )
        val_logits = 3.0 * base_logits

        def reference_nll(logits, labels):
            maxima = np.max(logits, axis=1)
            log_normalizers = maxima + np.log(
                np.exp(logits - maxima[:, None]).sum(axis=1)
            )
            return float(
                np.mean(log_normalizers - logits[np.arange(len(labels)), labels])
            )

        def reference_ece(probabilities, labels):
            confidences = np.max(probabilities, axis=1)
            predictions = np.argmax(probabilities, axis=1)
            total_error = 0.0
            for bin_index in range(10):
                lower = bin_index / 10.0
                upper = (bin_index + 1) / 10.0
                in_bin = (confidences > lower) & (confidences <= upper)
                if bin_index == 9:
                    in_bin |= confidences == 1.0
                if np.any(in_bin):
                    bin_accuracy = np.mean(predictions[in_bin] == labels[in_bin])
                    bin_confidence = np.mean(confidences[in_bin])
                    total_error += np.mean(in_bin) * abs(
                        float(bin_accuracy) - float(bin_confidence)
                    )
            return float(total_error)

        def reference_threshold(probabilities, labels, target_accuracy):
            confidences = np.max(probabilities, axis=1)
            predictions = np.argmax(probabilities, axis=1)
            candidates = []
            for threshold in threshold_grid:
                accepted = confidences >= threshold
                if not np.any(accepted):
                    continue
                coverage = float(np.mean(accepted))
                accuracy = float(np.mean(predictions[accepted] == labels[accepted]))
                candidates.append((float(threshold), accuracy, coverage))
            candidates.append((1.0, 0.0, 0.0))
            feasible = [candidate for candidate in candidates if candidate[1] >= target_accuracy]
            if feasible:
                return max(feasible, key=lambda item: (item[2], item[0]))
            return max(candidates, key=lambda item: (item[1], item[2], item[0]))

        reference_temperature = minimize_scalar(
            lambda temperature: reference_nll(val_logits / temperature, val_labels),
            bounds=(0.2, 5.0),
            method="bounded",
            options={"xatol": 1e-12},
        ).x
        val_probabilities_before = softmax(val_logits)
        val_probabilities_after = softmax(val_logits / reference_temperature)
        reference_tau, reference_accuracy, reference_coverage = reference_threshold(
            val_probabilities_after, val_labels, target_accuracy=0.90
        )
        expected_metrics = {
            "temperature": float(reference_temperature),
            "threshold": reference_tau,
            "val_acc_at_tau": reference_accuracy,
            "val_coverage_at_tau": reference_coverage,
            "target_accuracy": 0.90,
            "target_met": reference_accuracy >= 0.90,
            "val_ece_before": reference_ece(val_probabilities_before, val_labels),
            "val_ece_after": reference_ece(val_probabilities_after, val_labels),
            "val_nll_before": reference_nll(val_logits, val_labels),
            "val_nll_after": reference_nll(
                val_logits / reference_temperature, val_labels
            ),
        }

        expected_fields = {
            "model_name",
            "temperature",
            "threshold",
            "val_acc_at_tau",
            "val_coverage_at_tau",
            "target_accuracy",
            "target_met",
            "val_ece_before",
            "val_ece_after",
            "val_nll_before",
            "val_nll_after",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            metrics_dir = project_root / "artifacts" / "metrics"
            checkpoints_dir.mkdir(parents=True)
            metrics_dir.mkdir(parents=True)
            self.assertFalse(
                (project_root / "data" / "manifests" / "test_verified.csv").exists()
            )

            poisoned_test_logits = np.full_like(val_logits, np.nan)
            poisoned_test_labels = np.full(len(val_labels), np.nan)
            input_archives = (
                (
                    "knn_color",
                    checkpoints_dir / "knn_color_outputs.npz",
                ),
                (
                    "finetuned_resnet50",
                    metrics_dir / "finetuned_logits.npz",
                ),
            )
            for model_name, archive_path in input_archives:
                np.savez_compressed(
                    archive_path,
                    val_logits=val_logits,
                    val_labels=val_labels,
                    test_logits=poisoned_test_logits,
                    test_labels=poisoned_test_labels,
                )

                original_np_load = calibration.np.load

                class ValidationOnlyArchive:
                    def __init__(self, archive):
                        self.archive = archive

                    def __enter__(self):
                        return self

                    def __exit__(self, exc_type, exc_value, traceback):
                        self.archive.close()

                    def __getitem__(self, key):
                        if key.startswith("test_"):
                            raise AssertionError("calibration touched test_*")
                        return self.archive[key]

                    def __getattr__(self, name):
                        return getattr(self.archive, name)

                    def get(self, key, default=None):
                        if key.startswith("test_"):
                            raise AssertionError("calibration touched test_*")
                        return self.archive.get(key, default)

                with patch.object(
                    calibration.np,
                    "load",
                    side_effect=lambda *args, **kwargs: ValidationOnlyArchive(
                        original_np_load(*args, **kwargs)
                    ),
                ):
                    result = calibration.calibrate_validation_outputs(
                        project_root,
                        model_name=model_name,
                        target_accuracy=0.90,
                    )
                artifact_path = checkpoints_dir / "calibration.json"
                self.assertTrue(artifact_path.is_file())
                with artifact_path.open(encoding="utf-8") as handle:
                    artifact = json.load(handle)

                self.assertEqual(set(artifact), expected_fields)
                self.assertEqual(artifact["model_name"], model_name)
                self.assertIsInstance(result, dict)
                self.assertEqual(result["model_name"], model_name)
                for field, expected_value in expected_metrics.items():
                    with self.subTest(model_name=model_name, field=field):
                        if field == "target_met":
                            self.assertIs(artifact[field], expected_value)
                            self.assertIs(result[field], expected_value)
                        else:
                            self.assertTrue(math.isclose(
                                float(artifact[field]),
                                float(expected_value),
                                rel_tol=1e-9,
                                abs_tol=1e-9,
                            ))
                            self.assertTrue(math.isclose(
                                float(result[field]),
                                float(expected_value),
                                rel_tol=1e-9,
                                abs_tol=1e-9,
                            ))
                self.assertFalse(
                    (project_root / "data" / "manifests" / "test_verified.csv").exists()
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            metrics_dir = project_root / "artifacts" / "metrics"
            checkpoints_dir.mkdir(parents=True)
            metrics_dir.mkdir(parents=True)
            auto_labels = np.repeat(np.arange(10, dtype=np.int64), 5)
            error_counts = {
                "knn_resnet50": 1,
                "linear_probe_resnet50": 8,
                "finetuned_resnet50": 14,
            }
            self.assertEqual(
                {
                    model_name: 1.0 - error_count / len(auto_labels)
                    for model_name, error_count in error_counts.items()
                },
                {
                    "knn_resnet50": 0.98,
                    "linear_probe_resnet50": 0.84,
                    "finetuned_resnet50": 0.72,
                },
            )
            linear_probe_logits = None
            linear_probe_expected = None
            for candidate_name, error_count in error_counts.items():
                predicted = auto_labels.copy()
                for error_index in range(error_count):
                    predicted[error_index] = (predicted[error_index] + 1) % 10
                candidate_logits = np.full((len(auto_labels), 10), -10.0)
                for row, (label, prediction) in enumerate(
                    zip(auto_labels, predicted)
                ):
                    candidate_logits[row, prediction] = 4.0
                    if prediction != label:
                        candidate_logits[row, label] = 3.5

                archive_path = (
                    metrics_dir / "finetuned_logits.npz"
                    if candidate_name == "finetuned_resnet50"
                    else checkpoints_dir / f"{candidate_name}_outputs.npz"
                )
                np.savez_compressed(
                    archive_path,
                    val_logits=candidate_logits,
                    val_labels=auto_labels,
                    test_logits=np.full_like(candidate_logits, np.nan),
                    test_labels=np.full(len(auto_labels), np.nan),
                )
                if candidate_name == "linear_probe_resnet50":
                    linear_probe_logits = candidate_logits

            self.assertIsNotNone(linear_probe_logits)
            linear_temperature = float(
                minimize_scalar(
                    lambda candidate_temperature: reference_nll(
                        linear_probe_logits / candidate_temperature, auto_labels
                    ),
                    bounds=(0.2, 5.0),
                    method="bounded",
                    options={"xatol": 1e-12},
                ).x
            )
            linear_probabilities_before = softmax(linear_probe_logits)
            linear_probabilities_after = softmax(
                linear_probe_logits / linear_temperature
            )
            linear_tau, linear_accuracy, linear_coverage = reference_threshold(
                linear_probabilities_after, auto_labels, target_accuracy=0.90
            )
            linear_probe_expected = {
                "model_name": "linear_probe_resnet50",
                "temperature": linear_temperature,
                "threshold": linear_tau,
                "val_acc_at_tau": linear_accuracy,
                "val_coverage_at_tau": linear_coverage,
                "target_accuracy": 0.90,
                "target_met": linear_accuracy >= 0.90,
                "val_ece_before": reference_ece(
                    linear_probabilities_before, auto_labels
                ),
                "val_ece_after": reference_ece(
                    linear_probabilities_after, auto_labels
                ),
                "val_nll_before": reference_nll(linear_probe_logits, auto_labels),
                "val_nll_after": reference_nll(
                    linear_probe_logits / linear_temperature, auto_labels
                ),
            }
            auto_result = calibration.calibrate_validation_outputs(
                project_root, model_name=None, target_accuracy=0.90
            )
            with (checkpoints_dir / "calibration.json").open(
                encoding="utf-8"
            ) as handle:
                auto_artifact = json.load(handle)

            self.assertEqual(auto_artifact["model_name"], "linear_probe_resnet50")
            self.assertEqual(auto_result["model_name"], "linear_probe_resnet50")
            self.assertNotEqual(auto_artifact["model_name"], "knn_resnet50")
            for field, expected_value in linear_probe_expected.items():
                with self.subTest(auto_calibration_field=field):
                    if field in {"model_name", "target_met"}:
                        self.assertEqual(auto_artifact[field], expected_value)
                        self.assertEqual(auto_result[field], expected_value)
                    else:
                        self.assertTrue(
                            math.isclose(
                                float(auto_artifact[field]),
                                float(expected_value),
                                rel_tol=1e-9,
                                abs_tol=1e-9,
                            )
                        )
                        self.assertTrue(
                            math.isclose(
                                float(auto_result[field]),
                                float(expected_value),
                                rel_tol=1e-9,
                                abs_tol=1e-9,
                            )
                        )

    # Catches evaluation that does not honor saved outputs or validation model selection.
    def _write_evaluation_project(self, project_root):
        model_names = (
            "knn_color",
            "knn_resnet50",
            "linear_probe_efficientnet_b0",
            "linear_probe_resnet50",
            "finetuned_resnet50",
        )
        labels = np.repeat(np.arange(10, dtype=np.int64), 2)
        val_error_indices = {
            "knn_color": {0, 1, 2, 3, 4, 5, 6, 7},
            "knn_resnet50": {0, 1, 2, 3, 4, 5},
            "linear_probe_efficientnet_b0": {0, 1, 2, 3},
            "linear_probe_resnet50": {0, 1},
            "finetuned_resnet50": set(),
        }
        test_error_indices = {
            "knn_color": {0, 1, 4, 7, 10, 13, 17, 18},
            "knn_resnet50": {0, 1, 4, 5, 7, 10, 13},
            "linear_probe_efficientnet_b0": {0, 3, 6, 9},
            "linear_probe_resnet50": {2, 3},
            "finetuned_resnet50": {1, 4, 7, 10, 13, 16},
        }
        rank_three_indices = {1, 7, 13}

        def predictions_for(error_indices):
            predictions = labels.copy()
            for index in error_indices:
                predictions[index] = (labels[index] + 1) % 10
            return predictions

        def logits_for(y_true, y_pred):
            logits = np.full((len(y_true), 10), -10.0, dtype=np.float64)
            for row, (label, prediction) in enumerate(zip(y_true, y_pred)):
                if prediction == label:
                    logits[row, int(label)] = 4.0
                    alternate = (int(label) + 1) % 10
                    logits[row, alternate] = 2.0
                elif row in rank_three_indices:
                    filler = next(
                        candidate
                        for candidate in range(10)
                        if candidate not in (int(prediction), int(label))
                    )
                    logits[row, int(prediction)] = 4.0
                    logits[row, filler] = 3.5
                    logits[row, int(label)] = 3.0
                else:
                    logits[row, int(prediction)] = 4.0
                    logits[row, int(label)] = 3.5
            return logits

        def softmax(logits):
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exponentials = np.exp(shifted)
            return exponentials / exponentials.sum(axis=1, keepdims=True)

        predictions = {}
        output_paths = {}
        for model_name in model_names:
            val_preds = predictions_for(val_error_indices[model_name])
            test_preds = predictions_for(test_error_indices[model_name])
            val_logits = logits_for(labels, val_preds)
            test_logits = logits_for(labels, test_preds)
            output_path = (
                project_root / "artifacts" / "metrics" / "finetuned_logits.npz"
                if model_name == "finetuned_resnet50"
                else project_root
                / "artifacts"
                / "checkpoints"
                / f"{model_name}_outputs.npz"
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output_path,
                val_logits=val_logits,
                val_probs=softmax(val_logits),
                val_labels=labels,
                val_preds=val_preds,
                val_paths=np.asarray(
                    [f"data/images/val/val-{index:02d}.jpg" for index in range(len(labels))]
                ),
                test_logits=test_logits,
                test_probs=softmax(test_logits),
                test_labels=labels,
                test_preds=test_preds,
                test_paths=np.asarray(
                    [
                        f"data/images/test_verified/verified-{index:02d}.jpg"
                        for index in range(len(labels))
                    ]
                ),
            )
            predictions[model_name] = {
                "val_labels": labels.copy(),
                "val_logits": val_logits,
                "val_preds": val_preds,
                "test_labels": labels.copy(),
                "test_logits": test_logits,
                "test_preds": test_preds,
            }
            output_paths[model_name] = output_path

        checkpoints_dir = project_root / "artifacts" / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        (checkpoints_dir / "calibration.json").write_text(
            json.dumps(
                {
                    "model_name": "finetuned_resnet50",
                    "temperature": 1.5,
                    "threshold": 0.5,
                    "target_accuracy": 0.90,
                    "target_met": True,
                }
            ),
            encoding="utf-8",
        )

        manifests_dir = project_root / "data" / "manifests"
        images_dir = project_root / "data" / "images" / "test_verified"
        manifests_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifests_dir / "test_verified.csv"
        image_paths = []
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["image_path", "label_idx", "label_slug"]
            )
            writer.writeheader()
            for index, label in enumerate(labels):
                image_path = images_dir / f"verified-{index:02d}.jpg"
                color = (
                    20 + index * 9,
                    235 - index * 7,
                    (31 * index + 17) % 256,
                )
                Image.new("RGB", (24, 24), color=color).save(
                    image_path, format="JPEG"
                )
                image_paths.append(image_path.resolve())
                writer.writerow(
                    {
                        "image_path": str(image_path.relative_to(project_root)),
                        "label_idx": int(label),
                        "label_slug": CLASSES[int(label)].slug,
                    }
                )

        return {
            "model_names": model_names,
            "predictions": predictions,
            "output_paths": output_paths,
            "image_paths": image_paths,
            "manifest_path": manifest_path,
        }

    def test_mcnemar_test_and_evaluate_metrics_summary_report(self):
        from scipy.stats import binomtest

        labels = np.zeros(21, dtype=np.int64)
        proposed = np.zeros(21, dtype=np.int64)
        baseline = np.zeros(21, dtype=np.int64)
        proposed[:2] = 1  # Two proposed-only errors: n01.
        baseline[2:13] = 1  # Eleven baseline-only errors: n10.
        proposed[13:16] = 1
        baseline[13:16] = 1  # Concordant errors do not enter the test.

        exact_result = evaluate.compute_mcnemar_test(labels, proposed, baseline)
        expected_p_value = binomtest(
            2, 13, 0.5, alternative="two-sided"
        ).pvalue
        self.assertEqual(exact_result["n01"], 2)
        self.assertEqual(exact_result["n10"], 11)
        self.assertEqual(exact_result["discordant"], 13)
        self.assertEqual(exact_result["p_value"], expected_p_value)

        concordant_labels = np.asarray([0, 1, 2, 3], dtype=np.int64)
        no_discordance = evaluate.compute_mcnemar_test(
            concordant_labels, concordant_labels.copy(), concordant_labels.copy()
        )
        self.assertEqual(no_discordance["n01"], 0)
        self.assertEqual(no_discordance["n10"], 0)
        self.assertEqual(no_discordance["discordant"], 0)
        self.assertEqual(no_discordance["p_value"], 1.0)

        top_k_scores = np.asarray(
            [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.6, 0.3, 0.1]],
            dtype=np.float64,
        )
        top_k_labels = np.asarray([0, 1, 2], dtype=np.int64)
        self.assertEqual(
            evaluate.compute_top_k_accuracy(top_k_scores, top_k_labels, k=1),
            1.0 / 3.0,
        )
        self.assertEqual(evaluate.compute_top_k_accuracy(top_k_scores, top_k_labels, k=3), 1.0)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            fixture = self._write_evaluation_project(project_root)
            result = evaluate.run_evaluation(project_root)
            summary_path = project_root / "artifacts" / "metrics" / "summary.json"
            report_path = project_root / "artifacts" / "metrics" / "report_tables.md"
            self.assertTrue(summary_path.is_file())
            self.assertTrue(report_path.is_file())
            with summary_path.open(encoding="utf-8") as handle:
                summary = json.load(handle)
            report = report_path.read_text(encoding="utf-8")

            model_order = (
                "knn_color",
                "knn_resnet50",
                "linear_probe_efficientnet_b0",
                "linear_probe_resnet50",
                "finetuned_resnet50",
            )
            self.assertEqual(summary["best_model_name"], "finetuned_resnet50")
            self.assertEqual(summary["calibration"]["model_name"], "finetuned_resnet50")
            self.assertEqual(summary["mcnemar_proposed_model"], "finetuned_resnet50")
            self.assertEqual(set(summary["models"]), set(model_order))
            self.assertIsInstance(result, dict)
            self.assertEqual(result["best_model_name"], "finetuned_resnet50")

            def reference_top_k(scores, y_true, k):
                top_indices = np.argsort(scores, axis=1)[:, -k:]
                return float(
                    np.mean(
                        [label in row for label, row in zip(y_true, top_indices)]
                    )
                )

            def reference_class_f1(y_true, y_pred, class_idx):
                true_positive = int(
                    np.count_nonzero((y_true == class_idx) & (y_pred == class_idx))
                )
                false_positive = int(
                    np.count_nonzero((y_true != class_idx) & (y_pred == class_idx))
                )
                false_negative = int(
                    np.count_nonzero((y_true == class_idx) & (y_pred != class_idx))
                )
                denominator = 2 * true_positive + false_positive + false_negative
                return (2.0 * true_positive / denominator) if denominator else 0.0

            expected_metrics = {}
            for model_name in model_order:
                model_fixture = fixture["predictions"][model_name]
                val_labels = model_fixture["val_labels"]
                test_labels = model_fixture["test_labels"]
                val_preds = model_fixture["val_preds"]
                test_preds = model_fixture["test_preds"]
                val_logits = model_fixture["val_logits"]
                test_logits = model_fixture["test_logits"]
                val_per_class = {
                    insect_class.slug: reference_class_f1(
                        val_labels, val_preds, insect_class.idx
                    )
                    for insect_class in CLASSES
                }
                test_per_class = {
                    insect_class.slug: reference_class_f1(
                        test_labels, test_preds, insect_class.idx
                    )
                    for insect_class in CLASSES
                }
                expected = {
                    "val_top1_acc": float(np.mean(val_preds == val_labels)),
                    "val_top3_acc": reference_top_k(val_logits, val_labels, 3),
                    "val_macro_f1": float(np.mean(list(val_per_class.values()))),
                    "test_top1_acc": float(np.mean(test_preds == test_labels)),
                    "test_top3_acc": reference_top_k(test_logits, test_labels, 3),
                    "test_macro_f1": float(np.mean(list(test_per_class.values()))),
                    "test_per_class_f1": test_per_class,
                }
                expected_metrics[model_name] = expected
                actual = summary["models"][model_name]
                for metric in (
                    "val_top1_acc",
                    "val_top3_acc",
                    "val_macro_f1",
                    "test_top1_acc",
                    "test_top3_acc",
                    "test_macro_f1",
                ):
                    with self.subTest(model=model_name, metric=metric):
                        self.assertTrue(
                            math.isclose(
                                actual[metric], expected[metric], abs_tol=1e-12
                            )
                        )
                self.assertEqual(actual["test_per_class_f1"], test_per_class)

            self.assertGreater(
                summary["models"]["finetuned_resnet50"]["test_top3_acc"],
                summary["models"]["finetuned_resnet50"]["test_top1_acc"],
            )
            self.assertGreater(
                summary["models"]["linear_probe_resnet50"]["test_top1_acc"],
                summary["models"]["finetuned_resnet50"]["test_top1_acc"],
            )

            calibration_summary = summary["calibration"]
            temperature = float(calibration_summary["temperature"])
            threshold = float(calibration_summary["threshold"])
            calibrated_output = fixture["predictions"]["finetuned_resnet50"]

            def softmax(logits):
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                exponentials = np.exp(shifted)
                return exponentials / exponentials.sum(axis=1, keepdims=True)

            def reference_nll(logits, y_true):
                maxima = np.max(logits, axis=1)
                log_normalizers = maxima + np.log(
                    np.exp(logits - maxima[:, None]).sum(axis=1)
                )
                return float(
                    np.mean(log_normalizers - logits[np.arange(len(y_true)), y_true])
                )

            def reference_ece(scores, y_true):
                confidence = np.max(scores, axis=1)
                prediction = np.argmax(scores, axis=1)
                expected_error = 0.0
                for bin_index in range(10):
                    in_bin = (confidence > bin_index / 10.0) & (
                        confidence <= (bin_index + 1) / 10.0
                    )
                    if bin_index == 9:
                        in_bin |= confidence == 1.0
                    if np.any(in_bin):
                        expected_error += float(np.mean(in_bin)) * abs(
                            float(np.mean(prediction[in_bin] == y_true[in_bin]))
                            - float(np.mean(confidence[in_bin]))
                        )
                return expected_error

            calibrated_metrics = {}
            for split in ("val", "test"):
                split_labels = calibrated_output[f"{split}_labels"]
                split_logits = calibrated_output[f"{split}_logits"]
                before = softmax(split_logits)
                after = softmax(split_logits / temperature)
                confidence = np.max(after, axis=1)
                accepted = confidence >= threshold
                predictions = np.argmax(after, axis=1)
                calibrated_metrics[f"{split}_acc_at_tau"] = float(
                    np.mean(predictions[accepted] == split_labels[accepted])
                )
                calibrated_metrics[f"{split}_coverage_at_tau"] = float(
                    np.mean(accepted)
                )
                calibrated_metrics[f"{split}_ece_before"] = reference_ece(
                    before, split_labels
                )
                calibrated_metrics[f"{split}_ece_after"] = reference_ece(
                    after, split_labels
                )
                calibrated_metrics[f"{split}_nll_before"] = reference_nll(
                    split_logits, split_labels
                )
                calibrated_metrics[f"{split}_nll_after"] = reference_nll(
                    split_logits / temperature, split_labels
                )

            calibrated_summary = summary["calibrated_best_model"]
            self.assertEqual(calibrated_summary["model_name"], "finetuned_resnet50")
            self.assertEqual(calibrated_summary["temperature"], temperature)
            self.assertEqual(calibrated_summary["threshold"], threshold)
            for metric, expected_value in calibrated_metrics.items():
                with self.subTest(calibrated_metric=metric):
                    self.assertTrue(
                        math.isclose(
                            calibrated_summary[metric],
                            expected_value,
                            rel_tol=1e-10,
                            abs_tol=1e-10,
                        )
                    )

            expected_mcnemar = {}
            for comparison_key, baseline_name in (
                ("vs_knn_resnet50", "knn_resnet50"),
                ("vs_knn_color", "knn_color"),
            ):
                best_preds = calibrated_output["test_preds"]
                baseline_preds = fixture["predictions"][baseline_name]["test_preds"]
                y_true = calibrated_output["test_labels"]
                n01 = int(
                    np.count_nonzero((best_preds != y_true) & (baseline_preds == y_true))
                )
                n10 = int(
                    np.count_nonzero((best_preds == y_true) & (baseline_preds != y_true))
                )
                expected = {
                    "n01": n01,
                    "n10": n10,
                    "discordant": n01 + n10,
                    "p_value": binomtest(
                        min(n01, n10), n=n01 + n10, p=0.5, alternative="two-sided"
                    ).pvalue
                    if n01 + n10
                    else 1.0,
                }
                expected_mcnemar[comparison_key] = expected
                self.assertEqual(summary["mcnemar_tests"][comparison_key], expected)

            self.assertEqual(expected_mcnemar["vs_knn_resnet50"]["n01"], 1)
            self.assertEqual(expected_mcnemar["vs_knn_resnet50"]["n10"], 2)
            self.assertEqual(expected_mcnemar["vs_knn_color"]["n01"], 1)
            self.assertEqual(expected_mcnemar["vs_knn_color"]["n10"], 3)

            self.assertEqual(set(summary["mcnemar_tests"]), set(expected_mcnemar))
            for model_name in model_order:
                self.assertIn(model_name, report)
            report_lower = report.casefold()
            for report_section in ("calibrat", "per-class", "mcnemar"):
                self.assertIn(report_section, report_lower)
            self.assertGreater(report.count("|"), 20)
            for insect_class in CLASSES:
                self.assertIn(insect_class.slug, report)
            for metric_value in (
                expected_metrics["finetuned_resnet50"]["test_top1_acc"],
                expected_metrics["finetuned_resnet50"]["test_top3_acc"],
                expected_metrics["finetuned_resnet50"]["test_macro_f1"],
            ):
                formats = (
                    f"{metric_value:.4f}",
                    f"{metric_value:.3f}",
                    f"{metric_value:.2%}",
                    f"{metric_value:.1%}",
                )
                self.assertTrue(any(value in report for value in formats), formats)
            for expected in expected_mcnemar.values():
                p_value = expected["p_value"]
                self.assertTrue(
                    any(
                        value in report
                        for value in (
                            f"{p_value:.4f}",
                            f"{p_value:.3f}",
                            f"{p_value:.3e}",
                        )
                    )
                )

            self.assertEqual(
                set(summary["figures"]),
                {
                    "model_comparison.png",
                    "confusion_matrix.png",
                    "accuracy_coverage.png",
                    "sample_predictions.png",
                },
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            fixture = self._write_evaluation_project(project_root)
            linear_probe_path = fixture["output_paths"]["linear_probe_resnet50"]
            with np.load(linear_probe_path) as archive:
                swapped = {key: archive[key].copy() for key in archive.files}
            for key in ("test_paths", "test_logits", "test_probs", "test_preds"):
                swapped[key][[0, 1]] = swapped[key][[1, 0]]
            np.savez_compressed(linear_probe_path, **swapped)
            with self.assertRaises(ValueError):
                evaluate.run_evaluation(project_root)

        for invalid_calibration in (
            {"temperature": 0.1, "threshold": 0.5},
            {"temperature": 5.5, "threshold": 0.5},
            {"temperature": 1.5, "threshold": -0.01},
            {"temperature": 1.5, "threshold": 0.995},
        ):
            with self.subTest(invalid_calibration=invalid_calibration):
                with tempfile.TemporaryDirectory() as temp_dir:
                    project_root = Path(temp_dir)
                    self._write_evaluation_project(project_root)
                    calibration_path = (
                        project_root / "artifacts" / "checkpoints" / "calibration.json"
                    )
                    calibration_payload = {
                        "model_name": "finetuned_resnet50",
                        "temperature": invalid_calibration["temperature"],
                        "threshold": invalid_calibration["threshold"],
                        "target_accuracy": 0.90,
                        "target_met": True,
                    }
                    calibration_path.write_text(
                        json.dumps(calibration_payload), encoding="utf-8"
                    )
                    with self.assertRaises(ValueError):
                        evaluate.run_evaluation(project_root)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            fixture = self._write_evaluation_project(project_root)
            calibration_path = (
                project_root / "artifacts" / "checkpoints" / "calibration.json"
            )
            calibration_path.write_text(
                json.dumps(
                    {
                        "model_name": "knn_resnet50",
                        "temperature": 1.5,
                        "threshold": 0.5,
                        "target_accuracy": 0.90,
                        "target_met": True,
                    }
                ),
                encoding="utf-8",
            )
            evaluate.run_evaluation(project_root)
            with (project_root / "artifacts" / "metrics" / "summary.json").open(
                encoding="utf-8"
            ) as handle:
                summary = json.load(handle)

            self.assertEqual(summary["best_model_name"], "knn_resnet50")
            self.assertEqual(summary["mcnemar_proposed_model"], "finetuned_resnet50")
            self.assertEqual(
                set(summary["mcnemar_tests"]),
                {"vs_knn_resnet50", "vs_knn_color"},
            )
            proposed_predictions = fixture["predictions"]["finetuned_resnet50"][
                "test_preds"
            ]
            baseline_predictions = fixture["predictions"]["knn_resnet50"][
                "test_preds"
            ]
            test_labels = fixture["predictions"]["finetuned_resnet50"]["test_labels"]
            expected_comparison = evaluate.compute_mcnemar_test(
                test_labels, proposed_predictions, baseline_predictions
            )
            self.assertEqual(
                summary["mcnemar_tests"]["vs_knn_resnet50"]["n01"],
                expected_comparison["n01"],
            )
            self.assertEqual(
                summary["mcnemar_tests"]["vs_knn_resnet50"]["n10"],
                expected_comparison["n10"],
            )
            self.assertGreater(expected_comparison["discordant"], 0)

    # Catches missing, empty, reused, low-resolution, or invalid evaluation figures.
    def test_evaluate_generates_four_nonempty_figures(self):
        from unittest.mock import patch

        figure_names = (
            "model_comparison.png",
            "confusion_matrix.png",
            "accuracy_coverage.png",
            "sample_predictions.png",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            fixture = self._write_evaluation_project(project_root)
            finetuned_predictions = fixture["predictions"]["finetuned_resnet50"][
                "test_preds"
            ]
            true_labels = fixture["predictions"]["finetuned_resnet50"]["test_labels"]
            self.assertTrue(np.any(finetuned_predictions == true_labels))
            self.assertTrue(np.any(finetuned_predictions != true_labels))

            original_open = Image.open
            opened_image_paths = set()
            rendered_samples = []
            source_rgb_by_path = {}
            for image_path in fixture["image_paths"]:
                with original_open(image_path) as source_image:
                    source_rgb_by_path[image_path] = np.asarray(
                        source_image.convert("RGB")
                    ).copy()

            def capture_rendered_samples(ax, *args, **kwargs):
                image_argument = args[0] if args else kwargs.get("X")
                rendered_samples.append(np.asarray(image_argument).copy())
                return original_imshow(ax, *args, **kwargs)

            from matplotlib.axes import Axes

            original_imshow = Axes.imshow

            def track_image_open(image_file, *args, **kwargs):
                if isinstance(image_file, (str, Path)):
                    opened_image_paths.add(Path(image_file).resolve())
                return original_open(image_file, *args, **kwargs)

            with (
                patch.object(Image, "open", new=track_image_open),
                patch.object(Axes, "imshow", new=capture_rendered_samples),
            ):
                evaluate.run_evaluation(project_root)

            verified_paths = set(fixture["image_paths"])
            self.assertGreaterEqual(len(opened_image_paths & verified_paths), 2)
            self.assertGreaterEqual(len(rendered_samples), 2)
            self.assertLessEqual(opened_image_paths, verified_paths)
            rendered_path_arrays = []
            for rendered_array in rendered_samples:
                for image_path, source_rgb in source_rgb_by_path.items():
                    if np.array_equal(rendered_array, source_rgb):
                        rendered_path_arrays.append((image_path, rendered_array))
            self.assertGreaterEqual(
                len({image_path for image_path, _ in rendered_path_arrays}), 2,
                "Sample panels must plot RGB arrays from distinct verified images",
            )
            self.assertTrue(
                all(
                    np.array_equal(array, source_rgb_by_path[image_path])
                    for image_path, array in rendered_path_arrays
                ),
                "Sample panel arrays must match the exact RGB pixels from each image",
            )
            rendered_correctness = fixture["predictions"]["finetuned_resnet50"][
                "test_preds"
            ] == fixture["predictions"]["finetuned_resnet50"]["test_labels"]
            rendered_indices = {
                fixture["image_paths"].index(image_path)
                for image_path, _ in rendered_path_arrays
            }
            self.assertTrue(
                any(rendered_correctness[index] for index in rendered_indices),
                "At least one correctly classified sample must be plotted",
            )
            self.assertTrue(
                any(not rendered_correctness[index] for index in rendered_indices),
                "At least one misclassified sample must be plotted",
            )

            figures_dir = project_root / "artifacts" / "figures"
            figure_bytes = []
            for figure_name in figure_names:
                figure_path = figures_dir / figure_name
                with self.subTest(figure=figure_name):
                    self.assertTrue(figure_path.is_file())
                    self.assertGreater(figure_path.stat().st_size, 0)
                    figure_bytes.append(figure_path.read_bytes())
                    with Image.open(figure_path) as image:
                        self.assertEqual(image.format, "PNG")
                        dpi = image.info.get("dpi")
                        self.assertIsNotNone(dpi)
                        self.assertLessEqual(abs(dpi[0] - 300), 2)
                        self.assertLessEqual(abs(dpi[1] - 300), 2)
                        rgb_pixels = np.asarray(image.convert("RGB"))
                        self.assertGreater(float(rgb_pixels.std()), 5.0)

            self.assertEqual(
                len(set(figure_bytes)),
                len(figure_names),
                "Each evaluation figure must be distinct, not a copied placeholder",
            )


class TestDemoServer(unittest.TestCase):
    def test_demo_predictor_inference_calibration_tta_and_abstention(self):
        import torch
        from torch import nn

        class AsymmetricResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Identity()
                self.bn1 = nn.Identity()
                self.layer1 = nn.Identity()
                self.layer2 = nn.Identity()
                self.layer3 = nn.Identity()
                self.layer4 = nn.Identity()
                self.fc = nn.Linear(2048, 1000)
                self.active_predictor = None
                self.forward_checks = []

            def forward(self, images):
                if self.active_predictor is not None:
                    self.forward_checks.append(
                        (
                            self.active_predictor.lock.locked(),
                            torch.is_inference_mode_enabled(),
                        )
                    )
                features = images.new_zeros((images.shape[0], 2048))
                left_mean = images[:, 0, :, :112].mean(dim=(1, 2))
                right_mean = images[:, 0, :, 112:].mean(dim=(1, 2))
                features[:, 0] = left_mean - right_mean
                return self.fc(features)

        def softmax(logits):
            shifted = logits - np.max(logits)
            exponentials = np.exp(shifted)
            return exponentials / exponentials.sum()

        image = Image.new("RGB", (224, 224))
        pixels = image.load()
        for y in range(224):
            for x in range(224):
                pixels[x, y] = (240, 24, 12) if x < 112 else (12, 24, 240)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            checkpoints_dir.mkdir(parents=True)
            checkpoint_path = checkpoints_dir / "resnet50_finetuned.pt"
            (checkpoints_dir / "calibration.json").write_text(
                json.dumps(
                    {
                        "model_name": "finetuned_resnet50",
                        "temperature": 2.0,
                        "threshold": 0.99,
                    }
                ),
                encoding="utf-8",
            )

            def make_resnet50(*, weights):
                self.assertIsNone(weights)
                return AsymmetricResNet()

            with patch.object(train_finetune, "resnet50", side_effect=make_resnet50):
                checkpoint_model = train_finetune.build_resnet50_finetune_model(
                    num_classes=10, pretrained=False
                )

            classifier = checkpoint_model.fc[-1]
            with torch.no_grad():
                classifier.weight.zero_()
                classifier.weight[:, 0] = torch.tensor(
                    [0.30, -0.25, 0.12, 0.08, -0.08, 0.15, 0.04, -0.03, 0.02, -0.01]
                )
                classifier.bias.copy_(
                    torch.tensor([2.0, 1.5, 1.2, 0.9, 0.6, 0.3, 0.0, -0.2, -0.4, -0.6])
                )

            checkpoint_state = checkpoint_model.state_dict()
            loaded_models = []

            def load_predictor(*, use_tta):
                torch.save(
                    {"model_state_dict": checkpoint_state, "use_tta": use_tta},
                    checkpoint_path,
                )

                def make_loaded_resnet50(*, weights):
                    self.assertIsNone(weights)
                    model = AsymmetricResNet()
                    loaded_models.append(model)
                    return model

                with patch.object(
                    train_finetune, "resnet50", side_effect=make_loaded_resnet50
                ):
                    predictor = demo_server.load_demo_predictor(project_root)
                return predictor, loaded_models[-1]

            transformed_image = train_finetune.get_eval_transforms()(image)

            def assert_prediction_matches_reference(predictor, model, *, use_tta):
                model.eval()
                with torch.inference_mode():
                    original_logits = model(transformed_image.unsqueeze(0))[0].cpu().numpy()
                    if use_tta:
                        flipped_logits = model(
                            torch.flip(transformed_image, dims=(2,)).unsqueeze(0)
                        )[0].cpu().numpy()
                        self.assertFalse(
                            np.allclose(original_logits, flipped_logits, rtol=1e-6)
                        )
                        expected_logits = (original_logits + flipped_logits) / 2.0
                    else:
                        expected_logits = original_logits
                self.assertGreaterEqual(np.count_nonzero(expected_logits), 4)
                expected_probabilities = softmax(expected_logits / 2.0)
                self.assertGreater(np.count_nonzero(expected_probabilities), 3)
                model.active_predictor = predictor
                model.forward_checks.clear()
                result = demo_server.predict_image(predictor, image)
                expected_forward_count = 2 if use_tta else 1
                self.assertEqual(len(model.forward_checks), expected_forward_count)
                self.assertTrue(
                    all(lock_held for lock_held, _ in model.forward_checks)
                )
                self.assertTrue(
                    all(
                        inference_mode_enabled
                        for _, inference_mode_enabled in model.forward_checks
                    )
                )
                model.active_predictor = None

                self.assertEqual(len(result["probabilities"]), 10)
                self.assertTrue(
                    math.isclose(
                        sum(result["probabilities"]), 1.0, abs_tol=1e-5
                    )
                )
                np.testing.assert_allclose(
                    result["probabilities"], expected_probabilities, rtol=1e-6, atol=1e-7
                )
                ranked_indices = np.argsort(expected_probabilities)[::-1][:3]
                self.assertEqual(
                    [candidate["label_idx"] for candidate in result["top3"]],
                    ranked_indices.tolist(),
                )
                self.assertLess(
                    sum(candidate["confidence"] for candidate in result["top3"]),
                    1.0,
                )
                expected_fields = (
                    "label_idx",
                    "slug",
                    "display_name",
                    "scientific_name",
                    "confidence",
                    "wikipedia_url",
                )
                for rank, (candidate, label_idx) in enumerate(
                    zip(result["top3"], ranked_indices)
                ):
                    insect_class = CLASSES[int(label_idx)]
                    with self.subTest(use_tta=use_tta, rank=rank):
                        for field in expected_fields:
                            self.assertIn(field, candidate)
                        self.assertEqual(candidate["label_idx"], insect_class.idx)
                        self.assertEqual(candidate["slug"], insect_class.slug)
                        self.assertEqual(
                            candidate["display_name"], insect_class.display_name
                        )
                        self.assertEqual(
                            candidate["scientific_name"],
                            insect_class.scientific_name,
                        )
                        self.assertEqual(
                            candidate["wikipedia_url"], insect_class.wikipedia_url
                        )
                        self.assertAlmostEqual(
                            candidate["confidence"],
                            float(expected_probabilities[int(label_idx)]),
                            places=7,
                        )
                self.assertEqual(result["top1"], result["top3"][0])
                self.assertIsInstance(result["abstain"], bool)
                return result, expected_probabilities

            tta_predictor, tta_model = load_predictor(use_tta=True)
            tta_result, tta_probabilities = assert_prediction_matches_reference(
                tta_predictor, tta_model, use_tta=True
            )
            unaugmented_predictor, unaugmented_model = load_predictor(use_tta=False)
            _, unaugmented_probabilities = (
                assert_prediction_matches_reference(
                    unaugmented_predictor, unaugmented_model, use_tta=False
                )
            )
            self.assertFalse(
                np.allclose(tta_probabilities, unaugmented_probabilities, rtol=1e-6)
            )

            tta_predictor.threshold = tta_result["top1"]["confidence"] + 1e-6
            above_threshold = demo_server.predict_image(tta_predictor, image)
            self.assertIs(above_threshold["abstain"], True)
            self.assertTrue(above_threshold["abstention_message"])

            tta_predictor.threshold = tta_result["top1"]["confidence"]
            at_threshold = demo_server.predict_image(tta_predictor, image)
            self.assertEqual(
                at_threshold["top1"]["confidence"], tta_predictor.threshold
            )
            self.assertIs(at_threshold["abstain"], False)

    def test_demo_http_server_serves_ui_samples_and_predict_json(self):
        import torch
        from html.parser import HTMLParser
        from torch import nn

        class DemoResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Identity()
                self.bn1 = nn.Identity()
                self.layer1 = nn.Identity()
                self.layer2 = nn.Identity()
                self.layer3 = nn.Identity()
                self.layer4 = nn.Identity()
                self.fc = nn.Linear(2048, 1000)

            def forward(self, images):
                features = images.new_zeros((images.shape[0], 2048))
                features[:, 0] = images[:, 0].mean(dim=(1, 2))
                return self.fc(features)

        class SampleButtonParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.sample_buttons = 0
                self._button_depth = 0
                self._button_is_sample = False

            def handle_starttag(self, tag, attrs):
                if tag == "button":
                    self._button_depth += 1
                    self._button_is_sample = any(
                        "sample" in f"{name} {value}".casefold()
                        for name, value in attrs
                    )

            def handle_data(self, data):
                if self._button_depth and "sample" in data.casefold():
                    self._button_is_sample = True

            def handle_endtag(self, tag):
                if tag == "button" and self._button_depth:
                    if self._button_is_sample:
                        self.sample_buttons += 1
                    self._button_depth -= 1
                    if not self._button_depth:
                        self._button_is_sample = False

        parsed_args = demo_server._build_arg_parser().parse_args([])
        self.assertEqual(parsed_args.host, "127.0.0.1")
        self.assertEqual(parsed_args.port, 8000)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            manifests_dir = project_root / "data" / "manifests"
            checkpoints_dir.mkdir(parents=True)
            manifests_dir.mkdir(parents=True)
            (checkpoints_dir / "calibration.json").write_text(
                json.dumps(
                    {
                        "model_name": "finetuned_resnet50",
                        "temperature": 1.7,
                        "threshold": 0.1,
                    }
                ),
                encoding="utf-8",
            )

            model_load_calls = []

            def make_resnet50(*, weights):
                self.assertIsNone(weights)
                model_load_calls.append(weights)
                return DemoResNet()

            with patch.object(train_finetune, "resnet50", side_effect=make_resnet50):
                checkpoint_model = train_finetune.build_resnet50_finetune_model(
                    num_classes=10, pretrained=False
                )
            model_load_calls.clear()
            with torch.no_grad():
                checkpoint_model.fc[-1].weight.zero_()
                checkpoint_model.fc[-1].bias.copy_(
                    torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5])
                )
            torch.save(
                {
                    "model_state_dict": checkpoint_model.state_dict(),
                    "use_tta": False,
                },
                checkpoints_dir / "resnet50_finetuned.pt",
            )

            sample_rows = []
            sample_bytes = []
            image_dir = project_root / "data" / "images" / "verified"
            image_dir.mkdir(parents=True)
            for index, insect_class in enumerate(CLASSES[:3]):
                sample_path = image_dir / f"sample-{index}.jpg"
                sample_image = Image.new(
                    "RGB",
                    (48, 36),
                    color=(30 + 70 * index, 80 + 45 * index, 200 - 55 * index),
                )
                sample_image.save(sample_path, format="JPEG", quality=91)
                sample_bytes.append(sample_path.read_bytes())
                sample_rows.append(
                    {
                        "image_path": str(sample_path.relative_to(project_root)),
                        "label_idx": str(insect_class.idx),
                        "label_slug": insect_class.slug,
                    }
                )
            with (manifests_dir / "test_verified.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["image_path", "label_idx", "label_slug"]
                )
                writer.writeheader()
                writer.writerows(sample_rows)

            with patch.object(
                train_finetune, "resnet50", side_effect=make_resnet50
            ):
                server, predictor = demo_server.create_demo_server(
                    project_root, host="127.0.0.1", port=0
                )
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                host, port = server.server_address[:2]
                base_url = f"http://{host}:{port}"
                try:
                    with urlopen(f"{base_url}/") as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn(
                            "text/html", response.headers.get("Content-Type", "")
                        )
                        page = response.read().decode("utf-8")

                    page_lower = page.casefold()
                    self.assertIn("drag", page_lower)
                    self.assertIn("drop", page_lower)
                    self.assertRegex(page_lower, r"<input\b[^>]*type=[\"']file")
                    self.assertRegex(page_lower, r"<img\b[^>]*>")
                    self.assertIn("abortcontroller", page_lower)
                    self.assertIn("activerequestid", page_lower)
                    self.assertIn("clearprediction", page_lower)
                    for ui_feature in (
                        "preview",
                        "scientific",
                        "confidence",
                        "abstain",
                        "top-3",
                        "wikipedia",
                    ):
                        with self.subTest(ui_feature=ui_feature):
                            self.assertIn(ui_feature, page_lower)
                    sample_button_parser = SampleButtonParser()
                    sample_button_parser.feed(page)
                    self.assertEqual(sample_button_parser.sample_buttons, 3)

                    with urlopen(f"{base_url}/api/health") as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn(
                            "application/json",
                            response.headers.get("Content-Type", ""),
                        )
                        health = json.loads(response.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["model_name"], "finetuned_resnet50")
                    self.assertEqual(health["temperature"], 1.7)
                    self.assertEqual(health["threshold"], 0.1)
                    self.assertEqual(health["max_upload_bytes"], demo_server.MAX_UPLOAD_BYTES)
                    self.assertEqual(len(health["samples"]), 3)

                    for index, expected_bytes in enumerate(sample_bytes):
                        with self.subTest(sample_index=index):
                            with urlopen(f"{base_url}/api/sample/{index}") as response:
                                self.assertEqual(response.status, 200)
                                self.assertIn(
                                    "image/jpeg",
                                    response.headers.get("Content-Type", ""),
                                )
                                self.assertEqual(response.read(), expected_bytes)

                    def assert_prediction_response(response):
                        self.assertEqual(response.status, 200)
                        self.assertIn(
                            "application/json",
                            response.headers.get("Content-Type", ""),
                        )
                        result = json.loads(response.read().decode("utf-8"))
                        self.assertEqual(result["model_name"], "finetuned_resnet50")
                        self.assertEqual(result["temperature"], 1.7)
                        self.assertEqual(result["threshold"], 0.1)
                        self.assertEqual(len(result["probabilities"]), 10)
                        self.assertTrue(
                            math.isclose(
                                sum(result["probabilities"]), 1.0, abs_tol=1e-5
                            )
                        )
                        self.assertIsInstance(result["abstain"], bool)
                        self.assertGreaterEqual(result["latency_ms"], 0)
                        for prediction in (result["top1"], *result["top3"]):
                            for field in (
                                "label_idx",
                                "slug",
                                "display_name",
                                "scientific_name",
                                "confidence",
                                "wikipedia_url",
                            ):
                                self.assertIn(field, prediction)
                        self.assertEqual(len(result["top3"]), 3)
                        return result

                    upload_image = Image.new("RGB", (40, 40), color=(170, 45, 80))
                    upload_buffer = BytesIO()
                    upload_image.save(upload_buffer, format="JPEG")
                    upload_bytes = upload_buffer.getvalue()
                    boundary = "----DemoServerTestBoundary"
                    multipart_body = (
                        f"--{boundary}\r\n"
                        'Content-Disposition: form-data; name="file"; filename="upload.jpg"\r\n'
                        "Content-Type: image/jpeg\r\n\r\n"
                    ).encode("ascii") + upload_bytes + f"\r\n--{boundary}--\r\n".encode(
                        "ascii"
                    )
                    multipart_request = Request(
                        f"{base_url}/api/predict",
                        data=multipart_body,
                        headers={
                            "Content-Type": f"multipart/form-data; boundary={boundary}"
                        },
                        method="POST",
                    )
                    with urlopen(multipart_request) as response:
                        multipart_result = assert_prediction_response(response)

                    sample_request = Request(
                        f"{base_url}/api/predict",
                        data=json.dumps({"sample_idx": 0}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(sample_request) as response:
                        sample_result = assert_prediction_response(response)
                    self.assertEqual(
                        multipart_result["model_name"], sample_result["model_name"]
                    )
                    self.assertEqual(len(model_load_calls), 1)
                    self.assertIsNotNone(predictor)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()

    def test_demo_http_server_rejects_invalid_uploads_and_traversal(self):
        import torch
        from torch import nn

        class DemoResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Identity()
                self.bn1 = nn.Identity()
                self.layer1 = nn.Identity()
                self.layer2 = nn.Identity()
                self.layer3 = nn.Identity()
                self.layer4 = nn.Identity()
                self.fc = nn.Linear(2048, 1000)

            def forward(self, images):
                features = images.new_zeros((images.shape[0], 2048))
                features[:, 0] = images[:, 0].mean(dim=(1, 2))
                return self.fc(features)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            checkpoints_dir = project_root / "artifacts" / "checkpoints"
            manifests_dir = project_root / "data" / "manifests"
            checkpoints_dir.mkdir(parents=True)
            manifests_dir.mkdir(parents=True)
            (checkpoints_dir / "calibration.json").write_text(
                json.dumps(
                    {
                        "model_name": "finetuned_resnet50",
                        "temperature": 1.5,
                        "threshold": 0.2,
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(
                train_finetune, "resnet50", side_effect=lambda *, weights: DemoResNet()
            ):
                checkpoint_model = train_finetune.build_resnet50_finetune_model(
                    num_classes=10, pretrained=False
                )
            torch.save(
                {
                    "model_state_dict": checkpoint_model.state_dict(),
                    "use_tta": False,
                },
                checkpoints_dir / "resnet50_finetuned.pt",
            )

            samples_dir = project_root / "data" / "images" / "verified"
            samples_dir.mkdir(parents=True)
            sample_path = samples_dir / "sample.jpg"
            Image.new("RGB", (40, 30), color=(100, 150, 200)).save(
                sample_path, format="JPEG"
            )
            with (manifests_dir / "test_verified.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["image_path", "label_idx", "label_slug"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "image_path": str(sample_path.relative_to(project_root)),
                        "label_idx": str(CLASSES[0].idx),
                        "label_slug": CLASSES[0].slug,
                    }
                )

            secret_path = project_root / "secret.txt"
            secret_content = "SAMPLE-TRAVERSAL-SENTINEL-DO-NOT-READ"
            secret_path.write_text(secret_content, encoding="utf-8")
            predict_calls = []
            real_predict_image = demo_server.predict_image
            valid_jpeg = BytesIO()
            Image.new("RGB", (1, 1), color=(90, 130, 170)).save(
                valid_jpeg, format="JPEG", quality=10, optimize=True
            )
            valid_jpeg_bytes = valid_jpeg.getvalue()

            def counted_predict_image(predictor, image):
                predict_calls.append(image.size)
                return real_predict_image(predictor, image)

            with (
                patch.object(
                    train_finetune,
                    "resnet50",
                    side_effect=lambda *, weights: DemoResNet(),
                ),
                patch.object(
                    demo_server, "predict_image", side_effect=counted_predict_image
                ),
            ):
                server, _ = demo_server.create_demo_server(
                    project_root,
                    host="127.0.0.1",
                    port=0,
                    max_upload_bytes=512,
                )
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                port = server.server_address[1]
                try:
                    rejected_posts = (
                        ("empty body", b"", "application/octet-stream", 400),
                        (
                            "malformed multipart",
                            b"--broken-boundary\r\nnot a valid part",
                            "multipart/form-data; boundary=broken-boundary",
                            400,
                        ),
                        (
                            "valid JPEG with invalid multipart closing framing",
                            (
                                b"--test-boundary\r\n"
                                b'Content-Disposition: form-data; name="file"; '
                                b'filename="valid.jpg"\r\n'
                                b"Content-Type: image/jpeg\r\n\r\n"
                                + valid_jpeg_bytes
                                + b"\r\n--test-boundary--trailing-garbage"
                            ),
                            "multipart/form-data; boundary=test-boundary",
                            400,
                        ),
                        (
                            "valid jpeg followed by part missing disposition",
                            (
                                b"--test-boundary\r\n"
                                b'Content-Disposition: form-data; name="file"; '
                                b'filename="valid.jpg"\r\n'
                                b"Content-Type: image/jpeg\r\n\r\n"
                                + valid_jpeg_bytes
                                + b"\r\n--test-boundary\r\n"
                                b"Content-Type: text/plain\r\n\r\n"
                                b"second part without disposition\r\n"
                                b"--test-boundary--\r\n"
                            ),
                            "multipart/form-data; boundary=test-boundary",
                            400,
                        ),
                        (
                            "corrupt image",
                            b"this is not a decodable image payload",
                            "application/octet-stream",
                            400,
                        ),
                        (
                            "oversized request",
                            b"x" * 513,
                            "application/octet-stream",
                            413,
                        ),
                    )
                    malformed_jpeg_body = rejected_posts[2][1]
                    self.assertLessEqual(len(malformed_jpeg_body), 512)
                    missing_disposition_body = rejected_posts[3][1]
                    self.assertLessEqual(len(missing_disposition_body), 512)
                    for name, body, content_type, expected_status in rejected_posts:
                        request = Request(
                            f"http://127.0.0.1:{port}/api/predict",
                            data=body,
                            headers={"Content-Type": content_type},
                            method="POST",
                        )
                        with self.subTest(rejected_post=name):
                            try:
                                urlopen(request)
                            except HTTPError as error:
                                self.assertEqual(error.code, expected_status)
                                self.assertIn(
                                    "application/json",
                                    error.headers.get("Content-Type", ""),
                                )
                                error_body = error.read().decode(
                                    "utf-8", errors="replace"
                                )
                                self.assertNotIn(secret_content, error_body)
                                self.assertTrue(
                                    json.loads(error_body).get("error")
                                )
                            else:
                                self.fail(
                                    f"Expected {expected_status} for {name}"
                                )

                    traversal_paths = (
                        ("unknown index", "/api/sample/999", {404}),
                        (
                            "raw traversal",
                            "/api/sample/../../secret.txt",
                            {400, 404},
                        ),
                        (
                            "encoded traversal",
                            "/api/sample/%2e%2e%2fsecret.txt",
                            {400, 404},
                        ),
                    )
                    for name, path, expected_statuses in traversal_paths:
                        request = Request(f"http://127.0.0.1:{port}{path}")
                        with self.subTest(traversal=name):
                            try:
                                urlopen(request)
                            except HTTPError as error:
                                self.assertIn(error.code, expected_statuses)
                                response_body = error.read().decode(
                                    "utf-8", errors="replace"
                                )
                                self.assertNotIn(secret_content, response_body)
                            else:
                                self.fail(
                                    f"Expected traversal request {name} to be rejected"
                                )

                    self.assertEqual(predict_calls, [])
                    self.assertEqual(secret_path.read_text(encoding="utf-8"), secret_content)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()
