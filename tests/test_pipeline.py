import unittest

import csv
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import patch

from PIL import Image

import src.data_inat as data_inat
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
