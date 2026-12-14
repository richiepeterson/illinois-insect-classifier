import unittest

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
