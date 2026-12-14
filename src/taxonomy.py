from dataclasses import dataclass


@dataclass(frozen=True)
class InsectClass:
    idx: int
    slug: str
    display_name: str
    scientific_name: str
    inat_taxon_id: int
    wikimedia_categories: tuple[str, ...]
    wikipedia_url: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "wikimedia_categories",
            tuple(dict.fromkeys(self.wikimedia_categories)),
        )


CLASSES: tuple[InsectClass, ...] = (
    InsectClass(
        idx=0,
        slug="beetles",
        display_name="Beetles",
        scientific_name="Coleoptera",
        inat_taxon_id=47208,
        wikimedia_categories=(
            "Category:Coleoptera of Illinois",
            "Category:Coleoptera of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Beetle",
    ),
    InsectClass(
        idx=1,
        slug="butterflies_moths",
        display_name="Butterflies & Moths",
        scientific_name="Lepidoptera",
        inat_taxon_id=47157,
        wikimedia_categories=(
            "Category:Lepidoptera of Illinois",
            "Category:Lepidoptera of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Lepidoptera",
    ),
    InsectClass(
        idx=2,
        slug="bees",
        display_name="Bees",
        scientific_name="Anthophila",
        inat_taxon_id=630955,
        wikimedia_categories=(
            "Category:Anthophila of United States",
            "Category:Anthophila of the United States",
            "Category:Bees of the United States",
            "Category:Hymenoptera of Illinois",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Bee",
    ),
    InsectClass(
        idx=3,
        slug="wasps",
        display_name="Wasps",
        scientific_name="Vespidae",
        inat_taxon_id=52747,
        wikimedia_categories=(
            "Category:Vespidae of United States",
            "Category:Vespidae of the United States",
            "Category:Wasps of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Vespidae",
    ),
    InsectClass(
        idx=4,
        slug="ants",
        display_name="Ants",
        scientific_name="Formicidae",
        inat_taxon_id=47336,
        wikimedia_categories=(
            "Category:Formicidae of United States",
            "Category:Formicidae of the United States",
            "Category:Ants of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Ant",
    ),
    InsectClass(
        idx=5,
        slug="flies",
        display_name="Flies",
        scientific_name="Diptera",
        inat_taxon_id=47822,
        wikimedia_categories=(
            "Category:Diptera of Illinois",
            "Category:Diptera of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Fly",
    ),
    InsectClass(
        idx=6,
        slug="true_bugs",
        display_name="True Bugs",
        scientific_name="Hemiptera",
        inat_taxon_id=47744,
        wikimedia_categories=(
            "Category:Hemiptera of Illinois",
            "Category:Hemiptera of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Hemiptera",
    ),
    InsectClass(
        idx=7,
        slug="dragonflies_damselflies",
        display_name="Dragonflies & Damselflies",
        scientific_name="Odonata",
        inat_taxon_id=47792,
        wikimedia_categories=(
            "Category:Odonata of Illinois",
            "Category:Odonata of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Odonata",
    ),
    InsectClass(
        idx=8,
        slug="grasshoppers_crickets",
        display_name="Grasshoppers & Crickets",
        scientific_name="Orthoptera",
        inat_taxon_id=47651,
        wikimedia_categories=(
            "Category:Orthoptera of Illinois",
            "Category:Orthoptera of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Orthoptera",
    ),
    InsectClass(
        idx=9,
        slug="mantises",
        display_name="Mantises",
        scientific_name="Mantodea",
        inat_taxon_id=48112,
        wikimedia_categories=(
            "Category:Mantodea of Illinois",
            "Category:Tenodera sinensis",
            "Category:Stagmomantis carolina",
            "Category:Mantodea of the United States",
        ),
        wikipedia_url="https://en.wikipedia.org/wiki/Mantis",
    ),
)

SLUG_TO_IDX: dict[str, int] = {c.slug: c.idx for c in CLASSES}
IDX_TO_CLASS: dict[int, InsectClass] = {c.idx: c for c in CLASSES}
NUM_CLASSES: int = len(CLASSES)
