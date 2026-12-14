# Dataset Card: Illinois Wild Insect Classifier (10 Taxonomic Groups)

## 1. Dataset Overview

This dataset supports 10-class wild insect image classification for Illinois field observations (`src/taxonomy.py`). To prevent data leakage and avoid evaluating on an existing ML benchmark, the training/validation data and the held-out test data are sourced from **completely separate platforms**:

- **Train & Validation (`2,500` images total):** Sourced from the **iNaturalist API** (`place_id=35`, Illinois), split `80/20` using observer-grouped stratification (`StratifiedGroupKFold(n_splits=5)`, `seed=42`).
- **Held-Out Test (`250` verified images from `343` candidates):** Sourced exclusively from the **Wikimedia Commons MediaWiki API** (`commons.wikimedia.org/w/api.php`), filtered for non-iNaturalist wild photographs, perceptually deduplicated against all `2,500` train+val images and self-collisions via 64-bit `dhash`, and manually verified image-by-image (`src/verify_ui.py`).

Raw image binaries (`data/images/`) are excluded from the GitHub repository via `.gitignore` due to storage size and third-party Creative Commons licensing. Full reproducible manifests (`data/manifests/*.csv`) containing exact source URLs, licenses, attributions, and deterministic collection scripts (`src/data_inat.py`, `src/data_test.py`) are committed in the repository.

---

## 2. Taxonomic Scope & Split Counts

| `idx` | `slug` | Display Name | Scientific Name | iNat `taxon_id` | Wikipedia Reference | Train | Val | Test Candidates | Test Verified | Test Rejected |
| ---: | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | `beetles` | Beetles | *Coleoptera* | 47208 | https://en.wikipedia.org/wiki/Beetle | 200 | 50 | 35 | 30 | 5 |
| 1 | `butterflies_moths` | Butterflies & Moths | *Lepidoptera* | 47157 | https://en.wikipedia.org/wiki/Lepidoptera | 200 | 50 | 35 | 23 | 12 |
| 2 | `bees` | Bees | *Anthophila* | 630955 | https://en.wikipedia.org/wiki/Bee | 200 | 50 | 35 | 24 | 11 |
| 3 | `wasps` | Wasps | *Vespidae* | 52747 | https://en.wikipedia.org/wiki/Vespidae | 200 | 50 | 32 | 24 | 8 |
| 4 | `ants` | Ants | *Formicidae* | 47336 | https://en.wikipedia.org/wiki/Ant | 200 | 50 | 31 | 23 | 8 |
| 5 | `flies` | Flies | *Diptera* | 47822 | https://en.wikipedia.org/wiki/Fly | 200 | 50 | 35 | 22 | 13 |
| 6 | `true_bugs` | True Bugs | *Hemiptera* | 47744 | https://en.wikipedia.org/wiki/Hemiptera | 200 | 50 | 35 | 27 | 8 |
| 7 | `dragonflies_damselflies` | Dragonflies & Damselflies | *Odonata* | 47792 | https://en.wikipedia.org/wiki/Odonata | 200 | 50 | 35 | 25 | 10 |
| 8 | `grasshoppers_crickets` | Grasshoppers & Crickets | *Orthoptera* | 47651 | https://en.wikipedia.org/wiki/Orthoptera | 200 | 50 | 35 | 26 | 9 |
| 9 | `mantises` | Mantises | *Mantodea* | 48112 | https://en.wikipedia.org/wiki/Mantis | 200 | 50 | 35 | 26 | 9 |
| **Total** | | | | | | **2,000** | **500** | **343** | **250** | **93** |

---

## 3. Data Collection, Curation & Anti-Leakage Hygiene

### 3.1 Train & Validation Sets (`src/data_inat.py`)

- **API Query Constraints:**
  - Geography: `place_id=35` (Illinois, USA)
  - Quality & Media: `quality_grade=research`, `photos=true`
  - Life Stage: `term_id=1`, `term_value_id=2` (adult life stage only)
  - Allowed Licenses: `photo_license=cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa`
- **Observer Caps & Resolution Gate:**
  - Maximum `1` photo per observation (`obs_id`).
  - Maximum `2` observations per `observer_id` per class to limit photographer/camera/background bias.
  - Minimum image dimension `>= 128 px` on both width and height.
  - Exactly `250` valid images collected per class (`2,500` total).
- **Observer-Grouped Stratified Split:**
  - `StratifiedGroupKFold(n_splits=5)` grouped by `observer_id` with `seed=42`.
  - Produces `data/manifests/train.csv` (`2,000` rows, `200`/class) and `data/manifests/val.csv` (`500` rows, `50`/class).
  - **Zero shared `observer_id`** between `train.csv` and `val.csv`, ensuring validation measures generalization to unseen photographers and shooting conditions.

### 3.2 Held-Out Test Set (`src/data_test.py` + `src/verify_ui.py`)

- **Independent Source:** Wikimedia Commons MediaWiki API (`commons.wikimedia.org/w/api.php`), querying ordered Illinois -> United States -> species fallback categories defined in `src/taxonomy.py`.
- **Technical & Metadata Filtering:**
  - JPEG/PNG files only, with `width >= 224 px` and `height >= 128 px`.
  - Metadata keyword exclusion filter removing candidates containing `inaturalist`, `diagram`, `illustration`, `drawing`, `map`, `pinned`, or `specimen`.
- **Cross-Split Perceptual Deduplication:**
  - Computes 64-bit `dhash` (9x8 grayscale difference hash) for all `2,500` iNaturalist train+val images and every incoming test candidate.
  - Drops any candidate with Hamming distance `<= 8` against any train/val image or any previously accepted test candidate (self-collisions), yielding `343` unique candidates (`data/manifests/test_candidates.csv`).
- **Manual Human Verification (`src/verify_ui.py`):**
  - All `343` candidates were inspected manually through a local verification web UI.
  - Result: **`250` verified wild insect photographs** (`data/manifests/test_verified.csv`: `wikimedia=250`, `personal=0`, zero `iNaturalist` sources) and **`93` rejected candidates** (`data/manifests/test_rejected.csv`).

---

## 4. Manifest Files & Schemas

All manifests live under `data/manifests/`:

- `train.csv` (`2,000` rows) & `val.csv` (`500` rows):
  `image_path, label_idx, label_slug, obs_id, observer_id, species_name, license, photo_url, attribution`
- `test_candidates.csv` (`343` rows):
  `image_path, label_idx, label_slug, source, source_url, title, description, categories, license, attribution, dhash`
- `test_verified.csv` (`250` rows):
  `image_path, label_idx, label_slug, source, source_url, license, attribution, verified_at`
- `test_rejected.csv` (`93` rows):
  `image_path, reason, rejected_at`

---

## 5. Reproduction & Licensing Notes

- **Reproducing downloads:** Run `python -m src.data_inat --project-root .` and `python -m src.data_test --project-root .` from `project/`. Note that external API availability or upstream photo removals can alter live re-scrapes; the exact URLs and attributions used in this study are frozen in `data/manifests/*.csv`.
- **Licensing:** All images retain their original Creative Commons or public domain licenses (`cc0`, `cc-by`, `cc-by-sa`, `cc-by-nc`, `cc-by-nc-sa` on iNaturalist; CC/PD licenses recorded per row on Wikimedia Commons). Attribution strings are preserved per item in the manifests.
- **Known Limitations:**
  - **Adult-only scope:** Larvae, nymphs, pupae, and eggs are excluded.
  - **Synthetic class balance:** Training/validation (`200`/`50` per class) and test (`22`–`30` per class) are balanced by design rather than weighted by wild Illinois encounter rates.
  - **Geographic & domain shift:** Wikimedia Commons category fallbacks to United States categories introduce mild geographic and photographic-style shift relative to iNaturalist Illinois observations.
  - **Fine-grained mimicry:** Morphological overlap and Batesian mimicry among *Vespidae* (wasps), *Anthophila* (bees), and *Diptera* (flies) remain a primary source of label confusion.
