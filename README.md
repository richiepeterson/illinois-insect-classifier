# Illinois Wild Insect Classifier

Calibrated 10-class wild insect taxonomic classifier (`ResNet-50` partial fine-tuning + 2-view horizontal-flip TTA + temperature scaling + confidence-based abstention) trained on observer-grouped iNaturalist Illinois observations and evaluated on an independent, perceptually deduplicated, human-verified Wikimedia Commons test set.

## Key Results

| Model | Val Top-1 | Val Top-3 | Val Macro-F1 | Test Top-1 | Test Top-3 | Test Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `knn_color` (240-d HSV+RGB, `k=7, distance`) | 0.2040 | 0.4020 | 0.1978 | 0.1480 | 0.3840 | 0.1414 |
| `knn_resnet50` (2048-d cosine, `k=15, uniform`) | 0.7560 | 0.9000 | 0.7566 | 0.6720 | 0.8560 | 0.6668 |
| `linear_probe_efficientnet_b0` (`C=10.0`) | 0.7700 | 0.9280 | 0.7715 | 0.7280 | 0.8840 | 0.7158 |
| `linear_probe_resnet50` (`C=10.0`) | 0.8040 | 0.9600 | 0.8047 | 0.7600 | 0.9080 | 0.7515 |
| `finetuned_resnet50` (selected on Val) | **0.8640** | **0.9620** | **0.8656** | 0.7480 | **0.9360** | 0.7370 |

- **Calibration & Selective Abstention (`finetuned_resnet50`):**
  - Temperature `T = 0.7186`, abstention threshold `tau* = 0.5300` (fit strictly on validation).
  - **Validation:** ECE `0.1044 -> 0.0309`, NLL `0.5347 -> 0.4816`, selective accuracy `0.9007` at `0.9060` coverage (`target >= 0.90` met).
  - **Held-Out Test:** ECE `0.0722 -> 0.0650`, NLL `0.7733 -> 0.7409`, selective accuracy **`0.8586`** at `0.7920` coverage (`+11.06` percentage-point accuracy lift over unfiltered `0.7480` Top-1).
- **McNemar Exact Two-Sided Significance Tests (Held-Out Test):**
  - `finetuned_resnet50` vs `knn_resnet50`: `n01=12`, `n10=31`, discordant `43`, `p = 0.0054`.
  - `finetuned_resnet50` vs `knn_color`: `n01=8`, `n10=158`, discordant `166`, `p = 2.712e-37`.

## Repository Layout

```text
project/
├── app/
│   └── demo_server.py          # Local interactive web app (http://127.0.0.1:8000)
├── artifacts/
│   ├── checkpoints/            # Saved models & calibration.json (binary weights gitignored)
│   ├── embeddings/             # Cached feature .npz files (gitignored)
│   ├── figures/                # model_comparison.png, confusion_matrix.png,
│   │                           # accuracy_coverage.png, sample_predictions.png
│   └── metrics/                # summary.json, report_tables.md, val_sweeps.csv,
│                               # finetune_history.csv, finetuned_logits.npz
├── data/
│   └── manifests/              # train.csv, val.csv, test_candidates.csv,
│                               # test_verified.csv, test_rejected.csv
├── src/
│   ├── taxonomy.py             # 10 taxonomic classes, iNat taxon IDs, Wikimedia categories, Wikipedia URLs
│   ├── data_inat.py            # iNaturalist downloader & StratifiedGroupKFold (seed=42) splitter
│   ├── data_test.py            # Wikimedia Commons downloader, keyword filter & dHash deduplication
│   ├── verify_ui.py            # Local manual verification UI for test candidates
│   ├── features.py             # 240-d HSV+RGB, ResNet-50, and EfficientNet-B0 feature extraction
│   ├── train_baselines.py      # kNN and linear-probe hyperparameter sweeps
│   ├── train_finetune.py       # Partial ResNet-50 fine-tuning (layer4 + Dropout head) & 2-view TTA
│   ├── calibration.py          # Temperature scaling (T) and selective threshold (tau*) optimization
│   └── evaluate.py             # Frozen evaluation, McNemar tests, figures, and report tables
├── tests/
│   └── test_pipeline.py        # Pipeline unit tests
└── DATA_CARD.md                # Full dataset documentation, schema, and licensing notes
```

## Dataset & Licensing Note

Raw image binaries (`data/images/`), cached embeddings (`artifacts/embeddings/`), and binary model checkpoints (`*.pt`, `*.pkl`, `*.joblib`) are excluded via `.gitignore` due to storage size and third-party Creative Commons photo licensing. Full dataset manifests (`data/manifests/*.csv`) with exact URLs, licenses, and attributions, alongside deterministic download scripts (`src/data_inat.py`, `src/data_test.py`), are tracked in this repository. See [`DATA_CARD.md`](DATA_CARD.md) for complete dataset details.

## Running the Interactive Demo

From the `project/` directory (requires local checkpoint `artifacts/checkpoints/resnet50_finetuned.pt` and `artifacts/checkpoints/calibration.json`):

```bash
python -m app.demo_server --project-root . --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser. The UI provides:
- Drag-and-drop / file-picker image upload (`POST /api/predict`).
- `3` preloaded verified held-out test samples (`GET /api/sample/{0,1,2}`).
- Calibrated Top-3 class predictions (`T = 0.7186`) with confidence bars and Wikipedia reference links.
- Explicit abstention warning when maximum calibrated confidence is below `53.0%` (`tau* = 0.5300`).

## Reproducing the End-to-End Pipeline

Run all commands from `project/`:

```bash
# 1. Collect & split iNaturalist Illinois train/val (2,000 / 500)
python -m src.data_inat --project-root . --target-per-class 250 --val-ratio 0.2 --seed 42

# 2. Collect & deduplicate Wikimedia Commons test candidates (343 candidates)
python -m src.data_test --project-root . --target-per-class 35 --max-hamming 8

# 3. Manually inspect and verify held-out test candidates (250 verified, 93 rejected)
python -m src.verify_ui --project-root . --host 127.0.0.1 --port 8765

# 4. Extract color, ResNet-50, and EfficientNet-B0 features
python -m src.features --project-root .

# 5. Train & sweep kNN and linear-probe baselines strictly on validation
python -m src.train_baselines --project-root .

# 6. Partially fine-tune ResNet-50 (7 epochs, layer4 + fc) and compute 2-view TTA val logits
python -m src.train_finetune --project-root .

# 7. Fit temperature T and abstention threshold tau* strictly on validation logits
python -m src.calibration --project-root .

# 8. Freeze model selection and emit held-out test outputs for baselines & fine-tuned ResNet-50
python -m src.train_baselines --project-root . --include-test
python -m src.train_finetune --project-root . --eval-only --include-test

# 9. Run frozen evaluation, McNemar significance tests, and generate figures/tables
python -m src.evaluate --project-root .

# 10. Run unit test suite (41 tests)
python -m unittest discover -s tests -p "test_*.py" -v
```

## Acknowledgments

AI coding assistance was used for software implementation, test scaffolding, and documentation formatting; all experiments, manual dataset verification, slides, and video narration were conducted and verified by the author.
