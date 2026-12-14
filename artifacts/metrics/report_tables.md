# Evaluation Report Tables

Selected model (chosen strictly on validation): `finetuned_resnet50`

## Model Comparison

| Model | Val Top-1 Acc | Val Top-3 Acc | Val Macro-F1 | Test Top-1 Acc | Test Top-3 Acc | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `knn_color` | 0.2040 | 0.4020 | 0.1978 | 0.1480 | 0.3840 | 0.1414 |
| `knn_resnet50` | 0.7560 | 0.9000 | 0.7566 | 0.6720 | 0.8560 | 0.6668 |
| `linear_probe_efficientnet_b0` | 0.7700 | 0.9280 | 0.7715 | 0.7280 | 0.8840 | 0.7158 |
| `linear_probe_resnet50` | 0.8040 | 0.9600 | 0.8047 | 0.7600 | 0.9080 | 0.7515 |
| `finetuned_resnet50` | 0.8640 | 0.9620 | 0.8656 | 0.7480 | 0.9360 | 0.7370 |

## Per-Class Test F1

| Class Slug | Display Name | `knn_color` | `knn_resnet50` | `linear_probe_efficientnet_b0` | `linear_probe_resnet50` | `finetuned_resnet50` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `beetles` | Beetles | 0.1333 | 0.5957 | 0.7368 | 0.8000 | 0.7797 |
| `butterflies_moths` | Butterflies & Moths | 0.0364 | 0.5909 | 0.7234 | 0.7083 | 0.7451 |
| `bees` | Bees | 0.0000 | 0.7391 | 0.7660 | 0.7143 | 0.7727 |
| `wasps` | Wasps | 0.1053 | 0.3256 | 0.5405 | 0.5263 | 0.4324 |
| `ants` | Ants | 0.2000 | 0.5357 | 0.5769 | 0.6400 | 0.6383 |
| `flies` | Flies | 0.1429 | 0.7308 | 0.7547 | 0.7500 | 0.7636 |
| `true_bugs` | True Bugs | 0.2308 | 0.4364 | 0.4186 | 0.6038 | 0.5098 |
| `dragonflies_damselflies` | Dragonflies & Damselflies | 0.2000 | 0.8772 | 0.9259 | 0.8929 | 0.8772 |
| `grasshoppers_crickets` | Grasshoppers & Crickets | 0.1200 | 0.8750 | 0.7719 | 0.8980 | 0.8511 |
| `mantises` | Mantises | 0.2456 | 0.9615 | 0.9434 | 0.9811 | 1.0000 |

## Calibration & Abstention Summary

- Calibrated model: `finetuned_resnet50`
- Temperature `T`: `0.7186`
- Abstention threshold `tau*`: `0.5300`

| Split | ECE Before | ECE After | NLL Before | NLL After | Acc @ tau* | Coverage @ tau* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.1044 | 0.0309 | 0.5347 | 0.4816 | 0.9007 | 0.9060 |
| Test | 0.0722 | 0.0650 | 0.7733 | 0.7409 | 0.8586 | 0.7920 |

## McNemar Significance Tests

- Proposed model (`mcnemar_proposed_model`): `finetuned_resnet50`

| Comparison | Baseline | n01 (Proposed Wrong, Baseline Right) | n10 (Proposed Right, Baseline Wrong) | Discordant | Two-Sided Exact p-value |
| --- | --- | ---: | ---: | ---: | ---: |
| `vs_knn_resnet50` | `knn_resnet50` | 12 | 31 | 43 | 0.0054 |
| `vs_knn_color` | `knn_color` | 8 | 158 | 166 | 2.712e-37 |
