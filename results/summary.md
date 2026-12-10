## Detectors (449 test responses, 158 hallucinated)

| Detector | Response AUROC [95% CI] | Response AUPRC | Response F1 (P / R) | Sentence AUROC | Sentence F1 | ms / response |
|---|---|---|---|---|---|---|
| lexical | 0.748 [0.701, 0.791] | 0.541 | 0.621 (0.46 / 0.95) | 0.729 | 0.243 | 0 |
| full-small | 0.666 [0.618, 0.716] | 0.457 | 0.577 (0.42 / 0.91) | 0.523 | 0.156 | 504 |
| full-base | 0.752 [0.707, 0.796] | 0.545 | 0.616 (0.49 / 0.82) | 0.649 | 0.201 | 1107 |
| windowed-small | 0.653 [0.601, 0.704] | 0.431 | 0.596 (0.44 / 0.92) | 0.669 | 0.211 | 603 |
| windowed-base | 0.751 [0.706, 0.796] | 0.564 | 0.638 (0.49 / 0.93) | 0.772 | 0.270 | 1055 |

## Response-level AUROC by task

| Detector | Data2txt (97/151 hallucinated) | QA (27/147 hallucinated) | Summary (34/151 hallucinated) |
|---|---|---|---|
| lexical | 0.620 | 0.719 | 0.692 |
| full-small | 0.452 | 0.611 | 0.631 |
| full-base | 0.494 | 0.665 | 0.678 |
| windowed-small | 0.454 | 0.719 | 0.725 |
| windowed-base | 0.592 | 0.760 | 0.826 |

## windowed-base (best sentence-level detector) by task

| Task | Responses | Hallucinated | AUROC | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| Data2txt | 151 | 97 | 0.592 | 0.771 | 0.65 | 0.94 |
| QA | 147 | 27 | 0.760 | 0.505 | 0.36 | 0.85 |
| Summary | 151 | 34 | 0.826 | 0.492 | 0.33 | 0.97 |

## windowed-base: conformal recall guarantee (sentence level)

| Target recall | Test recall | False alarms on supported sentences | Precision |
|---|---|---|---|
| 95% | 97.0% | 70.6% | 0.11 |
| 90% | 92.2% | 59.7% | 0.12 |
| 80% | 84.4% | 43.0% | 0.15 |
| 70% | 74.0% | 34.9% | 0.16 |
