# Phase 2 teacher (teacher-smoke)

Generated 2026-12-19 on the **val** split. Each model's threshold was chosen on validation data to catch 90% of spoilers. Compare models by false-blur rate and PR-AUC.

> **Smoke run, not a quality result.** 2,000 training sentences on a 4-core CPU in 8 minutes, to prove the
> pipeline end to end. Only 54 validation spoilers, so these numbers are very noisy.

> Model answerdotai/ModernBERT-base, config configs/teacher-smoke.yaml.
> Data: ../data/processed/goodreads-5pct.jsonl (train 2000, val 2000).

| Model | Sentences | Spoilers | Threshold | Recall | False-blur rate | Precision | PR-AUC | Calibration error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| teacher | 2000 | 54 | 0.002 | 0.907 | 0.710 | 0.034 | 0.141 | 0.023 |

## Slices: teacher

**By source**

| Group | Sentences | Spoilers | Recall | False-blur rate |
| --- | --- | --- | --- | --- |
| goodreads | 2000 | 54 | 0.907 | 0.710 |

**By length**

| Group | Sentences | Spoilers | Recall | False-blur rate |
| --- | --- | --- | --- | --- |
| long (>25) | 316 | 9 | 1.000 | 0.876 |
| medium (10-25) | 1009 | 27 | 0.963 | 0.718 |
| short (<10 words) | 675 | 18 | 0.778 | 0.619 |

**By title mention**

| Group | Sentences | Spoilers | Recall | False-blur rate |
| --- | --- | --- | --- | --- |
| doesn't name it | 1279 | 28 | 0.964 | 0.708 |
| names the title | 56 | 0 | n/a | 0.839 |
| title unknown | 665 | 26 | 0.846 | 0.701 |
