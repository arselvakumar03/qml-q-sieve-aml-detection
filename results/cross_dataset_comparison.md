# LI-Small vs LI-Medium vs HI-Small Comparison

> Relative performance changes include LI-Small-baseline columns and a direct HI-Small vs LI-Medium column. Positive values improve in the metric's preferred direction. **DROP >10%** flags a relative performance decrease greater than 10%.

## 1. Classical sieve and OOD routing

| Metric | LI-Small | LI-Medium | HI-Small | Medium vs LI | Medium flag | HI vs LI | HI flag | HI vs Medium | HI/Medium flag |
|---|---:|---:|---:|---:|:---:|---:|:---:|---:|:---:|
| Val-A recall | 96.15% | 100.00% | 95.65% | +4.00% |  | -0.52% |  | -4.35% |  |
| Benign transactions removed | 1.37% | 0.01% | 18.72% | -99.35% | **DROP >10%** | +1262.43% |  | +207936.70% |  |
| Test PR-AUC | 0.0031828 | 0.000185023 | 0.15897 | -94.19% | **DROP >10%** | +4894.66% |  | +85818.88% |  |
| OOD-accepted Test boundary | 8 | 195,962 | 150,315 | N/A |  | N/A |  | N/A |  |
| Precision at 80% recall | 0.07% | 0.02% | 0.92% | -73.25% | **DROP >10%** | +1236.63% |  | +4896.28% |  |
| FPR at 80% recall | 60.72% | 99.99% | 16.86% | -64.68% | **DROP >10%** | +72.23% |  | +83.14% |  |

## 2. Projected quantum kernel comparison

| Metric | LI-Small | LI-Medium | HI-Small | Medium vs LI | Medium flag | HI vs LI | HI flag | HI vs Medium | HI/Medium flag |
|---|---:|---:|---:|---:|:---:|---:|:---:|---:|:---:|
| PQK Test PR-AUC | 0.982143 | 0.477931 | 0.365667 | -51.34% | **DROP >10%** invalid | -62.77% | **DROP >10%** invalid | -23.49% | **DROP >10%** |
| RBF Test PR-AUC | 0.982143 | 0.226403 | 0.309737 | -76.95% | **DROP >10%** invalid | -68.46% | **DROP >10%** invalid | +36.81% |  |
| Polynomial Test PR-AUC | 1 | 0.215608 | 0.469352 | -78.44% | **DROP >10%** invalid | -53.06% | **DROP >10%** invalid | +117.69% |  |
| Centered KTA | 0.136554 | 0.110753 | 0.0882268 | -18.89% | **DROP >10%** invalid | -35.39% | **DROP >10%** invalid | -20.34% | **DROP >10%** |
| Effective rank | 10.9572 | 1.34468 | 10.1773 | N/A | invalid | N/A | invalid | N/A |  |

## 3. Hidden-positive nnPU robustness

| Metric | LI-Small | LI-Medium | HI-Small | Medium vs LI | Medium flag | HI vs LI | HI flag | HI vs Medium | HI/Medium flag |
|---|---:|---:|---:|---:|:---:|---:|:---:|---:|:---:|
| nnPU PR-AUC (20% hidden) | 1 | 0.696748 | 0.587248 | -30.33% | **DROP >10%** invalid | -41.28% | **DROP >10%** invalid | -15.72% | **DROP >10%** |
| nnPU PR-AUC (50% hidden) | 1 | 0.532647 | 0.538749 | -46.74% | **DROP >10%** invalid | -46.13% | **DROP >10%** invalid | +1.15% |  |
| nnPU PR-AUC (80% hidden) | 0.982143 | 0.614682 | 0.447303 | -37.41% | **DROP >10%** invalid | -54.46% | **DROP >10%** invalid | -27.23% | **DROP >10%** |

## 4. Noise robustness

| Metric | LI-Small | LI-Medium | HI-Small | Medium vs LI | Medium flag | HI vs LI | HI flag | HI vs Medium | HI/Medium flag |
|---|---:|---:|---:|---:|:---:|---:|:---:|---:|:---:|
| Ideal vs finite-shot correlation | 0.99084 | 0.926332 | 0.97592 | -6.51% | invalid | -1.51% | invalid | +5.35% |  |
| Ideal vs calibrated-noise correlation | 0.989523 | 0.923258 | 0.973384 | -6.70% | invalid | -1.63% | invalid | +5.43% |  |

## 5. Scientific qualification

- **LI-Small:** sampling metadata is absent; treat legacy Stage 2/3 metrics according to their `evaluation_valid` flag.
- **LI-Medium:** `population_representative=false`; source Test prevalence=0.01%, cohort Test prevalence=8.59%.
- **HI-Small:** `population_representative=false`; source Test prevalence=0.15%, cohort Test prevalence=25.00%.
- LI-Small Stage 2 evaluation valid: `false`; Stage 3 valid: `false`.
- LI-Medium Stage 2 evaluation valid: `true`; Stage 3 valid: `true`.
- HI-Small Stage 2 evaluation valid: `true`; Stage 3 valid: `true`.
- Flags attached to invalid comparisons expose raw numerical drops but are not evidence of model regression.

## Verdict

Valid Stage 2/3 evaluations are available for LI-Medium, HI-Small. LI-Small Stage 2/3 results are smoke-only and must not be used to claim relative model performance. On LI-Medium, PQK is the strongest diagnostic-cohort kernel. On HI-Small, Polynomial is the strongest diagnostic-cohort kernel. Stage 2/3 cohorts are stratified diagnostics rather than population-level AML estimates; repeated temporal cohorts and larger landmark runs remain required.
