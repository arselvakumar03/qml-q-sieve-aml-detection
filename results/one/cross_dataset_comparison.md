# LI-Small vs HI-Small Comparison

> Relative performance change is measured from LI-Small to HI-Small. Positive values improve in the metric's preferred direction. **DROP >10%** flags a relative performance decrease greater than 10%.

## 1. Classical sieve and OOD routing

| Metric | LI-Small | HI-Small | Relative performance change | Flag | Valid comparison? |
|---|---:|---:|---:|:---:|:---:|
| Val-A recall | 96.15% | 95.65% | -0.52% |  | Yes |
| Benign transactions removed | 1.37% | 18.72% | +1262.43% |  | Yes |
| Test PR-AUC | 0.0031828 | 0.15897 | +4894.66% |  | Yes |
| OOD-accepted Test boundary | 8 | 150,315 | N/A |  | Yes |
| Precision at 80% recall | 0.07% | 0.92% | +1236.63% |  | Yes |
| FPR at 80% recall | 60.72% | 16.86% | +72.23% |  | Yes |

## 2. Projected quantum kernel comparison

| Metric | LI-Small | HI-Small | Relative performance change | Flag | Valid comparison? |
|---|---:|---:|---:|:---:|:---:|
| PQK Test PR-AUC | 0.982143 | 0.365667 | -62.77% | **DROP >10%** | No - smoke/invalid source |
| RBF Test PR-AUC | 0.982143 | 0.309737 | -68.46% | **DROP >10%** | No - smoke/invalid source |
| Polynomial Test PR-AUC | 1 | 0.469352 | -53.06% | **DROP >10%** | No - smoke/invalid source |
| Centered KTA | 0.136554 | 0.0882268 | -35.39% | **DROP >10%** | No - smoke/invalid source |
| Effective rank | 10.9572 | 10.1773 | N/A |  | No - smoke/invalid source |

## 3. Hidden-positive nnPU robustness

| Metric | LI-Small | HI-Small | Relative performance change | Flag | Valid comparison? |
|---|---:|---:|---:|:---:|:---:|
| nnPU PR-AUC (20% hidden) | 1 | 0.587248 | -41.28% | **DROP >10%** | No - smoke/invalid source |
| nnPU PR-AUC (50% hidden) | 1 | 0.538749 | -46.13% | **DROP >10%** | No - smoke/invalid source |
| nnPU PR-AUC (80% hidden) | 0.982143 | 0.447303 | -54.46% | **DROP >10%** | No - smoke/invalid source |

## 4. Noise robustness

| Metric | LI-Small | HI-Small | Relative performance change | Flag | Valid comparison? |
|---|---:|---:|---:|:---:|:---:|
| Ideal vs finite-shot correlation | 0.99084 | 0.97592 | -1.51% |  | No - smoke/invalid source |
| Ideal vs calibrated-noise correlation | 0.989523 | 0.973384 | -1.63% |  | No - smoke/invalid source |

## 5. Scientific qualification

- **LI-Small:** sampling metadata is absent; treat legacy Stage 2/3 metrics according to their `evaluation_valid` flag.
- **HI-Small:** `population_representative=false`; source Test prevalence=0.15%, cohort Test prevalence=25.00%.
- LI-Small Stage 2 evaluation valid: `false`; Stage 3 valid: `false`.
- HI-Small Stage 2 evaluation valid: `true`; Stage 3 valid: `true`.
- Flags attached to invalid comparisons expose raw numerical drops but are not evidence of model regression.

## Verdict

HI-Small provides the more usable end-to-end evaluation because its Stage 1/OOD Test boundary is large enough for Stage 2/3 analysis. LI-Small Stage 2/3 results are smoke-only and must not be used to claim relative model performance. On HI-Small, PQK outperforms RBF on the diagnostic cohort. Polynomial remains the strongest tested kernel, so the evidence does not establish quantum advantage. Stage 2/3 cohorts are stratified diagnostics rather than population-level AML estimates; repeated temporal cohorts and larger landmark runs remain required.
