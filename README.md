# Q-Sieve AML

Hybrid graph sieve and projected quantum kernel for detecting illicit movement in high-value payment networks.

Q-Sieve AML is a research prototype for Challenge 3 of the 2026 Quantum Applications Hackathon, sponsored by Northern Trust. It targets two rare but high-impact threats:

- payment fraud, including account takeover and business email compromise; and
- multi-hop money laundering involving fan-out, fan-in, cycles, and rapid layering.

The system uses a high-recall classical graph model to remove clearly benign transactions, an out-of-distribution (OOD) gate to protect the quantum model from unsupported inputs, and a 12-qubit projected quantum kernel (PQK) to score the remaining boundary cases. The design is optimized for the IBM Transactions for Anti-Money Laundering (AML) HI-Small dataset and for simulator or credential-gated qBraid execution.

> **Project status:** executable research prototype. Milestones 1-3 and their focused tests are implemented. Local statevector, shot, and calibrated-noise runs are available; live qBraid execution remains credential-gated.

## Quick start

Use Python 3.12. Python 3.14+ is intentionally excluded until the scientific Python and quantum dependencies used by this project provide compatible releases.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[quantum,dev]"
```

To enable the live qBraid adapter:

```powershell
python -m pip install -e ".[quantum,qbraid,dev]"
```

Configure authentication locally without placing a secret in source control or chat:

```powershell
$env:QBRAID_API_KEY = "<your qBraid API key>"
```

Recent qBraid environments may instead provide `QBRAID_ACCESS_TOKEN`. The adapter never logs either value. See `.env.example` for the supported names.

Place `LI-Small_Trans.csv` in the repository root or pass its absolute path with `--data`. The file is excluded from version control.

Run the tests:

```powershell
py -3.12 -m pytest
```

Run the three milestones:

```powershell
py -3.12 scripts\run_milestone1.py `
  --config configs\default.yaml `
  --data LI-Small_Trans.csv `
  --max-rows 1000000

py -3.12 scripts\run_milestone2.py `
  --config configs\default.yaml `
  --data LI-Small_Trans.csv `
  --max-rows 1000000

py -3.12 scripts\run_milestone3.py `
  --config configs\default.yaml `
  --data LI-Small_Trans.csv `
  --max-rows 1000000
```

The one-million-row limit is a development smoke configuration with positive examples in Train, Val-A, Val-B, and Test. Remove `--max-rows` and set `data.max_rows: null` for the complete chronological experiment.

Outputs are written to:

- `artifacts/milestone1.json`;
- `artifacts/milestone2.json`; and
- `artifacts/milestone3.json`.

The generated artifacts are ignored by version control because they are run-specific. Preserve final competition artifacts separately with their resolved configuration and source fingerprint.

Compare saved LI-Small and HI-Small runs and generate Markdown and CSV reports:

```powershell
py -3.12 scripts\compare_datasets.py `
  --small-dir artifacts\small `
  --medium-dir artifacts\medium `
  --high-dir artifacts\high
```

The comparison is written to `results/cross_dataset_comparison.md` and
`results/cross_dataset_comparison.csv`. LI-Small is the baseline; LI-Medium and
HI-Small metrics whose relative performance drops by more than 10% are flagged
separately. A direct HI-Small-vs-LI-Medium comparison is also included so valid
Stage 2/3 runs can be compared without the invalid LI-Small smoke cohort.
Invalid smoke-run metrics remain visible but are explicitly marked as
non-comparable.

### Current smoke-run interpretation

The included LI-Small development run validates execution, not quantum advantage. On the first one million chronologically sorted rows, the strict Stage 1 plus OOD policy left only eight in-distribution Test boundary transactions. Milestones 2 and 3 therefore set `evaluation_valid: false` and label their Test metrics as smoke-only.

Do not quote the resulting near-perfect small-sample PR-AUC values in a submission. Run the complete dataset, inspect the OOD drift, and require a sufficiently large positive and negative Test cohort before making a performance claim.

## Why this architecture

Illicit transactions represent a very small fraction of total payment traffic. Accuracy is therefore misleading: a model that marks every transaction as legitimate can exceed 99.9% accuracy while detecting nothing.

Q-Sieve instead optimizes operational metrics:

- precision-recall area under the curve (PR-AUC);
- false-positive rate at fixed recall;
- alert volume at 80%, 85%, 90%, and 95% recall;
- alert-volume reduction relative to strong classical baselines; and
- simulator, calibrated-noise, and QPU score agreement.

The architecture deliberately limits quantum execution to uncertain, in-distribution transactions. This makes the prototype feasible on current hardware and creates a fair experiment for testing whether the projected quantum representation improves on classical kernels using the same input features.

## System overview

```text
IBM AML HI-Small
       |
       v
Schema validation, timestamp sorting, and chronological partitioning
       |
       v
Causal transaction, account-history, velocity, and graph features
       |
       v
Stage 1: High-recall LightGBM sieve
       |
       +---- clearly benign ------------------------------> Clear
       |
       +---- boundary candidates
                    |
                    v
          Ledoit-Wolf Mahalanobis OOD gate
                    |
                    +---- OOD ----------------------------> Classical review
                    |
                    +---- in-distribution
                                 |
                                 v
                   Stage 2: 12-qubit projection
                                 |
                                 +---- ideal statevector
                                 +---- shot simulator
                                 +---- calibrated noise
                                 +---- qBraid adapter
                                 |
                                 v
                   36-dimensional 1-RDM vector
                                 |
                                 v
                   Stage 3: Projected quantum kernel
                                 |
                                 +---- supervised PQK-SVM
                                 +---- hidden-label nnPU study
                                 |
                                 v
                   Calibrated score and diagnostics
```

## Validated design choices

The following decisions are approved and must not be weakened during implementation.

| Component | Validated design | Reason |
|---|---|---|
| Entangling phase | $\phi_{ij}(x)=\alpha\frac{(\pi-x_i)(\pi-x_j)}{4\pi}$ | Bounds the raw interaction and prevents repeated $2\pi$ wrapping from producing arbitrary phase aliasing. |
| Projected representation | 36 values: $\langle X_k\rangle$, $\langle Y_k\rangle$, and $\langle Z_k\rangle$ for $k=1,\ldots,12$ | Correctly describes a local-density projection. All qubits can be measured together, so only three measurement circuits are required per transaction. |
| Complexity | $O(N)$ quantum circuit batches and $O(N^2)$ classical kernel assembly | Avoids claiming that the complete pairwise kernel pipeline is linear. Nyström or landmark approximations are required when the boundary set grows too large. |
| Ablation isolation | Supervised PQK comparison first; hidden-label and nnPU studies second | Separates improvements from the quantum representation from improvements caused by PU risk weighting. |
| Kernel diagnostics | Effective rank, off-diagonal distribution, centered KTA, and $g_{C\to Q}$ | Detects uniform-kernel concentration and identity-kernel collapse before performance claims are made. |
| Privacy | Quantile mapping is pseudonymization, combined with feature allowlisting and angle quantization | Avoids claiming that a monotonic quantile transform is mathematically non-invertible. |

## Mandatory implementation contracts

These five requirements prevent known schema bugs, temporal leakage, validation overfitting, kernel collapse, and qBraid submission failures.

### 1. Match the real IBM AML schema

`HI-Small_Trans.csv` contains these columns:

```text
Timestamp
From Bank
Account
To Bank
Account.1
Amount Received
Receiving Currency
Amount Paid
Payment Currency
Payment Format
Is Laundering
```

There are no origin-country or destination-country fields.

Implement the following replacements:

- cross-bank transition: `From Bank != To Bank`;
- cross-currency transition: `Receiving Currency != Payment Currency`;
- sender node ID: `f"{From Bank}:{Account}"`; and
- receiver node ID: `f"{To Bank}:{Account.1}"`.

Account strings are not globally unique. Using an account string without its bank ID can merge unrelated entities and corrupt every graph feature.

The loader must:

1. verify the exact required columns and data types;
2. attach a stable `original_row_id`;
3. parse `Timestamp` explicitly and reject unparseable values;
4. sort by `(Timestamp, original_row_id)` using a stable sort; and
5. perform all chronological partitioning and trailing-feature calculation after that sort.

The CSV is not guaranteed to be strictly timestamp-sorted on disk.

### 2. Use causal, amortized sliding-window graph updates

HI-Small contains approximately 5.08 million transactions. Never rebuild a NetworkX subgraph or call `nx.simple_cycles` for each row.

Process transactions once in chronological order. Maintain lightweight time-indexed structures such as:

```text
out_edges[sender] -> deque[(timestamp, receiver, edge_id)]
in_edges[receiver] -> deque[(timestamp, sender, edge_id)]
```

Evict entries older than the largest configured window, initially seven days. Maintain incremental counters for shorter windows such as one hour and 24 hours.

Required behavior:

- updates are $O(1)$ amortized for insertion and expiration;
- feature values for transaction $t$ use only edges strictly preceding $t$;
- equal-timestamp handling is deterministic and follows `original_row_id`;
- two-hop reach, three-hop layering, and cycle closure are computed with bounded local traversal over active neighbors;
- traversal has explicit degree and visit caps to prevent hubs from causing unbounded work; and
- truncation is recorded as a feature or diagnostic rather than silently ignored.

Examples of causal motif checks:

- two-hop reach from sender $u$: active neighbors of active neighbors of $u$;
- rapid layering: recent paths $u\rightarrow a\rightarrow b$ within the configured window;
- two-hop cycle closure for candidate $u\rightarrow v$: an active path $v\rightarrow u$;
- three-hop cycle closure: an active path $v\rightarrow a\rightarrow u$.

The implementation must include tests proving that adding future rows cannot change earlier feature values.

### 3. Separate validation responsibilities

After stable timestamp sorting, create strict chronological partitions:

| Partition | Share | Purpose |
|---|---:|---|
| Train | 60% | Feature fitting and model training |
| Val-A | 10% | Stage 1 threshold and OOD calibration |
| Val-B | 10% | Quantum/kernel hyperparameters and nnPU prior selection |
| Test | 20% | One-time final evaluation |

This is equivalent to a 60/20/20 train/validation/test split with the validation interval divided chronologically.

Use Val-A only for:

- choosing the Stage 1 threshold at the required recall;
- measuring benign-volume removal; and
- calibrating the Ledoit-Wolf Mahalanobis OOD threshold.

Use Val-B only for:

- the circuit interaction scale $\alpha$;
- kernel bandwidth $\gamma$;
- SVM regularization $C$;
- shot/noise configuration selection; and
- validation-estimated or rolling nnPU class prior $\pi_p$.

The test interval must not influence feature selection, preprocessing, thresholds, circuit parameters, kernel parameters, prior estimation, or operating-point selection.

If three-fold purged temporal validation is added, purge a gap at least as long as the maximum feature window between training and validation folds.

### 4. Initialize PQK bandwidth with the median heuristic

For the projected one-qubit density matrices:

$$
\left\|\rho_k(x_i)-\rho_k(x_j)\right\|_F^2
=
\frac{1}{2}
\sum_{P\in\{X,Y,Z\}}
\left(
\langle P_k\rangle_i-\langle P_k\rangle_j
\right)^2.
$$

Each per-qubit distance lies in $[0,2]$, so the 12-qubit sum lies in $[0,24]$.

For training boundary samples, compute:

$$
D_{ij}^2
=
\sum_{k=1}^{12}
\left\|\rho_k(x_i)-\rho_k(x_j)\right\|_F^2.
$$

Then initialize:

$$
\gamma_0
=
\frac{1}
{\operatorname{median}\left(D_{\text{off-diagonal}}^2\right)}.
$$

Search on Val-B using:

$$
\gamma
\in
\gamma_0
\times
\{0.1,0.25,0.5,1.0,2.0,5.0\}.
$$

Required edge handling:

- exclude the diagonal before computing the median;
- reject non-finite distances;
- if the off-diagonal median is zero, report representation collapse explicitly instead of dividing by zero; and
- compute large distance matrices blockwise or from a deterministic sample.

For every candidate $\gamma$, record:

- centered kernel-target alignment;
- effective rank;
- off-diagonal minimum, median, mean, maximum, and quantiles;
- condition diagnostics; and
- validation PR-AUC.

No PQK performance result is valid without accompanying kernel-health diagnostics.

### 5. Respect qBraid SDK limits and billing scope

Target:

```text
qbraid >= 0.11.0
```

Discover live devices with `QbraidProvider().get_devices()` rather than relying on hard-coded device IDs.

By default, retain devices in namespaces billed through qBraid credits:

- `qbraid:*`;
- `aws:*`; and
- `ionq:*`.

Exclude `openquantum:*` unless the operator explicitly enables it and confirms that a separate Open Quantum account is linked.

Submission rules:

- send 15-25 circuits per micro-batch;
- make the exact micro-batch size configurable;
- use `QuantumDevice.run(circuits, as_batch=True)` only through the adapter;
- apply bounded exponential backoff with jitter to rate-limit responses;
- retry only errors classified as transient;
- persist job IDs, device IDs, submission time, SDK version, shots, and circuit hashes;
- make resumption idempotent so completed jobs are not billed twice;
- expose terminal provider errors without replacing them with simulated output; and
- never silently switch from QPU to simulator.

qBraid SDK behavior can vary by installed version. The adapter must isolate version-specific API calls and fail with an actionable compatibility error when the active SDK does not provide the expected interface.

## Data and feature pipeline

### Causal transaction features

- log amount paid;
- difference and ratio between amount paid and amount received;
- amount z-score against the sender's trailing history;
- first-time beneficiary flag;
- beneficiary frequency;
- time since the sender's previous payment;
- receiving/payment currency change;
- payment-format change;
- anomalous hour or day; and
- cross-bank and cross-currency indicators.

All trailing statistics must be computed before the current transaction is inserted into state.

### Causal graph features

Calculate features over configured one-hour, 24-hour, and seven-day windows:

- sender out-degree and receiver in-degree;
- fan-out burst and fan-in convergence;
- unique counterparties;
- two-hop reach;
- bounded three-hop layering count;
- two-hop and three-hop cycle closure;
- pass-through velocity;
- inbound-to-outbound amount ratio; and
- shared-counterparty count.

### Stage 1 sieve

Train LightGBM when available and use `HistGradientBoostingClassifier` as the documented fallback. Select a threshold on Val-A that meets the recall requirement and, among qualifying thresholds, maximizes benign-volume removal.

The proposed 95% benign removal is a target to measure, not a hard-coded result.

### OOD gate

Fit a Ledoit-Wolf shrinkage covariance model on supported Stage 1 boundary samples. Calibrate its Mahalanobis threshold on Val-A.

Routing is explicit:

- in-distribution boundary samples continue to the quantum path;
- OOD samples go to classical review or the configured classical fallback; and
- OOD samples are never silently marked benign.

Use Isolation Forest only as a recorded ablation.

## Quantum projection

### Feature selection and encoding

Select 12 features using Train only:

1. remove near-constant features;
2. remove or group highly correlated features;
3. rank the remaining features using training-only importance or mutual information;
4. retain representation across behavioral, temporal, and graph categories; and
5. freeze the feature list before Val-B and Test evaluation.

Fit a training-only quantile transform and map features to $[-\pi,\pi]^{12}$. Clip out-of-range values and quantize angles using a configurable resolution.

Only allowlisted numeric features may cross the quantum boundary. Raw account IDs, bank IDs, timestamps, labels, and exact transaction amounts must not be submitted.

### Circuit

Use a 12-qubit, two-layer data-reuploading feature map. Each layer applies single-qubit feature rotations followed by hardware-aware ZZ interactions:

$$
\phi_{ij}(x)
=
\alpha
\frac{(\pi-x_i)(\pi-x_j)}{4\pi}.
$$

The same circuit-building function must be used by statevector, shot, noise, and qBraid backends so backend comparisons do not accidentally compare different ansatze.

### Projected representation

Estimate all 12 qubits in each Pauli basis:

$$
r(x)
=
[
\langle X_1\rangle,\langle Y_1\rangle,\langle Z_1\rangle,
\ldots,
\langle X_{12}\rangle,\langle Y_{12}\rangle,\langle Z_{12}\rangle
]
\in\mathbb{R}^{36}.
$$

This requires three basis circuits per transaction:

1. all-qubit X-basis measurement;
2. all-qubit Y-basis measurement; and
3. all-qubit Z-basis measurement.

Reconstruct each local density matrix as:

$$
\rho_k(x)
=
\frac{1}{2}
\left(
I+\langle X_k\rangle X+\langle Y_k\rangle Y+\langle Z_k\rangle Z
\right).
$$

## Projected quantum kernel

Define:

$$
K_Q(x_i,x_j)
=
\exp\left(
-\gamma
\sum_{k=1}^{12}
\left\|\rho_k(x_i)-\rho_k(x_j)\right\|_F^2
\right).
$$

Quantum feature extraction requires $O(N)$ circuit batches. Exact kernel assembly and storage require $O(N^2)$ classical work. When the boundary set exceeds the configured exact-kernel limit, use deterministic landmark selection and a Nyström approximation rather than attempting an unbounded allocation.

## Experiment design

### Experiment 1: Supervised kernel comparison

Use the original IBM labels and compare:

- LightGBM on all engineered features;
- linear SVM on the selected 12 features;
- RBF-SVM on the selected 12 features;
- degree-three polynomial SVM on the selected 12 features; and
- PQK-SVM on the projected representation.

All kernel models must use identical samples, features, partitions, and preprocessing. This experiment measures the effect of the quantum representation without PU-learning confounding.

### Experiment 2: Hidden-positive stress test

Hide a deterministic, seeded share of positive training labels while retaining the original labels for evaluation. Recommended scenarios:

- 20% hidden;
- 50% hidden; and
- 80% hidden.

Never hide Test labels.

### Experiment 3: nnPU evaluation

Compare RBF and PQK models using the same non-negative PU risk estimator under:

- known experimental class prior;
- Val-B-estimated class prior; and
- rolling chronological prior.

This experiment measures the interaction between projected quantum features and incomplete labels without attributing all nnPU gains to the quantum kernel.

## Evaluation and diagnostics

### Operational metrics

- PR-AUC;
- precision and false-positive rate at 80%, 85%, 90%, and 95% recall;
- alert count at each recall point;
- alert-volume reduction relative to LightGBM and RBF baselines;
- confusion matrix at the selected operating point; and
- bootstrap confidence intervals using chronology-aware blocks.

### Quantum diagnostics

- centered kernel-target alignment;
- effective rank and eigenvalue spectrum;
- off-diagonal kernel-value distribution;
- classical-to-quantum geometric difference $g_{C\to Q}$;
- shot-count sensitivity;
- calibrated-noise sensitivity;
- statevector-to-QPU Spearman margin correlation; and
- simulator-to-QPU classification agreement.

Quantum advantage is not established by a PQK PR-AUC result alone. Any claim must use identical-feature classical baselines, uncertainty estimates, kernel-health diagnostics, and hardware or calibrated-noise evidence.

## Repository structure

```text
q-sieve-aml/
|-- README.md
|-- pyproject.toml
|-- configs/
|   `-- default.yaml
|-- src/
|   |-- data/
|   |   |-- schema.py
|   |   `-- splitter.py
|   |-- sieve/
|   |   |-- graph_features.py
|   |   |-- model.py
|   |   `-- ood.py
|   |-- quantum/
|   |   |-- encoder.py
|   |   |-- circuit.py
|   |   |-- backends.py
|   |   `-- pqk.py
|   |-- models/
|   |   |-- baselines.py
|   |   `-- nnpu.py
|   `-- eval/
|       |-- metrics.py
|       `-- diagnostics.py
|-- scripts/
|   |-- run_milestone1.py
|   |-- run_milestone2.py
|   `-- run_milestone3.py
|-- tests/
|   |-- test_schema.py
|   |-- test_splitter.py
|   |-- test_graph_features.py
|   |-- test_no_temporal_leakage.py
|   |-- test_ood.py
|   |-- test_encoder.py
|   |-- test_pqk.py
|   `-- test_qbraid_adapter.py
`-- .gitignore
```

`data/`, CSV files, environment files, credentials, and raw quantum job payloads must not be committed.

## Default configuration

`configs/default.yaml` should define at least:

```yaml
data:
  csv_path: null
  timestamp_column: Timestamp

split:
  train: 0.60
  val_a: 0.10
  val_b: 0.10
  test: 0.20

features:
  windows:
    - 1h
    - 24h
    - 7d
  max_local_degree: 256
  max_bfs_visits: 2048

sieve:
  minimum_recall: 0.95

quantum:
  qubits: 12
  layers: 2
  shots:
    development: 512
    final_simulator: 4096
  angle_quantization_bins: 4096
  qbraid_batch_size: 20

kernel:
  gamma_multipliers: [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
  exact_kernel_max_samples: 10000
```

## Implementation order

Generate the codebase in two clean passes. Do not start qBraid integration before the data, leakage, and kernel invariants are covered by tests.

### Pass 1: Milestone 1 - classical foundation

Implement:

- project configuration and packaging;
- exact IBM schema validation;
- composite account IDs;
- stable timestamp sorting;
- 60/10/10/20 chronological splitting;
- causal sliding-window features;
- LightGBM and fallback classifier;
- recall-constrained thresholding;
- Ledoit-Wolf Mahalanobis OOD gate;
- Isolation Forest ablation;
- operational metrics; and
- focused unit and integration tests.

Exit criteria:

- malformed schemas fail with actionable errors;
- split boundaries are deterministic;
- future transactions cannot affect past features;
- equal-timestamp behavior is deterministic;
- no per-row graph reconstruction is used;
- Stage 1 threshold selection uses Val-A only; and
- one command reproduces baseline PR-AUC and fixed-recall results.

Run:

```text
python scripts/run_milestone1.py --config configs/default.yaml --data <HI-Small_Trans.csv>
```

### Pass 2: Milestones 2 and 3 - quantum kernel and PU experiments

Milestone 2 implements:

- training-only 12-feature selection;
- quantile encoding and angle quantization;
- normalized 12-qubit circuit;
- ideal 36-dimensional 1-RDM extraction;
- median-heuristic PQK;
- linear, RBF, polynomial, and PQK ablations;
- kernel diagnostics; and
- statevector tests against analytically checkable circuits.

Milestone 3 implements:

- shot-based simulation;
- calibrated-noise backend interface;
- qBraid device discovery and billing-scope filters;
- paced, resumable micro-batch submission;
- hidden-positive scenarios;
- known, validation, and rolling nnPU priors; and
- simulator/noise/QPU correlation reports.

Exit criteria:

- all feature transforms are fitted on Train only;
- $\alpha$, $\gamma$, and $C$ are selected on Val-B only;
- collapsed PQKs fail validation explicitly;
- all ablations use identical selected features and samples;
- qBraid runs are credential-gated and never silently simulated;
- failed jobs retain enough metadata to resume safely; and
- Test is evaluated only after the configuration is frozen.

Run:

```text
python scripts/run_milestone2.py --config configs/default.yaml
python scripts/run_milestone3.py --config configs/default.yaml
```

## Reproducibility requirements

Every run must persist:

- resolved configuration;
- random seeds;
- source-data fingerprint;
- split timestamp boundaries;
- selected feature names;
- preprocessing parameters;
- model and kernel hyperparameters;
- package and qBraid SDK versions;
- backend and calibration metadata;
- quantum job IDs and circuit hashes; and
- metrics with confidence intervals.

Cached quantum representations must be keyed by the data fingerprint, feature-transform fingerprint, circuit definition, backend, shots, and calibration snapshot. Stale cache entries must never be reused silently.

## Production framing

The hackathon prototype should demonstrate an asynchronous shadow workflow:

1. the classical path produces the operational decision;
2. eligible boundary transactions are queued for quantum scoring;
3. quantum results are compared with simulator and classical scores; and
4. evidence is accumulated before any pre-settlement deployment claim.

A 50 ms deterministic fallback may be an orchestrator requirement, but thousands of remote QPU shots should not be represented as reliably completing within that budget. Near-real-time QPU screening remains a research-roadmap milestone.

## References

1. Altman, E. et al. (2023). *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*. NeurIPS Datasets and Benchmarks.
2. Grossi, M. et al. (2022). *Mixed Quantum-Classical Method for Fraud Detection with Quantum Feature Selection*. IEEE Transactions on Quantum Engineering.
3. Huang, H.-Y. et al. (2021). *Power of Data in Quantum Machine Learning*. Nature Communications.
4. Kiryo, R. et al. (2017). *Positive-Unlabeled Learning with Non-Negative Risk Estimator*. NeurIPS.

## License and data

Add the project license before distribution. The IBM AML dataset is not included in this repository; obtain and use it under its source terms. Do not commit raw transaction data, credentials, provider tokens, or customer-derived data.
