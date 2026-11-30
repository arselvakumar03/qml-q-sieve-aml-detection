from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from src.quantum.circuit import build_feature_circuit


class QuantumFeatureBackend(Protocol):
    def extract(self, encoded_features: np.ndarray) -> np.ndarray:
        """Return one X/Y/Z Bloch vector per qubit."""


@dataclass
class StatevectorBackend:
    layers: int = 2
    alpha: float = 1.0

    def extract(self, encoded_features: np.ndarray) -> np.ndarray:
        try:
            from qiskit.quantum_info import Pauli, Statevector
        except ImportError as exc:
            raise RuntimeError("Statevector execution requires Qiskit.") from exc

        encoded_features = np.asarray(encoded_features, dtype=float)
        result = np.empty((len(encoded_features), encoded_features.shape[1] * 3))
        for row_index, angles in enumerate(encoded_features):
            state = Statevector.from_instruction(
                build_feature_circuit(angles, self.layers, self.alpha)
            )
            values: list[float] = []
            for qubit in range(len(angles)):
                for basis in ("X", "Y", "Z"):
                    label = ["I"] * len(angles)
                    label[len(angles) - 1 - qubit] = basis
                    expectation = state.expectation_value(Pauli("".join(label)))
                    values.append(float(np.real(expectation)))
            result[row_index] = values
        return result


@dataclass
class ShotSimulatorBackend:
    shots: int = 512
    layers: int = 2
    alpha: float = 1.0
    random_state: int = 42

    def extract(self, encoded_features: np.ndarray) -> np.ndarray:
        if self.shots <= 0:
            raise ValueError("Shot count must be positive.")
        exact = StatevectorBackend(self.layers, self.alpha).extract(encoded_features)
        probabilities = np.clip((exact + 1.0) / 2.0, 0.0, 1.0)
        rng = np.random.default_rng(self.random_state)
        positive_counts = rng.binomial(self.shots, probabilities)
        return (2.0 * positive_counts / self.shots) - 1.0


@dataclass
class CalibratedNoiseBackend:
    shots: int = 512
    expectation_shrinkage: float = 0.96
    readout_flip_probability: float = 0.01
    layers: int = 2
    alpha: float = 1.0
    random_state: int = 42

    def extract(self, encoded_features: np.ndarray) -> np.ndarray:
        if not 0.0 <= self.expectation_shrinkage <= 1.0:
            raise ValueError("Expectation shrinkage must be in [0, 1].")
        if not 0.0 <= self.readout_flip_probability < 0.5:
            raise ValueError("Readout flip probability must be in [0, 0.5).")
        exact = StatevectorBackend(self.layers, self.alpha).extract(encoded_features)
        noisy = (
            exact
            * self.expectation_shrinkage
            * (1.0 - 2.0 * self.readout_flip_probability)
        )
        probabilities = np.clip((noisy + 1.0) / 2.0, 0.0, 1.0)
        rng = np.random.default_rng(self.random_state)
        return (2.0 * rng.binomial(self.shots, probabilities) / self.shots) - 1.0


class QBraidAdapter:
    ALLOWED_NAMESPACES = ("qbraid:", "aws:", "ionq:")

    def __init__(
        self,
        device_id: str | None = None,
        batch_size: int = 20,
        job_directory: str | Path = "artifacts/quantum_jobs",
        max_retries: int = 5,
        allow_openquantum: bool = False,
    ) -> None:
        if not 15 <= batch_size <= 25:
            raise ValueError("qBraid micro-batch size must be between 15 and 25.")
        self.device_id = device_id
        self.batch_size = batch_size
        self.job_directory = Path(job_directory)
        self.max_retries = max_retries
        self.allow_openquantum = allow_openquantum

    @staticmethod
    def _provider():
        try:
            from qbraid.runtime import QbraidProvider
        except ImportError as exc:
            raise RuntimeError(
                "qBraid execution requires qbraid>=0.11.0. "
                "Install the 'qbraid' project extra and configure credentials."
            ) from exc
        return QbraidProvider()

    def discover_devices(self) -> list[object]:
        provider = self._provider()
        from qbraid.runtime.exceptions import ResourceNotFoundError

        try:
            discovered = provider.get_devices()
        except ResourceNotFoundError as exc:
            raise RuntimeError(
                "qBraid authentication is missing or expired. Configure "
                "QBRAID_API_KEY or QBRAID_ACCESS_TOKEN locally, then retry."
            ) from None
        devices = list(discovered.values() if isinstance(discovered, Mapping) else discovered)
        allowed = self.ALLOWED_NAMESPACES + (
            ("openquantum:",) if self.allow_openquantum else ()
        )
        return [
            device
            for device in devices
            if str(
                getattr(device, "id", getattr(device, "device_id", device))
            ).startswith(allowed)
        ]

    def submit(
        self,
        circuits: Iterable[object],
        shots: int,
    ) -> list[str]:
        circuits = list(circuits)
        if not circuits:
            return []
        if self.device_id is None:
            raise ValueError("A discovered qBraid device_id is required for submission.")
        if self.device_id.startswith("openquantum:") and not self.allow_openquantum:
            raise ValueError(
                "openquantum devices require explicit enablement and linked billing."
            )
        if not self.device_id.startswith(self.ALLOWED_NAMESPACES) and not (
            self.allow_openquantum and self.device_id.startswith("openquantum:")
        ):
            raise ValueError(f"Unsupported qBraid billing namespace: {self.device_id}")

        provider = self._provider()
        self.job_directory.mkdir(parents=True, exist_ok=True)
        device = provider.get_device(self.device_id)
        job_ids: list[str] = []
        for offset in range(0, len(circuits), self.batch_size):
            batch = circuits[offset : offset + self.batch_size]
            digest = self._circuit_hash(batch, shots)
            manifest_path = self.job_directory / f"{digest}.job.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                job_ids.extend(manifest["job_ids"])
                continue
            jobs = self._run_with_backoff(device, batch, shots)
            ids = [
                str(getattr(job, "id", getattr(job, "job_id", job)))
                for job in (jobs if isinstance(jobs, (list, tuple)) else [jobs])
            ]
            manifest = {
                "device_id": self.device_id,
                "shots": shots,
                "circuit_hash": digest,
                "submitted_at": time.time(),
                "qbraid_version": self._qbraid_version(),
                "job_ids": ids,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            job_ids.extend(ids)
        return job_ids

    @staticmethod
    def _qbraid_version() -> str:
        try:
            return version("qbraid")
        except PackageNotFoundError:
            return "unknown"

    def _run_with_backoff(self, device: object, batch: list[object], shots: int):
        for attempt in range(self.max_retries + 1):
            try:
                return device.run(batch, shots=shots, as_batch=True)
            except Exception as exc:
                text = str(exc).lower()
                transient = any(
                    marker in text
                    for marker in ("429", "rate limit", "too many requests", "timeout")
                )
                if not transient or attempt == self.max_retries:
                    raise
                delay = min(60.0, 2.0**attempt) + random.random()
                time.sleep(delay)
        raise RuntimeError("Unreachable qBraid retry state.")

    def _circuit_hash(self, circuits: list[object], shots: int) -> str:
        digest = hashlib.sha256()
        digest.update(self.device_id.encode())
        digest.update(str(shots).encode())
        for circuit in circuits:
            digest.update(str(circuit).encode())
        return digest.hexdigest()

