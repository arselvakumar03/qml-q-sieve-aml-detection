from __future__ import annotations

import numpy as np


def normalized_entangling_phase(left: float, right: float, alpha: float) -> float:
    return float(alpha * ((np.pi - left) * (np.pi - right)) / (4.0 * np.pi))


def build_feature_circuit(
    angles: np.ndarray, layers: int = 2, alpha: float = 1.0
):
    try:
        from qiskit import QuantumCircuit
    except ImportError as exc:
        raise RuntimeError(
            "Qiskit is required for circuit construction. "
            "Install the 'quantum' project extra."
        ) from exc

    angles = np.asarray(angles, dtype=float)
    qubits = len(angles)
    if qubits == 0 or layers <= 0:
        raise ValueError("Circuit requires at least one qubit and one layer.")
    circuit = QuantumCircuit(qubits)
    circuit.h(range(qubits))
    for _ in range(layers):
        for qubit, angle in enumerate(angles):
            circuit.ry(float(angle), qubit)
            circuit.rz(float(angle), qubit)
        for qubit in range(qubits):
            neighbor = (qubit + 1) % qubits
            phase = normalized_entangling_phase(
                angles[qubit], angles[neighbor], alpha
            )
            circuit.rzz(phase, qubit, neighbor)
    return circuit

