"""Check the exact NumPy fidelity kernels (qkern.py) against PennyLane circuits.

Optional: needs `pip install pennylane`. Usage: python src/validate_pennylane.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qkern  # noqa: E402


def main():
    try:
        import pennylane as qml
    except ImportError:
        print("PennyLane not installed: check skipped")
        return None
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev)
    def zz_state(x):
        for i in range(4):
            qml.Hadamard(wires=i); qml.RZ(2.0 * x[i], wires=i)
        for i in range(4):
            for j in range(i + 1, 4):
                qml.CNOT(wires=[i, j]); qml.RZ(2.0 * (np.pi - x[i]) * (np.pi - x[j]), wires=j); qml.CNOT(wires=[i, j])
        return qml.state()

    @qml.qnode(dev)
    def ri_state(x):
        for i in range(4):
            qml.Hadamard(wires=i); qml.RY(np.pi * x[i], wires=i)
        for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
            qml.CNOT([i, j]); qml.RZ(np.pi * x[i] * x[j], wires=j); qml.CNOT([i, j])
        return qml.state()

    Xt = np.random.default_rng(0).normal(size=(40, 4)) * np.pi / 6
    out = {}
    for name, fn, ref in [("ZZ", qkern.zz_states, zz_state), ("RI", qkern.ri_states, ri_state)]:
        S = np.array([ref(x) for x in Xt])
        out[name] = float(np.abs(np.abs(S.conj() @ S.T) ** 2 - qkern.fidelity_kernel(fn(Xt), fn(Xt))).max())
        print(f"{name}: max |K_numpy - K_pennylane| = {out[name]:.2e}")
    return out


if __name__ == "__main__":
    main()
