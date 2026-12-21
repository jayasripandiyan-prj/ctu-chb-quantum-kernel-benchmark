"""Exact 4-qubit state-vector simulation of the ZZ and ring-interaction (RI) fidelity kernels."""

import numpy as np
NQ = 4
_Z = np.array([[1 - 2*((k >> (NQ-1-q)) & 1) for k in range(2**NQ)] for q in range(NQ)], dtype=float)  # z eigenvalue (+1/-1) per qubit, wire 0 = most significant

def _apply_1q(psi, U, q):
    # psi: (N, 16) complex; U: (N,2,2) or (2,2)
    N = psi.shape[0]
    p = psi.reshape(N, *([2]*NQ))
    p = np.moveaxis(p, q+1, -1)
    if U.ndim == 2:
        p = p @ U.T
    else:
        p = np.einsum('n...j,nij->n...i', p, U)
    p = np.moveaxis(p, -1, q+1)
    return p.reshape(N, 2**NQ)

_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

def _rz_diag(theta, q):
    # theta: (N,) -> phase per basis state (N,16)
    return np.exp(-0.5j * theta[:, None] * _Z[q][None, :])

def _ry(theta):
    c, s = np.cos(theta/2), np.sin(theta/2)
    U = np.zeros((len(theta), 2, 2)); U[:, 0, 0] = c; U[:, 0, 1] = -s; U[:, 1, 0] = s; U[:, 1, 1] = c
    return U

def _zz_phase(theta, i, j):
    # CNOT(i,j) RZ_j(theta) CNOT(i,j) = exp(-i theta/2 Z_i Z_j)
    return np.exp(-0.5j * theta[:, None] * (_Z[i]*_Z[j])[None, :])

ZZ_PAIRS = [(i, j) for i in range(NQ) for j in range(i+1, NQ)]
RING_PAIRS = [(0, 1), (1, 2), (2, 3), (0, 3)]

def zz_states(X, reps=1):
    """ZZ feature map (Havlicek et al., 2019): H, RZ(2x), CNOT-RZ(2(pi-xi)(pi-xj))-CNOT on all pairs."""
    X = np.asarray(X, float); N = len(X)
    psi = np.zeros((N, 2**NQ), complex); psi[:, 0] = 1
    for _ in range(reps):
        for q in range(NQ):
            psi = _apply_1q(psi, _H, q)
            psi = psi * _rz_diag(2*X[:, q], q)
        for i, j in ZZ_PAIRS:
            psi = psi * _zz_phase(2*(np.pi - X[:, i])*(np.pi - X[:, j]), i, j)
    return psi

def ri_states(X, reps=1, pairs=RING_PAIRS):
    """Ring-interaction (RI) map: H, RY(pi x), CNOT-RZ(pi xi xj)-CNOT on ring pairs."""
    X = np.asarray(X, float); N = len(X)
    psi = np.zeros((N, 2**NQ), complex); psi[:, 0] = 1
    for _ in range(reps):
        for q in range(NQ):
            psi = _apply_1q(psi, _H, q)
            psi = _apply_1q(psi, _ry(np.pi*X[:, q]), q)
        for i, j in pairs:
            psi = psi * _zz_phase(np.pi*X[:, i]*X[:, j], i, j)
    return psi

def fidelity_kernel(S1, S2):
    return np.abs(S1.conj() @ S2.T) ** 2

def scale_angles(X, s):
    return np.clip(X, -3, 3) * s
