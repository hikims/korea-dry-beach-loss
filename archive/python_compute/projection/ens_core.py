"""Ensemble of wave-driven shoreline anomalies for re-ordered wave years (Bruun frame, no sea-level rise)."""
import os, sys
import numpy as np
from numba import njit, prange
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import coastpde as cp


@njit(parallel=True, cache=True)
def ensemble(Ey, Py, order, N, dy, Dc, kappa, a, b, ce, ca, dtf, nspin):
    M, ntot = order.shape
    nrec = ntot - nspin
    smin = np.empty((M, nrec, N), dtype=np.float32)
    smean = np.empty((M, nrec, N), dtype=np.float32)
    for m in prange(M):
        S = np.zeros(N); Q = np.zeros(N + 1)
        for y in range(ntot):
            E = Ey[order[m, y]]; P = Py[order[m, y]]
            mn = np.full(N, 1e30); sm = np.zeros(N)
            for n in range(E.size):
                cp.step_block(S, Q, E[n], P[n], 0.0, 0.0, dtf, dy, Dc, kappa, a, b, ce, ca, 0.4)
                for i in range(N):
                    if S[i] < mn[i]:
                        mn[i] = S[i]
                    sm[i] += S[i]
            if y >= nspin:
                for i in range(N):
                    smin[m, y - nspin, i] = mn[i]
                    smean[m, y - nspin, i] = sm[i] / E.size
    return smin, smean


