"""Shoreline ensemble with coastal structures (existing harbour breakwaters and structural measures).

No wave model is solved. As in ../code/coastshelter.py the wave energy and breaker angle at the shoreline are
multiplied by a sheltering coefficient K(y, t) built from the diffraction closure K_d(delta) of Kamphuis (1992)
as given by van Rijn (2015), and the transport has the wave-height-gradient term of GENESIS.

Structures (rows of the array `st`: type, y1, y2, X, Kt, depth index):
  type 0  one tip of a harbour breakwater at alongshore y1, X seaward of the shoreline; y2 = +1 if the beach lies
          on the +y side of the tip, -1 otherwise.          K = K_d(sgn * theta - atan(|y - y1| / X))
  type 1  shore-normal groyne at y1 of length X: the same K on both sides, and the longshore flux through the
          cell face at y1 is multiplied by max(0, 1 - X tan(beta) / h_b)   (by-passing when the surf zone is
          wider than the groyne; a GENESIS-type rule written with distances on a plane slope)
  type 2  detached breakwater from y1 to y2, X seaward, transmission Kt:
          K_L = K_d(-theta - atan((y1 - y) / X)),  K_R = K_d(theta - atan((y - y2) / X))
          K_diff = min(1, sqrt(K_L^2 + K_R^2))       energy sum of the waves coming round the two tips
          K = sqrt(Kt^2 + (1 - Kt^2) K_diff^2)       transmitted energy added
Different structures multiply. theta [deg] is the wave angle at the tip: Snell's law (linear dispersion) from
deep water to the tip depth X tan(beta), or the breaker angle when the tip is inside the surf zone.

Model choices of this file (not from the sources): the energy sum for the two tips of one breakwater, the
transmission rule, the by-passing rule, the tip depth from a plane slope, fixed geometry (K does not depend on
the shoreline position, so the sea-level retreat still enters by superposition)."""
import os, sys
import numpy as np
from numba import njit, prange
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import coastshelter as cs

GAMMA_B = 0.78
D2R = np.pi / 180.0


@njit(parallel=True, cache=True)
def ktable(Ey, Py, TH, st, N, dy, tan_beta, rule):
    """K for every wave year, 3-hour step and cell. TH: (depths, wave years, steps) tip angles [deg].
    rule 0: energy sum for a detached breakwater. rule 1: product of the two tips; tried and not used, because with
    semi-infinite tips it also shelters the beach outside the breakwater."""
    nwy, ns = Ey.shape
    K = np.ones((nwy, ns, N), dtype=np.float32)
    nst = st.shape[0]
    for w in prange(nwy):
        for n in range(ns):
            hb = 4.0 * np.sqrt(Ey[w, n]) / GAMMA_B
            for s in range(nst):
                typ = int(st[s, 0]); y1 = st[s, 1]; y2 = st[s, 2]; X = st[s, 3]; Kt = st[s, 4]
                th = TH[int(st[s, 5]), w, n] if X * tan_beta > hb else Py[w, n] / D2R
                for i in range(N):
                    y = (i + 0.5) * dy
                    if typ == 0:
                        if (y - y1) * y2 <= 0.0:
                            continue
                        k = cs.kd_of_delta(y2 * th - np.arctan(abs(y - y1) / X) / D2R, False)
                    elif typ == 1:
                        sg = 1.0 if y > y1 else -1.0
                        k = cs.kd_of_delta(sg * th - np.arctan(abs(y - y1) / X) / D2R, False)
                    else:
                        kl = cs.kd_of_delta(-th - np.arctan((y1 - y) / X) / D2R, False)
                        kr = cs.kd_of_delta(th - np.arctan((y - y2) / X) / D2R, False)
                        kd2 = kl * kl * kr * kr if rule == 1 else min(1.0, kl * kl + kr * kr)
                        k = np.sqrt(Kt * Kt + (1.0 - Kt * Kt) * kd2)
                    K[w, n, i] *= k
    return K


@njit(cache=True)
def step(S, Q, Kd, E, phi, dtf, dy, Dc, kappa, a, barr, ce, ca, cfl, eps2, gface, glen, tan_beta):
    """One forcing step. Kd: sheltering coefficient at the cell centres, barr: equilibrium offset per cell."""
    N = S.size
    E54 = E ** 1.25
    sqE = np.sqrt(E)
    Dmax = 2.0 * kappa * E54 / Dc
    nsub = int(np.ceil(dtf * Dmax / (cfl * dy * dy)))
    if nsub < 1:
        nsub = 1
    dt = dtf / nsub
    hb = 4.0 * sqE / GAMMA_B
    for k in range(nsub):
        Q[0] = 0.0
        Q[N] = 0.0
        for j in range(1, N):
            kf = 0.5 * (Kd[j - 1] + Kd[j])
            dH = 4.0 * sqE * (Kd[j] - Kd[j - 1]) / dy
            ang = phi * kf ** 0.38 - np.arctan((S[j] - S[j - 1]) / dy)
            Q[j] = kappa * E54 * kf ** 2.5 * (np.sin(2.0 * ang) - eps2 * np.cos(ang) * dH)
        for g in range(gface.size):
            Q[gface[g]] *= max(0.0, 1.0 - glen[g] * tan_beta / hb)
        for i in range(N):
            El = E * Kd[i] * Kd[i]
            dE = El - (a * S[i] + barr[i])
            c = ce if dE > 0.0 else ca
            S[i] += dt * (-(Q[i + 1] - Q[i]) / (Dc * dy) + c * np.sqrt(El) * dE)


@njit(parallel=True, cache=True)
def ensemble(Ey, Py, KA, KB, order, S0, kswitch, dy, Dc, kappa, a, bA, bB, ce, ca, dtf, eps2,
             gfA, glA, gfB, glB, tan_beta, store):
    """Members follow the wave years order[m, :] from the states S0. Configuration A (sheltering table KA, offsets
    bA, groynes gfA/glA) holds for the years before kswitch, configuration B afterwards.
    Returns the annual minimum and mean of every cell (if store) and the final states."""
    M, ny = order.shape
    N = S0.shape[1]
    nst = ny if store else 1
    smin = np.empty((M, nst, N), dtype=np.float32)
    smean = np.empty((M, nst, N), dtype=np.float32)
    Send = np.empty((M, N))
    for m in prange(M):
        S = S0[m].copy(); Q = np.zeros(N + 1); Kd = np.ones(N)
        for y in range(ny):
            w = order[m, y]
            E = Ey[w]; P = Py[w]
            sw = y >= kswitch
            mn = np.full(N, 1e30); sm = np.zeros(N)
            for n in range(E.size):
                if sw:
                    for i in range(N):
                        Kd[i] = KB[w, n, i]
                    step(S, Q, Kd, E[n], P[n], dtf, dy, Dc, kappa, a, bB, ce, ca, 0.4, eps2, gfB, glB, tan_beta)
                else:
                    for i in range(N):
                        Kd[i] = KA[w, n, i]
                    step(S, Q, Kd, E[n], P[n], dtf, dy, Dc, kappa, a, bA, ce, ca, 0.4, eps2, gfA, glA, tan_beta)
                if store:
                    for i in range(N):
                        if S[i] < mn[i]:
                            mn[i] = S[i]
                        sm[i] += S[i]
            if store:
                for i in range(N):
                    smin[m, y, i] = mn[i]
                    smean[m, y, i] = sm[i] / E.size
        Send[m] = S
    return smin, smean, Send


@njit(parallel=True, cache=True)
def xs_mean(Ey, K, a, b, ce, ca, dtf, passes):
    """Stationary mean position of every cell under the cross-shore term alone (no longshore transport),
    wave record repeated `passes` times, mean over the last pass."""
    nwy, ns, N = K.shape
    out = np.zeros(N)
    for i in prange(N):
        S = 0.0; acc = 0.0
        for p in range(passes):
            for w in range(nwy):
                for n in range(ns):
                    El = Ey[w, n] * K[w, n, i] * K[w, n, i]
                    dE = El - (a * S + b)
                    c = ce if dE > 0.0 else ca
                    S += dtf * c * np.sqrt(El) * dE
                    if p == passes - 1:
                        acc += S
        out[i] = acc / (nwy * ns)
    return out
