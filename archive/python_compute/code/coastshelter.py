"""Sheltering by the end structures: an alongshore-varying wave field for the shoreline PDE.

No wave model is solved. The wave energy and breaker angle at the shoreline are multiplied by
closures taken from engineering practice:

  K_d(delta)   diffraction coefficient of Kamphuis (1992) as given by van Rijn (2015, Eq. 2.1):
                 0.7 - 0.0077 delta           0 <= delta <= 90    (inside the geometric shadow)
                 0.7 + 0.37 sin|delta|      -40 <= delta <  0     (transition zone)
                 0.83 + 0.17 sin|delta|     -90 <= delta < -40
                 1                                 delta < -90
               delta [deg]: angle at the structure tip between the incoming ray and the ray to the
               shoreline point, positive inside the shadow.
  phi_loc = K_d^0.38 phi                       breaker angle in the diffraction zone (van Rijn 2015, Eq. 2.2c)
  Q = kappa E_loc^(5/4) [ sin 2(phi_loc - arctan S_y) - eps2 cos(phi_loc - arctan S_y) dH_loc/dy ]
               second term: transport driven by the alongshore gradient of the breaker height
               (GENESIS, Hanson & Kraus 1989), eps2 = sqrt(2) (K2/K1) / tan(beta).

Model choices of this note (not from the sources):
  * the tip angle follows from Snell's law in shallow water, theta_tip = phi sqrt(max(h_tip/h_b, 1)),
    h_tip = ell tan(beta), h_b = Hs / 0.78;
  * the structure tips sit a fixed distance ell seaward of the reference shoreline, so K_d does not
    depend on S and sea-level rise still enters by superposition S = S-tilde - B(t);
  * mode 1 applies K_d of both structures (updrift one always in its transition zone, i.e. absorbing
    structures in a directionally spread sea); mode 2 applies only the structure in whose lee the beach lies;
    mode 3 is mode 1 with the slope jump of K_d at 40 deg smoothed.
"""
import numpy as np
from numba import njit, prange
import coastpde as cp

GAMMA_B = 0.78
D2R = np.pi / 180.0


@njit(cache=True)
def kd_of_delta(delta_deg, smooth=False):
    """smooth=True blends the two transition-zone branches over 30-50 deg, which removes the slope
    jump of the published piecewise formula at 40 deg (a model choice, used as a robustness check)."""
    if delta_deg >= 0.0:
        k = 0.7 - 0.0077 * min(delta_deg, 90.0)
        return k if k > 0.02 else 0.02
    ad = -delta_deg
    if ad > 90.0:
        return 1.0
    k1 = 0.7 + 0.37 * np.sin(ad * D2R)
    k2 = 0.83 + 0.17 * np.sin(ad * D2R)
    if smooth:
        if ad <= 30.0:
            return k1
        if ad >= 50.0:
            return k2
        x = (ad - 30.0) / 20.0
        wgt = x * x * (3.0 - 2.0 * x)
        return (1.0 - wgt) * k1 + wgt * k2
    return k1 if ad <= 40.0 else k2


@njit(cache=True)
def tip_angle(E, phi, ell, tan_beta):
    """Wave angle at the structure tip [rad] from the breaker angle (shallow-water Snell's law)."""
    hb = 4.0 * np.sqrt(E) / GAMMA_B
    g = np.sqrt(max(ell * tan_beta / hb, 1.0))
    th = g * phi
    lim = 60.0 * D2R
    return min(max(th, -lim), lim)


@njit(cache=True)
def kd_profile(Kd, E, phi, psi0, psiL, ell, tan_beta, mode):
    """Fill Kd at the points whose tip-ray angles (from shore normal) are psi0 (structure at y=0) and psiL."""
    if mode == 0:
        for i in range(Kd.size):
            Kd[i] = 1.0
        return
    th = tip_angle(E, phi, ell, tan_beta) / D2R
    for i in range(Kd.size):
        k0 = kd_of_delta(th - psi0[i], mode == 3)    # structure at y = 0: shadow when the waves travel towards +y
        kL = kd_of_delta(-th - psiL[i], mode == 3)   # structure at y = L
        if mode == 2:
            if th >= 0.0:
                kL = 1.0
            else:
                k0 = 1.0
        Kd[i] = k0 * kL


@njit(cache=True)
def step_block_sh(S, Q, Kd, E, phi, B, dB, dtf, dy, Dc, kappa, a, b, c_ero, c_acc, cfl, eps2):
    """One forcing step with the sheltered wave field. Kd: coefficient at the cell centres."""
    N = S.size
    E54 = E ** 1.25
    sqE = np.sqrt(E)
    Dmax = 2.0 * kappa * E54 / Dc
    nsub = int(np.ceil(dtf * Dmax / (cfl * dy * dy)))
    if nsub < 1:
        nsub = 1
    dt = dtf / nsub
    dBs = dB / nsub
    for k in range(nsub):
        Bk = B + k * dBs
        Q[0] = 0.0
        Q[N] = 0.0
        for j in range(1, N):
            kf = 0.5 * (Kd[j - 1] + Kd[j])
            dH = 4.0 * sqE * (Kd[j] - Kd[j - 1]) / dy
            ang = phi * kf ** 0.38 - np.arctan((S[j] - S[j - 1]) / dy)
            Q[j] = kappa * E54 * kf ** 2.5 * (np.sin(2.0 * ang) - eps2 * np.cos(ang) * dH)
        for i in range(N):
            El = E * Kd[i] * Kd[i]
            dE = El - (a * (S[i] + Bk) + b)
            c = c_ero if dE > 0.0 else c_acc
            S[i] += dt * (-(Q[i + 1] - Q[i]) / (Dc * dy) + c * np.sqrt(El) * dE) - dBs
    return nsub


@njit(cache=True)
def ray_angles(N, L, ell):
    """Angles [deg] from shore normal of the rays from the two tips to the cell centres."""
    psi0 = np.empty(N)
    psiL = np.empty(N)
    dy = L / N
    for i in range(N):
        y = (i + 0.5) * dy
        psi0[i] = np.arctan(y / ell) / D2R if ell > 0.0 else 90.0
        psiL[i] = np.arctan((L - y) / ell) / D2R if ell > 0.0 else 90.0
    return psi0, psiL


@njit(cache=True)
def solve_single_sh(S0, E, phi, Barr, dtf, dy, Dc, kappa, a, b, c_ero, c_acc, cfl, every, ell, tan_beta, mode, eps2):
    nsteps = E.size
    N = S0.size
    S = S0.copy()
    Q = np.zeros(N + 1)
    Kd = np.ones(N)
    psi0, psiL = ray_angles(N, N * dy, ell)
    nout = nsteps // every
    out = np.empty((nout, N))
    for n in range(nsteps):
        kd_profile(Kd, E[n], phi[n], psi0, psiL, ell, tan_beta, mode)
        step_block_sh(S, Q, Kd, E[n], phi[n], Barr[n], Barr[n + 1] - Barr[n], dtf, dy, Dc, kappa,
                      a, b, c_ero, c_acc, cfl, eps2)
        if (n + 1) % every == 0:
            out[(n + 1) // every - 1, :] = S
    return out


@njit(parallel=True, cache=True)
def run_ensemble_sh(M, nyears, spin_years, seed0, N, L, Dc, kappa, a, b, c_ero, c_acc, dtf, w, cfl,
                    ell, tan_beta, mode, eps2):
    """Ensemble in the Bruun frame with sheltering. Same forcing seeds as coastpde.run_ensemble.

    Returns daily mean, daily minimum over cells and steps, its cell index, and per member the
    time-mean and time-mean-square shoreline profile (3-hourly samples)."""
    spd = cp.STEPS_PER_DAY
    steps_y = int(cp.HOURS_PER_YEAR / dtf)
    nspin = spin_years * steps_y
    nrec = nyears * steps_y
    nsteps = nspin + nrec
    ndays = nrec // spd
    dy = L / N
    mean = np.empty((M, ndays), dtype=np.float32)
    smin = np.empty((M, ndays), dtype=np.float32)
    imin = np.empty((M, ndays), dtype=np.int16)
    prof = np.zeros((M, N))
    prof2 = np.zeros((M, N))
    psi0, psiL = ray_angles(N, L, ell)
    for m in prange(M):
        one = np.ones(nsteps)
        E, phi, _ = cp.make_forcing(nsteps, dtf, seed0 + m, w, one, one, -nspin * dtf)
        S = np.zeros(N)
        Q = np.zeros(N + 1)
        Kd = np.ones(N)
        dmin = 1e30
        dimin = 0
        for n in range(nsteps):
            kd_profile(Kd, E[n], phi[n], psi0, psiL, ell, tan_beta, mode)
            step_block_sh(S, Q, Kd, E[n], phi[n], 0.0, 0.0, dtf, dy, Dc, kappa, a, b, c_ero, c_acc, cfl, eps2)
            if n >= nspin:
                r = n - nspin
                for i in range(N):
                    prof[m, i] += S[i]
                    prof2[m, i] += S[i] * S[i]
                    if S[i] < dmin:
                        dmin = S[i]
                        dimin = i
                if (r + 1) % spd == 0:
                    d = (r + 1) // spd - 1
                    if d < ndays:
                        sm = 0.0
                        for i in range(N):
                            sm += S[i]
                        mean[m, d] = sm / N
                        smin[m, d] = dmin
                        imin[m, d] = dimin
                    dmin = 1e30
                    dimin = 0
        for i in range(N):
            prof[m, i] /= nrec
            prof2[m, i] /= nrec
    return mean, smin, imin, prof, prof2
