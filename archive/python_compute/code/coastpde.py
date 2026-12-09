"""Alongshore reaction-diffusion shoreline model (no hydrodynamics).

State   S(y,t): shoreline position [m], seaward positive, y in (0,L) on a pocket beach.
Model   dS/dt = -(1/Dc) dQ/dy + c(+/-) sqrt(E) (E - a (S + B(t)) - b) - dB/dt
        Q     = kappa E^(5/4) sin 2(phi - arctan S_y),   Q = 0 at y = 0, L
        B(t)  = (eta(t) - eta(0)) / tan(beta)            (Bruun offset)
Forcing E(t) = Hs^2/16 [m^2], phi(t) breaker angle [rad], eta(t) sea level [m].
Time unit: hour.  All parameter values are illustrative, not calibrated.
"""
import numpy as np
from numba import njit, prange

HOURS_PER_YEAR = 8766.0
STEPS_PER_DAY = 8          # forcing step dtf = 3 h

DEFAULT = dict(
    # geometry and transport
    L=2000.0, N=40, Dc=8.0, kappa=5000.0,
    # equilibrium (Yates-type) cross-shore term; a < 0, c < 0
    a=-0.009, b=0.07, c_ero=-0.2, c_acc=-0.13,
    # sea level
    tan_beta=1.0 / 50.0, alpha_slr=3.4e-3, T_ref=0.1,   # m/yr/K, K
    dtf=3.0,
    # background waves: log Hs = log(hs_med) + hs_seas cos(season) + OU
    hs_med=0.8, hs_seas=0.3, hs_sig=0.35, hs_tau=48.0,
    # storms: Poisson events, Gaussian pulse in energy
    storm_rate=10.0, storm_seas=0.5, storm_hs0=2.5, storm_hs_scale=0.6,
    storm_dur_min=12.0, storm_dur_max=36.0, storm_hs_max=7.0,
    # breaker angle [deg]
    phi_seas=1.5, phi_sig=2.0, phi_tau=72.0, phi_storm_sig=3.0, phi_clip=40.0,
)


def wave_vector(p):
    """Pack wave parameters into a float array for numba."""
    d2r = np.pi / 180.0
    return np.array([p["hs_med"], p["hs_seas"], p["hs_sig"], p["hs_tau"],
                     p["storm_rate"], p["storm_seas"], p["storm_hs0"], p["storm_hs_scale"],
                     p["storm_dur_min"], p["storm_dur_max"],
                     p["phi_seas"] * d2r, p["phi_sig"] * d2r, p["phi_tau"],
                     p["phi_storm_sig"] * d2r, p["phi_clip"] * d2r, p["storm_hs_max"]])


@njit(cache=True)
def make_forcing(nsteps, dtf, seed, w, rate_fac, int_fac, t_offset):
    """Wave energy E[n], breaker angle phi[n] and the storm catalogue for one realisation.

    Catalogue columns: peak time t0 [h], peak height Hp [m], width tau [h], direction [rad].

    rate_fac, int_fac: per-step multipliers of storm rate and storm peak height
    (temperature pathway). t_offset: time of step 0 in hours (season phase)."""
    np.random.seed(seed)
    hs_med, hs_seas, hs_sig, hs_tau = w[0], w[1], w[2], w[3]
    lam0, lam_seas, hs0, hs_scale = w[4], w[5], w[6], w[7]
    dmin, dmax = w[8], w[9]
    phi_seas, phi_sig, phi_tau, phi_ssig, phi_clip = w[10], w[11], w[12], w[13], w[14]
    hs_max = w[15]
    two_pi = 2.0 * np.pi
    Eb = np.empty(nsteps)
    pb = np.empty(nsteps)
    Es = np.zeros(nsteps)
    Esp = np.zeros(nsteps)
    ncat_max = int(60.0 * nsteps * dtf / HOURS_PER_YEAR) + 100
    cat = np.empty((ncat_max, 4))
    ncat = 0
    rx = np.exp(-dtf / hs_tau)
    sx = hs_sig * np.sqrt(1.0 - rx * rx)
    rp = np.exp(-dtf / phi_tau)
    sp = phi_sig * np.sqrt(1.0 - rp * rp)
    x = hs_sig * np.random.normal()
    ph = phi_sig * np.random.normal()
    for n in range(nsteps):
        t = t_offset + n * dtf
        season = np.cos(two_pi * t / HOURS_PER_YEAR)      # +1 in mid-winter
        hs = hs_med * np.exp(hs_seas * season + x)
        Eb[n] = hs * hs / 16.0
        pm = phi_seas * season
        pb[n] = pm + ph
        x = rx * x + sx * np.random.normal()
        ph = rp * ph + sp * np.random.normal()
        lam = lam0 * (1.0 + lam_seas * season) * rate_fac[n]
        if np.random.random() < lam * dtf / HOURS_PER_YEAR:
            hp = min((hs0 + hs_scale * np.random.exponential()) * int_fac[n], hs_max)
            tau = (dmin + (dmax - dmin) * np.random.random()) / 2.0
            pstorm = pm + phi_ssig * np.random.normal()
            t0 = t + 3.0 * tau
            Ep = hp * hp / 16.0
            if ncat < ncat_max:
                cat[ncat, 0] = t0
                cat[ncat, 1] = hp
                cat[ncat, 2] = tau
                cat[ncat, 3] = pstorm
                ncat += 1
            n0 = max(0, int((t0 - 4.0 * tau - t_offset) / dtf))
            n1 = min(nsteps, int((t0 + 4.0 * tau - t_offset) / dtf) + 1)
            for m in range(n0, n1):
                z = (t_offset + m * dtf - t0) / tau
                e = Ep * np.exp(-0.5 * z * z)
                Es[m] += e
                Esp[m] += e * pstorm
    E = np.empty(nsteps)
    phi = np.empty(nsteps)
    for n in range(nsteps):
        E[n] = Eb[n] + Es[n]
        p = (Eb[n] * pb[n] + Esp[n]) / E[n]
        if p > phi_clip:
            p = phi_clip
        elif p < -phi_clip:
            p = -phi_clip
        phi[n] = p
    return E, phi, cat[:ncat]


@njit(cache=True)
def step_block(S, Q, E, phi, B, dB, dtf, dy, Dc, kappa, a, b, c_ero, c_acc, cfl):
    """Advance S over one forcing step dtf with explicit sub-steps.

    B: Bruun offset at the start of the step, dB: its increment over the step."""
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
            s = (S[j] - S[j - 1]) / dy
            Q[j] = kappa * E54 * np.sin(2.0 * (phi - np.arctan(s)))
        for i in range(N):
            dE = E - (a * (S[i] + Bk) + b)
            c = c_ero if dE > 0.0 else c_acc
            S[i] += dt * (-(Q[i + 1] - Q[i]) / (Dc * dy) + c * sqE * dE) - dBs
    return nsub


@njit(cache=True)
def solve_single(S0, E, phi, Barr, dtf, dy, Dc, kappa, a, b, c_ero, c_acc, cfl, every):
    """Deterministic solve for given forcing arrays; returns snapshots every `every` steps."""
    nsteps = E.size
    N = S0.size
    S = S0.copy()
    Q = np.zeros(N + 1)
    nout = nsteps // every
    out = np.empty((nout, N))
    for n in range(nsteps):
        step_block(S, Q, E[n], phi[n], Barr[n], Barr[n + 1] - Barr[n], dtf, dy, Dc, kappa,
                   a, b, c_ero, c_acc, cfl)
        if (n + 1) % every == 0:
            out[(n + 1) // every - 1, :] = S
    return out


@njit(parallel=True, cache=True)
def run_ensemble(M, nyears, spin_years, seed0, N, L, Dc, kappa, a, b, c_ero, c_acc, dtf, w,
                 rate_fac_y, int_fac_y, cfl):
    """Ensemble in the Bruun frame (B = 0): returns daily diagnostics of S-tilde.

    Sea-level rise enters afterwards by superposition, S = S-tilde - B(t).
    rate_fac_y, int_fac_y: yearly storm multipliers (length nyears)."""
    spd = STEPS_PER_DAY
    steps_y = int(HOURS_PER_YEAR / dtf)
    nspin = spin_years * steps_y
    nrec = nyears * steps_y
    nsteps = nspin + nrec
    ndays = nrec // spd
    dy = L / N
    mean = np.empty((M, ndays), dtype=np.float32)
    smin = np.empty((M, ndays), dtype=np.float32)
    imin = np.empty((M, ndays), dtype=np.int16)
    amp1 = np.empty((M, ndays), dtype=np.float32)
    field0 = np.empty((ndays, N), dtype=np.float32)
    cosb = np.cos(np.pi * (np.arange(N) + 0.5) / N)
    for m in prange(M):
        rf = np.ones(nsteps)
        itf = np.ones(nsteps)
        for n in range(nrec):
            yi = min(n // steps_y, nyears - 1)
            rf[nspin + n] = rate_fac_y[yi]
            itf[nspin + n] = int_fac_y[yi]
        E, phi, _ = make_forcing(nsteps, dtf, seed0 + m, w, rf, itf, -nspin * dtf)
        S = np.zeros(N)
        Q = np.zeros(N + 1)
        dmin = 1e30
        dimin = 0
        for n in range(nsteps):
            step_block(S, Q, E[n], phi[n], 0.0, 0.0, dtf, dy, Dc, kappa, a, b, c_ero, c_acc, cfl)
            if n >= nspin:
                r = n - nspin
                for i in range(N):
                    if S[i] < dmin:
                        dmin = S[i]
                        dimin = i
                if (r + 1) % spd == 0:
                    d = (r + 1) // spd - 1
                    if d < ndays:
                        sm = 0.0
                        a1 = 0.0
                        for i in range(N):
                            sm += S[i]
                            a1 += S[i] * cosb[i]
                        mean[m, d] = sm / N
                        amp1[m, d] = 2.0 * a1 / N
                        smin[m, d] = dmin
                        imin[m, d] = dimin
                        if m == 0:
                            for i in range(N):
                                field0[d, i] = S[i]
                    dmin = 1e30
                    dimin = 0
    return mean, smin, imin, amp1, field0


def temperature_path(years, T_start, T_end):
    """Linear global-mean temperature anomaly [K above pre-industrial]."""
    return T_start + (T_end - T_start) * (years - years[0]) / (years[-1] - years[0])


def bruun_offset(t_years, T, alpha, T_ref, tan_beta):
    """B(t) = (eta(t)-eta(0))/tan(beta) with d eta/dt = alpha (T - T_ref) (semi-empirical)."""
    rate = alpha * (T - T_ref)
    eta = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t_years))])
    return eta / tan_beta, eta
