"""Analytic approximations for the linearised shoreline model (see ../theory/first_passage_derivation.md).

Notation (Bruun frame, centred b):
  A(t)   alongshore-mean shoreline (obeys the ODE)
  R(t)   end displacement relative to the mean:  S(0,t) = A + R,  S(L,t) = A - R
  storm  Gaussian energy pulse  E_s = Ep exp(-z^2/2), z = (t-t0)/tau, direction theta
"""
import numpy as np
from math import erf
from numba import njit, prange
import coastpde as cp

SQ2 = np.sqrt(2.0)


def Phi(x):
    return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x, dtype=float) / SQ2))


# ---------------------------------------------------------------- storm integrals
_Z = np.linspace(-8.0, 8.0, 1601)
_R_GRID = np.logspace(-2, 4, 241)


def _F_table(q):
    g = np.exp(-0.5 * _Z ** 2)
    return np.array([np.trapezoid((1.0 + r * g) ** q - 1.0, _Z) for r in _R_GRID])


_F = {q: _F_table(q) for q in (0.5, 1.25, 1.5)}


def J(q, Ep, tau, eb):
    """Excess storm integral  int [(E_s + eb)^q - eb^q] dt  = tau eb^q F_q(Ep/eb)."""
    r = np.asarray(Ep) / eb
    return tau * eb ** q * np.interp(np.log(r), np.log(_R_GRID), _F[q])


def I(q, Ep, tau):
    """Leading closed form without background:  int E_s^q dt = Ep^q tau sqrt(2 pi / q)."""
    return Ep ** q * tau * np.sqrt(2.0 * np.pi / q)


def storm_response(p, b, Ep, tau, eb):
    """Per-storm quantities.

    K   : relaxation exponent of the mean mode over the storm
    Jm  : drop of the mean mode for a beach at A = 0 [m]
    G   : end-wall displacement per unit breaker angle, 2 sqrt(tau_D/pi) [m/rad]
    tauD: diffusion clock of the storm [m^2]"""
    a, ce = abs(p["a"]), abs(p["c_ero"])
    K = a * ce * J(0.5, Ep, tau, eb)
    Jm = ce * (J(1.5, Ep, tau, eb) - b * J(0.5, Ep, tau, eb)) * np.exp(-0.5 * K)
    tauD = 2.0 * p["kappa"] / p["Dc"] * J(1.25, Ep, tau, eb)
    G = 2.0 * np.sqrt(tauD / np.pi) * np.exp(-0.5 * K)
    return K, Jm, G, tauD


# ---------------------------------------------------------------- background statistics
def background(p, b, season):
    """Lognormal background at a given season (cos of the annual phase).

    Returns mean energy eb, drift g0 = <c sqrt(E)(E-b)> at A = 0 and relaxation rate k = |a|<|c| sqrt(E)>."""
    mu = 2.0 * (np.log(p["hs_med"]) + p["hs_seas"] * season) - np.log(16.0)
    s = 2.0 * p["hs_sig"]
    lb = np.log(b)

    def mom(q, upper):          # E[E^q ; E > b] if upper else E[E^q ; E < b]
        full = np.exp(q * mu + 0.5 * q * q * s * s)
        pu = Phi((mu + q * s * s - lb) / s)
        return full * (pu if upper else 1.0 - pu)

    ce, ca, a = p["c_ero"], p["c_acc"], abs(p["a"])
    eb = np.exp(mu + 0.5 * s * s)
    g0 = ce * (mom(1.5, True) - b * mom(0.5, True)) + ca * (mom(1.5, False) - b * mom(0.5, False))
    k = a * (abs(ce) * mom(0.5, True) + abs(ca) * mom(0.5, False))
    return eb, g0, k


def sample_storms(p, n, rng):
    hp = np.minimum(p["storm_hs0"] + p["storm_hs_scale"] * rng.exponential(size=n), p["storm_hs_max"])
    tau = 0.5 * (p["storm_dur_min"] + (p["storm_dur_max"] - p["storm_dur_min"]) * rng.random(n))
    return hp * hp / 16.0, tau


def mean_mode_moments(p, b, nphase=73, nsamp=200000, seed=1):
    """Periodic mean m(s) and variance v(s) of the mean mode A from the jump-linear moment equations

        dm/dt = g0 - k m - lam (<kap> m + <J>)
        dq/dt = 2 g0 m - 2 k q + lam ( q (<(1-kap)^2> - 1) - 2 m <(1-kap) J> + <J^2> ),   q = E[A^2]
    """
    rng = np.random.default_rng(seed)
    Ep, tau = sample_storms(p, nsamp, rng)
    ph = (np.arange(nphase) + 0.5) / nphase * 2.0 * np.pi
    co = np.cos(ph)
    g0 = np.empty(nphase); k = np.empty(nphase); lam = np.empty(nphase)
    mk = np.empty(nphase); mJ = np.empty(nphase); m1k2 = np.empty(nphase); m1kJ = np.empty(nphase); mJ2 = np.empty(nphase)
    for i, c in enumerate(co):
        eb, g0[i], k[i] = background(p, b, c)
        K, Jm, G, tD = storm_response(p, b, Ep, tau, eb)
        kap = 1.0 - np.exp(-K)
        lam[i] = p["storm_rate"] * (1.0 + p["storm_seas"] * c) / cp.HOURS_PER_YEAR
        mk[i], mJ[i] = kap.mean(), Jm.mean()
        m1k2[i], m1kJ[i], mJ2[i] = ((1 - kap) ** 2).mean(), ((1 - kap) * Jm).mean(), (Jm ** 2).mean()
    dt = cp.HOURS_PER_YEAR / nphase
    m, q = 0.0, 25.0
    for cycle in range(60):
        ms, qs = np.empty(nphase), np.empty(nphase)
        for i in range(nphase):
            nsub = 20
            for _ in range(nsub):
                dm = g0[i] - k[i] * m - lam[i] * (mk[i] * m + mJ[i])
                dq = 2 * g0[i] * m - 2 * k[i] * q + lam[i] * (q * (m1k2[i] - 1.0) - 2 * m * m1kJ[i] + mJ2[i])
                m += dt / nsub * dm
                q += dt / nsub * dq
            ms[i], qs[i] = m, q
    return ph, ms, qs - ms ** 2


# ---------------------------------------------------------------- first-passage hazard
def hazard(p, b, dy, barrier, mA, vA, mR=None, vR=None, nsamp=40000, seed=2):
    """Annual rate [1/yr] at which a storm drives an end cell below -barrier.

    mA, vA: periodic mean and variance of the pre-storm mean mode (arrays over the annual phase).
    mR, vR: optional periodic mean and variance of the pre-storm end displacement (cell value)."""
    rng = np.random.default_rng(seed)
    nph = mA.size
    barrier = np.atleast_1d(np.asarray(barrier, dtype=float))
    d2r = np.pi / 180.0
    out = np.zeros(barrier.size)
    wsum = 0.0
    for i in range(nph):
        c = np.cos((i + 0.5) / nph * 2.0 * np.pi)
        eb, _, _ = background(p, b, c)
        Ep, tau = sample_storms(p, nsamp, rng)
        K, Jm, G, tD = storm_response(p, b, Ep, tau, eb)
        A0 = mA[i] + np.sqrt(vA[i]) * rng.standard_normal(nsamp)
        g = np.maximum(G - 0.5 * dy, 0.0)
        mu = -p["phi_seas"] * d2r * c * g
        var = (p["phi_storm_sig"] * d2r * g) ** 2
        if mR is not None:
            d = np.exp(-(np.pi / p["L"]) ** 2 * tD - K)
            mu = mu + mR[i] * d
            var = var + vR[i] * d * d
        sd = np.sqrt(var) + 1e-12
        lam = p["storm_rate"] * (1.0 + p["storm_seas"] * c)
        for j, bj in enumerate(barrier):
            x = bj + A0 * np.exp(-K) - Jm                 # crossing iff |R_c| > x
            pr = np.where(x <= 0.0, 1.0, Phi((-x - mu) / sd) + 1.0 - Phi((x - mu) / sd))
            out[j] += lam * pr.mean()
        wsum += 1.0
    return out / wsum


def survival(t_yr, barrier_t, haz_fn):
    """exp(-int_0^t Lambda(b(s)) ds) for a slowly moving barrier b(t)."""
    h = haz_fn(barrier_t)
    return np.exp(-np.concatenate([[0.0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(t_yr))]))


# ---------------------------------------------------------------- simulation helpers
@njit(parallel=True, cache=True)
def run_series(M, nyears, spin_years, seed0, N, L, Dc, kappa, a, b, c_ero, c_acc, dtf, w, cfl):
    """3-hourly series of the mean, the two end cells and the first cosine mode, plus storm catalogues."""
    steps_y = int(cp.HOURS_PER_YEAR / dtf)
    nspin = spin_years * steps_y
    nrec = nyears * steps_y
    nsteps = nspin + nrec
    dy = L / N
    mean = np.empty((M, nrec), dtype=np.float32)
    s0 = np.empty((M, nrec), dtype=np.float32)
    sN = np.empty((M, nrec), dtype=np.float32)
    ncmax = 40 * (nyears + spin_years) + 100
    cats = np.full((M, ncmax, 4), np.nan)
    for m in prange(M):
        one = np.ones(nsteps)
        E, phi, cat = cp.make_forcing(nsteps, dtf, seed0 + m, w, one, one, -nspin * dtf)
        nc = min(cat.shape[0], ncmax)
        for i in range(nc):
            for j in range(4):
                cats[m, i, j] = cat[i, j]
        S = np.zeros(N)
        Q = np.zeros(N + 1)
        for n in range(nsteps):
            cp.step_block(S, Q, E[n], phi[n], 0.0, 0.0, dtf, dy, Dc, kappa, a, b, c_ero, c_acc, cfl)
            if n >= nspin:
                r = n - nspin
                sm = 0.0
                for i in range(N):
                    sm += S[i]
                mean[m, r] = sm / N
                s0[m, r] = S[0]
                sN[m, r] = S[N - 1]
    return mean, s0, sN, cats


# ---------------------------------------------------------------- modal closure (mean mode + odd cosine modes)
def _F_force_table():
    g = np.exp(-0.5 * _Z ** 2)
    return np.array([np.trapezoid((1.0 + r * g) ** 0.25 * r * g, _Z) for r in _R_GRID])


_FF = _F_force_table()


def J_force(Ep, tau, eb):
    """int (E_s + eb)^(1/4) E_s dt : energy-weighted storm direction forcing of the diffusion term."""
    return tau * eb ** 1.25 * np.interp(np.log(np.asarray(Ep) / eb), np.log(_R_GRID), _FF)


def modes(p):
    """Odd cosine modes of the finite-volume Neumann Laplacian: index n, eigenvalue, end-cell weight."""
    N, dy = p["N"], p["L"] / p["N"]
    n = np.arange(1, N, 2)
    lam = 4.0 / dy ** 2 * np.sin(n * np.pi / (2 * N)) ** 2
    wgt = np.cos(n * np.pi / (2 * N))
    return n, lam, wgt


def storm_map(p, b, Ep, tau, eb):
    """Affine storm map x+ = d * x- - theta * g - J e_A for x = (A, a_1, a_3, ...).

    Returns d (nsamp, 1+m), g (nsamp, 1+m) with g[:,0] = 0, and J (nsamp,)."""
    n, lam, wgt = modes(p)
    K, Jm, G, tD = storm_response(p, b, Ep, tau, eb)
    force = 2.0 * p["kappa"] / p["Dc"] * J_force(Ep, tau, eb)
    x = lam[None, :] * tD[:, None]
    d = np.exp(-x - K[:, None])
    g = 4.0 / p["L"] * wgt[None, :] * (force * np.exp(-0.5 * K))[:, None] * (-np.expm1(-x)) / x
    d = np.concatenate([np.exp(-K)[:, None], d], axis=1)
    g = np.concatenate([np.zeros((Ep.size, 1)), g], axis=1)
    return d, g, Jm


def _gh(nq=40):
    x, wq = np.polynomial.hermite_e.hermegauss(nq)
    return x, wq / wq.sum()


def moment_coefs(p, b, nphase=24, nsamp=20000, seed=3):
    """Seasonal coefficients of the jump-linear moment equations for x = (A, a_1, a_3, ...)."""
    rng = np.random.default_rng(seed)
    n, lam, wgt = modes(p)
    nm = n.size + 1
    d2r = np.pi / 180.0
    ce, ca = p["c_ero"], p["c_acc"]
    xq, wq = _gh()
    co = np.cos((np.arange(nphase) + 0.5) / nphase * 2.0 * np.pi)
    coef = []
    for c in co:
        eb, g0, k = background(p, b, c)
        mu_l = 2.0 * (np.log(p["hs_med"]) + p["hs_seas"] * c) - np.log(16.0)
        s_l = 2.0 * p["hs_sig"]
        Eq = np.exp(mu_l + s_l * xq)
        D1 = 2.0 * p["kappa"] / p["Dc"] * np.sum(wq * Eq ** 1.25)
        D2 = (2.0 * p["kappa"] / p["Dc"]) ** 2 * np.sum(wq * Eq ** 2.5)
        gq = np.where(Eq > b, ce, ca) * np.sqrt(Eq) * (Eq - b)
        var_g = np.sum(wq * gq ** 2) - np.sum(wq * gq) ** 2
        thb = p["phi_seas"] * d2r * c
        mu = np.concatenate([[k], lam * D1 + k])
        F = np.concatenate([[g0], -4.0 / p["L"] * wgt * D1 * thb])
        # white-noise equivalents of the coloured background forcing
        nu_th, nu_E = 1.0 / p["phi_tau"], 1.0 / p["hs_tau"]
        sf2 = D2 * (p["phi_sig"] * d2r) ** 2 + (D2 - D1 ** 2) * thb ** 2
        cm = 4.0 / p["L"] * wgt
        Q = np.zeros((nm, nm))
        Q[1:, 1:] = np.outer(cm, cm) * sf2 * (1.0 / (mu[1:, None] + nu_th) + 1.0 / (mu[None, 1:] + nu_th))
        Q[0, 0] = 2.0 * var_g / (mu[0] + nu_E)
        Ep, tau = sample_storms(p, nsamp, rng)
        d, g, Jm = storm_map(p, b, Ep, tau, eb)
        ths, sig_s = thb, p["phi_storm_sig"] * d2r
        lam_s = p["storm_rate"] * (1.0 + p["storm_seas"] * c) / cp.HOURS_PER_YEAR
        md = d.mean(axis=0)
        mdd = d.T @ d / nsamp
        eA = np.zeros(nm); eA[0] = 1.0
        mu_u = ths * g.mean(axis=0) + Jm.mean() * eA
        mdu = ths * (d.T @ g) / nsamp + np.outer((d * Jm[:, None]).mean(axis=0), eA)       # <d_i u_j>
        gJ = (g * Jm[:, None]).mean(axis=0)
        muu = (ths ** 2 + sig_s ** 2) * (g.T @ g) / nsamp + ths * (np.outer(gJ, eA) + np.outer(eA, gJ)) \
            + (Jm ** 2).mean() * np.outer(eA, eA)
        kap1 = d[:, 0]                              # (1 - kappa) of the mean mode
        j3 = ((kap1 ** 3).mean(), (kap1 ** 2 * Jm).mean(), (kap1 * Jm ** 2).mean(), (Jm ** 3).mean())
        coef.append((mu, F, Q, lam_s, md, mdd, mu_u, mdu, muu, j3))
    return co, coef


def advance_phase(cf, m, P, T3, dt, nsub=40):
    """Advance mean m, second moment P and third raw moment T3 of A over a time dt with frozen coefficients.

        dm/dt = F - mu m + lam ((<d> - 1) m - <u>)
        dP/dt = -(mu_i + mu_j) P + F m' + m F' + Q + lam ((<d d'> - 1) P - m <d u'> - (m <d u'>)' + <u u'>)
        dT/dt = 3 g0 P_AA - 3 k T + 3 Q_AA m_A + lam ((<d_A^3> - 1) T - 3 <d_A^2 J> P_AA + 3 <d_A J^2> m_A - <J^3>)
    """
    mu, F, Q, lam_s, md, mdd, mu_u, mdu, muu, j3 = cf
    h = dt / nsub
    r1 = mu + lam_s * (1.0 - md)
    r2 = mu[:, None] + mu[None, :] + lam_s * (1.0 - mdd)
    r3 = 3.0 * mu[0] + lam_s * (1.0 - j3[0])
    e1, e2, e3 = np.exp(-r1 * h), np.exp(-r2 * h), np.exp(-r3 * h)
    f1, f2, f3 = -np.expm1(-r1 * h) / r1, -np.expm1(-r2 * h) / r2, -np.expm1(-r3 * h) / r3
    for _ in range(nsub):
        s3 = 3.0 * F[0] * P[0, 0] + 3.0 * Q[0, 0] * m[0] + lam_s * (-3.0 * j3[1] * P[0, 0] + 3.0 * j3[2] * m[0] - j3[3])
        T3 = T3 * e3 + s3 * f3
        src = np.outer(F, m) + np.outer(m, F) + Q + lam_s * (muu - m[:, None] * mdu - (m[:, None] * mdu).T)
        P = P * e2 + src * f2
        m = m * e1 + (F - lam_s * mu_u) * f1
    return m, P, T3


def modal_moments(p, b, nphase=24, nsamp=20000, seed=3, ncycle=40):
    """Periodic mean vector m(s), covariance C(s) and skewness of A from the moment equations
    (storms = Poisson affine maps, background = averaged drift + coloured noise)."""
    co, coef = moment_coefs(p, b, nphase, nsamp, seed)
    nm = coef[0][0].size
    dt = cp.HOURS_PER_YEAR / nphase
    m, P, T3 = np.zeros(nm), np.eye(nm), 0.0
    ms, Cs, skew = np.empty((nphase, nm)), np.empty((nphase, nm, nm)), np.empty(nphase)
    for cycle in range(ncycle):
        for i in range(nphase):
            m, P, T3 = advance_phase(coef[i], m, P, T3, dt)
            ms[i] = m
            Cs[i] = P - np.outer(m, m)
            vA = Cs[i][0, 0]
            skew[i] = (T3 - 3.0 * m[0] * vA - m[0] ** 3) / vA ** 1.5
    return co, ms, Cs, skew


def hazard_modal(p, b, barrier, co, ms, Cs, skew=None, nsamp=300000, seed=4, return_samples=False,
                 downcross=False):
    """Annual rate [1/yr] of storms that push an end cell below -barrier, with the pre-storm state
    drawn from the Gaussian closure N(m(s), C(s)) and the storm map applied exactly."""
    rng = np.random.default_rng(seed)
    n, lam, wgt = modes(p)
    d2r = np.pi / 180.0
    barrier = np.atleast_1d(np.asarray(barrier, dtype=float))
    out = np.zeros(barrier.size)
    allM = []
    for i, c in enumerate(co):
        eb = background(p, b, c)[0]
        Ep, tau = sample_storms(p, nsamp, rng)
        d, g, Jm = storm_map(p, b, Ep, tau, eb)
        C = Cs[i] + 1e-9 * np.eye(ms.shape[1])
        x0 = ms[i][None, :] + rng.standard_normal((nsamp, ms.shape[1])) @ np.linalg.cholesky(C).T
        if skew is not None:
            # Pearson-III marginal for A (Wilson-Hilferty map of the Gaussian component), same mean and variance
            gam = skew[i]
            sdA = np.sqrt(C[0, 0])
            z = (x0[:, 0] - ms[i][0]) / sdA
            zz = 2.0 / gam * (np.maximum(1.0 + gam * z / 6.0 - gam * gam / 36.0, 0.0) ** 3 - 1.0)
            x0[:, 0] = ms[i][0] + sdA * zz
        ths = p["phi_seas"] * d2r * c + p["phi_storm_sig"] * d2r * rng.standard_normal(nsamp)
        x1 = d * x0 - ths[:, None] * g
        A1 = x1[:, 0] - Jm
        R1 = x1[:, 1:] @ wgt
        Mpost = A1 - np.abs(R1)
        Mmin = np.sort(Mpost)
        lam_s = p["storm_rate"] * (1.0 + p["storm_seas"] * c)
        cnt = np.searchsorted(Mmin, -barrier, side="right")
        if downcross:
            # count only storms that take the end cell from above the barrier to below it
            Mpre = x0[:, 0] - np.abs(x0[:, 1:] @ wgt)
            cnt = cnt - np.searchsorted(np.sort(np.maximum(Mpost, Mpre)), -barrier, side="right")
        out += lam_s * cnt / nsamp
        if return_samples:
            allM.append(Mmin[:: max(1, nsamp // 2000)])
    out /= len(co)
    return (out, np.concatenate(allM)) if return_samples else out


# ---------------------------------------------------------------- clustering of down-crossings
def _wh(z, gam):
    """Wilson-Hilferty map of a standard normal to a unit-variance Pearson-III variable with skewness gam."""
    if abs(gam) < 1e-3:
        return z
    gam = float(np.clip(gam, -2.5, 2.5))
    return 2.0 / gam * (np.maximum(1.0 + gam * z / 6.0 - gam * gam / 36.0, 0.0) ** 3 - 1.0)


def _phase_draws(p, b, co, nsamp, seed):
    """Common random numbers per seasonal phase: standard normals, storm maps and storm directions."""
    rng = np.random.default_rng(seed)
    n, lam, wgt = modes(p)
    d2r = np.pi / 180.0
    out = []
    for c in co:
        eb = background(p, b, c)[0]
        Ep, tau = sample_storms(p, nsamp, rng)
        d, g, Jm = storm_map(p, b, Ep, tau, eb)
        ths = p["phi_seas"] * d2r * c + p["phi_storm_sig"] * d2r * rng.standard_normal(nsamp)
        out.append(dict(Z=rng.standard_normal((nsamp, n.size + 1)), d=d, g=g, Jm=Jm, ths=ths,
                        lam=p["storm_rate"] * (1.0 + p["storm_seas"] * c)))
    return out, wgt


def _cross(draw, wgt, m, C, gam=None, n=None):
    """Pre- and post-storm end minima and post-storm states for a pre-storm state with mean m,
    covariance C and (optionally) skewness gam of the mean mode. Uses the first n draws."""
    sl = slice(None) if n is None else slice(0, n)
    Cj = 0.5 * (C + C.T) + 1e-9 * np.eye(m.size)
    try:
        x0 = draw["Z"][sl] @ np.linalg.cholesky(Cj).T
    except np.linalg.LinAlgError:           # conditional covariances can be numerically semi-definite
        ev, V = np.linalg.eigh(Cj)
        x0 = draw["Z"][sl] @ (V * np.sqrt(np.maximum(ev, 1e-9))).T
    if gam is not None:
        sdA = np.sqrt(Cj[0, 0])
        x0[:, 0] = sdA * _wh(x0[:, 0] / sdA, gam)
    x0 += m[None, :]
    x1 = draw["d"][sl] * x0 - draw["ths"][sl, None] * draw["g"][sl]
    x1[:, 0] -= draw["Jm"][sl]
    Mpre = x0[:, 0] - np.abs(x0[:, 1:] @ wgt)
    Mpost = x1[:, 0] - np.abs(x1[:, 1:] @ wgt)
    return Mpre, Mpost, x1


def clump_excess(p, b, barriers, co, ms, Cs, coef, skew=None, years_fwd=1.5, nsamp=300000, nfw=40000,
                 seed=5, stride=2, min_cond=60, sub=1):
    """Expected excess number nu(b) of later down-crossings that follow a down-crossing of -b.

    The state just after a crossing storm is summarised by its conditional mean, covariance and
    third moment of A, these are propagated with the moment equations, and the down-crossing rate
    under the propagated state is compared with the unconditional one:

        nu(b) = int_0^inf [ Lambda(b | crossing at time 0)(t) - Lambda(b)(t) ] dt .

    Right after the crossing the end cell is below the barrier, so the conditional rate at t = 0
    is exactly zero. The first-passage rate is Lambda / (1 + nu) (geometric clumps of mean size 1 + nu).
    Returns nu per barrier (NaN where too few conditional samples) and the season-mean down-crossing rate."""
    nph = len(co)
    nfwd = int(round(years_fwd * nph)) * sub              # forward steps of length (1/nph)/sub years
    dt_h = cp.HOURS_PER_YEAR / nph / sub
    dt_y = 1.0 / nph / sub
    draws, wgt = _phase_draws(p, b, co, nsamp, seed)
    barriers = np.asarray(barriers, dtype=float)
    sk = (lambda i: None) if skew is None else (lambda i: skew[i])
    L0 = np.empty((nph, barriers.size))                    # unconditional down-crossing rate [1/yr]
    L0s = np.empty((nph, barriers.size))                   # the same from the first nfw draws (control variate)
    for k in range(nph):
        Mpre, Mpost, _ = _cross(draws[k], wgt, ms[k], Cs[k], sk(k))
        for j, bj in enumerate(barriers):
            hit = (Mpost < -bj) & (Mpre >= -bj)
            L0[k, j] = draws[k]["lam"] * hit.mean()
            L0s[k, j] = draws[k]["lam"] * hit[:nfw].mean()
    num = np.zeros(barriers.size)
    den = np.zeros(barriers.size)
    for i in range(0, nph, stride):
        Mpre, Mpost, x1 = _cross(draws[i], wgt, ms[i], Cs[i], sk(i))
        for j, bj in enumerate(barriers):
            mask = (Mpost < -bj) & (Mpre >= -bj)
            if mask.sum() < min_cond:
                continue
            xs = x1[mask]
            m_ = xs.mean(axis=0)
            P_ = xs.T @ xs / xs.shape[0]
            T_ = float(np.mean(xs[:, 0] ** 3))
            nu = -0.5 * L0s[i, j] * dt_y                    # t = 0: conditional rate is zero
            for k in range(1, nfwd + 1):
                ph_prev = (i + (k - 1) // sub) % nph        # phase that contains the step (k-1, k)
                phk = (i + k // sub) % nph
                m_, P_, T_ = advance_phase(coef[ph_prev], m_, P_, T_, dt_h, nsub=max(40 // sub, 8))
                C_ = P_ - np.outer(m_, m_)
                gam = None
                if skew is not None:
                    vA = max(C_[0, 0], 1e-12)
                    gam = (T_ - 3.0 * m_[0] * vA - m_[0] ** 3) / vA ** 1.5
                a_, b_, _ = _cross(draws[phk], wgt, m_, C_, gam, nfw)
                rc = draws[phk]["lam"] * np.mean((b_ < -bj) & (a_ >= -bj))
                nu += (0.5 if k == nfwd else 1.0) * (rc - L0s[phk, j]) * dt_y
            num[j] += L0[i, j] * nu
            den[j] += L0[i, j]
    return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan), L0.mean(axis=0)


def clump_fn(barriers, nu):
    """Interpolant of nu(b), held constant outside the range where it could be computed."""
    ok = np.isfinite(nu)
    bb, nn = np.asarray(barriers)[ok], np.maximum(np.asarray(nu)[ok], 0.0)
    return lambda x: np.interp(x, bb, nn)


# ---------------------------------------------------------------- first crossings: state-resolved pair counting
def fine_moments(co, ms, Cs, skew, coef, sub=3):
    """Unconditional mean, covariance and skewness on a grid of sub steps per seasonal phase, and the
    diagonal decay factor of the mean deviation over each fine step. Fine index g = i*sub + q is the
    time (q+1)/sub of the way through phase i, so g = i*sub + sub-1 is the stored state (ms[i], Cs[i])."""
    nph, nm = ms.shape
    dt_h = cp.HOURS_PER_YEAR / nph / sub
    mf, Cf, sf, ef = (np.empty((nph * sub, nm)), np.empty((nph * sub, nm, nm)), np.empty(nph * sub),
                      np.empty((nph * sub, nm)))
    for i in range(nph):
        j = (i - 1) % nph
        m = ms[j].copy()
        P = Cs[j] + np.outer(m, m)
        vA = Cs[j][0, 0]
        T3 = skew[j] * vA ** 1.5 + 3.0 * m[0] * vA + m[0] ** 3
        mu, lam_s, md = coef[i][0], coef[i][3], coef[i][4]
        for q in range(sub):
            m, P, T3 = advance_phase(coef[i], m, P, T3, dt_h, nsub=max(40 // sub, 8))
            g = i * sub + q
            C = P - np.outer(m, m)
            mf[g], Cf[g] = m, C
            sf[g] = (T3 - 3.0 * m[0] * C[0, 0] - m[0] ** 3) / C[0, 0] ** 1.5
            ef[g] = np.exp(-(mu + lam_s * (1.0 - md)) * dt_h)
    return mf, Cf, sf, ef


def fresh_excess(p, b, barriers, co, ms, Cs, coef, skew, years_back=1.5, nsamp=300000, nfw=20000, seed=5,
                 stride=2, min_cond=60, sub=3, nbin=5, per_bin=60):
    """Share kappa(b) of the down-crossings of -b that have no earlier crossing in the same clump.

    Everything is computed inside the Gaussian closure. Crossing storms at time 0 are grouped by their
    pre-storm end minimum; for each group the pre-storm state is summarised by its mean and covariance,
    the state at the earlier time -t follows from the Gaussian two-time law (cross-covariance = decay of
    the mean deviation times the covariance at -t), and the storm at -t is drawn independently, so

        n = int_0^T [ Lambda(b | group)(-t) - Lambda(b)(-t) ] dt

    is the expected excess number of earlier crossings; the group counts as a first crossing with
    probability 1 / (1 + max(n, 0)). Because the earlier state is conditioned on the pre-storm state
    only, the aftermath of one particular large storm does not enter: n measures slow fluctuations.

    Returns kappa (state-resolved), the crossing-weighted mean of n, 1/(1 + mean n) and the
    season-mean down-crossing rate, per barrier (NaN where too few conditional samples)."""
    nph, nm = ms.shape
    nback = int(round(years_back * nph)) * sub
    dt_y = 1.0 / nph / sub
    ng = nph * sub
    draws, wgt = _phase_draws(p, b, co, nsamp, seed)
    barriers = np.asarray(barriers, dtype=float)
    mf, Cf, sf, ef = fine_moments(co, ms, Cs, skew, coef, sub)
    L0 = np.empty((nph, barriers.size))
    for k in range(nph):
        Mpre, Mpost, _ = _cross(draws[k], wgt, ms[k], Cs[k], skew[k])
        for j, bj in enumerate(barriers):
            L0[k, j] = draws[k]["lam"] * np.mean((Mpost < -bj) & (Mpre >= -bj))
    L0f = np.empty((ng, barriers.size))                     # baseline on the fine grid, first nfw draws
    for g in range(ng):
        a_, b_, _ = _cross(draws[g // sub], wgt, mf[g], Cf[g], sf[g], nfw)
        for j, bj in enumerate(barriers):
            L0f[g, j] = draws[g // sub]["lam"] * np.mean((b_ < -bj) & (a_ >= -bj))
    num, numn, den = np.zeros(barriers.size), np.zeros(barriers.size), np.zeros(barriers.size)
    eye = 1e-9 * np.eye(nm)
    for i in range(0, nph, stride):
        g0 = i * sub + sub - 1
        dr = draws[i]
        Cj = 0.5 * (Cs[i] + Cs[i].T) + eye
        x0 = dr["Z"] @ np.linalg.cholesky(Cj).T
        sdA = np.sqrt(Cj[0, 0])
        x0[:, 0] = sdA * _wh(x0[:, 0] / sdA, skew[i])
        x0 += ms[i][None, :]
        x1 = dr["d"] * x0 - dr["ths"][:, None] * dr["g"]
        x1[:, 0] -= dr["Jm"]
        Mpre = x0[:, 0] - np.abs(x0[:, 1:] @ wgt)
        Mpost = x1[:, 0] - np.abs(x1[:, 1:] @ wgt)
        Cinv = np.linalg.inv(Cj)
        # backward gains B_k = C(-k) diag(Phi_k) C(0)^-1 for all lags
        gains, phi = [], np.ones(nm)
        for k in range(1, nback + 1):
            phi = phi * ef[(g0 - k + 1) % ng]
            gains.append((Cf[(g0 - k) % ng] * phi[None, :]) @ Cinv)
        for j, bj in enumerate(barriers):
            mask = (Mpost < -bj) & (Mpre >= -bj)
            nc = int(mask.sum())
            if nc < min_cond:
                continue
            xs, mp = x0[mask], Mpre[mask]
            nb = int(max(1, min(nbin, nc // per_bin)))
            edges = np.quantile(mp, np.linspace(0.0, 1.0, nb + 1))
            which = np.clip(np.searchsorted(edges, mp, side="right") - 1, 0, nb - 1)
            kap, nmean = 0.0, 0.0
            for q in range(nb):
                xq = xs[which == q]
                share = xq.shape[0] / nc
                dm = xq.mean(axis=0) - ms[i]
                Sq = np.cov(xq.T) if xq.shape[0] > 2 else np.zeros((nm, nm))
                n = 0.0                                     # t = 0: no second crossing at the same instant
                for k in range(1, nback + 1):
                    g = (g0 - k) % ng
                    B = gains[k - 1]
                    Cc = Cf[g] - B @ (Cj - Sq) @ B.T
                    a_, b_, _ = _cross(draws[g // sub], wgt, mf[g] + B @ dm, Cc, sf[g], nfw)
                    rc = draws[g // sub]["lam"] * np.mean((b_ < -bj) & (a_ >= -bj))
                    n += (0.5 if k == nback else 1.0) * (rc - L0f[g, j]) * dt_y
                kap += share / (1.0 + max(n, 0.0))
                nmean += share * n
            num[j] += L0[i, j] * kap
            numn[j] += L0[i, j] * nmean
            den[j] += L0[i, j]
    ok = den > 0
    kappa = np.where(ok, num / np.maximum(den, 1e-300), np.nan)
    nbar = np.where(ok, numn / np.maximum(den, 1e-300), np.nan)
    return kappa, nbar, 1.0 / (1.0 + np.maximum(nbar, 0.0)), L0.mean(axis=0)


# ---------------------------------------------------------------- first crossings: fresh-state (mixture) closure
def _third(m, C, gam):
    return gam * C[0, 0] ** 1.5 + 3.0 * m[0] * C[0, 0] + m[0] ** 3


def _valid(C, tol=1e-9):
    return C[0, 0] > 1e-8 and np.linalg.eigvalsh(0.5 * (C + C.T)).min() > -tol


def fresh_state_rate(p, b, barriers, co, ms, Cs, coef, skew, years_fwd=3.0, nsamp=120000, seed=5, sub=3,
                     min_cond=30, nit=40, damp=0.5, tol=2e-4, verbose=False):
    """First-crossing rate of -b [1/yr] from the fresh-state closure.

    The pre-storm law of the first crossings is the full law minus the excess occupation of the states
    that follow a first crossing,

        pi_0(t) = pi(t) - int_0^inf f(t - s) [ q(t; t - s) - pi(t) ] ds ,       f(t) = lam(t) P_{pi_0(t)}(storm crosses) ,

    where q(t; t0) is the law at time t after a first crossing at t0. Because the moment equations are
    linear, the mean, second moment and third moment of q - pi follow exactly from the state just after
    the crossing, so pi_0 is summarised by its own mean, covariance and skewness (Pearson-III mean mode)
    and f solves a fixed-point problem per barrier. For rare crossings pi_0 -> pi and f -> the one-step
    rate; for frequent crossings pi_0 loses the low states of the recovery and f drops below it.

    Returns f (season mean) per barrier, the one-step rate with the same draws, the fresh-law season-mean
    mean and standard deviation of the alongshore-mean position, the last relative change of f and the
    number of times f had to be reduced because the remaining covariance was not positive."""
    nph, nm = ms.shape
    nfwd = int(round(years_fwd * nph)) * sub
    dt_h = cp.HOURS_PER_YEAR / nph / sub
    dt_y = 1.0 / nph / sub
    draws, wgt = _phase_draws(p, b, co, nsamp, seed)
    barriers = np.asarray(barriers, dtype=float)
    Ps = Cs + np.einsum("pi,pj->pij", ms, ms)
    Ts = np.array([_third(ms[i], Cs[i], skew[i]) for i in range(nph)])
    # unconditional path on the fine grid from every phase end (for the deviations)
    base = []
    for i in range(nph):
        m_, P_, T_ = ms[i].copy(), Ps[i].copy(), Ts[i]
        pm, pP, pT = [m_], [P_], [T_]
        for k in range(1, nfwd + 1):
            m_, P_, T_ = advance_phase(coef[(i + 1 + (k - 1) // sub) % nph], m_, P_, T_, dt_h, nsub=max(40 // sub, 8))
            pm.append(m_); pP.append(P_); pT.append(T_)
        base.append((np.array(pm), np.array(pP), np.array(pT)))
    tgt = (np.arange(nfwd + 1) + sub // 2) // sub                         # phases ahead reached at fine lag k
    wk = np.full(nfwd + 1, dt_y); wk[0] = wk[-1] = 0.5 * dt_y
    out_f, out_1, out_m, out_s, out_e, out_k = (np.empty(barriers.size) for _ in range(6))
    for j, bj in enumerate(barriers):
        hit0 = np.empty(nph)
        for i in range(nph):
            Mpre, Mpost, _ = _cross(draws[i], wgt, ms[i], Cs[i], skew[i])
            hit0[i] = draws[i]["lam"] * np.mean((Mpost < -bj) & (Mpre >= -bj))
        f = hit0.copy()
        m0, C0, g0 = ms.copy(), Cs.copy(), skew.copy()
        err, nshrink = np.nan, 0
        for it in range(nit):
            # states just after a crossing from the current fresh law, and their summed deviations
            Sm, SP, ST = np.zeros((nph, nm)), np.zeros((nph, nm, nm)), np.zeros(nph)
            fn = np.empty(nph)
            for i in range(nph):
                Mpre, Mpost, x1 = _cross(draws[i], wgt, m0[i], C0[i], g0[i])
                mask = (Mpost < -bj) & (Mpre >= -bj)
                fn[i] = draws[i]["lam"] * mask.mean()
                if mask.sum() < min_cond:
                    continue
                xs = x1[mask]
                m_, P_, T_ = xs.mean(axis=0), xs.T @ xs / xs.shape[0], float(np.mean(xs[:, 0] ** 3))
                bm, bP, bT = base[i]
                dm, dP, dT = m_ - bm[0], P_ - bP[0], T_ - bT[0]
                for k in range(nfwd + 1):
                    if k > 0:
                        m_, P_, T_ = advance_phase(coef[(i + 1 + (k - 1) // sub) % nph], m_, P_, T_, dt_h,
                                                   nsub=max(40 // sub, 8))
                        dm, dP, dT = m_ - bm[k], P_ - bP[k], T_ - bT[k]
                    g = (i + tgt[k]) % nph
                    Sm[g] += wk[k] * f[i] * dm
                    SP[g] += wk[k] * f[i] * dP
                    ST[g] += wk[k] * f[i] * dT
            ok = True
            m1, C1, g1 = np.empty_like(ms), np.empty_like(Cs), np.empty_like(skew)
            for i in range(nph):
                m1[i] = ms[i] - Sm[i]
                P1 = Ps[i] - SP[i]
                C1[i] = P1 - np.outer(m1[i], m1[i])
                if not _valid(C1[i]):
                    ok = False
                    break
                vA = C1[i][0, 0]
                g1[i] = ((Ts[i] - ST[i]) - 3.0 * m1[i][0] * vA - m1[i][0] ** 3) / vA ** 1.5
            if not ok:                                      # too much mass removed: shrink f and try again
                f *= 0.7
                nshrink += 1
                continue
            m0, C0, g0 = m1, C1, g1
            err = np.abs(fn - f).max() / max(f.max(), 1e-300)
            f = (1.0 - damp) * f + damp * fn
            if verbose:
                print(f"  b {bj:.0f} it {it} f {f.mean():.5f} err {err:.2e}")
            if it > 0 and err < tol:        # at it = 0 the law is still the full one, so fn = f trivially
                break
        out_f[j], out_1[j] = f.mean(), hit0.mean()
        out_m[j] = (m0[:, 0]).mean()
        out_s[j] = np.sqrt(C0[:, 0, 0].mean())
        out_e[j], out_k[j] = err, nshrink
    return out_f, out_1, out_m, out_s, out_e, out_k
