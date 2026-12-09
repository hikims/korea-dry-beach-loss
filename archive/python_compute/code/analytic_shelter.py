"""Analytic approximations for the sheltered shoreline model (see ../theory/sheltered_first_passage.md).

Generalises analytic.py to an alongshore-varying wave field:
  * modes   = eigenvectors of the finite-volume operator  -d/dy( K0^(5/2) d/dy )  with no-flux ends
  * forcing = flat-beach rate f(y; E, phi) evaluated at the actual wave angle; between storms it is replaced
              by its average over the angle plus an equivalent linear gain (statistical linearisation)
  * storms  = Poisson affine maps  x+ = d * x- + u(Hp, tau, theta_s)  in mode coordinates (direct quadrature)
  * between storms: averaged drift with mode coupling through the alongshore-varying relaxation rate
  * first passage = down-crossing of the alongshore minimum  min_y S(y)
With mode = 0 (no sheltering) the modes are the cosine modes and the theory reduces to analytic.py."""
import numpy as np
import coastpde as cp
import coastshelter as cs
import analytic as an

D2R = np.pi / 180.0


def kd_np(delta, smooth=False):
    """Vectorised coastshelter.kd_of_delta (delta in degrees)."""
    d = np.asarray(delta, dtype=float)
    ad = np.clip(-d, 0.0, 90.0)
    k_in = np.maximum(0.7 - 0.0077 * np.clip(d, 0.0, 90.0), 0.02)
    k1 = 0.7 + 0.37 * np.sin(ad * D2R)
    k2 = 0.83 + 0.17 * np.sin(ad * D2R)
    if smooth:
        x = np.clip((ad - 30.0) / 20.0, 0.0, 1.0)
        w = x * x * (3.0 - 2.0 * x)
        kt = (1.0 - w) * k1 + w * k2
    else:
        kt = np.where(ad <= 40.0, k1, k2)
    return np.where(d >= 0.0, k_in, np.where(-d > 90.0, 1.0, kt))


class Sheltered:
    """Linearised sheltered model for one parameter set. mode: 0 none, 1 both structures, 3 both, smoothed."""

    def __init__(self, p, b, mode, ell, eps2, nm=None):
        assert mode in (0, 1, 3), "the lee-only variant (mode 2) is not differentiable in the wave angle"
        self.p, self.b, self.mode, self.ell, self.eps2 = p, b, mode, ell, eps2
        self.N, self.L = p["N"], p["L"]
        self.dy = self.L / self.N
        self.psi0, self.psiL = cs.ray_angles(self.N, self.L, ell)
        self.K0 = self.K(np.array(1.0), np.array(0.0))
        cf = (0.5 * (self.K0[:-1] + self.K0[1:])) ** 2.5                 # flux coefficient at interior faces
        A = np.zeros((self.N, self.N))
        for j, c in enumerate(cf):                                       # face between cells j and j+1
            A[j, j] += c; A[j + 1, j + 1] += c; A[j, j + 1] -= c; A[j + 1, j] -= c
        lam, V = np.linalg.eigh(A / self.dy ** 2)
        lam[0] = 0.0
        if V[:, 0].sum() < 0:
            V[:, 0] *= -1.0
        self.nm = self.N if nm is None else nm
        self.lam, self.V = lam[: self.nm], V[:, : self.nm]              # x = V^T S ;  x_0 = sqrt(N) * mean
        self.V2 = self.V ** 2

    # ----- wave field and forcing on a straight beach
    def K(self, E, phi):
        E, phi = np.asarray(E, dtype=float), np.asarray(phi, dtype=float)
        if self.mode == 0:
            return np.ones(np.broadcast(E, phi).shape + (self.N,))
        p = self.p
        hb = 4.0 * np.sqrt(E) / cs.GAMMA_B
        th = np.clip(np.sqrt(np.maximum(self.ell * p["tan_beta"] / hb, 1.0)) * phi, -60.0 * D2R, 60.0 * D2R) / D2R
        sm = self.mode == 3
        return kd_np(th[..., None] - self.psi0, sm) * kd_np(-th[..., None] - self.psiL, sm)

    def D(self, E):
        return 2.0 * self.p["kappa"] / self.p["Dc"] * np.asarray(E) ** 1.25

    def force(self, E, phi):
        """dS/dt of a straight beach at S = 0 (transport divergence + cross-shore term), shape (..., N)."""
        p = self.p
        E, phi = np.asarray(E, dtype=float), np.asarray(phi, dtype=float)
        E_, phi_ = np.broadcast_arrays(E, phi)
        K = self.K(E_, phi_)
        kf = 0.5 * (K[..., :-1] + K[..., 1:])
        dH = 4.0 * np.sqrt(E_)[..., None] * (K[..., 1:] - K[..., :-1]) / self.dy
        ang = phi_[..., None] * kf ** 0.38
        Qi = p["kappa"] * (E_ ** 1.25)[..., None] * kf ** 2.5 * (np.sin(2.0 * ang) - self.eps2 * np.cos(ang) * dH)
        zero = np.zeros(Qi.shape[:-1] + (1,))
        Q = np.concatenate([zero, Qi, zero], axis=-1)
        El = K * K * E_[..., None]
        dE = El - self.b
        c = np.where(dE > 0.0, p["c_ero"], p["c_acc"])
        return -(Q[..., 1:] - Q[..., :-1]) / (p["Dc"] * self.dy) + c * np.sqrt(El) * dE

    def relax(self, E):
        """Local relaxation rate |a| |c| sqrt(E_loc) at normal incidence, shape (..., N)."""
        p = self.p
        El = self.K0 ** 2 * np.asarray(E, dtype=float)[..., None]
        c = np.where(El > self.b, abs(p["c_ero"]), abs(p["c_acc"]))
        return abs(p["a"]) * c * np.sqrt(El)

    # ----- storms
    def storm_table(self, eb, thb=0.0, nhp=28, ntau=9, nth=19, nz=81, th_max=18.0):
        """Storm maps x+ = d * x- + u on a grid of peak height, width and storm direction, for background
        energy eb and background direction thb. Returns hp, tau, theta grids, d (nhp, ntau, nm) and
        u (nhp, ntau, nth, nm). The forcing is evaluated at the actual wave angle (no expansion in the angle)."""
        p = self.p
        hp = np.linspace(p["storm_hs0"], p["storm_hs_max"], nhp)
        tau = np.linspace(0.5 * p["storm_dur_min"], 0.5 * p["storm_dur_max"], ntau)
        thg = np.linspace(-th_max, th_max, nth) * D2R
        z = np.linspace(-4.0, 4.0, nz)
        gz = np.exp(-0.5 * z * z)
        Es = (hp * hp / 16.0)[:, None] * gz[None, :]
        E = eb + Es
        fb = self.force(np.array(eb), np.array(thb))
        rho = (self.D(E) - self.D(eb))[..., None] * self.lam + (self.relax(E) - self.relax(np.array(eb))) @ self.V2
        dz = z[1] - z[0]
        seg = 0.5 * (rho[:, 1:] + rho[:, :-1]) * dz                       # integrals over z-intervals
        cum = np.concatenate([np.cumsum(seg[:, ::-1], axis=1)[:, ::-1], np.zeros_like(rho[:, :1])], axis=1)
        W = np.exp(-tau[:, None, None, None] * cum[None])                 # (ntau, nhp, nz, nm)
        d = np.transpose(W[:, :, 0], (1, 0, 2)).copy()
        u = np.empty((nhp, ntau, nth, self.nm))
        for j, th in enumerate(thg):
            g = (self.force(E, (Es * th + eb * thb) / E) - fb) @ self.V   # (nhp, nz, nm)
            u[:, :, j] = np.transpose(tau[:, None, None] * np.trapezoid(W * g[None], z, axis=2), (1, 0, 2))
        return hp, tau, thg, d, u

    @staticmethod
    def interp(tab, hp_s, tau_s, th_s):
        """Linear interpolation of the storm table at sampled (hp, tau, theta). Returns d and u, shape (n, nm)."""
        hp, tau, thg, d, u = tab
        fi = np.clip((hp_s - hp[0]) / (hp[1] - hp[0]), 0.0, hp.size - 1 - 1e-9)
        fk = np.clip((tau_s - tau[0]) / (tau[1] - tau[0]), 0.0, tau.size - 1 - 1e-9)
        fj = np.clip((th_s - thg[0]) / (thg[1] - thg[0]), 0.0, thg.size - 1 - 1e-9)
        i, k, j = fi.astype(int), fk.astype(int), fj.astype(int)
        a, c, e = (fi - i)[:, None], (fk - k)[:, None], (fj - j)[:, None]
        dd = (1 - a) * (1 - c) * d[i, k] + a * (1 - c) * d[i + 1, k] + (1 - a) * c * d[i, k + 1] + a * c * d[i + 1, k + 1]
        uu = 0.0
        for jj, wj in ((j, 1 - e), (j + 1, e)):
            uu = uu + wj * ((1 - a) * (1 - c) * u[i, k, jj] + a * (1 - c) * u[i + 1, k, jj]
                            + (1 - a) * c * u[i, k + 1, jj] + a * c * u[i + 1, k + 1, jj])
        return dd, uu

    def sample_storms(self, n, rng):
        p = self.p
        hp = np.minimum(p["storm_hs0"] + p["storm_hs_scale"] * rng.exponential(size=n), p["storm_hs_max"])
        tau = 0.5 * (p["storm_dur_min"] + (p["storm_dur_max"] - p["storm_dur_min"]) * rng.random(n))
        return hp, tau

    # ----- moment equations
    def coefs(self, nphase=24, nsamp=20000, seed=3):
        p, V = self.p, self.V
        rng = np.random.default_rng(seed)
        xq, wq = an._gh()
        co = np.cos((np.arange(nphase) + 0.5) / nphase * 2.0 * np.pi)
        nu_th, nu_E = 1.0 / p["phi_tau"], 1.0 / p["hs_tau"]
        out, tabs = [], []
        for c in co:
            mu_l = 2.0 * (np.log(p["hs_med"]) + p["hs_seas"] * c) - np.log(16.0)
            s_l = 2.0 * p["hs_sig"]
            Eq = np.exp(mu_l + s_l * xq)
            eb = float(np.exp(mu_l + 0.5 * s_l * s_l))
            thb = p["phi_seas"] * D2R * c
            sig_b = p["phi_sig"] * D2R
            fq = self.force(Eq[:, None], thb + sig_b * xq[None, :])       # (nq, nq, N): energy x angle nodes
            H = np.einsum("k,ikn->in", wq, fq) @ V                         # angle-averaged forcing
            f1m = np.einsum("k,ikn->in", wq * xq, fq) @ V / sig_b          # equivalent linear gain in the angle
            F = wq @ H
            Rb = V.T @ ((wq @ self.relax(Eq))[:, None] * V)
            mu = self.lam * (wq @ self.D(Eq)) + np.diag(Rb)
            Goff = Rb - np.diag(np.diag(Rb))
            Cth = sig_b ** 2 * (f1m.T * wq) @ f1m
            Hc = H - F
            CE = (Hc.T * wq) @ Hc
            Q = Cth * (1.0 / (mu[:, None] + nu_th) + 1.0 / (mu[None, :] + nu_th)) \
                + CE * (1.0 / (mu[:, None] + nu_E) + 1.0 / (mu[None, :] + nu_E))
            tab = self.storm_table(eb, thb)
            hp_s, tau_s = self.sample_storms(nsamp, rng)
            sig_s = p["phi_storm_sig"] * D2R
            ths = thb + sig_s * rng.standard_normal(nsamp)
            d, u = self.interp(tab, hp_s, tau_s, ths)
            lam_s = p["storm_rate"] * (1.0 + p["storm_seas"] * c) / cp.HOURS_PER_YEAR
            n = nsamp
            md, mdd = d.mean(axis=0), d.T @ d / n
            mu_u, mdu, muu = u.mean(axis=0), d.T @ u / n, u.T @ u / n      # mdu = <d_i u_j>
            uA, dA = u[:, 0], d[:, 0]
            j3 = ((dA ** 3).mean(), (dA ** 2 * uA).mean(), (dA * uA ** 2).mean(), (uA ** 3).mean())
            out.append((mu, F, Q, lam_s, md, mdd, mu_u, mdu, muu, j3, Goff))
            tabs.append((tab, thb, sig_s, lam_s * cp.HOURS_PER_YEAR))
        self.co, self.coef, self.tabs = co, out, tabs
        return co, out

    @staticmethod
    def advance(cf, m, P, T3, dt, nsub=40):
        """Mean m, second moment P and third raw moment T3 of x_0 over dt with frozen coefficients (x+ = d x + u)."""
        mu, F, Q, lam_s, md, mdd, mu_u, mdu, muu, j3, Goff = cf
        h = dt / nsub
        r1 = mu + lam_s * (1.0 - md)
        r2 = mu[:, None] + mu[None, :] + lam_s * (1.0 - mdd)
        r3 = 3.0 * mu[0] + lam_s * (1.0 - j3[0])
        e1, e2, e3 = np.exp(-r1 * h), np.exp(-r2 * h), np.exp(-r3 * h)
        f1 = -np.expm1(-r1 * h) / np.where(r1 > 0, r1, 1.0)
        f1 = np.where(r1 > 0, f1, h)
        f2 = -np.expm1(-r2 * h) / np.where(r2 > 0, r2, 1.0)
        f2 = np.where(r2 > 0, f2, h)
        f3 = -np.expm1(-r3 * h) / r3
        for _ in range(nsub):
            s3 = 3.0 * F[0] * P[0, 0] + 3.0 * Q[0, 0] * m[0] + lam_s * (3.0 * j3[1] * P[0, 0] + 3.0 * j3[2] * m[0] + j3[3])
            T3 = T3 * e3 + s3 * f3
            GP = Goff @ P
            mm = m[:, None] * mdu
            src = np.outer(F, m) + np.outer(m, F) + Q - GP - GP.T + lam_s * (muu + mm + mm.T)
            P = P * e2 + src * f2
            m = m * e1 + (F - Goff @ m + lam_s * mu_u) * f1
        return m, P, T3

    def moments(self, ncycle=40):
        """Periodic mean, covariance and skewness of x_0 at the end of each seasonal phase."""
        co, coef = self.co, self.coef
        nph, nm = len(co), self.nm
        dt = cp.HOURS_PER_YEAR / nph
        m, P, T3 = np.zeros(nm), np.eye(nm), 0.0
        ms, Cs, skew = np.empty((nph, nm)), np.empty((nph, nm, nm)), np.empty(nph)
        for _ in range(ncycle):
            for i in range(nph):
                m, P, T3 = self.advance(coef[i], m, P, T3, dt)
                ms[i], Cs[i] = m, P - np.outer(m, m)
                v0 = Cs[i][0, 0]
                skew[i] = (T3 - 3.0 * m[0] * v0 - m[0] ** 3) / v0 ** 1.5
        self.ms, self.Cs, self.skew = ms, Cs, skew
        return ms, Cs, skew

    def profile(self):
        """Annual-mean shoreline profile and its standard deviation (seasonal cycle included)."""
        Sm = self.ms @ self.V.T                                           # (nph, N)
        var = np.einsum("ik,pkl,il->pi", self.V, self.Cs, self.V)
        mean = Sm.mean(axis=0)
        return mean, np.sqrt(var.mean(axis=0) + Sm.var(axis=0))

    # ----- sampling of storm crossings
    def draws(self, nsamp, seed):
        rng = np.random.default_rng(seed)
        out = []
        for tab, thb, sig_s, lam_y in self.tabs:
            hp_s, tau_s = self.sample_storms(nsamp, rng)
            ths = thb + sig_s * rng.standard_normal(nsamp)
            d, u = self.interp(tab, hp_s, tau_s, ths)
            out.append(dict(Z=rng.standard_normal((nsamp, self.nm)), d=d, u=u, lam=lam_y))
        return out

    def cross(self, draw, m, C, gam=None, n=None):
        """Alongshore minimum before and after a storm, its location after, and the post-storm state."""
        sl = slice(None) if n is None else slice(0, n)
        Cj = 0.5 * (C + C.T) + 1e-9 * np.eye(m.size)
        try:
            x0 = draw["Z"][sl] @ np.linalg.cholesky(Cj).T
        except np.linalg.LinAlgError:
            ev, U = np.linalg.eigh(Cj)
            x0 = draw["Z"][sl] @ (U * np.sqrt(np.maximum(ev, 1e-9))).T
        if gam is not None:
            sd0 = np.sqrt(Cj[0, 0])
            x0[:, 0] = sd0 * an._wh(x0[:, 0] / sd0, gam)
        x0 += m[None, :]
        x1 = draw["d"][sl] * x0 + draw["u"][sl]
        S1 = x1 @ self.V.T
        return (x0 @ self.V.T).min(axis=1), S1.min(axis=1), S1.argmin(axis=1), x1

    def hazard(self, barrier, loc_barriers=None, nsamp=200000, seed=4, skew=True, nrep=1):
        """Season-mean down-crossing rate [1/yr] of -barrier by the alongshore minimum.
        With loc_barriers also the rate per cell of the minimum, shape (len(loc_barriers), N).
        nrep independent batches of nsamp storms per phase are averaged."""
        barrier = np.atleast_1d(np.asarray(barrier, dtype=float))
        out = np.zeros(barrier.size)
        loc = None if loc_barriers is None else np.zeros((len(loc_barriers), self.N))
        nph = len(self.tabs)
        for rep in range(nrep):
            drs = self.draws(nsamp, seed + 1000 * rep)
            for i, dr in enumerate(drs):
                Mpre, Mpost, imin, _ = self.cross(dr, self.ms[i], self.Cs[i], self.skew[i] if skew else None)
                cnt = np.searchsorted(np.sort(Mpost), -barrier, side="right") \
                    - np.searchsorted(np.sort(np.maximum(Mpost, Mpre)), -barrier, side="right")
                out += dr["lam"] * cnt / nsamp
                if loc is not None:
                    for j, bj in enumerate(loc_barriers):
                        hit = (Mpost < -bj) & (Mpre >= -bj)
                        loc[j] += dr["lam"] * np.bincount(imin[hit], minlength=self.N) / nsamp
            del drs
        out /= nph * nrep
        return out if loc is None else (out, loc / (nph * nrep))

    def clump_excess(self, barriers, years_fwd=1.5, nsamp=200000, nfw=20000, seed=5, stride=3, min_cond=60, sub=3):
        """Expected excess number nu(b) of later down-crossings after a down-crossing (see analytic.clump_excess)."""
        co, coef = self.co, self.coef
        nph = len(co)
        nfwd = int(round(years_fwd * nph)) * sub
        dt_h, dt_y = cp.HOURS_PER_YEAR / nph / sub, 1.0 / nph / sub
        drs = self.draws(nsamp, seed)
        barriers = np.asarray(barriers, dtype=float)
        L0 = np.empty((nph, barriers.size)); L0s = np.empty_like(L0)
        base = []
        for k in range(nph):
            Mpre, Mpost, _, x1 = self.cross(drs[k], self.ms[k], self.Cs[k], self.skew[k])
            if k % stride == 0:
                base.append((Mpre, Mpost, x1))
            for j, bj in enumerate(barriers):
                hit = (Mpost < -bj) & (Mpre >= -bj)
                L0[k, j], L0s[k, j] = drs[k]["lam"] * hit.mean(), drs[k]["lam"] * hit[:nfw].mean()
        num, den = np.zeros(barriers.size), np.zeros(barriers.size)
        for ib, i in enumerate(range(0, nph, stride)):
            Mpre, Mpost, x1 = base[ib]
            for j, bj in enumerate(barriers):
                mask = (Mpost < -bj) & (Mpre >= -bj)
                if mask.sum() < min_cond:
                    continue
                xs = x1[mask]
                m_, P_, T_ = xs.mean(axis=0), xs.T @ xs / xs.shape[0], float(np.mean(xs[:, 0] ** 3))
                nu = -0.5 * L0s[i, j] * dt_y
                for k in range(1, nfwd + 1):
                    phk = (i + k // sub) % nph
                    m_, P_, T_ = self.advance(coef[(i + (k - 1) // sub) % nph], m_, P_, T_, dt_h, nsub=max(40 // sub, 8))
                    C_ = P_ - np.outer(m_, m_)
                    v0 = max(C_[0, 0], 1e-12)
                    gam = (T_ - 3.0 * m_[0] * v0 - m_[0] ** 3) / v0 ** 1.5
                    a_, b_, _, _ = self.cross(drs[phk], m_, C_, gam, nfw)
                    rc = drs[phk]["lam"] * np.mean((b_ < -bj) & (a_ >= -bj))
                    nu += (0.5 if k == nfwd else 1.0) * (rc - L0s[phk, j]) * dt_y
                num[j] += L0[i, j] * nu
                den[j] += L0[i, j]
        return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan), L0.mean(axis=0)
