"""Hindcast of the pilot beach with the shoreline PDE of ../code/coastpde.py, and its comparison with the
satellite-derived shorelines. Shared by calibrate.py and the figure script.

Structure (as in CoSMoS-COAST): observed waterline position on transect i at time t
    d_i(t) = o_i + S(s_i, t) + v (t - t0) + g * w(t) [+ h * cot(sun elevation)] + noise
  S   : PDE solution driven by the reanalysis waves (longshore diffusion + equilibrium cross-shore response)
  o_i : mean position of transect i, v : residual linear trend
  g*w : wave set-up and run-up at image time, w = sqrt(H0 L0)
  h   : optional illumination term (the seasonal cycle of the waterline follows the sun elevation as closely as
        an annual harmonic, so an optical artefact cannot be excluded)
The nonlinear parameters are (a, c_ero, c_acc, kappa); the wave-angle offset delta is fixed by the condition of
zero net longshore drift (the mean planform is taken as the equilibrium planform). o_i, v, g, h are solved by
linear least squares."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import coastpde as cp
import coastshelter as cs
import forcing as fo
import sitecfg as st

DTF, DC, EVERY, SPIN_Y = 3.0, 8.0, 2, 3
_per = [None if p is None else (np.datetime64(p[0]), np.datetime64(p[1])) for p in st.C["periods"]]
T_CAL, T_VAL, T_POST = _per                # T_POST is None where no separate third period is defined
EDGE = 1                                 # transects dropped at each end of the beach
NAMES = ("a", "c_ero", "c_acc", "kappa", "delta_deg")
LO = np.array([-0.08, -3.0, -3.0, 30.0, -30.0])
HI = np.array([-0.001, -0.005, -0.005, 60000.0, 30.0])
LAT, LON = st.C["lat"], st.C["lon"]
B_EQ = 0.05                              # equilibrium offset (not identifiable separately from o_i)


class Site:
    def __init__(self, pos_key=None):
        self.T = json.load(open(f"{st.OUT}/transects.json"))
        d = np.load(st.SDS, allow_pickle=True)
        self.s = d["s"]; self.N = self.s.size; self.dy = float(self.s[1] - self.s[0]); self.L = self.N * self.dy
        self.f = fo.load(self.T["normal_azimuth_deg"], DTF, csv=st.WAVES, start=st.C["forcing_start"])
        t, pos = d["time"].astype("datetime64[h]"), d[pos_key or st.C["pos_key"]].copy()
        pos[:, :EDGE] = np.nan; pos[:, self.N - EDGE:] = np.nan
        dev = pos - np.nanmedian(pos, axis=0)
        # quality control: scenes with few transects or an implausible common shift, isolated spikes
        A = np.nanmedian(dev, axis=1)
        keep = (np.isfinite(dev).sum(axis=1) >= 20) & (np.abs(A) < 45.0)
        dev[np.abs(dev - A[:, None]) > 45.0] = np.nan
        self.t, self.obs = t[keep], dev[keep]
        self.platform = d["platform"][keep]
        self.ty = (self.t - np.datetime64("2000-01-01T00")).astype(float) / 8766.0          # years since 2000
        # model output index of each observation
        t0 = self.f["time"][0]
        self.idx = np.clip(((self.t - t0).astype(float) / (DTF * EVERY)).round().astype(int) - 1, 0, None)
        k3 = np.clip(((self.t - t0).astype(float) / DTF).round().astype(int), 0, self.f["E"].size - 1)
        L0 = 9.81 * self.f["T"][k3] ** 2 / (2 * np.pi)
        self.w = np.sqrt(self.f["H0"][k3] * L0)                                             # set-up scale [m]
        self.nspin = int(SPIN_Y * cp.HOURS_PER_YEAR / DTF)
        self.E = np.concatenate([self.f["E"][: self.nspin], self.f["E"]])
        self.phi0 = np.concatenate([self.f["phi"][: self.nspin], self.f["phi"]])
        self.m_cal = (self.t >= T_CAL[0]) & (self.t < T_CAL[1])
        self.m_val = (self.t >= T_VAL[0]) & (self.t < T_VAL[1])
        self.m_post = (self.t >= T_POST[0]) & (self.t < T_POST[1]) if T_POST is not None else np.zeros(self.t.size, bool)
        self.reg = dict(trend=self.ty, setup=self.w, cos=np.cos(2 * np.pi * self.ty), sin=np.sin(2 * np.pi * self.ty),
                        sun=1.0 / np.tan(self.sun_elevation()))
        ds = np.radians(np.linspace(-20.0, 20.0, 4001))
        q, ph = self.f["E"] ** 1.25, self.f["phi"]
        self.delta0 = float(np.degrees(ds[np.argmin(np.abs([(q * np.sin(2 * (ph + d))).sum() for d in ds]))]))
        self.use = tuple(st.C["regressors"])        # regressors of the linear part

    def sun_elevation(self):
        """Solar elevation [rad] at the scene times (declination from the day of year, hour angle from UTC)."""
        doy = (self.t - self.t.astype("datetime64[Y]")).astype(float) / 24.0
        hour = (self.t - self.t.astype("datetime64[D]")).astype(float)
        dec = np.radians(-23.44) * np.cos(2 * np.pi * (doy + 10.0) / 365.25)
        ha = np.radians(15.0 * (hour + LON / 15.0 - 12.0))
        lat = np.radians(LAT)
        return np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha))

    def theta(self, x):
        """Full parameter vector from the 4 free ones (delta fixed) or from 5."""
        return np.asarray(x, float) if len(x) == 5 else np.append(np.asarray(x, float), self.delta0)

    def run(self, th, shelter=None, full=False):
        """Model shoreline at the observation times (n_obs, N). shelter = (ell, K2/K1) switches sheltering on."""
        a, ce, ca, kap, dl = th
        phi = self.phi0 + np.radians(dl)
        nst = self.E.size
        if shelter is None:
            o = cp.solve_single(np.zeros(self.N), self.E, phi, np.zeros(nst + 1), DTF, self.dy, DC, kap, a, B_EQ, ce, ca, 0.4, EVERY)
        else:
            ell, k21 = shelter
            tb = 0.02
            o = cs.solve_single_sh(np.zeros(self.N), self.E, phi, np.zeros(nst + 1), DTF, self.dy, DC, kap, a, B_EQ, ce, ca,
                                   0.4, EVERY, ell, tb, 1, np.sqrt(2.0) * k21 / tb)
        o = o[self.nspin // EVERY:]
        return o if full else o[np.clip(self.idx, 0, o.shape[0] - 1)]

    def linear(self, S, mask, weights=None):
        """Least-squares transect means o_i and regressor coefficients on the scenes selected by mask
        (weights = number of times each scene counts, for the bootstrap)."""
        wk = mask.astype(float) if weights is None else weights * mask
        W = np.where(np.isfinite(self.obs), wk[:, None], 0.0)
        n = np.maximum(W.sum(axis=0), 1e-12)
        dm = lambda X: X - (W * np.where(W > 0, X, 0.0)).sum(axis=0) / n
        ok = W > 0
        r = dm(self.obs - S)
        beta = np.zeros(len(self.use))
        if self.use:
            sw = np.sqrt(W[ok])
            X = np.column_stack([dm(np.repeat(self.reg[k][:, None], self.N, 1))[ok] * sw for k in self.use])
            beta = np.linalg.lstsq(X, r[ok] * sw, rcond=None)[0]
        lin = sum(b_ * self.reg[k] for b_, k in zip(beta, self.use)) if self.use else np.zeros(self.t.size)
        off = (W * np.where(ok, self.obs - S - lin[:, None], 0.0)).sum(axis=0) / n
        return off, dict(zip(self.use, map(float, beta)))

    def predict(self, S, lin):
        off, beta = lin
        return S + off[None, :] + sum(b_ * self.reg[k] for k, b_ in beta.items())[:, None] if beta else S + off[None, :]

    def cost(self, x, shelter=None, mask=None, huber=15.0, weights=None):
        mask = self.m_cal if mask is None else mask
        th = self.theta(x)
        if np.any(th < LO) or np.any(th > HI):
            return 1e9
        S = self.run(th, shelter)
        if not np.isfinite(S).all():
            return 1e9
        r = (self.obs - self.predict(S, self.linear(S, mask, weights)))
        wk = mask.astype(float) if weights is None else weights * mask
        W = np.where(np.isfinite(r), wk[:, None], 0.0)
        r = np.where(W > 0, r, 0.0)
        q = np.where(np.abs(r) < huber, 0.5 * r * r, huber * (np.abs(r) - 0.5 * huber))
        return float((W * q).sum() / W.sum())

    def rmse(self, pred, mask):
        return float(np.sqrt(np.nanmean((self.obs - pred)[mask] ** 2)))

    # ----- summary signals
    def modes(self, X, off=0.0):
        """Alongshore mean and rotation (end-to-end difference of the fitted straight line) of each row of
        X - off, evaluated only where the observations are valid. off = transect means, so that the result
        does not depend on which transects happen to be valid in a scene."""
        X = X - off
        ok = np.isfinite(self.obs) & np.isfinite(X)
        sc = (self.s - self.s.mean()) / self.L
        A = np.full(X.shape[0], np.nan); R = np.full(X.shape[0], np.nan)
        for k in range(X.shape[0]):
            m = ok[k]
            if m.sum() >= 20:
                p = np.polyfit(sc[m], X[k, m], 1)
                A[k], R[k] = p[1], p[0]
        return A, R
