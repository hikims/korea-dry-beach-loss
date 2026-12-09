"""Shoreline model with the measured layouts of existing shore-parallel structures (salient_sites.SITES).

Per beach: ERA5 waves of the nearest offshore point refracted for the beach orientation, wave-angle offset fixed by
zero net longshore drift (as reg_vuln.py), 41 wave years in historical order, grid 25 m, no transport through the
beach ends. The structures are switched on at year 0; the result is the paired difference to the run without them
(same waves), so it is the effect of the structures at a given age.

Variants as in struct_mangsang.py: mp (the cross-shore term keeps its mean position; sand only moves alongshore) and
full (the equilibrium position follows the sheltered wave energy; sand is gained from the shoreface).
Transmission: Kt = 0.6 for the submerged structures (crest depth unknown; 0.4 and 0.8 as a range), 0 for the others.
Used by salient_compare.py."""
import glob, json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/../calibration"); sys.path.insert(0, f"{HERE}/../code")
import forcing as fo
import struct_core as sc
import salient_core as sa

STEPS, DC, B_EQ, DTF, TAN_BETA, DY = 2920, 8.0, 0.05, 3.0, 1.0 / 50.0, 25.0
SETS = dict(calibrated=(-0.0013390791900338276, -0.07785850730415425, -0.028061776045302952, 468.98189551726523), idealised=(-0.009, -0.2, -0.13, 5000.0))
WAVES = sorted(glob.glob(f"{HERE}/data/waves/era5_*.csv"))
WLAT = np.array([float(os.path.basename(w).split("_")[1]) for w in WAVES])


class Forcing:
    def __init__(self, lat, az):
        self.csv = WAVES[int(np.argmin(np.abs(WLAT - lat)))]; self.az = az
        f = fo.load(az, DTF, csv=self.csv)
        ds = np.radians(np.linspace(-30.0, 30.0, 601)); q = f["E"] ** 1.25
        self.delta = float(ds[np.argmin(np.abs([(q * np.sin(2 * (f["phi"] + d))).sum() for d in ds]))])
        self.i0 = int(np.argmax(f["time"] >= np.datetime64("1984-07-01T00"))); self.nwy = (f["time"].size - self.i0) // STEPS
        sl = slice(self.i0, self.i0 + self.nwy * STEPS)
        self.Ey = f["E"][sl].reshape(self.nwy, STEPS).copy(); self.Py = (f["phi"][sl] + self.delta).reshape(self.nwy, STEPS).copy()
        self._th = {}

    def tip_angle(self, depth):
        """Wave angle [deg] at a given depth for every wave year and step (as struct_mangsang.Setup.tip_angle)."""
        key = round(float(depth), 3)
        if key not in self._th:
            df = pd.read_csv(self.csv, parse_dates=["time"])
            H0 = df["wave_height"].to_numpy(); T = df["wave_peak_period"].fillna(df["wave_period"] * 1.2).to_numpy()
            a0 = np.radians((df["wave_direction"].to_numpy() - self.az + 180.0) % 360.0 - 180.0)
            Hb, _ = fo.breaking(H0, T, a0); E = Hb ** 2 / 16.0
            om = 2 * np.pi / np.maximum(T, 1.0); k = om ** 2 / 9.81
            for _ in range(60):
                k = 0.5 * (k + om ** 2 / (9.81 * np.tanh(k * depth)))
            ratio = (om / k) / (9.81 * np.maximum(T, 1.0) / (2 * np.pi))
            ok = (np.abs(a0) < np.radians(89.0)) & (H0 > 0.01)
            ah = np.where(ok, np.arcsin(np.clip(np.sin(a0) * ratio, -0.99, 0.99)), 0.0)
            n = (E.size // 3) * 3
            th3 = -(E[:n] * ah[:n]).reshape(-1, 3).sum(axis=1) / np.maximum(E[:n].reshape(-1, 3).sum(axis=1), 1e-12)
            th3 = np.degrees(th3) + np.degrees(self.delta)
            self._th[key] = th3[self.i0:self.i0 + self.nwy * STEPS].reshape(self.nwy, STEPS).copy()
        return self._th[key]

    def table(self, structs, N):
        """Sheltering table of detached structures (s1, s2, X, Kt)."""
        if not structs:
            return np.ones((self.nwy, STEPS, N), dtype=np.float32)
        depths = sorted({round(s[2] * TAN_BETA, 3) for s in structs})
        TH = np.array([self.tip_angle(d) for d in depths])
        arr = np.array([[2, s[0], s[1], s[2], s[3], depths.index(round(s[2] * TAN_BETA, 3))] for s in structs], dtype=np.float64)
        return sc.ktable(self.Ey, self.Py, TH, arr, N, DY, TAN_BETA, 0)


def effect(F, N, st_pre, st_all, pset, variant, k2k1=0.5):
    """Annual-mean shoreline change (years, N) caused by switching from the layout st_pre to st_all at year 0."""
    a, ce, ca, kap = SETS[pset]
    eps2 = np.sqrt(2.0) * k2k1 / TAN_BETA
    e0 = np.zeros(0, np.int64); l0 = np.zeros(0)
    K0 = F.table([], N); KA = F.table(st_pre, N) if st_pre else K0; KB = F.table(st_all, N)
    order = np.arange(F.nwy)[None, :]
    b0 = np.full(N, B_EQ)
    xs0 = sc.xs_mean(F.Ey, K0, a, B_EQ, ce, ca, DTF, 6); xsA = sc.xs_mean(F.Ey, KA, a, B_EQ, ce, ca, DTF, 6) if st_pre else xs0; xsB = sc.xs_mean(F.Ey, KB, a, B_EQ, ce, ca, DTF, 6)
    bA, bB = (b0 + a * (xsA - xs0), b0 + a * (xsB - xs0)) if variant == "mp" else (b0, b0)
    run = lambda S, od, ksw, st: sc.ensemble(F.Ey, F.Py, KA, KB, od, S, ksw, DY, DC, kap, a, bA, bB, ce, ca, DTF, eps2, e0, l0, e0, l0, TAN_BETA, st)
    _, _, S0 = run(np.zeros((1, N)), np.tile(order, 3), 10 ** 9, False)          # 123 years with the old layout
    _, m0, _ = run(S0, order, 10 ** 9, True)
    _, m1, _ = run(S0, order, 0, True)
    return (m1[0] - m0[0]).astype(np.float64), xsB - xsA


def layout(st, kt_sub=0.6, kt_em=0.0):
    return [(s["s1"], s["s2"], s["X"], kt_sub if s["kind"] == "sub" else kt_em) for s in st]
