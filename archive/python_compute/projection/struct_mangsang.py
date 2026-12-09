"""Mangsang-Okgye with structures: the two harbour breakwaters that exist, and structural measures built in 2030
on the narrow north-western stretch (alongshore 150-2000 m).

  python struct_mangsang.py verify        checks of the code
  python struct_mangsang.py run [M]       ensembles for all parameter sets, measures and variants -> out/struct/
  python struct_mangsang.py matched [M]   measures again with closures moved towards the measurements (section 5)

Geometry of the existing structures was read from the Sentinel-2 composite (10 m pixels):
  Okgye port breakwater   tip about 450 m beyond the NW end of the beach and 660 m seaward of the waterline
  Daejin harbour          tip about 340 m beyond the SE end and 300 m seaward
The members use the same re-ordered wave years as ensemble_mangsang.py (paired comparison).

Variants of a measure (how the cross-shore term reacts to the sheltered wave energy):
  mp    mean-preserving: the equilibrium offset of each cell is shifted so that the cross-shore term alone gives
        the same mean position as before; the structure then only moves sand alongshore and damps storm cuts
  full  the equilibrium position follows the sheltered energy (sand gained from the lower shoreface)"""
import json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["COAST_SITE"] = "mangsang"
os.chdir(f"{HERE}/../calibration"); sys.path.insert(0, os.getcwd()); sys.path.insert(0, f"{HERE}/../code"); sys.path.insert(0, HERE)
import hindcast as hc, sitecfg as st, forcing as fo
import struct_core as sc

Y0, Y1, SPIN, STEPS = 2026, 2100, 300, 2920
BUILD = 2030
TAN_BETA = 1.0 / 50.0
K2K1 = 0.5
ZONE = (150.0, 2000.0)
OUT = f"{HERE}/out/struct"
os.makedirs(OUT, exist_ok=True)


def eps2_of(k2k1):
    return np.sqrt(2.0) * k2k1 / TAN_BETA


class Setup:
    def __init__(self, M=500):
        S = hc.Site()
        self.N, self.dy, self.L = S.N, S.dy, S.N * S.dy
        self.c = json.load(open(f"{st.OUT}/calibration_base.json"))["theta"]
        t = S.f["time"]
        self.i0 = int(np.argmax(t >= np.datetime64("1984-07-01T00")))
        self.nwy = (t.size - self.i0) // STEPS
        sl = slice(self.i0, self.i0 + self.nwy * STEPS)
        self.Ey = S.f["E"][sl].reshape(self.nwy, STEPS).copy()
        self.Py = (S.f["phi"][sl] + np.radians(S.delta0)).reshape(self.nwy, STEPS).copy()
        self.delta0, self.az = S.delta0, S.T["normal_azimuth_deg"]
        rng = np.random.default_rng(20261207)                      # same draws as ensemble_mangsang.py
        self.order = rng.integers(0, self.nwy, size=(500, SPIN + (Y1 - Y0 + 1)))[:M]
        self.M = M
        c = self.c
        self.sets = dict(calibrated=(c["a"], c["c_ero"], c["c_acc"], c["kappa"]),
                         rotation=(c["a"], c["c_ero"], c["c_acc"], 0.05 * 25780.0),
                         idealised=(-0.009, -0.2, -0.13, 5000.0))
        self._th = {}

    def tip_angle(self, depth):
        """Wave angle [deg] at a given depth for every wave year and step (positive towards +y)."""
        key = round(float(depth), 3)
        if key not in self._th:
            df = pd.read_csv(st.WAVES, parse_dates=["time"])
            H0 = df["wave_height"].to_numpy()
            T = df["wave_peak_period"].fillna(df["wave_period"] * 1.2).to_numpy()
            a0 = np.radians((df["wave_direction"].to_numpy() - self.az + 180.0) % 360.0 - 180.0)
            Hb, _ = fo.breaking(H0, T, a0)
            E = Hb ** 2 / 16.0
            om = 2 * np.pi / np.maximum(T, 1.0)
            k = om ** 2 / 9.81
            for _ in range(60):                                       # linear dispersion, fixed-point with damping
                k = 0.5 * (k + om ** 2 / (9.81 * np.tanh(k * depth)))
            ratio = (om / k) / (9.81 * np.maximum(T, 1.0) / (2 * np.pi))
            ok = (np.abs(a0) < np.radians(89.0)) & (H0 > 0.01)
            ah = np.where(ok, np.arcsin(np.clip(np.sin(a0) * ratio, -0.99, 0.99)), 0.0)
            n = (E.size // 3) * 3
            th3 = -(E[:n] * ah[:n]).reshape(-1, 3).sum(axis=1) / np.maximum(E[:n].reshape(-1, 3).sum(axis=1), 1e-12)
            th3 = np.degrees(th3) + self.delta0
            self._th[key] = th3[self.i0:self.i0 + self.nwy * STEPS].reshape(self.nwy, STEPS).copy()
        return self._th[key]

    def table(self, structs, rule=0, N=None, dy=None):
        """Sheltering table and groyne arrays of a list of structures (type, y1, y2, X, Kt)."""
        N = N or self.N; dy = dy or self.dy
        gf = np.array([int(round(s[1] / dy)) for s in structs if s[0] == 1], dtype=np.int64)
        gl = np.array([s[3] for s in structs if s[0] == 1], dtype=np.float64)
        if not structs:
            return np.ones((self.nwy, STEPS, N), dtype=np.float32), gf, gl
        depths = sorted({round(s[3] * TAN_BETA, 3) for s in structs})
        TH = np.array([self.tip_angle(d) for d in depths])
        arr = np.array([[s[0], s[1], s[2], s[3], s[4], depths.index(round(s[3] * TAN_BETA, 3))] for s in structs], dtype=np.float64)
        return sc.ktable(self.Ey, self.Py, TH, arr, N, dy, TAN_BETA, rule), gf, gl


def existing(L):
    return [(0, -450.0, 1.0, 660.0, 0.0), (0, L + 340.0, -1.0, 300.0, 0.0)]


def detached(B, G, X, Kt, zone=ZONE):
    out, y = [], zone[0]
    while y + B <= zone[1] + 1e-6:
        out.append((2, y, y + B, X, Kt)); y += B + G
    return out


def groynes(Lg, spacing, zone=ZONE):
    return [(1, y, 0.0, Lg, 0.0) for y in np.arange(zone[0] + 50.0, zone[1] + 1e-6, spacing)]


MEASURES = {
    "detached":  dict(label="detached breakwaters 200 m, gaps 200 m, 150 m offshore", st=lambda: detached(200.0, 200.0, 150.0, 0.0)),
    "submerged": dict(label="submerged breakwaters, same layout, transmission 0.6", st=lambda: detached(200.0, 200.0, 150.0, 0.6)),
    "reef":      dict(label="submerged breakwaters 300 m, gaps 100 m, transmission 0.6", st=lambda: detached(300.0, 100.0, 150.0, 0.6)),
    "groynes":   dict(label="groynes 100 m every 400 m", st=lambda: groynes(100.0, 400.0)),
    "groynes200": dict(label="groynes 200 m every 600 m", st=lambda: groynes(200.0, 600.0)),
}


def pack(x):
    return np.clip(np.round(x * 100.0), -32000, 32000).astype(np.int16)


def run_all(M):
    U = Setup(M)
    eps2 = eps2_of(K2K1)
    none_gf = np.zeros(0, np.int64); none_gl = np.zeros(0)
    KE, gfE, glE = U.table(existing(U.L))
    meta = dict(members=M, build=BUILD, zone=ZONE, tan_beta=TAN_BETA, k2k1=K2K1, measures={k: v["label"] for k, v in MEASURES.items()},
                existing=existing(U.L), layouts={k: v["st"]() for k, v in MEASURES.items()}, stats={})
    meta["K_mean_existing"] = [float(x) for x in np.sqrt((U.Ey[:, :, None] * KE.astype(np.float64) ** 2).sum(axis=(0, 1)) / U.Ey.sum())]
    nrec = Y1 - Y0 + 1
    ksw = BUILD - Y0
    for name, (a, ce, ca, kap) in U.sets.items():
        bE = np.full(U.N, hc.B_EQ)
        t0 = time.time()
        _, _, S300 = sc.ensemble(U.Ey, U.Py, KE, KE, U.order[:, :SPIN], np.zeros((M, U.N)), SPIN, U.dy, hc.DC, kap, a, bE, bE, ce, ca, hc.DTF, eps2,
                                 gfE, glE, gfE, glE, TAN_BETA, False)
        smin, smean, _ = sc.ensemble(U.Ey, U.Py, KE, KE, U.order[:, SPIN:], S300, nrec, U.dy, hc.DC, kap, a, bE, bE, ce, ca, hc.DTF, eps2,
                                     gfE, glE, gfE, glE, TAN_BETA, True)
        ref = smean.mean(axis=(0, 1))
        np.savez_compressed(f"{OUT}/{name}_existing.npz", smin=pack(smin - ref), mean=(smean - ref).mean(axis=0), ref=ref)
        x = np.linspace(-0.5, 0.5, U.N)
        meta["stats"][f"{name}|existing"] = dict(sd_annual_mean=float(smean.mean(axis=2).std()), sd_rotation=float(((smean - ref) * x).sum(axis=2).std() / (x * x).sum()),
                                                 median_annual_min_ends=float(np.median((smin - ref)[:, :, [3, U.N - 4]])), ref_range=[float(ref.min()), float(ref.max())])
        print("%-10s existing %.0f s | ref %.1f..%.1f | %s" % (name, time.time() - t0, ref.min(), ref.max(), meta["stats"][f"{name}|existing"]), flush=True)
        xsE = sc.xs_mean(U.Ey, KE, a, hc.B_EQ, ce, ca, hc.DTF, 8)
        for mk, md in MEASURES.items():
            KB, gfB, glB = U.table(existing(U.L) + md["st"]())
            xsB = sc.xs_mean(U.Ey, KB, a, hc.B_EQ, ce, ca, hc.DTF, 8)
            for var in ("mp", "full"):
                t0 = time.time()
                bB = bE + a * (xsB - xsE) if var == "mp" else bE
                smin, smean, _ = sc.ensemble(U.Ey, U.Py, KE, KB, U.order[:, SPIN:], S300, ksw, U.dy, hc.DC, kap, a, bE, bB, ce, ca, hc.DTF, eps2,
                                             gfE, glE, gfB, glB, TAN_BETA, True)
                mean = (smean - ref).mean(axis=0)
                np.savez_compressed(f"{OUT}/{name}_{mk}_{var}.npz", smin=pack(smin - ref), mean=mean)
                z = (np.arange(U.N) + 0.5) * U.dy
                inz = (z >= ZONE[0]) & (z <= ZONE[1])
                meta["stats"][f"{name}|{mk}|{var}"] = dict(xs_shift_zone=float((xsB - xsE)[inz].mean()), mean_2040_zone=float(mean[2040 - Y0][inz].mean()), mean_2100_zone=float(mean[-1][inz].mean()),
                                                            mean_2100_zone_min=float(mean[-1][inz].min()), mean_2100_zone_max=float(mean[-1][inz].max()),
                                                            mean_2100_outside_min=float(mean[-1][~inz].min()), mean_2100_all=float(mean[-1].mean()))
                print("%-10s %-10s %-4s %.0f s | %s" % (name, mk, var, time.time() - t0, {k: round(v, 1) for k, v in meta["stats"][f"{name}|{mk}|{var}"].items()}), flush=True)
        json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)


def verify():
    U = Setup(40)
    a, ce, ca, kap = U.sets["calibrated"]
    eps2 = eps2_of(K2K1)
    nrec = Y1 - Y0 + 1
    e0 = np.zeros(0, np.int64); l0 = np.zeros(0)
    b = np.full(U.N, hc.B_EQ)
    # V1: without structures the old ensemble is reproduced
    K1, _, _ = U.table([])
    smin, smean, _ = sc.ensemble(U.Ey, U.Py, K1, K1, U.order, np.zeros((40, U.N)), 10 ** 9, U.dy, hc.DC, kap, a, b, b, ce, ca, hc.DTF, eps2, e0, l0, e0, l0, TAN_BETA, True)
    old = np.load(f"{HERE}/out/ens_calibrated.npz")
    ref_old = None
    d = (smin[:, SPIN:] - smean[:, SPIN:].mean(axis=(0, 1))) - old["smin"][:40]
    print("V1 no structures vs ens_calibrated (first 40 members; the old reference used 500 members): max |diff - const| %.2e m, const sd over transects %.3f m"
          % (np.abs(d - d.mean(axis=(0, 1))).max(), d.mean(axis=(0, 1)).std()))
    # V2: sand conservation with the cross-shore term off, all structure types present
    stc = existing(U.L) + detached(200.0, 200.0, 150.0, 0.3) + groynes(100.0, 400.0, (3000.0, 4500.0))
    K, gf, gl = U.table(stc)
    _, sm, Se = sc.ensemble(U.Ey, U.Py, K, K, U.order[:4, :20], np.zeros((4, U.N)), 10 ** 9, U.dy, hc.DC, kap, a, b, b, 0.0, 0.0, hc.DTF, eps2, gf, gl, gf, gl, TAN_BETA, True)
    print("V2 sand conservation (20 years, cross-shore off): mean position %.2e m, range of the planform %.1f m" % (np.abs(Se.mean(axis=1)).max(), np.ptp(Se, axis=1).mean()))
    # V3: mean-preserving offset: cross-shore-only mean with shifted offsets equals the unsheltered one
    xs0 = sc.xs_mean(U.Ey, K1, a, hc.B_EQ, ce, ca, hc.DTF, 8); xs1 = sc.xs_mean(U.Ey, K, a, hc.B_EQ, ce, ca, hc.DTF, 8)
    Sx = np.zeros((1, U.N)); bb = b + a * (xs1 - xs0)
    _, sm, _ = sc.ensemble(U.Ey, U.Py, K, K, np.tile(np.arange(U.nwy), 8)[None, :], Sx, 10 ** 9, U.dy, hc.DC, 0.0, a, bb, bb, ce, ca, hc.DTF, 0.0, e0, l0, e0, l0, TAN_BETA, True)
    print("V3 cross-shore shift by sheltering: %.1f..%.1f m; after the offset correction the mean differs from the unsheltered one by %.2e m"
          % ((xs1 - xs0).min(), (xs1 - xs0).max(), np.abs(sm[0, -U.nwy:].mean(axis=0) - xs0).max()))
    # V4: grid 50 m against 25 m for the detached breakwaters (longshore only, mean planform after 30 years)
    for dy, N in ((50.0, U.N), (25.0, 2 * U.N)):
        Kg, gf, gl = U.table(existing(U.L) + detached(200.0, 200.0, 150.0, 0.0), N=N, dy=dy)
        bg = np.full(N, hc.B_EQ)
        _, sm, _ = sc.ensemble(U.Ey, U.Py, Kg, Kg, U.order[:8, :30], np.zeros((8, N)), 10 ** 9, dy, hc.DC, kap, a, bg, bg, 0.0, 0.0, hc.DTF, eps2, e0, l0, e0, l0, TAN_BETA, True)
        p = sm[:, -5:].mean(axis=(0, 1))
        if dy == 50.0:
            p50 = p
        else:
            p25 = p.reshape(-1, 2).mean(axis=1)
    print("V4 grid 50 m vs 25 m (planform after 30 years, 50 m means): max diff %.2f m, rms %.2f m, planform range %.1f m" % (np.abs(p50 - p25).max(), np.sqrt(((p50 - p25) ** 2).mean()), np.ptp(p50)))
    # sheltering coefficients
    KE, _, _ = U.table(existing(U.L))
    km = np.sqrt((U.Ey[:, :, None] * KE.astype(np.float64) ** 2).sum(axis=(0, 1)) / U.Ey.sum())
    print("energy-weighted K of the existing structures at s = 25, 275, 525, 1025, 2025, 2825, 4625, 5125, 5375, 5625:", np.round(km[[0, 5, 10, 20, 40, 56, 92, 102, 107, 112]], 3))
    for mk, md in MEASURES.items():
        KB, _, _ = U.table(md["st"]())
        km = np.sqrt((U.Ey[:, :, None] * KB.astype(np.float64) ** 2).sum(axis=(0, 1)) / U.Ey.sum())
        print("%-10s n %d | energy-weighted K at s = 125..675 step 50:" % (mk, len(md["st"]())), np.round(km[2:14], 2))
    for d in (3.0, 6.0, 13.2):
        th = U.tip_angle(d); w = U.Ey ** 1.25
        print("tip angle at depth %.1f m: energy-weighted mean %.1f deg, sd %.1f, p1 %.0f p99 %.0f | breaker angle sd %.1f"
              % (d, (w * th).sum() / w.sum(), np.sqrt((w * (th - (w * th).sum() / w.sum()) ** 2).sum() / w.sum()), *np.quantile(th, [.01, .99]), np.degrees(np.sqrt((w * U.Py ** 2).sum() / w.sum()))))


def extra(M, name="calibrated"):
    """Sensitivity of the detached-breakwater result (mean-preserving variant) to the closures and the layout."""
    U = Setup(M)
    a, ce, ca, kap = U.sets[name]
    nrec, ksw = Y1 - Y0 + 1, BUILD - Y0
    bE = np.full(U.N, hc.B_EQ)
    KE, gfE, glE = U.table(existing(U.L))
    xsE = sc.xs_mean(U.Ey, KE, a, hc.B_EQ, ce, ca, hc.DTF, 8)
    cases = [("k2k1_0", 0.0, 0, detached(200.0, 200.0, 150.0, 0.0)), ("k2k1_1", 1.0, 0, detached(200.0, 200.0, 150.0, 0.0)),
             ("x100", K2K1, 0, detached(200.0, 200.0, 100.0, 0.0)),
             ("x250", K2K1, 0, detached(200.0, 200.0, 250.0, 0.0)), ("long", K2K1, 0, detached(300.0, 100.0, 150.0, 0.0)),
             ("wholebeach", K2K1, 0, detached(200.0, 200.0, 150.0, 0.0, (150.0, 5500.0)))]
    spun = {}
    for tag, k2k1, rule, lay in cases:
        e2 = eps2_of(k2k1)
        if k2k1 not in spun:
            _, _, S300 = sc.ensemble(U.Ey, U.Py, KE, KE, U.order[:, :SPIN], np.zeros((M, U.N)), SPIN, U.dy, hc.DC, kap, a, bE, bE, ce, ca, hc.DTF, e2, gfE, glE, gfE, glE, TAN_BETA, False)
            smin, smean, _ = sc.ensemble(U.Ey, U.Py, KE, KE, U.order[:, SPIN:], S300, nrec, U.dy, hc.DC, kap, a, bE, bE, ce, ca, hc.DTF, e2, gfE, glE, gfE, glE, TAN_BETA, True)
            ref = smean.mean(axis=(0, 1)); spun[k2k1] = (S300, ref)
            np.savez_compressed(f"{OUT}/x_{name}_existing_k2k1_{k2k1:g}.npz", smin=pack(smin - ref), mean=(smean - ref).mean(axis=0), ref=ref)
        S300, ref = spun[k2k1]
        KB, gfB, glB = U.table(existing(U.L) + lay, rule=rule)
        xsB = sc.xs_mean(U.Ey, KB, a, hc.B_EQ, ce, ca, hc.DTF, 8)
        smin, smean, _ = sc.ensemble(U.Ey, U.Py, KE, KB, U.order[:, SPIN:], S300, ksw, U.dy, hc.DC, kap, a, bE, bE + a * (xsB - xsE), ce, ca, hc.DTF, e2, gfE, glE, gfB, glB, TAN_BETA, True)
        np.savez_compressed(f"{OUT}/x_{name}_{tag}.npz", smin=pack(smin - ref), mean=(smean - ref).mean(axis=0), k2k1=k2k1)
        print(name, tag, "done", flush=True)


MATCHED_K2K1, MATCHED_KT = 1.0, 0.8


def matched(M):
    """Measures again with the closures moved towards the measurements at existing structures (README section 5):
    K2/K1 = 1 (advance behind emerged structures) and transmission 0.8 for submerged ones (no advance seen behind
    them). Mean-preserving variant, all parameter sets. submerged06 keeps Kt = 0.6 to separate the two changes."""
    U = Setup(M)
    e2 = eps2_of(MATCHED_K2K1)
    nrec, ksw = Y1 - Y0 + 1, BUILD - Y0
    lay = {"detached": detached(200.0, 200.0, 150.0, 0.0), "submerged06": detached(200.0, 200.0, 150.0, 0.6), "submerged": detached(200.0, 200.0, 150.0, MATCHED_KT),
           "reef": detached(300.0, 100.0, 150.0, MATCHED_KT), "groynes": groynes(100.0, 400.0), "groynes200": groynes(200.0, 600.0)}
    KE, gfE, glE = U.table(existing(U.L))
    stats = {}
    for name, (a, ce, ca, kap) in U.sets.items():
        bE = np.full(U.N, hc.B_EQ)
        _, _, S300 = sc.ensemble(U.Ey, U.Py, KE, KE, U.order[:, :SPIN], np.zeros((M, U.N)), SPIN, U.dy, hc.DC, kap, a, bE, bE, ce, ca, hc.DTF, e2, gfE, glE, gfE, glE, TAN_BETA, False)
        smin, smean, _ = sc.ensemble(U.Ey, U.Py, KE, KE, U.order[:, SPIN:], S300, nrec, U.dy, hc.DC, kap, a, bE, bE, ce, ca, hc.DTF, e2, gfE, glE, gfE, glE, TAN_BETA, True)
        ref = smean.mean(axis=(0, 1)); m0 = (smean - ref).mean(axis=0)
        np.savez_compressed(f"{OUT}/m_{name}_existing.npz", smin=pack(smin - ref), mean=m0, ref=ref)
        xsE = sc.xs_mean(U.Ey, KE, a, hc.B_EQ, ce, ca, hc.DTF, 8)
        for mk, st in lay.items():
            KB, gfB, glB = U.table(existing(U.L) + st)
            xsB = sc.xs_mean(U.Ey, KB, a, hc.B_EQ, ce, ca, hc.DTF, 8)
            smin, smean, _ = sc.ensemble(U.Ey, U.Py, KE, KB, U.order[:, SPIN:], S300, ksw, U.dy, hc.DC, kap, a, bE, bE + a * (xsB - xsE), ce, ca, hc.DTF, e2, gfE, glE, gfB, glB, TAN_BETA, True)
            mean = (smean - ref).mean(axis=0)
            np.savez_compressed(f"{OUT}/m_{name}_{mk}.npz", smin=pack(smin - ref), mean=mean)
            d = mean[-1] - m0[-1]
            stats[f"{name}|{mk}"] = dict(advance_max=float(d.max()), retreat_max=float(d.min()), mean_all=float(d.mean()))
            print("%-10s %-11s planform change in 2100: max %+5.1f min %+5.1f mean %+5.2f m" % (name, mk, d.max(), d.min(), d.mean()), flush=True)
    json.dump(dict(k2k1=MATCHED_K2K1, kt=MATCHED_KT, members=M, layouts=lay, stats=stats), open(f"{OUT}/meta_matched.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    elif sys.argv[1] == "matched":
        matched(int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    elif sys.argv[1] == "extra":
        extra(int(sys.argv[2]) if len(sys.argv) > 2 else 500, sys.argv[3] if len(sys.argv) > 3 else "calibrated")
    else:
        run_all(int(sys.argv[2]) if len(sys.argv) > 2 else 500)
