"""Wave-driven shoreline fluctuations at Mangsang-Okgye for 2026-2100 in the Bruun frame (no sea-level rise).

Forcing: the ERA5 record 1984-2025 cut into July-June wave years and re-ordered at random (with replacement),
so the wave climate is assumed stationary. Three parameter sets bracket the response:
  calibrated - the Sentinel-2 calibration (weak response),
  rotation   - the same with the longshore coefficient that fits the observed rotation best,
  idealised  - the values of the idealised study (strong response).
Stores, for every member, year and transect, the annual minimum and mean of the shoreline anomaly."""
import json, os, sys, time
import numpy as np
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["COAST_SITE"] = "mangsang"
os.chdir(f"{HERE}/../calibration"); sys.path.insert(0, os.getcwd()); sys.path.insert(0, f"{HERE}/../code")
sys.path.insert(0, HERE)
import hindcast as hc, sitecfg as st, coastpde as cp

Y0, Y1, SPIN = 2026, 2100, 300
STEPS = 2920                                  # 365 days of 3-hour steps


from ens_core import ensemble


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    S = hc.Site()
    c = json.load(open(f"{st.OUT}/calibration_base.json"))["theta"]
    t = S.f["time"]
    i0 = int(np.argmax(t >= np.datetime64("1984-07-01T00")))
    nwy = (t.size - i0) // STEPS
    Ey = S.f["E"][i0:i0 + nwy * STEPS].reshape(nwy, STEPS).copy()
    Py = (S.f["phi"][i0:i0 + nwy * STEPS] + np.radians(S.delta0)).reshape(nwy, STEPS).copy()
    rng = np.random.default_rng(20261207)
    order = rng.integers(0, nwy, size=(M, SPIN + (Y1 - Y0 + 1)))
    sets = dict(calibrated=(c["a"], c["c_ero"], c["c_acc"], c["kappa"]),
                rotation=(c["a"], c["c_ero"], c["c_acc"], 0.05 * 25780.0),
                idealised=(-0.009, -0.2, -0.13, 5000.0))
    print("N %d dy %.0f Dc %.1f b %.3f delta %.2f | wave years %d | members %d" % (S.N, S.dy, hc.DC, hc.B_EQ, S.delta0, nwy, M))
    meta = dict(years=list(range(Y0, Y1 + 1)), members=M, wave_years=nwy, spin_years=SPIN, sets={k: list(map(float, v)) for k, v in sets.items()}, stats={})
    for name, (a, ce, ca, kap) in sets.items():
        t0 = time.time()
        smin, smean = ensemble(Ey, Py, order, S.N, S.dy, hc.DC, kap, a, hc.B_EQ, ce, ca, hc.DTF, SPIN)
        ref = smean.mean(axis=(0, 1))                      # stationary mean position of every transect
        smin -= ref; smean -= ref
        am = smean.mean(axis=2); x = np.linspace(-0.5, 0.5, S.N)
        rot = (smean * x).sum(axis=2) / (x * x).sum()
        st_ = dict(sd_annual_mean_alongshore=float(am.std()), sd_annual_rotation=float(rot.std()), sd_annual_mean_local=float(smean.std(axis=(0, 1)).mean()),
                   median_annual_min_local=float(np.median(smin)), p01_annual_min_local=float(np.quantile(smin, 0.01)),
                   median_annual_min_ends=float(np.median(smin[:, :, [3, S.N - 4]])), drift_first_last_decade=float(am[:, -10:].mean() - am[:, :10].mean()))
        meta["stats"][name] = st_
        np.savez_compressed(f"{HERE}/out/ens_{name}.npz", smin=smin, smean=smean)
        print("%-10s %.0f s |" % (name, time.time() - t0), " ".join("%s %.2f" % kv for kv in st_.items()))
    json.dump(meta, open(f"{HERE}/out/ensemble_meta.json", "w"), indent=1)
