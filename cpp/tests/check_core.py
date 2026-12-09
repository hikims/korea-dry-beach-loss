"""Compare cpp/tests/out/core_selftest.npz (C++ core) with the former Python implementation (archived numba code).
Run from the project folder:  python3 cpp/tests/check_core.py"""
import json, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEG = os.path.join(ROOT, "archive", "python_compute")
sys.path.insert(0, os.path.join(LEG, "code") if os.path.isdir(LEG) else os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(LEG, "calibration") if os.path.isdir(LEG) else os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.join(LEG, "projection") if os.path.isdir(LEG) else os.path.join(ROOT, "projection"))
import coastpde as cp, coastshelter as cs, forcing as fo, climate as cl
cl.HERE = os.path.join(ROOT, "projection")   # archived module: data stay in projection/data

c = np.load(os.path.join(ROOT, "cpp/tests/out/core_selftest.npz"))
res = {}


def cmp(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        res[name] = f"SHAPE {a.shape} vs {b.shape}"; return
    d = np.nanmax(np.abs(a.astype(float) - b.astype(float))) if a.size else 0.0
    res[name] = "identical" if np.array_equal(a, b, equal_nan=True) else f"max diff {d:.3e}"


p = dict(cp.DEFAULT); w = cp.wave_vector(p)
sy = int(cp.HOURS_PER_YEAR / 3.0); ns = 8 * sy
E, phi, cat = cp.make_forcing(ns, 3.0, 5000, w, np.ones(ns), np.ones(ns), -5 * sy * 3.0)
cmp("forcing E", c["E"], E); cmp("forcing phi", c["phi"], phi); cmp("storm catalogue", c["cat"], cat)
n2 = 2 * sy
Barr = 0.001 * np.arange(n2 + 1)
args = (p["Dc"], p["kappa"], p["a"], p["b"], p["c_ero"], p["c_acc"])
o = cp.solve_single(np.zeros(40), E[:n2], phi[:n2], Barr, 3.0, 50.0, *args, 0.4, 8)
cmp("solve_single", c["solve"], o)
o = cs.solve_single_sh(np.zeros(40), E[:n2], phi[:n2], Barr, 3.0, 50.0, *args, 0.4, 8, 300.0, 0.02, 1, np.sqrt(2) * 0.5 / 0.02)
cmp("solve_single_sh", c["solve_sh"], o)
mean, smin, imin, amp1, _ = cp.run_ensemble(4, 3, 1, 900, 40, 2000.0, *args, 3.0, w, np.ones(3), np.array([1.0, 1.02, 1.05]), 0.4)
cmp("run_ensemble mean", c["ens_mean"], mean); cmp("run_ensemble smin", c["ens_smin"], smin)
cmp("run_ensemble imin", c["ens_imin"], imin); cmp("run_ensemble amp1", c["ens_amp1"], amp1)
r = cs.run_ensemble_sh(4, 3, 1, 900, 40, 2000.0, *args, 3.0, w, 0.4, 300.0, 0.02, 1, np.sqrt(2) * 0.5 / 0.02)
cmp("run_ensemble_sh smin", c["ensh_smin"], r[1]); cmp("run_ensemble_sh prof", c["ensh_prof"], r[3])
cmp("default_rng integers", c["ints"], np.random.default_rng(20261207).integers(0, 41, size=(3, 10)))
cmp("default_rng random", c["uni"], np.random.default_rng(1).uniform(size=5))
T = json.load(open(os.path.join(ROOT, "calibration/out_mangsang/transects.json")))
f = fo.load(T["normal_azimuth_deg"], 3.0, csv=os.path.join(ROOT, "calibration/data/waves_era5.csv"))
for k in ("E", "phi", "H0", "T"):
    cmp("ERA5 forcing " + k, c["mf_" + k], f[k])
cmp("ERA5 forcing time", c["mf_time"], f["time"].astype(np.int64))
ds = np.radians(np.linspace(-20.0, 20.0, 4001)); q, ph = f["E"] ** 1.25, f["phi"]
d0 = float(np.degrees(ds[np.argmin(np.abs([(q * np.sin(2 * (ph + d))).sum() for d in ds]))]))
cmp("delta0", c["delta0"], d0)
cmp("rise", c["rise"], cl.rise("mukho", "ssp245", [2030.5, 2050.5, 2100.5], np.array([0.005, 0.05, 0.3, 0.5, 0.9, 0.995])))
from scipy.stats import norm
cmp("norm.ppf", c["ppf"], norm.ppf([1e-10, 0.001, 0.05, 0.17, 0.5, 0.83, 0.95, 0.999]))
for k, v in res.items():
    print(f"{k:28s} {v}")
