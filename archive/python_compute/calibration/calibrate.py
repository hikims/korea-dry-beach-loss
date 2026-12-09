"""Calibration of the shoreline PDE on 1984-2001 and blind test on 2002-2009 (2010-2025 reported separately,
because the images show engineering works from about 2010).
    python calibrate.py base     linear part = trend + wave set-up at image time
    python calibrate.py sun      linear part = trend + set-up + illumination term
    python calibrate.py free     as base, wave-angle offset delta free
Writes out/calibration_{tag}.json and .npz."""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import differential_evolution, minimize
import hindcast as hc
import sitecfg as st

S = hc.Site()
SHELTER = None
TAG = sys.argv[1] if len(sys.argv) > 1 else "base"
if "sun" in TAG:                       # set at import so that worker processes see the same regressors
    S.use = S.use + ("sun",)
if "trend" in TAG and "trend" not in S.use:
    S.use = ("trend",) + S.use
BASE = st.C["baselines"]               # regressions without the dynamic model
PERIODS = (("cal", "m_cal"), ("val", "m_val"), ("post", "m_post"))


def obj(x):
    return S.cost(x, SHELTER)


def baselines(S, mask_fit, weights=None):
    """Predictions without the dynamic model (linear regressions only)."""
    out, keep = {}, S.use
    zero = np.zeros_like(S.obs)
    for name, use in BASE.items():
        S.use = use
        lin = S.linear(zero, mask_fit, weights)
        out[name] = (S.predict(zero, lin), lin)
    S.use = keep
    return out


def scores(S, pred, mask, off):
    Ao, Ro = S.modes(S.obs, off); Ap, Rp = S.modes(pred, off)
    m = mask & np.isfinite(Ao) & np.isfinite(Ap)
    cc = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 1e-9 else float("nan")
    return dict(n_scenes=int(m.sum()), rmse_field=S.rmse(pred, mask),
                rmse_mean=float(np.sqrt(np.mean((Ao[m] - Ap[m]) ** 2))), r_mean=cc(Ao[m], Ap[m]),
                rmse_rot=float(np.sqrt(np.mean((Ro[m] - Rp[m]) ** 2))), r_rot=cc(Ro[m], Rp[m]),
                sd_obs_mean=float(Ao[m].std()), sd_obs_rot=float(Ro[m].std()))


def polish(x0):
    r = minimize(obj, x0, method="Nelder-Mead", options=dict(maxfev=600, xatol=1e-4, fatol=1e-6))
    return r.x, float(r.fun)


def fit(nfree, seed=1, popsize=24, maxiter=90):
    """Global search (differential evolution) followed by local searches from the global result and from a grid
    of other starting points; the cost surface is flat and has several shallow minima."""
    bounds = list(zip(hc.LO[:nfree], hc.HI[:nfree]))
    res = differential_evolution(obj, bounds, popsize=popsize, maxiter=maxiter, tol=1e-4, seed=seed, workers=10,
                                 updating="deferred", polish=False, init="sobol")
    starts = [res.x]
    for y in ((-0.02, -0.25, -0.6), (-0.01, -0.5, -0.25), (-0.04, -0.02, -0.02)):
        for kap in (60.0, 180.0, 600.0, 2000.0):
            starts.append(np.array(list(y) + [kap] + [S.delta0] * (nfree - 4)))
    with Pool(len(starts)) as pool:
        cand = pool.map(polish, starts)
    cand.append((res.x, float(res.fun)))
    x, c = min(cand, key=lambda z: z[1])
    print("local minima found (cost): " + " ".join("%.2f" % z[1] for z in sorted(cand, key=lambda z: z[1])), flush=True)
    return x, c


if __name__ == "__main__":
    tag = TAG
    nfree = 5 if "free" in tag else 4
    t0 = time.time()
    print("scenes: cal %d, val %d, post %d; transects %d; delta0 %.2f deg" % (S.m_cal.sum(), S.m_val.sum(), S.m_post.sum(), S.N, S.delta0), flush=True)
    x, c = fit(nfree)
    th = S.theta(x)
    print("cost %.4f | %s | %.0f s" % (c, dict(zip(hc.NAMES, np.round(th, 5))), time.time() - t0), flush=True)
    Sm = S.run(th, SHELTER)
    lin = S.linear(Sm, S.m_cal)
    pred = S.predict(Sm, lin)
    base = baselines(S, S.m_cal)
    off0 = base[next(iter(base))][1][0]             # transect means of the calibration period
    print("linear part", lin[1])
    out = dict(tag=tag, theta=dict(zip(hc.NAMES, map(float, th))), cost=float(c), delta_fixed=nfree == 4,
               K_cerc=float(th[3] / 25780.0), linear=lin[1], regressors=list(S.use),
               baseline_linear={k: v[1][1] for k, v in base.items()},
               n_cal=int(S.m_cal.sum()), n_val=int(S.m_val.sum()), n_post=int(S.m_post.sum()))
    for per, mk in PERIODS:
        mask = getattr(S, mk)
        if mask.sum() == 0:
            continue
        out[f"model_{per}"] = scores(S, pred, mask, off0)
        for name, (bp, _) in base.items():
            out[f"{name}_{per}"] = scores(S, bp, mask, off0)
        print(per, "model", {k: round(v, 2) for k, v in out[f"model_{per}"].items()})
        for name in base:
            print("    %-15s" % name, {k: round(v, 2) for k, v in out[f"{name}_{per}"].items() if k.startswith(("rmse", "r_"))})
    json.dump(out, open(f"{st.OUT}/calibration_{tag}.json", "w"), indent=1)
    np.savez_compressed(f"{st.OUT}/calibration_{tag}.npz", theta=th, pred=pred, S=Sm, off=lin[0], off0=off0, t=S.t, obs=S.obs,
                        s=S.s, w=S.w, sun=S.reg["sun"], **{f"base_{k}": v[0] for k, v in base.items()})
    print("seconds", round(time.time() - t0, 1))
