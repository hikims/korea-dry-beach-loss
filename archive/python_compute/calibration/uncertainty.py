"""How well are the calibrated parameters constrained?
  A. block bootstrap over the calibration period (blocks of one year; shorter where set in sitecfg) (refit each time, score on the blind period)
  B. profile of the cost over the longshore coefficient kappa (other parameters refitted)
Reads out/calibration_base.json; writes out/uncertainty.json and out/uncertainty.npz. About 4 minutes on 16 cores."""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import differential_evolution, minimize
import hindcast as hc
import sitecfg as st

S = hc.Site()
X0 = np.array([json.load(open(f"{st.OUT}/calibration_base.json"))["theta"][k] for k in hc.NAMES[:4]])
BLOCK = st.C.get("boot_block_years", 1.0)          # length of the resampled blocks [yr]
YEARS = np.floor((2000.0 + S.ty) / BLOCK).astype(int)      # block index of every scene
ZERO = np.zeros_like(S.obs)


def val_scores(x, wts):
    """Blind-period field RMSE of the model and of the regression without dynamics, both fitted with weights wts."""
    Sm = S.run(S.theta(x))
    m = S.rmse(S.predict(Sm, S.linear(Sm, S.m_cal, wts)), S.m_val)
    b = S.rmse(S.predict(ZERO, S.linear(ZERO, S.m_cal, wts)), S.m_val)
    return m, b


def boot(seed):
    rng = np.random.default_rng(1000 + seed)
    ys = np.unique(YEARS[S.m_cal])
    pick = rng.choice(ys, ys.size, replace=True)
    wts = np.array([(pick == y).sum() for y in YEARS], float)
    f = lambda x: S.cost(x, None, S.m_cal, 15.0, wts)
    res = differential_evolution(f, list(zip(hc.LO[:4], hc.HI[:4])), popsize=8, maxiter=30, tol=1e-4, seed=seed, polish=False,
                                 init="sobol", x0=X0)
    best = minimize(f, res.x, method="Nelder-Mead", options=dict(maxfev=300, xatol=1e-4, fatol=1e-5))
    x = best.x if best.fun < res.fun else res.x
    return np.concatenate([x, val_scores(x, wts)])


def profile(kappa):
    f = lambda y: S.cost(np.append(y, kappa))
    best = None
    for start in (X0[:3], np.array([-0.01, -0.5, -0.25]), np.array([-0.04, -0.02, -0.02])):
        r = minimize(f, start, method="Nelder-Mead", options=dict(maxfev=250, xatol=1e-4, fatol=1e-5))
        if best is None or r.fun < best.fun:
            best = r
    x = np.append(best.x, kappa)
    return np.concatenate([x, [best.fun], val_scores(x, None)])


if __name__ == "__main__":
    t0 = time.time()
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    kap = np.logspace(np.log10(32.0), np.log10(30000.0), 13)
    with Pool(16) as pool:
        # "python uncertainty.py 0" reuses the stored bootstrap and recomputes only the profile
        B = np.array(pool.map(boot, range(nb))) if nb > 0 else np.load(f"{st.OUT}/uncertainty.npz")["boot"]
        P = np.array(pool.map(profile, kap))
    nb = B.shape[0]
    q = lambda v: [float(x) for x in np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])]
    out = dict(n_boot=nb, best=dict(zip(hc.NAMES[:4], map(float, X0))),
               quantiles_5_25_50_75_95={n: q(B[:, i]) for i, n in enumerate(hc.NAMES[:4])},
               share_at_bound={n: float(np.mean((np.abs(B[:, i] - hc.LO[i]) < 1e-3 * abs(hc.LO[i])) | (np.abs(B[:, i] - hc.HI[i]) < 2e-2 * abs(hc.HI[i]))))
                               for i, n in enumerate(hc.NAMES[:4])},
               val_rmse_model=q(B[:, 4]), val_rmse_no_dynamics=q(B[:, 5]), val_rmse_difference=q(B[:, 4] - B[:, 5]),
               share_model_better=float(np.mean(B[:, 4] < B[:, 5])),
               profile_kappa=[float(k) for k in kap], profile_K_cerc=[float(k / 25780.0) for k in kap],
               profile_cost=[float(c) for c in P[:, 4]], profile_val_rmse=[float(c) for c in P[:, 5]],
               seconds=round(time.time() - t0, 1))
    json.dump(out, open(f"{st.OUT}/uncertainty.json", "w"), indent=1)
    np.savez_compressed(f"{st.OUT}/uncertainty.npz", boot=B, profile=P, kappa=kap)
    print(json.dumps(out, indent=1))
