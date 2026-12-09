"""Twin experiment: can this calibration recover known parameters from data with the sampling and noise of the
Landsat series? Synthetic observations = model with known parameters + trend + set-up term + noise, at the
actual scene times and with the actual gaps; then the same fit and the same blind test as for the real data.
Noise = scene-wide shift + scene-wide rotation + independent error per transect (levels read from the residuals
of the real data; factor 0.5 stands for a sensor with half the error).
Writes out/twin.json. About 3 minutes on 16 cores."""
import json, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import differential_evolution, minimize
import hindcast as hc
import sitecfg as st

S = hc.Site()
OBS = S.obs.copy()
ZERO = np.zeros_like(OBS)
SC = (S.s - S.s.mean()) / S.L
SIG = st.C.get("twin_noise", dict(common=4.5, rotation=8.5, transect=6.5))        # m
G_SETUP, TREND = st.C.get("twin_setup", -1.4), (-0.2 if "trend" in S.use else 0.0)
TRUTH = {"idealised": np.array([-0.009, -0.2, -0.13, 5000.0]),          # parameters of ../code (K = 0.19)
         "weak": np.array(st.C.get("twin_weak", [-0.02, -0.24, -0.6, 430.0]))}   # a fit to the real data


def one(task):
    name, fac, seed = task
    rng = np.random.default_rng(seed)
    xt = TRUTH[name]
    St = S.run(S.theta(xt))
    nt = S.t.size
    noise = fac * (SIG["common"] * rng.standard_normal(nt)[:, None] + SIG["rotation"] * rng.standard_normal(nt)[:, None] * SC[None, :]
                   + SIG["transect"] * rng.standard_normal((nt, S.N)))
    S.obs = np.where(np.isfinite(OBS), St + G_SETUP * S.w[:, None] + TREND * S.ty[:, None] + noise, np.nan)
    f = lambda x: S.cost(x)
    res = differential_evolution(f, list(zip(hc.LO[:4], hc.HI[:4])), popsize=10, maxiter=40, tol=1e-4, seed=seed, polish=False, init="sobol")
    best = minimize(f, res.x, method="Nelder-Mead", options=dict(maxfev=400, xatol=1e-4, fatol=1e-5))
    x = best.x if best.fun < res.fun else res.x
    Sm = S.run(S.theta(x))
    lin = S.linear(Sm, S.m_cal)
    off0 = S.linear(ZERO, S.m_cal)[0]
    At, Rt = S.modes(St, 0.0); Am, Rm = S.modes(Sm, 0.0)
    v = S.m_val & np.isfinite(At)
    out = dict(truth=name, noise_factor=fac, seed=seed, x_true=xt.tolist(), x_fit=[float(z) for z in x], setup_fit=lin[1]["setup"],
               cost_fit=float(min(best.fun, res.fun)), cost_truth=float(f(xt)),
               val_rmse_model=S.rmse(S.predict(Sm, lin), S.m_val),
               val_rmse_no_dynamics=S.rmse(S.predict(ZERO, S.linear(ZERO, S.m_cal)), S.m_val),
               val_rmse_truth=S.rmse(S.predict(St, S.linear(St, S.m_cal)), S.m_val),
               r_mean_state=float(np.corrcoef(At[v], Am[v])[0, 1]), r_rot_state=float(np.corrcoef(Rt[v], Rm[v])[0, 1]),
               sd_true_mean=float(At[v].std()), sd_true_rot=float(Rt[v].std()))
    return out


if __name__ == "__main__":
    t0 = time.time()
    tasks = [(n, fac, 10 + k) for n in TRUTH for fac in (1.0, 0.5) for k in range(4)]
    with Pool(16) as pool:
        R = pool.map(one, tasks)
    summ = {}
    for n in TRUTH:
        for fac in (1.0, 0.5):
            r = [x for x in R if x["truth"] == n and x["noise_factor"] == fac]
            xf = np.array([x["x_fit"] for x in r])
            g = lambda k: [round(float(x[k]), 3) for x in r]
            summ[f"{n}_noise{fac}"] = dict(x_true=TRUTH[n].tolist(), fit_min=xf.min(axis=0).tolist(), fit_max=xf.max(axis=0).tolist(),
                                           val_rmse_model=g("val_rmse_model"), val_rmse_no_dynamics=g("val_rmse_no_dynamics"),
                                           val_rmse_truth=g("val_rmse_truth"), r_mean_state=g("r_mean_state"), r_rot_state=g("r_rot_state"),
                                           setup_fit=g("setup_fit"), sd_true_mean=r[0]["sd_true_mean"], sd_true_rot=r[0]["sd_true_rot"])
    json.dump(dict(noise_sd_m=SIG, setup_true=G_SETUP, runs=R, summary=summ, seconds=round(time.time() - t0, 1)), open(f"{st.OUT}/twin.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
