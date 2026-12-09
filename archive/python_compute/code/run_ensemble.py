"""First ensemble simulation: pocket beach, 2025-2100, two temperature scenarios.

Writes out/ensemble.npz (derived diagnostics) and out/params.json."""
import json
import time
import numpy as np
import coastpde as cp

M = 1000            # ensemble members
NYEARS = 75         # 2025 -> 2100
SPIN = 5
YEAR0 = 2025
W_CRIT = 5.0        # beach counted as lost when the local (50 m cell) width drops below this [m]
WIDTHS = np.arange(30.0, 101.0, 5.0)   # initial mean beach width W0 [m]
W_MAIN = 60.0
STORM_GAMMA = 0.03  # hypothetical: storm peak height +3 % per K (sensitivity run only)

p = dict(cp.DEFAULT)
w = cp.wave_vector(p)
ones = np.ones(NYEARS)


def ens(N, b, int_fac=ones, M_=M, ny=NYEARS, seed=5000):
    return cp.run_ensemble(M_, ny, SPIN, seed, N, p["L"], p["Dc"], p["kappa"], p["a"], b,
                           p["c_ero"], p["c_acc"], p["dtf"], w, np.ones(ny), int_fac[:ny], 0.4)


t0 = time.time()
# 1. centre the stationary mean shoreline at S = 0 by shifting b (the model is invariant under
#    S -> S + S0, b -> b + a S0)
mean_c = ens(p["N"], p["b"], M_=256, ny=30, seed=900)[0]
S0 = float(mean_c.mean())
b = p["b"] + p["a"] * S0
p["b_centred"] = b
mean_o = ens(1, p["b"], M_=256, ny=30, seed=900)[0]
b_ode = p["b"] + p["a"] * float(mean_o.mean())
p["b_centred_ode"] = b_ode

# 2. temperature scenarios -> Bruun offset B(t), daily
ndays = NYEARS * int(cp.HOURS_PER_YEAR / p["dtf"]) // cp.STEPS_PER_DAY
t_yr = (np.arange(ndays) + 1) / 365.25
scen = {"low": (1.3, 1.8), "high": (1.3, 4.4)}
B, eta, Tpath = {}, {}, {}
for k, (Ta, Tb) in scen.items():
    Tpath[k] = cp.temperature_path(np.concatenate([[0.0], t_yr]), Ta, Tb)[1:]
    Bk, ek = cp.bruun_offset(t_yr, Tpath[k], p["alpha_slr"], p["T_ref"], p["tan_beta"])
    B[k], eta[k] = Bk, ek
B["none"] = np.zeros(ndays)

# 3. ensembles in the Bruun frame
mean, smin, imin, amp1, field0 = ens(p["N"], b)                       # PDE, stationary storms
mean_ode = ens(1, b_ode)[0]                                           # ODE (N = 1), same forcing
T_year = cp.temperature_path(np.arange(NYEARS) + 0.5, *scen["high"])
int_fac = 1.0 + STORM_GAMMA * (T_year - scen["high"][0])
mean_s, smin_s, imin_s, amp1_s, _ = ens(p["N"], b, int_fac=int_fac)   # PDE, intensifying storms
print("simulations done in %.1f s" % (time.time() - t0))


def first_passage(series, Bk, width):
    """First day index at which series - B <= -(width - W_CRIT); -1 if never (censored)."""
    hit = (series - Bk[None, :]) <= -(width - W_CRIT)
    idx = hit.argmax(axis=1)
    idx[~hit.any(axis=1)] = -1
    return idx


out = dict(t_yr=t_yr, widths=WIDTHS, field0=field0[:365 * 10], y=(np.arange(p["N"]) + 0.5) * p["L"] / p["N"])
cases = {"pde_none": (smin, "none"), "pde_low": (smin, "low"), "pde_high": (smin, "high"),
         "ode_low": (mean_ode, "low"), "ode_high": (mean_ode, "high"),
         "pdemean_high": (mean, "high"), "pde_high_storm": (smin_s, "high")}
for name, (ser, sk) in cases.items():
    fp = np.stack([first_passage(ser, B[sk], W) for W in WIDTHS])     # (n_width, M)
    out["fp_" + name] = fp.astype(np.int32)
# location of the first passage (cell index) for the PDE cases
for name, (ser, im, sk) in {"pde_low": (smin, imin, "low"), "pde_high": (smin, imin, "high"),
                            "pde_high_storm": (smin_s, imin_s, "high")}.items():
    fp = out["fp_" + name]
    loc = np.full(fp.shape, -1, dtype=np.int16)
    for iw in range(len(WIDTHS)):
        ok = fp[iw] >= 0
        loc[iw, ok] = im[np.where(ok)[0], fp[iw, ok]]
    out["loc_" + name] = loc
qs = [5, 25, 50, 75, 95]
for sk in ("low", "high"):
    out["B_" + sk], out["eta_" + sk], out["T_" + sk] = B[sk], eta[sk], Tpath[sk]
    out["q_mean_" + sk] = np.percentile(mean - B[sk][None, :], qs, axis=0)[:, ::5]
    out["q_min_" + sk] = np.percentile(smin - B[sk][None, :], qs, axis=0)[:, ::5]
out["t_q"] = t_yr[::5]
# seasonal composite of the rotation mode and of the mean (Bruun frame)
doy = (np.arange(ndays) % 365.25).astype(int)
month = np.minimum(doy // 31, 11)       # 12 bins of 31 days (last bin shorter)
out["amp1_month_mean"] = np.array([amp1[:, month == k].mean() for k in range(12)])
out["amp1_month_sd"] = np.array([amp1[:, month == k].std() for k in range(12)])
out["mean_month_mean"] = np.array([mean[:, month == k].mean() for k in range(12)])
out["sample_mean"] = mean[:5, :365 * 10]
out["sample_amp1"] = amp1[:5, :365 * 10]
out["sample_min"] = smin[:5, :365 * 10]
# forcing of member 0 (same seed and season phase as in run_ensemble)
steps_y = int(cp.HOURS_PER_YEAR / p["dtf"])
nsteps = (SPIN + NYEARS) * steps_y
E, phi, _ = cp.make_forcing(nsteps, p["dtf"], 5000, w, np.ones(nsteps), np.ones(nsteps), -SPIN * steps_y * p["dtf"])
out["hs0"] = 4.0 * np.sqrt(E[SPIN * steps_y: SPIN * steps_y + 3 * steps_y])
out["phi0"] = phi[SPIN * steps_y: SPIN * steps_y + 3 * steps_y]
np.savez_compressed("out/ensemble.npz", **out)

# summary statistics
summ = dict(M=M, S0_shift=S0, b_centred=b, mean_of_mean=float(mean.mean()), sd_mean=float(mean.std()),
            sd_mean_ode=float(mean_ode.std()), sd_amp1=float(amp1.std()),
            annual_min_median=float(np.median(smin[:, :NYEARS * 365].reshape(M, NYEARS, 365).min(axis=2))),
            eta_2100_low=float(eta["low"][-1]), eta_2100_high=float(eta["high"][-1]),
            B_2100_low=float(B["low"][-1]), B_2100_high=float(B["high"][-1]))
iw = int(np.where(WIDTHS == W_MAIN)[0][0])
for name in cases:
    fp = out["fp_" + name][iw]
    hit = fp >= 0
    summ["frac_hit_by_2100_" + name] = float(hit.mean())
    # all members are censored at the same time, so the median over all members is well defined
    # whenever more than half of them have crossed
    fps = np.sort(np.where(hit, fp, ndays + 1))
    summ["median_year_" + name] = float(YEAR0 + t_yr[fps[M // 2]]) if hit.mean() > 0.5 else None
for name in ("pde_low", "pde_high", "pde_high_storm"):
    loc = out["loc_" + name][iw]
    loc = loc[loc >= 0]
    summ["frac_first_hit_in_end_cells_" + name] = float(np.isin(loc, [0, 1, p["N"] - 2, p["N"] - 1]).mean()) if loc.size else None
    summ["frac_first_hit_y_lt_half_" + name] = float((loc < p["N"] // 2).mean()) if loc.size else None
json.dump(dict(params=p, summary=summ, W_MAIN=W_MAIN, W_CRIT=W_CRIT, STORM_GAMMA=STORM_GAMMA, YEAR0=YEAR0,
               scenarios=scen), open("out/params.json", "w"), indent=1)
for k, v in summ.items():
    print(f"{k:45s} {v}")
