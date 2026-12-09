"""Sheltering by the end structures: verification and ensembles. Writes out/shelter.json and out/shelter.npz.

Cases (all with the forcing seeds of run_ensemble.py, each re-centred so that the stationary mean shoreline is 0):
  base      no sheltering (must reproduce out/ensemble.npz)
  E         sheltered energy and angle only                 ell = 300 m, K2/K1 = 0
  EG        ... plus the wave-height-gradient transport     ell = 300 m, K2/K1 = 0.5   (main sheltered case)
  EG1       ...                                             ell = 300 m, K2/K1 = 1
  EG_lee    as EG but only the structure whose lee holds the beach
  EG_smooth as EG with the slope jump of K_d at 40 deg smoothed
  EG_100 ... EG_600   as EG with ell = 100, 150, 450, 600 m"""
import json
import time
import numpy as np
import coastpde as cp
import coastshelter as cs

meta = json.load(open("out/params.json"))
p, W_CRIT, YEAR0, W_MAIN = meta["params"], meta["W_CRIT"], meta["YEAR0"], meta["W_MAIN"]
b0, N, L, dtf, tb = p["b_centred"], p["N"], p["L"], p["dtf"], p["tan_beta"]
dy = L / N
w = cp.wave_vector(p)
ens0 = np.load("out/ensemble.npz")
t, widths = ens0["t_yr"], ens0["widths"]
B = {"none": np.zeros_like(t), "low": ens0["B_low"], "high": ens0["B_high"]}
EPS = lambda r: np.sqrt(2.0) * r / tb               # eps2 = sqrt(2) (K2/K1) / tan(beta)
CASES = {"base": (0, 300.0, 0.0), "E": (1, 300.0, 0.0), "EG": (1, 300.0, 0.5), "EG1": (1, 300.0, 1.0),
         "EG_lee": (2, 300.0, 0.5), "EG_smooth": (3, 300.0, 0.5), "EG_100": (1, 100.0, 0.5), "EG_600": (1, 600.0, 0.5),
         "EG_150": (1, 150.0, 0.5), "EG_450": (1, 450.0, 0.5)}
res, out = {}, dict(widths=widths, y=(np.arange(N) + 0.5) * dy)
args = lambda b_, kap=p["kappa"]: (p["Dc"], kap, p["a"], b_, p["c_ero"], p["c_acc"])

# ---------------------------------------------------------------- verification
ver = {}
# V2 sand conservation of the transport terms (cross-shore term off)
steps_y = int(cp.HOURS_PER_YEAR / dtf)
E, phi, _ = cp.make_forcing(3 * steps_y, dtf, 11, w, np.ones(3 * steps_y), np.ones(3 * steps_y), 0.0)
o = cs.solve_single_sh(np.zeros(N), E, phi, np.zeros(E.size + 1), dtf, dy, p["Dc"], p["kappa"], p["a"], b0, 0.0, 0.0,
                       0.4, 8, 300.0, tb, 1, EPS(0.5))
ver["V2_mean_drift_no_cross_shore_m"] = float(np.abs(o.mean(axis=1)).max())
ver["V2_shoreline_range_m"] = float(np.ptp(o))
# V3 steady planform under constant normal waves: 2 sin(ang) = eps2 dH/dy, ang = -arctan S_y
Ec, eps = 0.25, EPS(0.5)
ns = 40000
o = cs.solve_single_sh(np.zeros(N), np.full(ns, Ec), np.zeros(ns), np.zeros(ns + 1), dtf, dy, p["Dc"], p["kappa"],
                       p["a"], b0, 0.0, 0.0, 0.4, ns, 300.0, tb, 1, eps)[-1]
psi0, psiL = cs.ray_angles(N, L, 300.0)
Kd = np.ones(N)
cs.kd_profile(Kd, Ec, 0.0, psi0, psiL, 300.0, tb, 1)
dH = 4.0 * np.sqrt(Ec) * np.diff(Kd) / dy
slope = -np.tan(np.arcsin(0.5 * eps * dH))
S_an = np.concatenate([[0.0], np.cumsum(slope * dy)])
S_an -= S_an.mean()
ver["V3_steady_planform_max_err_m"] = float(np.abs(o - S_an).max())
ver["V3_steady_planform_range_m"] = float(np.ptp(S_an))
# V4 grid convergence of 50 m segment means (10 yr, stochastic forcing)
E, phi, _ = cp.make_forcing(10 * steps_y, dtf, 12, w, np.ones(10 * steps_y), np.ones(10 * steps_y), 0.0)
seg = {}
for n_ in (40, 80, 160):
    o = cs.solve_single_sh(np.zeros(n_), E, phi, np.zeros(E.size + 1), dtf, L / n_, p["Dc"], p["kappa"], p["a"], b0,
                           p["c_ero"], p["c_acc"], 0.4, 8, 300.0, tb, 1, EPS(0.5))[365:]
    seg[n_] = o.reshape(o.shape[0], 40, n_ // 40).mean(axis=2)
ver["V4_segment_mean_max_diff_N40_N160_m"] = float(np.abs(seg[40] - seg[160]).max())
ver["V4_segment_mean_max_diff_N80_N160_m"] = float(np.abs(seg[80] - seg[160]).max())
ver["V4_end_segment_rms_diff_N40_N160_m"] = float(np.sqrt(((seg[40][:, [0, -1]] - seg[160][:, [0, -1]]) ** 2).mean()))
# V5 superposition with sea-level rise
Barr = np.linspace(0.0, 30.0, E.size + 1) ** 1.0
o1 = cs.solve_single_sh(np.zeros(N), E, phi, Barr, dtf, dy, *args(b0), 0.4, 8, 300.0, tb, 1, EPS(0.5))
o0 = cs.solve_single_sh(np.zeros(N), E, phi, np.zeros(E.size + 1), dtf, dy, *args(b0), 0.4, 8, 300.0, tb, 1, EPS(0.5))
ver["V5_superposition_max_err_m"] = float(np.abs(o1 - (o0 - Barr[8::8][:, None])).max())
res["verify"] = ver
print(json.dumps(ver, indent=1), flush=True)

# ---------------------------------------------------------------- ensembles
M, NY, SPIN = 1000, 75, 5
iw60 = int(np.where(widths == W_MAIN)[0][0])
for name, (mode, ell, ratio) in CASES.items():
    t0 = time.time()
    eps2 = EPS(ratio)
    run = lambda b_, M_, ny, seed: cs.run_ensemble_sh(M_, ny, SPIN, seed, N, L, *args(b_), dtf, w, 0.4, ell, tb, mode, eps2)
    shift = float(run(b0, 256, 30, 900)[0].mean())              # stationary mean shoreline with the base b
    b = b0 + p["a"] * shift                                      # re-centre: S -> S - shift
    mean, smin, imin, prof, prof2 = run(b, M, NY, 5000)
    r = dict(mode=mode, ell=ell, K2_over_K1=ratio, eps2=eps2, mean_shift_m=shift, b=b, seconds=round(time.time() - t0, 1))
    pm = prof.mean(axis=0)
    psd = np.sqrt(np.maximum(prof2.mean(axis=0) - pm ** 2, 0.0))
    out[f"prof_mean_{name}"], out[f"prof_sd_{name}"] = pm, psd
    r["residual_mean_m"] = float(mean.mean())
    r["sd_mean_m"] = float(mean.std())
    r["mean_profile_end_m"] = float(0.5 * (pm[0] + pm[-1]))
    r["mean_profile_min_m"] = float(pm.min())
    r["mean_profile_min_at_m"] = float((np.argmin(pm[: N // 2]) + 0.5) * dy)
    r["sd_profile_end_m"] = float(0.5 * (psd[0] + psd[-1]))
    r["sd_profile_centre_m"] = float(psd[N // 2])
    am = smin[:, : NY * 365].reshape(M, NY, 365).min(axis=2)
    r["annual_min_median_m"] = float(np.median(am))
    for sk, Bk in B.items():
        med, frac = [], []
        for iw, W in enumerate(widths):
            hit = (smin - Bk[None, :]) <= -(W - W_CRIT)
            idx = np.where(hit.any(axis=1), hit.argmax(axis=1), t.size + 1)
            fr = float((idx <= t.size).mean())
            med.append(YEAR0 + t[np.sort(idx)[M // 2]] if fr > 0.5 else np.nan)
            frac.append(fr)
            if iw == iw60:
                out[f"fp60_{sk}_{name}"] = idx.astype(np.int32)
                ok = idx <= t.size
                loc = imin[np.where(ok)[0], idx[ok]]
                out[f"loc60_{sk}_{name}"] = loc.astype(np.int16)
                r[f"frac_2100_{sk}"] = fr
                r[f"median_{sk}"] = None if np.isnan(med[-1]) else float(med[-1])
                srt = np.sort(idx)
                r[f"q25_{sk}"] = float(YEAR0 + t[srt[M // 4]]) if fr > 0.25 else None
                r[f"q75_{sk}"] = float(YEAR0 + t[srt[3 * M // 4]]) if fr > 0.75 else None
                if loc.size:
                    dist = np.minimum(loc, N - 1 - loc) * dy + dy / 2          # distance from the nearer structure
                    r[f"loc_within_100m_{sk}"] = float((dist <= 100).mean())
                    r[f"loc_dist_median_m_{sk}"] = float(np.median(dist))
                    r[f"loc_y_lt_half_{sk}"] = float((loc < N // 2).mean())
        out[f"median_{sk}_{name}"], out[f"frac_{sk}_{name}"] = np.array(med), np.array(frac)
    res[name] = r
    print(name, json.dumps(r), flush=True)
# consistency of the base case with run_ensemble.py
res["base_matches_ensemble"] = bool(np.array_equal(out["fp60_high_base"][out["fp60_high_base"] <= t.size],
                                                   ens0["fp_pde_high"][iw60][ens0["fp_pde_high"][iw60] >= 0]))
np.savez_compressed("out/shelter.npz", **out)
json.dump(res, open("out/shelter.json", "w"), indent=1)
print("base matches ensemble:", res["base_matches_ensemble"])
