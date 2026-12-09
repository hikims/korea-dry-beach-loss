"""Sheltered first-passage theory against the sheltered ensembles. Reads out/shelter.json, out/shelter.npz;
writes out/shelter_theory.json and out/shelter_theory.npz."""
import json
import time
import numpy as np
import coastpde as cp
import coastshelter as cs
import analytic as an
import analytic_shelter as ash

meta = json.load(open("out/params.json"))
p, W_CRIT, YEAR0, W_MAIN = meta["params"], meta["W_CRIT"], meta["YEAR0"], meta["W_MAIN"]
sh = json.load(open("out/shelter.json"))
sim = np.load("out/shelter.npz")
ens0 = np.load("out/ensemble.npz")
t, widths = ens0["t_yr"], ens0["widths"]
N, L = p["N"], p["L"]
dy = L / N
tt = np.concatenate([[0.0], t[::30]])
B = {"none": np.zeros_like(tt), "low": np.interp(tt, t, ens0["B_low"]), "high": np.interp(tt, t, ens0["B_high"])}
bgrid = np.linspace(-10.0, 90.0, 201)
bar_c = np.arange(15.0, 61.0, 5.0)
iw60 = int(np.where(widths == W_MAIN)[0][0])
CASES = ["base", "E", "EG", "EG1", "EG_smooth", "EG_100", "EG_150", "EG_450", "EG_600"]
res, out = {}, dict(bgrid=bgrid, bar_c=bar_c, tt=tt, widths=widths, cases=np.array(CASES))

# ---------------------------------------------------------------- A. single storms: storm map against the PDE
rows = []
eb = 0.07
for name in ("base", "E", "EG"):
    c = sh[name]
    T = ash.Sheltered(p, c["b"], c["mode"], c["ell"], c["eps2"])
    tab = T.storm_table(eb)
    for hp in (3.0, 4.0, 5.0, 6.0, 7.0):
        for tau in (6.0, 12.0, 18.0):
            for thd in (-15.0, -9.0, -5.0, 0.0, 3.0, 5.0, 9.0, 15.0):
                th = np.deg2rad(thd)
                _, u = T.interp(tab, np.array([hp]), np.array([tau]), np.array([th]))
                S_th = u[0] @ T.V.T
                dt = 0.5
                ns = int(8 * tau / dt)
                tm = (np.arange(ns) + 0.5) * dt
                Es = hp * hp / 16 * np.exp(-0.5 * ((tm - 4 * tau) / tau) ** 2)
                E = eb + Es
                arg = (dt, dy, p["Dc"], p["kappa"], p["a"], c["b"], p["c_ero"], p["c_acc"], 0.4, ns, c["ell"], p["tan_beta"], c["mode"], c["eps2"])
                o = cs.solve_single_sh(np.zeros(N), E, Es * th / E, np.zeros(ns + 1), *arg)[-1]
                r = cs.solve_single_sh(np.zeros(N), np.full(ns, eb), np.zeros(ns), np.zeros(ns + 1), *arg)[-1]
                S_pde = o - r
                rows.append((("base", "E", "EG").index(name), hp, tau, thd, S_pde.min(), S_th.min(),
                             (S_pde.argmin() + 0.5) * dy, (S_th.argmin() + 0.5) * dy, np.sqrt(((S_pde - S_th) ** 2).mean()),
                             S_pde.max(), S_th.max()))
rows = np.array(rows)
out["storm_rows"] = rows
for i, name in enumerate(("base", "E", "EG")):
    r = rows[rows[:, 0] == i]
    res[f"A_{name}_min_rel_err_max"] = float(np.abs(r[:, 5] / r[:, 4] - 1).max())
    res[f"A_{name}_min_abs_err_max_m"] = float(np.abs(r[:, 5] - r[:, 4]).max())
    res[f"A_{name}_profile_rms_err_max_m"] = float(r[:, 8].max())
    res[f"A_{name}_accretion_abs_err_max_m"] = float(np.abs(r[:, 10] - r[:, 9]).max())             # accreting side
    res[f"A_{name}_min_rel_err_median"] = float(np.median(np.abs(r[:, 5] / r[:, 4] - 1)))
    small = np.abs(r[:, 3]) <= 5.0
    res[f"A_{name}_min_rel_err_max_within_5deg"] = float(np.abs(r[small, 5] / r[small, 4] - 1).max())
    dist = lambda y: np.minimum(y, L - y)
    ro = r[(r[:, 3] != 0.0) | (i > 0)]            # a normal storm on an unsheltered beach leaves a flat profile
    res[f"A_{name}_location_within_50m_share"] = float((np.abs(dist(ro[:, 6]) - dist(ro[:, 7])) <= 50.0).mean())
print(json.dumps({k: v for k, v in res.items() if k.startswith("A_")}, indent=1), flush=True)

# ---------------------------------------------------------------- B. ensembles
def quant_sim(idx, q):
    srt = np.sort(idx)
    v = srt[int(q * idx.size)]
    return float(YEAR0 + t[v]) if v < t.size else None


for name in CASES:
    c = sh[name]
    t0 = time.time()
    T = ash.Sheltered(p, c["b"], c["mode"], c["ell"], c["eps2"])
    T.coefs(); T.moments()
    mean, sd = T.profile()
    haz, loc = T.hazard(bgrid, loc_barriers=bar_c, nrep=5)
    nu, _ = T.clump_excess(bar_c)
    nu_fn = an.clump_fn(bar_c, nu)
    hazc = haz / (1.0 + nu_fn(bgrid))
    out[f"haz_{name}"], out[f"hazc_{name}"], out[f"nu_{name}"], out[f"locrate_{name}"] = haz, hazc, nu, loc
    out[f"prof_mean_{name}"], out[f"prof_sd_{name}"] = mean, sd
    r = dict(seconds=round(time.time() - t0, 1),
             prof_mean_max_diff_m=float(np.abs(mean - sim[f"prof_mean_{name}"]).max()),
             prof_sd_max_diff_m=float(np.abs(sd - sim[f"prof_sd_{name}"]).max()),
             prof_mean_end_theory=float(0.5 * (mean[0] + mean[-1])), prof_mean_end_sim=c["mean_profile_end_m"],
             prof_mean_min_theory=float(mean.min()), prof_mean_min_sim=c["mean_profile_min_m"],
             prof_sd_end_theory=float(0.5 * (sd[0] + sd[-1])), prof_sd_end_sim=c["sd_profile_end_m"],
             prof_sd_centre_theory=float(sd[N // 2]), prof_sd_centre_sim=c["sd_profile_centre_m"],
             nu_30=float(nu_fn(30.0)), nu_40=float(nu_fn(40.0)))
    for tag, h in (("raw", haz), ("clump", hazc)):
        for sk in B:
            med, frac = [], []
            for iw, W in enumerate(widths):
                bt = W - W_CRIT - B[sk]
                s = an.survival(tt, bt, lambda x: np.interp(x, bgrid, h))
                med.append(YEAR0 + np.interp(0.5, 1 - s, tt) if s[-1] < 0.5 else np.nan)
                frac.append(1 - s[-1])
                if iw == iw60:
                    out[f"surv_{tag}_{sk}_{name}"] = s
                    r[f"frac_2100_{sk}_{tag}"] = float(1 - s[-1])
                    for q in (0.25, 0.5, 0.75):
                        r[f"q{int(q * 100)}_{sk}_{tag}"] = float(YEAR0 + np.interp(q, 1 - s, tt)) if s[-1] < 1 - q else None
                    if tag == "clump":
                        # where the first loss happens: mixture of the crossing-location distributions along b(t)
                        pi = loc / np.maximum(loc.sum(axis=1, keepdims=True), 1e-300)
                        wt = -np.diff(s)
                        bm = 0.5 * (bt[1:] + bt[:-1])
                        idx = np.clip(np.interp(bm, bar_c, np.arange(bar_c.size)), 0, bar_c.size - 1)
                        i0 = np.floor(idx).astype(int); i1 = np.minimum(i0 + 1, bar_c.size - 1); f = (idx - i0)[:, None]
                        pl = (wt[:, None] * ((1 - f) * pi[i0] + f * pi[i1])).sum(axis=0)
                        out[f"locdist_{sk}_{name}"] = pl
                        if pl.sum() > 0:
                            pn = pl / pl.sum()
                            dist = np.minimum(np.arange(N), N - 1 - np.arange(N)) * dy + dy / 2
                            order = np.argsort(dist)
                            cdf = np.cumsum(pn[order])
                            r[f"loc_dist_median_m_{sk}_theory"] = float(dist[order][np.searchsorted(cdf, 0.5)])
                            r[f"loc_within_100m_{sk}_theory"] = float(pn[dist <= 100].sum())
                            r[f"loc_y_lt_half_{sk}_theory"] = float(pn[: N // 2].sum())
            out[f"median_{tag}_{sk}_{name}"], out[f"frac_{tag}_{sk}_{name}"] = np.array(med), np.array(frac)
    for sk in B:
        idx = sim[f"fp60_{sk}_{name}"]
        r[f"frac_2100_{sk}_sim"] = c[f"frac_2100_{sk}"]
        for q in (0.25, 0.5, 0.75):
            r[f"q{int(q * 100)}_{sk}_sim"] = quant_sim(idx, q)
        r[f"loc_dist_median_m_{sk}_sim"] = c.get(f"loc_dist_median_m_{sk}")
        r[f"loc_within_100m_{sk}_sim"] = c.get(f"loc_within_100m_{sk}")
        r[f"loc_y_lt_half_{sk}_sim"] = c.get(f"loc_y_lt_half_{sk}")
    res[name] = r
    print(name, json.dumps(r), flush=True)
np.savez_compressed("out/shelter_theory.npz", **out)
json.dump(res, open("out/shelter_theory.json", "w"), indent=1)
