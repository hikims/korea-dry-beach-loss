"""Feasibility check (2026-12-08): can the Sentinel-2 waterlines of the Mangsang-Okgye beach test the intermediate
quantities of the first-loss theory (fluctuation variance, recovery time, down-crossing rate of shallow levels)?

Signals at the scene times (263 scenes, 2017-2025), each a linear function of the field of waterline deviations:
  A   alongshore mean                      R   rotation (end-to-end difference of the fitted line)
  NW  mean of the narrow north-west 1.8 km  NWr = NW - A (the scene-wide shift cancels)
A and NW are corrected for the wave set-up at image time by a linear regression on w = sqrt(H0 L0).

1. Observed variogram  gamma(lag) = 0.5 E[(x(t+lag) - x(t))^2];  pairs at most 5 days apart give the part that
   cannot be shoreline change in the model (image error and response to the wave state at image time).
2. The same for the PDE driven by the ERA5 waves, with the parameters fitted to this beach ('fitted') and with
   those of the idealised study ('idealised').
3. Down-crossings of levels 3-15 m below the median between consecutive scenes: observed counts against
   (a) image error only, (b) fitted model + error, (c) idealised model + error, at the actual scene times.
4. Share of the model's own down-crossings (6-hourly series) that the scene times can see at all.

Run:  COAST_SITE=mangsang .venv/bin/python check_empirical.py   -> out_mangsang/empirical_check.json  (about 1 min)
"""
import json
import numpy as np
import hindcast as hc
import sitecfg as st

assert st.SITE == "mangsang", "set COAST_SITE=mangsang"
S = hc.Site()
nt, N = S.obs.shape
rng = np.random.default_rng(20261208)
OK = np.isfinite(S.obs)
sc = (S.s - S.s.mean()) / S.L
NWSEC = S.s < 1800.0
off = np.nanmean(S.obs, axis=0)
off[~np.isfinite(off)] = 0.0
tday = (S.t - S.t[0]).astype(float) / 24.0
years = tday[-1] / 365.25

# ---- signals as linear weights on the field (same validity mask for observations and model)
WA, WR, WN = np.zeros((nt, N)), np.zeros((nt, N)), np.zeros((nt, N))
good = np.zeros(nt, bool)
for k in range(nt):
    m = OK[k]
    if m.sum() < 20 or (m & NWSEC).sum() < 12:
        continue
    P = np.linalg.pinv(np.column_stack([sc[m], np.ones(m.sum())]))        # rows: slope, intercept
    WR[k, m], WA[k, m] = P[0], P[1]
    WN[k, m & NWSEC] = 1.0 / (m & NWSEC).sum()
    good[k] = True


def signals(X):
    """A, R, NW of a field at the scene times (nt, N)."""
    Z = np.where(OK, X - off, 0.0)
    return (WA * Z).sum(1), (WR * Z).sum(1), (WN * Z).sum(1)


def setup_out(x, w=S.w):
    """Remove the linear dependence on the set-up scale; returns residual and coefficient."""
    m = good & np.isfinite(x)
    wc = w - w[m].mean()
    g = float((wc[m] * (x[m] - x[m].mean())).sum() / (wc[m] ** 2).sum())
    return x - g * wc - x[m].mean(), g


def package(A, R, NW):
    A2, gA = setup_out(A)
    NW2, gN = setup_out(NW)
    NWr = NW - A
    return {"A": A2, "R": R - np.median(R[good]), "NW": NW2, "NWr": NWr - np.median(NWr[good])}, dict(setup_A=gA, setup_NW=gN)


BINS = [(0, 5.5), (5.5, 15), (15, 45), (45, 120), (120, 240), (240, 300), (300, 430), (430, 640), (640, 800), (800, 1500), (1500, 4000)]
I, J = np.triu_indices(nt, 1)
pg = good[I] & good[J]
I, J = I[pg], J[pg]
LAG = tday[J] - tday[I]
BIN = [np.nonzero((LAG > lo) & (LAG <= hi))[0] for lo, hi in BINS]


def variogram(x):
    d2 = 0.5 * (x[J] - x[I]) ** 2
    return np.array([d2[b].mean() if b.size else np.nan for b in BIN])


def fit_time(g, npairs):
    """gamma = n + s (1 - exp(-lag/T)), nugget n fixed to the first bin; grid over T, weighted by sqrt(pairs)."""
    lag = np.array([LAG[b].mean() for b in BIN])
    w = np.sqrt(npairs)
    best = None
    for T in np.geomspace(3.0, 3000.0, 400):
        f = 1.0 - np.exp(-lag / T)
        s = max(float((w * f * (g - g[0])).sum() / (w * f * f).sum()), 0.0)
        e = float((w * (g - g[0] - s * f) ** 2).sum())
        if best is None or e < best[0]:
            best = (e, T, s)
    e0 = best[0]
    Ts = [T for T in np.geomspace(3.0, 3000.0, 400)
          if float((w * (g - g[0] - max(float((w * (1 - np.exp(-lag / T)) * (g - g[0])).sum() / (w * (1 - np.exp(-lag / T)) ** 2).sum()), 0.0)
                         * (1 - np.exp(-lag / T))) ** 2).sum()) <= 1.25 * e0 + 1e-12]
    return dict(T_days=float(best[1]), slow_var=float(best[2]), T_range_days=[float(min(Ts)), float(max(Ts))])


LEVELS = np.array([3.0, 5.0, 8.0, 10.0, 15.0])


def crossings(x):
    """Down-crossings of -level between consecutive valid scenes."""
    y = x[good]
    return np.array([int(((y[:-1] >= -L) & (y[1:] < -L)).sum()) for L in LEVELS])


npairs = np.array([b.size for b in BIN])
res = dict(scenes=int(good.sum()), record_years=float(years), lag_bins_days=BINS, pairs_per_bin=npairs.tolist(),
           levels_m=LEVELS.tolist(), nw_section_transects=int(NWSEC.sum()))

# ---------------------------------------------------------------- 1. observations
obs_sig, reg = package(*signals(np.where(OK, S.obs, 0.0)))
res["observed"] = dict(setup_coefficients=reg)
print(f"scenes {good.sum()}, record {years:.1f} yr, pairs within 5.5 d: {npairs[0]}")
print("\nOBSERVED            total sd   sd from pairs<=5d   slow sd    fitted time (days)     variogram by bin (m2)")
NUG = {}
for k, x in obs_sig.items():
    g = variogram(x)
    ft = fit_time(g, npairs)
    tot = float(x[good].var())
    NUG[k] = float(g[0])
    res["observed"][k] = dict(total_var=tot, pair_var=float(g[0]), variogram=g.tolist(), fit=ft, crossings=crossings(x).tolist())
    print(f"  {k:4s} {np.sqrt(tot):10.2f} {np.sqrt(g[0]):14.2f} {np.sqrt(max(tot - g[0], 0)):14.2f}   {ft['T_days']:7.0f} ({ft['T_range_days'][0]:.0f}-{ft['T_range_days'][1]:.0f})   "
          + " ".join(f"{v:6.1f}" for v in g))

# covariance of the scene-level error of (A, R, NW) from the close pairs (after the set-up correction)
b0 = BIN[0]
D = np.column_stack([obs_sig[k][J[b0]] - obs_sig[k][I[b0]] for k in ("A", "R", "NW")])
CERR = 0.5 * (D.T @ D) / b0.size
res["error_cov_A_R_NW"] = CERR.tolist()
print("\nerror sd from close pairs: A %.2f  R %.2f  NW %.2f m; corr(A,NW) %.2f" %
      (*np.sqrt(np.diag(CERR)), CERR[0, 2] / np.sqrt(CERR[0, 0] * CERR[2, 2])))

# ---------------------------------------------------------------- 2. model
th_fit = json.load(open(f"{st.OUT}/calibration_base.json"))["theta"]
PAR = {"fitted": np.array([th_fit["a"], th_fit["c_ero"], th_fit["c_acc"], th_fit["kappa"]]),
       "idealised": np.array([-0.009, -0.2, -0.13, 5000.0])}
g_setup = float(np.mean([reg["setup_A"], reg["setup_NW"]]))
MOD, FULL = {}, {}
print("\nMODEL (no error)    total sd   sd of pairs<=5d   fitted time (days)")
for name, x in PAR.items():
    full = S.run(S.theta(x), full=True)                       # 6-hourly, from the start of the forcing
    St = full[np.clip(S.idx, 0, full.shape[0] - 1)]
    St = St - St[good].mean(axis=0)
    MOD[name] = St
    sig, _ = package(*signals(St + off))
    res[name] = dict(theta=x.tolist())
    for k, v in sig.items():
        g = variogram(v)
        ft = fit_time(g, npairs)
        res[name][k] = dict(total_var=float(v[good].var()), pair_var=float(g[0]), variogram=g.tolist(), fit=ft)
        print(f"  {name:9s} {k:4s} {np.sqrt(v[good].var()):8.2f} {np.sqrt(g[0]):12.2f}   {ft['T_days']:7.0f} ({ft['T_range_days'][0]:.0f}-{ft['T_range_days'][1]:.0f})")
    # 6-hourly series of the same signals on the full beach (no mask), 2017-2025 and the whole run
    i0 = int(S.idx[good][0]); i1 = int(S.idx[good][-1])
    Af = full[:, hc.EDGE:N - hc.EDGE].mean(axis=1)
    NWf = full[:, NWSEC & (np.arange(N) >= hc.EDGE)].mean(axis=1)
    FULL[name] = dict(A=Af, NW=NWf, i0=i0, i1=i1)

# ---------------------------------------------------------------- 3. crossings: observed against simulations
NSIM = 4000
Lc = np.linalg.cholesky(CERR)


def simulate(St):
    """Counts of down-crossings in NSIM synthetic records = model + set-up + scene error, processed as the data."""
    A0, R0, N0 = signals(St + off) if St is not None else (np.zeros(nt), np.zeros(nt), np.zeros(nt))
    out = {k: np.zeros((NSIM, LEVELS.size), int) for k in ("A", "R", "NW", "NWr")}
    for q in range(NSIM):
        e = rng.standard_normal((nt, 3)) @ Lc.T
        sig, _ = package(A0 + g_setup * (S.w - S.w[good].mean()) + e[:, 0], R0 + e[:, 1],
                         N0 + g_setup * (S.w - S.w[good].mean()) + e[:, 2])
        for k in out:
            out[k][q] = crossings(sig[k])
    return out


SIM = {"error_only": simulate(None), "fitted": simulate(MOD["fitted"]), "idealised": simulate(MOD["idealised"])}
res["crossing_test"] = {}
print(f"\nDOWN-CROSSINGS between consecutive scenes in {years:.1f} yr: observed | error only | fitted + error | idealised + error  (mean, 5-95 %)")
for k in ("NW", "NWr", "A", "R"):
    res["crossing_test"][k] = {}
    oc = crossings(obs_sig[k])
    for j, L in enumerate(LEVELS):
        row = dict(observed=int(oc[j]))
        txt = f"  {k:4s} {L:4.0f} m: {oc[j]:3d} |"
        for nm in SIM:
            c = SIM[nm][k][:, j]
            row[nm] = dict(mean=float(c.mean()), sd=float(c.std()), p05=float(np.quantile(c, .05)), p95=float(np.quantile(c, .95)),
                           share_below_observed=float((c < oc[j]).mean()), share_above_observed=float((c > oc[j]).mean()))
            txt += f" {c.mean():5.1f} ({np.quantile(c, .05):.0f}-{np.quantile(c, .95):.0f}) |"
        # separation between 'error only' and each model, in units of the pooled sd
        for nm in ("fitted", "idealised"):
            a, b = SIM["error_only"][k][:, j], SIM[nm][k][:, j]
            row[f"separation_{nm}"] = float((b.mean() - a.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-12))
        txt += f"  sep {row['separation_fitted']:+.2f} / {row['separation_idealised']:+.2f}"
        res["crossing_test"][k][str(L)] = row
        print(txt)

# ---------------------------------------------------------------- 4. what the scene times can see of the model's crossings
print("\nMODEL'S OWN DOWN-CROSSINGS of the NW section, 2017-2025: 6-hourly series | seen at the scene times (no error)")
res["sampling"] = {}
for name in PAR:
    f = FULL[name]
    x = f["NW"][f["i0"]:f["i1"] + 1]
    x = x - np.median(x)
    xs = f["NW"][np.clip(S.idx[good], 0, f["NW"].size - 1)] - np.median(f["NW"][f["i0"]:f["i1"] + 1])
    row = {}
    for L in LEVELS:
        n6 = int(((x[:-1] >= -L) & (x[1:] < -L)).sum())
        ns = int(((xs[:-1] >= -L) & (xs[1:] < -L)).sum())
        row[str(L)] = dict(six_hourly=n6, at_scene_times=ns)
    res["sampling"][name] = dict(sd_6h=float(x.std()), min_6h=float(x.min()), counts=row)
    print(f"  {name:9s} sd {x.std():.2f} m, lowest {x.min():.1f} m: " + "  ".join(f"{L:.0f} m {row[str(L)]['six_hourly']}|{row[str(L)]['at_scene_times']}" for L in LEVELS))

gaps = np.diff(tday[good])
res["scene_gaps_days"] = dict(median=float(np.median(gaps)), p90=float(np.quantile(gaps, .9)), max=float(gaps.max()))
print(f"\ngap between scenes: median {np.median(gaps):.0f} d, 90 % below {np.quantile(gaps, .9):.0f} d, longest {gaps.max():.0f} d")
json.dump(res, open(f"{st.OUT}/empirical_check.json", "w"), indent=1)

# ---------------------------------------------------------------- 5. one free parameter: can kappa alone match the rotation?
# Size, recovery time and crossing counts of the rotation are three observables; the longshore coefficient kappa
# is one number.  Cross-shore parameters held at the fitted values ('weak') or at those of the idealised study.
print("\nKAPPA SCAN, rotation R: slow sd | fitted time | crossings of 8, 10, 15 m (model + error, mean) ; NWr crossings of 3, 5 m")
o = res["observed"]
print(f"  observed                 {np.sqrt(o['R']['total_var'] - o['R']['pair_var']):5.2f} | {o['R']['fit']['T_days']:5.0f} | "
      + " ".join(str(o['R']['crossings'][j]) for j in (2, 3, 4)) + " ; " + " ".join(str(o['NWr']['crossings'][j]) for j in (0, 1)))
NSIM = 1000
res["kappa_scan"] = []
for cross, (a, ce, ca) in (("weak", PAR["fitted"][:3]), ("idealised", PAR["idealised"][:3])):
    for kap in (470.0, 1000.0, 1700.0, 3000.0, 5000.0, 9000.0):
        full = S.run(S.theta(np.array([a, ce, ca, kap])), full=True)
        St = full[np.clip(S.idx, 0, full.shape[0] - 1)]
        St = St - St[good].mean(axis=0)
        sig, _ = package(*signals(St + off))
        g = variogram(sig["R"])
        ft = fit_time(g, npairs)
        sim = simulate(St)
        row = dict(cross_shore=cross, kappa=kap, K_cerc=kap * th_fit["kappa"] ** -1 * 0.0181916949386061,
                   R_sd=float(sig["R"][good].std()), R_time_days=ft["T_days"], R_time_range=ft["T_range_days"],
                   NWr_sd=float(sig["NWr"][good].std()),
                   R_crossings={str(L): [float(sim["R"][:, j].mean()), float(np.quantile(sim["R"][:, j], .05)), float(np.quantile(sim["R"][:, j], .95))]
                                for j, L in enumerate(LEVELS)},
                   NWr_crossings={str(L): [float(sim["NWr"][:, j].mean()), float(np.quantile(sim["NWr"][:, j], .05)), float(np.quantile(sim["NWr"][:, j], .95))]
                                  for j, L in enumerate(LEVELS)})
        res["kappa_scan"].append(row)
        print(f"  {cross:9s} kappa {kap:6.0f} (K {row['K_cerc']:.3f})  {row['R_sd']:5.2f} | {ft['T_days']:5.0f} ({ft['T_range_days'][0]:.0f}-{ft['T_range_days'][1]:.0f}) | "
              + " ".join(f"{sim['R'][:, j].mean():.1f}" for j in (2, 3, 4)) + " ; " + " ".join(f"{sim['NWr'][:, j].mean():.1f}" for j in (0, 1)))
json.dump(res, open(f"{st.OUT}/empirical_check.json", "w"), indent=1)
