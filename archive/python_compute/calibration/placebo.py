"""Placebo test of the hindcast skill: the calibrated model is driven by the waves of other years (the record
shifted by whole years, so that the seasonal cycle is kept) and scored against the same observations. If the
skill of the true-year forcing comes only from the seasonal cycle, shifted forcings do as well.
Also: rotation skill as a function of the longshore coefficient. Writes <out>/placebo.json."""
import json
import numpy as np
import hindcast as hc
import sitecfg as st

S = hc.Site()
c = json.load(open(f"{st.OUT}/calibration_base.json"))
th = np.array([c["theta"][k] for k in hc.NAMES])
ZERO = np.zeros_like(S.obs)
off0 = S.linear(ZERO, S.m_cal)[0] if not S.use else np.load(f"{st.OUT}/calibration_base.npz")["off0"]
Ao, Ro = S.modes(S.obs, off0)
E0, P0, n0 = S.E.copy(), S.phi0.copy(), S.nspin
NYR = int(round(hc.cp.HOURS_PER_YEAR / hc.DTF))
PER = (("cal", S.m_cal), ("val", S.m_val), ("all", S.m_cal | S.m_val))


def score(theta):
    Sm = S.run(theta)
    pred = S.predict(Sm, S.linear(Sm, S.m_cal))
    Ap, Rp = S.modes(pred, off0)
    out = {}
    for name, mk in PER:
        m = mk & np.isfinite(Ao) & np.isfinite(Ap)
        out[name] = dict(rmse_field=S.rmse(pred, mk), rmse_mean=float(np.sqrt(np.mean((Ao[m] - Ap[m]) ** 2))),
                         r_mean=float(np.corrcoef(Ao[m], Ap[m])[0, 1]), rmse_rot=float(np.sqrt(np.mean((Ro[m] - Rp[m]) ** 2))),
                         r_rot=float(np.corrcoef(Ro[m], Rp[m])[0, 1]) if np.std(Rp[m]) > 1e-9 else float("nan"))
    return out


def shifted(k):
    """Forcing shifted by k years (circular within the record), with the same spin-up construction."""
    E, P = np.roll(E0[n0:], k * NYR), np.roll(P0[n0:], k * NYR)
    S.E, S.phi0 = np.concatenate([E[:n0], E]), np.concatenate([P[:n0], P])


res = dict(true=score(th), shifts={})
nyears = (E0.size - n0) // NYR
for k in range(1, nyears):
    shifted(k)
    res["shifts"][k] = score(th)
S.E, S.phi0 = E0, P0
for per in ("cal", "val", "all"):
    for key in ("rmse_field", "rmse_mean", "r_mean", "rmse_rot", "r_rot"):
        v = np.array([res["shifts"][k][per][key] for k in res["shifts"]])
        t = res["true"][per][key]
        better = (v < t).mean() if key.startswith("rmse") else (v > t).mean()
        res[f"{per}_{key}"] = dict(true=t, placebo_median=float(np.median(v)), placebo_5=float(np.quantile(v, .05)), placebo_95=float(np.quantile(v, .95)),
                                   share_placebo_better=float(better))
        print("%-4s %-10s true %6.2f | shifted years: median %6.2f (5-95 %%: %6.2f to %6.2f) | share of shifts doing better %.2f" % (
              per, key, t, np.median(v), np.quantile(v, .05), np.quantile(v, .95), better))
# rotation skill against the longshore coefficient (other parameters as calibrated)
res["kappa_scan"] = []
for kap in np.logspace(np.log10(32.0), np.log10(30000.0), 13):
    x = th.copy(); x[3] = kap
    s_ = score(x)
    res["kappa_scan"].append(dict(kappa=float(kap), K=float(kap / 25780.0), **{f"{p}_{k}": s_[p][k] for p in ("cal", "val") for k in ("rmse_rot", "r_rot", "rmse_field")}))
    print("kappa %8.0f K %.4f | cal rot rmse %.2f r %.2f field %.2f | val rot rmse %.2f r %.2f field %.2f" % (kap, kap / 25780.0, s_["cal"]["rmse_rot"], s_["cal"]["r_rot"],
          s_["cal"]["rmse_field"], s_["val"]["rmse_rot"], s_["val"]["r_rot"], s_["val"]["rmse_field"]))
json.dump(res, open(f"{st.OUT}/placebo.json", "w"), indent=1)
