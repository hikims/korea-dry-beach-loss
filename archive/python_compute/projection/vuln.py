"""First loss of the dry beach at Mangsang-Okgye: wave ensemble (Bruun frame) + AR6 relative sea level at Mukho.

A transect is lost in a year when   W0_i + min_year S~_i - F * (eta(t) - eta(2021)) + n_i(t) < Wc ,
W0 present width, S~ wave-driven anomaly, F Bruun factor (retreat per unit sea-level rise), n optional measure."""
import json, os
import numpy as np
import climate as cl

HERE = os.path.dirname(os.path.abspath(__file__))
EDGE = 3
YEARS = np.arange(2026, 2101)
W = json.load(open(f"{HERE}/out/width_mangsang.json"))
W0 = np.array(W["width"]); S_AL = np.array(W["s"])
VALID = np.zeros(W0.size, bool); VALID[EDGE:W0.size - EDGE] = True; VALID &= W0 > 0
_ens = {}


def ens(name):
    if name not in _ens:
        _ens[name] = np.load(f"{HERE}/out/ens_{name}.npz")["smin"]
    return _ens[name]


def first_loss(name="calibrated", scenario="ssp245", F=60.0, Wc=5.0, station="mukho", seed=1, extra=None, u=None, w0=None, waves=True, smin=None):
    """Index of the first lost year for every member and transect (len(YEARS) = never until 2100).
    extra: array (years, N) or (N,) added to the width (measures). u: fixed sea-level quantile for all members.
    smin: annual minima (members, years, N) to use instead of the stored ensemble `name` (structure runs)."""
    smin = ens(name) if smin is None else smin
    M = smin.shape[0]
    uu = np.random.default_rng(seed).uniform(size=M) if u is None else np.full(M, u)
    B = F * cl.rise(station, scenario, YEARS + 0.5, uu)                      # (M, years)
    width = (W0 if w0 is None else w0)[None, None, :] + (smin if waves else 0.0) - B[:, :, None]
    if extra is not None:
        width = width + (extra[None, :, :] if extra.ndim == 2 else extra[None, None, :])
    lost = width < Wc
    first = np.where(lost.any(axis=1), lost.argmax(axis=1), YEARS.size)
    return first                                                              # (M, N)


def summary(first):
    f = first[:, VALID]
    out = {}
    cum = (f[:, None, :] <= np.arange(YEARS.size)[None, :, None])             # (M, years, N)
    P = cum.mean(axis=0)                                                      # (years, N)
    out["P"] = P
    for y in (2050, 2070, 2100):
        k = y - YEARS[0]
        out[f"frac_{y}"] = float(P[k].mean())                                 # expected share of the beach length lost
        out[f"any_{y}"] = float((f.min(axis=1) <= k).mean())                  # probability that some transect is lost
        out[f"n10_{y}"] = int((P[k] >= 0.10).sum()); out[f"n50_{y}"] = int((P[k] >= 0.50).sum())
    fa = f.min(axis=1)
    out["any_median_year"] = float(YEARS[int(np.median(fa))]) if np.median(fa) < YEARS.size else float("nan")
    t50 = np.full(f.shape[1], np.nan); t10 = np.full(f.shape[1], np.nan)
    for i in range(f.shape[1]):
        k = np.argmax(P[:, i] >= 0.5); t50[i] = YEARS[k] if P[k, i] >= 0.5 else np.nan
        k = np.argmax(P[:, i] >= 0.1); t10[i] = YEARS[k] if P[k, i] >= 0.1 else np.nan
    out["t50"], out["t10"] = t50, t10
    return out


if __name__ == "__main__":
    print("valid transects %d of %d | width median %.0f, min %.0f (s = %.0f m)" % (VALID.sum(), W0.size, np.median(W0[VALID]), W0[VALID].min(), S_AL[VALID][W0[VALID].argmin()]))
    res = {}
    print("\n== scenario x parameter set (F = 60, Wc = 5 m): share of length lost by 2050 / 2100 | P(any loss) 2050 / 2100 | transects with P>=50 % in 2100 | median year of first loss anywhere")
    for sc in cl.SSP:
        for name in ("calibrated", "rotation", "idealised"):
            r = summary(first_loss(name, sc)); res[f"{sc}|{name}|60|5"] = r
            print("%-7s %-10s  %.3f / %.3f | %.2f / %.2f | %3d | %s" % (sc, name, r["frac_2050"], r["frac_2100"], r["any_2050"], r["any_2100"], r["n50_2100"], r["any_median_year"]))
    print("\n== warming level (calibrated, F = 60, Wc = 5)")
    for T_, sc in cl.WARMING.items():
        r = summary(first_loss("calibrated", sc)); res[f"{sc}|calibrated|60|5"] = r
        print("%.1f K  rise 2100 %.2f m | %.3f / %.3f | %.2f / %.2f | %3d | %s" % (T_, cl.rise("mukho", sc, [2100.5])[0], r["frac_2050"], r["frac_2100"], r["any_2050"], r["any_2100"], r["n50_2100"], r["any_median_year"]))
    print("\n== one factor at a time around ssp245, calibrated, F = 60, Wc = 5: share lost by 2100, P(any) 2100, median first year")
    base = dict(name="calibrated", scenario="ssp245", F=60.0, Wc=5.0)
    var = [("baseline", {}), ("scenario ssp126", dict(scenario="ssp126")), ("scenario ssp585", dict(scenario="ssp585")),
           ("Bruun factor 40", dict(F=40.0)), ("Bruun factor 80", dict(F=80.0)), ("Bruun factor 100", dict(F=100.0)),
           ("sea-level quantile 17 %", dict(u=0.17)), ("sea-level quantile 83 %", dict(u=0.83)), ("sea-level quantile 95 %", dict(u=0.95)),
           ("parameters idealised", dict(name="idealised")), ("parameters rotation", dict(name="rotation")), ("no wave variability", dict(waves=False)),
           ("critical width 20 m", dict(Wc=20.0)), ("width -10 m (measurement)", dict(w0=W0 - 10.0)), ("width +10 m (measurement)", dict(w0=W0 + 10.0))]
    oat = {}
    for lab, kw in var:
        r = summary(first_loss(**{**base, **kw})); oat[lab] = {k: r[k] for k in ("frac_2050", "frac_2100", "any_2050", "any_2100", "any_median_year", "n10_2100", "n50_2100")}
        print("%-28s %.3f | %.2f | %s | n10 %d" % (lab, r["frac_2100"], r["any_2100"], r["any_median_year"], r["n10_2100"]))
    np.savez_compressed(f"{HERE}/out/vuln_mangsang.npz", s=S_AL[VALID], W0=W0[VALID], years=YEARS, **{k.replace("|", "__") + "__P": v["P"].astype(np.float32) for k, v in res.items()},
                        **{k.replace("|", "__") + "__t50": v["t50"] for k, v in res.items()}, **{k.replace("|", "__") + "__t10": v["t10"] for k, v in res.items()})
    json.dump(dict(cases={k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)} for k, v in res.items()}, one_at_a_time=oat,
                   rise_2100={sc: [float(x) for x in cl.rise("mukho", sc, [2100.5], np.array([.05, .17, .5, .83, .95]))[:, 0]] for sc in cl.SSP + tuple(cl.WARMING.values())}),
              open(f"{HERE}/out/vuln_mangsang.json", "w"), indent=1)
