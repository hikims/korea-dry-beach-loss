"""Preventive measures at Mangsang-Okgye in the first-loss framework.

  reference   no sea-level rise (F = 0): what the wave variability alone does
  mitigation  lower emission pathway (handled by the scenario)
  nourishment sand placed on a stretch; in the Bruun frame it is an extra advance n(y,t) that spreads alongshore
              by the linearised longshore diffusion  dn/dt = D d2n/dy2  with no flux through the ends (closed cell)
  setback     the landward limit is moved back where the beach is narrow (managed retreat)"""
import json, os, sys
import numpy as np
import vuln as vu, climate as cl

HERE = vu.HERE
N, YEARS, S = vu.W0.size, vu.YEARS, vu.S_AL
L = N * 50.0
H_ACTIVE = 10.0            # closure depth 8.5 m (Hallermeier, ERA5) + berm about 1.5 m: volume per unit advance


def diffusivity(kappa):
    """Time-mean alongshore diffusivity [m2/yr] of the linearised transport for the ERA5 wave record."""
    os.environ["COAST_SITE"] = "mangsang"
    cwd = os.getcwd(); os.chdir(f"{HERE}/../calibration"); sys.path.insert(0, os.getcwd())
    import forcing as fo
    T = json.load(open("out_mangsang/transects.json"))
    f = fo.load(T["normal_azimuth_deg"], 3.0, csv="data/waves_era5.csv")
    os.chdir(cwd)
    return float(2.0 * kappa * np.mean(f["E"] ** 1.25 * np.cos(2.0 * f["phi"])) / 8.0 * 8766.0)


def nourishment(zone, X, start, every, D):
    """Advance n (years, N) of placements of X metres on `zone` (boolean, N) in the years start, start+every, ..."""
    k = np.arange(N); y = (k + 0.5) / N
    modes = np.array([np.cos(np.pi * j * y) for j in range(N)])                 # (mode, transect)
    norm = np.where(np.arange(N) == 0, 1.0 / N, 2.0 / N)
    coef = (modes * zone[None, :]).sum(axis=1) * norm * X
    lam = D * (np.pi * np.arange(N) / L) ** 2
    out = np.zeros((YEARS.size, N))
    for t0 in (range(start, 2101, every) if every else [start]):
        age = (YEARS + 0.5) - t0
        on = age > 0
        out[on] += (coef[None, :] * np.exp(-lam[None, :] * age[on, None])) @ modes
    return out


def row(lab, **kw):
    r = vu.summary(vu.first_loss(**kw))
    print("%-58s %.3f | %.2f | %.2f | %s | n10 %d" % (lab, r["frac_2100"], r["any_2050"], r["any_2100"], r["any_median_year"], r["n10_2100"]))
    return {k: r[k] for k in ("frac_2050", "frac_2100", "any_2050", "any_2100", "any_median_year", "n10_2100", "n50_2100")}, r


if __name__ == "__main__":
    out = {}
    D = {k: diffusivity(v) for k, v in dict(calibrated=469.0, rotation=1289.0, idealised=5000.0).items()}
    zone = (S >= 150) & (S <= 2000)
    ell = zone.sum() * 50.0
    print("alongshore diffusivity [m2/yr]:", {k: round(v) for k, v in D.items()}, "| half-life of a %.0f m placement (0.21 l^2/D) [yr]:" % ell, {k: round(0.21 * ell ** 2 / v, 1) for k, v in D.items()})
    out["diffusivity_m2_per_yr"] = D; out["zone_m"] = [150, 2000]; out["h_active"] = H_ACTIVE
    print("\ncolumns: share of length lost by 2100 | P(any) 2050 | P(any) 2100 | median first year | transects with P >= 10 % in 2100")
    for name in ("calibrated", "rotation", "idealised"):
        for sc in ("ssp245", "ssp585"):
            base = dict(name=name, scenario=sc)
            print(f"--- {name}, {sc}")
            o = {}
            o["no measure"], _ = row("no measure", **base)
            o["no sea-level rise"], _ = row("reference: no sea-level rise", **{**base, "F": 0.0})
            for X in (10.0, 20.0, 30.0):
                o[f"whole beach +{X:.0f} m in 2030"], _ = row("whole beach +%.0f m once in 2030 (%.2f Mm3)" % (X, X * L * H_ACTIVE / 1e6), **base, extra=nourishment(np.ones(N, bool), X, 2030, 0, D[name]))
            for X in (20.0, 40.0):
                o[f"NW stretch +{X:.0f} m once"], _ = row("NW stretch +%.0f m once in 2030 (%.2f Mm3)" % (X, X * ell * H_ACTIVE / 1e6), **base, extra=nourishment(zone, X, 2030, 0, D[name]))
                o[f"NW stretch +{X:.0f} m every 10 yr"], _ = row("NW stretch +%.0f m every 10 yr from 2030 (8 x %.2f Mm3)" % (X, X * ell * H_ACTIVE / 1e6), **base, extra=nourishment(zone, X, 2030, 10, D[name]))
            for Wt in (60.0, 80.0, 100.0):
                add = np.maximum(0.0, Wt - vu.W0) * (vu.W0 > 0)
                o[f"setback to {Wt:.0f} m"], _ = row("setback: landward limit moved so that width >= %.0f m (%.1f km, mean %.0f m)" % (Wt, (add > 0).sum() * 0.05, add[add > 0].mean()), **base, extra=add)
            # smallest uniform advance (once, 2030) and smallest 10-yearly NW placement that keep every transect below 10 % until 2100
            def worst(extra):
                return vu.summary(vu.first_loss(**base, extra=extra))["P"][-1].max()
            for lab, fn in (("whole beach once", lambda X: nourishment(np.ones(N, bool), X, 2030, 0, D[name])), ("NW stretch every 10 yr", lambda X: nourishment(zone, X, 2030, 10, D[name]))):
                lo, hi = 0.0, 200.0
                if worst(fn(hi)) >= 0.10:
                    o[f"required {lab}"] = None; print("required advance, %s: more than 200 m (not reachable this way)" % lab); continue
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if worst(fn(mid)) >= 0.10 else (lo, mid)
                o[f"required {lab}"] = hi; print("required advance, %s, for P < 10 %% at every transect until 2100: %.0f m" % (lab, hi))
            out[f"{name}|{sc}"] = o
    json.dump(out, open(f"{HERE}/out/measures_mangsang.json", "w"), indent=1)
