"""First loss of the dry beach for every East Coast beach of out/reg_geometry.json.

Per beach: ERA5 waves of the nearest of seven offshore points, refracted for the beach orientation; wave-angle
offset fixed by zero net longshore drift; wave-year re-ordering ensemble with the two parameter sets transferred
from Mangsang (calibrated = weak response, idealised = strong response); AR6 relative sea level of the nearest tide
gauge; Bruun factor 60; loss = width below 5 m on a transect. Writes out/reg_vuln.json."""
import json, os, sys, time, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/../calibration")
import forcing as fo
import climate as cl
from ens_core import ensemble

M, SPIN, STEPS, DC, B_EQ, DTF = 200, 300, 2920, 8.0, 0.05, 3.0
YEARS = np.arange(2026, 2101)
SETS = dict(calibrated=(-0.0013390791900338276, -0.07785850730415425, -0.028061776045302952, 468.98189551726523), idealised=(-0.009, -0.2, -0.13, 5000.0))
F, WC, WMIN = 60.0, 5.0, 10.0
WAVES = sorted(glob.glob(f"{HERE}/data/waves/era5_*.csv"))
WLAT = np.array([float(os.path.basename(w).split("_")[1]) for w in WAVES])


def station(lat):
    return min(cl.STATION_LAT, key=lambda k: abs(cl.STATION_LAT[k] - lat))


def first_loss(smin, W0, B, extra=0.0):
    lost = (W0[None, None, :] + smin - B[:, :, None] + extra) < WC
    return np.where(lost.any(axis=1), lost.argmax(axis=1), YEARS.size)


def stats(first):
    P = (first[:, None, :] <= np.arange(YEARS.size)[None, :, None]).mean(axis=0)       # (years, transects)
    share = P.mean(axis=1)
    yr = lambda q: float(YEARS[np.argmax(share >= q)]) if share[-1] >= q else None
    return dict(share_2050=float(share[2050 - 2026]), share_2070=float(share[2070 - 2026]), share_2100=float(share[-1]), year_10=yr(0.10), year_50=yr(0.50),
                n_p50_2100=int((P[-1] >= 0.5).sum()))


def one(r, rng):
    wfile = WAVES[int(np.argmin(np.abs(WLAT - r["lat"])))]
    f = fo.load(r["normal_azimuth_deg"], DTF, csv=wfile)
    ds = np.radians(np.linspace(-30.0, 30.0, 6001)); q = f["E"] ** 1.25
    delta = float(ds[np.argmin(np.abs([(q * np.sin(2 * (f["phi"] + d))).sum() for d in ds[::10]])) * 10])
    i0 = int(np.argmax(f["time"] >= np.datetime64("1984-07-01T00"))); nwy = (f["time"].size - i0) // STEPS
    Ey = f["E"][i0:i0 + nwy * STEPS].reshape(nwy, STEPS).copy(); Py = (f["phi"][i0:i0 + nwy * STEPS] + delta).reshape(nwy, STEPS).copy()
    order = rng.integers(0, nwy, size=(M, SPIN + YEARS.size))
    W0 = np.array(r["width"]); ok = W0 >= WMIN
    out = dict(id=r["id"], name=r["name"], lat=r["lat"], lon=r["lon"], length=r["length"], n=r["n"], normal_azimuth_deg=r["normal_azimuth_deg"], delta_deg=float(np.degrees(delta)),
               width_median=float(np.median(W0)), width_min=float(W0.min()), width_p10=float(np.quantile(W0, 0.1)), share_narrow_now=float((~ok).mean()), width_source=r["width_source"],
               wave_point=os.path.basename(wfile)[5:-4], station=station(r["lat"]), mean_E=float(f["E"].mean()), res={})
    if ok.sum() < 3:
        out["skip"] = "fewer than 3 transects wider than 10 m"; return out
    u = rng.uniform(size=M)
    for name, (a, ce, ca, kap) in SETS.items():
        smin, smean = ensemble(Ey, Py, order, r["n"], 50.0, DC, kap, a, B_EQ, ce, ca, DTF, SPIN)
        smin = (smin - smean.mean(axis=(0, 1)))[:, :, ok]
        out[f"sd_annual_min_{name}"] = float(smin.std(axis=(0, 1)).mean())
        for sc in ("ssp126", "ssp245", "ssp585"):
            B = F * cl.rise(out["station"], sc, YEARS + 0.5, u)
            out["res"][f"{sc}|{name}"] = stats(first_loss(smin, W0[ok], B))
        out["res"][f"none|{name}"] = stats(first_loss(smin, W0[ok], np.zeros((M, YEARS.size))))
        out["res"][f"ssp245mukho|{name}"] = stats(first_loss(smin, W0[ok], F * cl.rise("mukho", "ssp245", YEARS + 0.5, u)))
        wo = np.array(r["width_osm"], float)
        if name == "calibrated" and r["width_source"] == "image" and np.isfinite(wo).all() and (wo[ok] >= WMIN).mean() > 0.8:
            out["res"]["ssp245map|calibrated"] = stats(first_loss(smin, np.maximum(wo[ok], WMIN), F * cl.rise(out["station"], "ssp245", YEARS + 0.5, u)))
            out["width_map_median"] = float(np.median(wo))
    return out


if __name__ == "__main__":
    G = json.load(open(f"{HERE}/out/reg_geometry.json"))
    # beaches found twice (two name points on one long beach): keep the longer one
    G.sort(key=lambda r: -r["n"]); keep = []
    for r in G:
        x, y = np.array(r["x"]), np.array(r["y"])
        if any(np.hypot(x[:, None] - np.array(k["x"])[None, :], y[:, None] - np.array(k["y"])[None, :]).min() < 100.0 for k in keep):
            print("dropped as a duplicate:", r["id"], r["name"]); continue
        keep.append(r)
    G = sorted(keep, key=lambda r: -r["lat"])
    only = sys.argv[1:]
    rng = np.random.default_rng(7)
    res, t0 = [], time.time()
    for r in G:
        if only and r["id"] not in only:
            continue
        o = one(r, rng); res.append(o)
        a = o["res"].get("ssp245|calibrated", {}); b = o["res"].get("ssp245|idealised", {}); c = o["res"].get("none|calibrated", {})
        print("%s %-20s n %3d Wmed %3.0f min %3.0f delta %5.1f %s/%s | ssp245 share 2100: cal %.2f ideal %.2f | no rise %.2f | yr10 %s" % (o["id"], (o["name"] or "-")[:20], o["n"], o["width_median"], o["width_min"],
              o["delta_deg"], o["wave_point"], o["station"], a.get("share_2100", -1), b.get("share_2100", -1), c.get("share_2100", -1), a.get("year_10")), flush=True)
    if not only:
        json.dump(res, open(f"{HERE}/out/reg_vuln.json", "w"), ensure_ascii=False, indent=1)
    print("seconds", round(time.time() - t0))
