"""Waterline behind existing shore-parallel structures from the yearly Sentinel-2 scenes (data/salient).

Per scene: sub-pixel waterline on transects every 10 m (NDWI of green and near-infrared, threshold fixed per beach
from the 2021-2025 composite), image shift against the composite from the land part of the near-infrared image
(phase correlation) removed. Per year: median images, and for every structure the strength of its image signal, so
that the year it first shows can be read.

Measures
  A   advance behind a structure: waterline over the central half of the structure minus the waterline in 30 m
      windows at the centres of the neighbouring gaps (60 m beyond the end where there is no neighbour), after a
      quadratic trend over the structure field +-300 m is removed. The same operator is applied to the model.
  mean position (no trend removed) of the field, of the 300 m next to it and of the whole beach, per year.
Writes out/salient_structures.json, out/salient_obs.npz, out/salient_obs.json."""
import glob, json, sys
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from skimage.filters import threshold_otsu
from skimage.registration import phase_cross_correlation
import salient_core as sc, salient_sites as ss

YEARS = list(range(2017, 2027))


def frame(g, lo, hi):
    """Chord frame of the stretch lo <= s <= hi: origin, unit vector along the shore and seaward normal."""
    m = (g["s"] >= lo) & (g["s"] <= hi)
    c = np.array([g["x"][m].mean(), g["y"][m].mean()])
    P = np.c_[g["x"][m] - c[0], g["y"][m] - c[1]]
    t = np.linalg.svd(P, full_matrices=False)[2][0]
    if t @ (P[-1] - P[0]) < 0:
        t = -t
    n = np.array([-t[1], t[0]])
    if n @ np.array([g["nx"][m].mean(), g["ny"][m].mean()]) < 0:
        n = -n
    return m, c, t, n


def advance(s, v, st, lo, hi):
    """Operator A on a position profile v(s) (any straight frame): one value per structure. NaN-tolerant."""
    m = (s >= lo) & (s <= hi) & np.isfinite(v)
    if m.sum() < 12:
        return np.full(len(st), np.nan)
    d = v - np.polyval(np.polyfit(s[m], v[m], 2), s)
    out = []
    for i, q in enumerate(st):
        B = q["s2"] - q["s1"]; cen = 0.5 * (q["s1"] + q["s2"])
        left = 0.5 * (st[i - 1]["s2"] + q["s1"]) if i > 0 else q["s1"] - 60.0
        right = 0.5 * (q["s2"] + st[i + 1]["s1"]) if i < len(st) - 1 else q["s2"] + 60.0
        mean = lambda a, b: np.nanmean(d[(s >= a) & (s <= b)]) if ((s >= a) & (s <= b) & np.isfinite(d)).any() else np.nan
        refs = [mean(x - 15, x + 15) for x in (left, right) if lo <= x <= hi]
        out.append(mean(cen - B / 4, cen + B / 4) - np.nanmean(refs) if refs else np.nan)
    return np.array(out)


def image_shift(nir, ref, land):
    """Shift (east, north) [m] of a scene against the reference image, from the land part of the near-infrared."""
    hp = lambda a: (a - gaussian_filter(a, 4.0)) * land
    a = np.where(np.isfinite(nir), nir, np.nanmedian(nir))
    sh, err, _ = phase_cross_correlation(hp(ref), hp(a), upsample_factor=20)
    return 10.0 * sh[1], -10.0 * sh[0], err                 # the scene content must be moved by this to match the reference


def site(bid):
    g = sc.geometry(bid); z = np.load(f"data/reg/{bid}.npz"); tr = z["transform"]
    G0, N0 = np.nan_to_num(z["green"]), np.nan_to_num(z["nir"])
    sg0, sn0 = sc.straighten(G0, tr, g), sc.straighten(N0, tr, g)
    w0 = sc.ndwi(sg0, sn0)
    thr = float(threshold_otsu(w0[:, (sc.P > -60) & (sc.P < 60)]))
    ref = sc.waterline(w0, thr)
    valid = np.zeros(g["s"].size, bool)
    for a, b in ss.VALID[bid]:
        valid |= (g["s"] >= a) & (g["s"] <= b)
    ref[~valid] = np.nan
    st = ss.refine(bid, sg0, sn0, g)
    land = (distance_transform_edt(N0 > 0.07) * 10.0 > 60.0).astype(float)
    lo, hi = max(st[0]["s1"] - 300.0, 0.0), min(st[-1]["s2"] + 300.0, g["s"][-1] + 5)
    m, c, t, n = frame(g, lo, hi)
    rec = dict(year=[], date=[], wl=[], dx=[], dy=[], A=[]); sig = np.full((len(YEARS), len(st)), np.nan); A_year = np.full((len(YEARS), len(st)), np.nan)
    for iy, y in enumerate(YEARS):
        fn = f"data/salient/{bid}_{y}.npz"
        try:
            d = np.load(fn)
        except FileNotFoundError:
            continue
        f = lambda a: np.where(a < 0, np.nan, a / 1e4)
        Gs, Ns = f(d["green"].astype(float)), f(d["nir"].astype(float))
        sgy, sny = sc.straighten(np.nan_to_num(np.nanmedian(Gs, axis=0)), tr, g), sc.straighten(np.nan_to_num(np.nanmedian(Ns, axis=0)), tr, g)
        for k, q in enumerate(st):
            cc, _ = ss.contrast(sgy, sny, g, q["kind"], q["X"], half=30.0 if q["kind"] == "sub" else 20.0)
            sig[iy, k] = np.nanmedian(cc[(g["s"] >= q["s1"] + 10) & (g["s"] <= q["s2"] - 10)])
        for j in range(Gs.shape[0]):
            if np.isnan(Gs[j]).mean() > 0.02:
                continue
            dx, dy, err = image_shift(Ns[j], N0, land)
            if np.hypot(dx, dy) > 15.0:
                dx = dy = np.nan
            wl = sc.waterline(sc.ndwi(sc.straighten(np.nan_to_num(Gs[j]), tr, g), sc.straighten(np.nan_to_num(Ns[j]), tr, g)), thr, ref=ref, reach=40.0)
            wl_reg = wl + (np.nan_to_num(dx) * g["nx"] + np.nan_to_num(dy) * g["ny"])
            v = (g["x"] + wl * g["nx"] - c[0]) * n[0] + (g["y"] + wl * g["ny"] - c[1]) * n[1]
            rec["year"].append(y); rec["date"].append(str(d["dates"][j])); rec["wl"].append(wl_reg); rec["dx"].append(dx); rec["dy"].append(dy)
            rec["A"].append(advance(g["s"], v, st, lo, hi))
    year = np.array(rec["year"]); wl = np.array(rec["wl"]); A = np.array(rec["A"])
    v0 = (g["x"] + ref * g["nx"] - c[0]) * n[0] + (g["y"] + ref * g["ny"] - c[1]) * n[1]
    for iy, y in enumerate(YEARS):
        if (year == y).sum() >= 3:
            A_year[iy] = np.nanmedian(A[year == y], axis=0)
    return dict(g=g, st=st, thr=thr, ref=ref, valid=valid, lo=lo, hi=hi, year=year, date=np.array(rec["date"]), wl=wl, dx=np.array(rec["dx"]), dy=np.array(rec["dy"]), A=A, A_year=A_year, sig=sig,
                A_comp=advance(g["s"], v0, st, lo, hi), frame=(c, t, n))


def zones(R):
    g, st = R["g"], R["st"]; s = g["s"]
    f = (s >= st[0]["s1"]) & (s <= st[-1]["s2"])
    near = ~f & (s >= st[0]["s1"] - 300.0) & (s <= st[-1]["s2"] + 300.0)
    return dict(field=f, near=near, far=~f & ~near, all=np.ones(s.size, bool))


if __name__ == "__main__":
    ids = sys.argv[1:] or list(ss.SITES)
    S, J, Z = {}, {}, {}
    for bid in ids:
        R = site(bid); g, st = R["g"], R["st"]
        S[bid] = dict(name=ss.SITES[bid]["name"], lat=g["lat"], az=g["az"], length=float(g["s"][-1] + 5), st=st)
        zn = zones(R); yr = R["year"]
        zmean = {k: [float(np.nanmean(np.nanmedian(R["wl"][yr == y][:, m], axis=0))) if (yr == y).sum() >= 3 and m.any() else None for y in YEARS] for k, m in zn.items()}
        late = yr >= 2023
        J[bid] = dict(n_scenes=int(yr.size), threshold=R["thr"], shift_sd=[float(np.nanstd(R["dx"])), float(np.nanstd(R["dy"]))], signal=R["sig"].tolist(), A_year=R["A_year"].tolist(),
                      A_late_mean=np.nanmean(R["A"][late], axis=0).tolist(), A_late_se=(np.nanstd(R["A"][late], axis=0) / np.sqrt(max(late.sum(), 1))).tolist(), A_late_n=int(late.sum()),
                      A_composite=R["A_comp"].tolist(), zone_mean=zmean, lo=R["lo"], hi=R["hi"])
        for k in ("year", "date", "wl", "A", "ref", "valid"):
            Z[f"{bid}|{k}"] = R[k]
        Z[f"{bid}|s"] = g["s"]
        print(f"\n{bid} {S[bid]['name']} lat {g['lat']} | scenes {yr.size} | NDWI threshold {R['thr']:.2f} | image shift sd east {np.nanstd(R['dx']):.1f} north {np.nanstd(R['dy']):.1f} m | scatter of the beach-mean waterline between scenes {np.nanstd(np.nanmean(R['wl'], axis=1)):.1f} m")
        for k, q in enumerate(st):
            print("  %s s %4.0f-%4.0f B %3.0f X %3.0f B/X %.1f | signal by year %s | A 2023-26 %+5.1f +- %.1f m (composite %+5.1f) | A by year %s"
                  % (q["kind"], q["s1"], q["s2"], q["s2"] - q["s1"], q["X"], (q["s2"] - q["s1"]) / q["X"], " ".join("%4.0f" % (1000 * x) if np.isfinite(x) else "   -" for x in R["sig"][:, k]),
                     J[bid]["A_late_mean"][k], J[bid]["A_late_se"][k], R["A_comp"][k], " ".join("%+3.0f" % x if np.isfinite(x) else "  -" for x in R["A_year"][:, k])))
        for k in ("field", "near", "far"):
            print("  mean waterline, %-5s: %s" % (k, " ".join("%+5.1f" % x if x is not None and np.isfinite(x) else "    -" for x in zmean[k])))
    if not sys.argv[1:]:
        json.dump(S, open("out/salient_structures.json", "w"), indent=1); json.dump(J, open("out/salient_obs.json", "w")); np.savez_compressed("out/salient_obs.npz", **Z)
