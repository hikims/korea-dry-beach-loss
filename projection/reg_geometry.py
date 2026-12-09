"""Waterline, transects and present dry-beach width of every East Coast beach from its Sentinel-2 composite.

Waterline: MNDWI contour (Otsu) next to the mapped beach polygon, on the side of the open sea. Transects every 50 m,
alongshore coordinate increasing with the sea on the left (the convention of the wave forcing). Width: landward
extent of bright sand from the waterline (green reflectance above a per-beach threshold), as at Mangsang; where a
map polygon exists the polygon width along the same transect is kept for comparison. Writes out/reg_geometry.json."""
import json, os, sys
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter1d, label
from scipy.signal import savgol_filter
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
from shapely.geometry import shape, LineString, Point

SP = 50.0
P_ = np.arange(-250.0, 42.5, 2.5)            # cross-shore samples, seaward positive, 0 = waterline


def samp(img, tr, X, Y, order=1):
    return map_coordinates(img, [(Y - tr[5]) / tr[4] - 0.5, (X - tr[2]) / tr[0] - 0.5], order=order, mode="nearest")


def runs(mask, maxgap=2):
    """Index ranges of contiguous True runs (gaps up to maxgap bridged)."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > maxgap + 1)
    return [(idx[a], idx[b]) for a, b in zip(np.r_[0, cut + 1], np.r_[cut, idx.size - 1])]


def widths(g, thr):
    """Sand width on each transect from the cross-shore green profiles g (n, len(P_))."""
    k0 = int(np.searchsorted(P_, 0.0))
    w = np.zeros(g.shape[0])
    for i in range(g.shape[0]):
        gi = uniform_filter1d(g[i], 3)
        k = k0 - 1
        while k > 0 and -P_[k] < 40.0 and gi[k] < thr:
            k -= 1
        if gi[k] < thr:
            continue
        while k > 0 and gi[k] >= thr:
            k -= 1
        f = (thr - gi[k]) / max(gi[k + 1] - gi[k], 1e-9)
        w[i] = -(P_[k] + np.clip(f, 0, 1) * 2.5)
    return w


def one(b):
    fn = f"data/reg/{b['id']}.npz"
    if not os.path.exists(fn):
        return None, "no image"
    z = np.load(fn); G, S_, tr = z["green"], z["swir"], z["transform"]
    G = np.where(np.isfinite(G), G, np.nanmedian(G)); S_ = np.where(np.isfinite(S_), S_, np.nanmedian(S_))
    mn = (G - S_) / np.maximum(G + S_, 1e-6)
    thr = float(threshold_otsu(mn))
    water = mn > thr
    if not (0.03 < water.mean() < 0.97):
        return None, "no land-sea contrast"
    lab, n = label(water)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); edge = edge[edge > 0]
    if edge.size == 0:
        return None, "no open water"
    sea = lab == edge[np.argmax([(lab == e).sum() for e in edge])]
    poly = shape(b["polygon"]) if b["polygon"] else None
    near = poly.buffer(45.0) if poly is not None else Point(b["px"], b["py"]).buffer(800.0)
    best = None
    for c in find_contours(mn, thr):
        x = tr[2] + (c[:, 1] + 0.5) * tr[0]; y = tr[5] + (c[:, 0] + 0.5) * tr[4]
        if len(x) < 12:
            continue
        inside = np.array([near.contains(Point(a, b_)) for a, b_ in zip(x, y)])
        for i0, i1 in runs(inside, maxgap=6):
            xs, ys = x[i0:i1 + 1], y[i0:i1 + 1]
            L = np.hypot(np.diff(xs), np.diff(ys)).sum()
            if L < 150.0:
                continue
            # the contour must border the open sea: test 25 m to either side
            tx, ty = np.gradient(xs), np.gradient(ys); nr = np.maximum(np.hypot(tx, ty), 1e-9)
            left = samp(sea.astype(float), tr, xs - 25 * ty / nr, ys + 25 * tx / nr, 0).mean(); right = samp(sea.astype(float), tr, xs + 25 * ty / nr, ys - 25 * tx / nr, 0).mean()
            if max(left, right) < 0.6:
                continue
            if best is None or L > best[0]:
                best = (L, xs if left >= right else xs[::-1], ys if left >= right else ys[::-1])
    if best is None:
        return None, "no waterline next to the mapped sand"
    L, x, y = best
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    su = np.arange(0, s[-1], 5.0); xu, yu = np.interp(su, s, x), np.interp(su, s, y)
    win = min(61, (len(su) // 2) * 2 - 1)
    if win >= 7:
        xu, yu = savgol_filter(xu, win, 3, mode="interp"), savgol_filter(yu, win, 3, mode="interp")
    ss = np.r_[0, np.cumsum(np.hypot(np.diff(xu), np.diff(yu)))]
    sc = np.arange(SP / 2, ss[-1], SP)
    if sc.size < 4:
        return None, "shorter than 200 m"
    xc, yc = np.interp(sc, ss, xu), np.interp(sc, ss, yu)
    tx, ty = np.interp(sc, ss, np.gradient(xu, ss)), np.interp(sc, ss, np.gradient(yu, ss)); nr = np.hypot(tx, ty); tx, ty = tx / nr, ty / nr
    nx, ny = -ty, tx                                               # left of the walking direction = seaward
    X = xc[:, None] + P_[None, :] * nx[:, None]; Y = yc[:, None] + P_[None, :] * ny[:, None]
    g = samp(G, tr, X, Y)
    # sand / backshore threshold: half-way between the sand next to the waterline and the darker backshore
    g_sand = float(np.quantile(g[:, (P_ > -40) & (P_ < -5)], 0.80)); g_back = float(np.quantile(g[:, (P_ > -250) & (P_ < -120)], 0.25))
    fallback = g_sand - g_back < 0.05
    gthr = 0.5 * (g_sand + g_back) if not fallback else max(0.6 * g_sand, 0.10)
    w = widths(g, gthr)
    wo = np.full(sc.size, np.nan)
    if poly is not None:
        for i in range(sc.size):
            seg = LineString([(xc[i] + 30 * nx[i], yc[i] + 30 * ny[i]), (xc[i] - 300 * nx[i], yc[i] - 300 * ny[i])])
            wo[i] = seg.intersection(poly).length
            if wo[i] > 0:
                wo[i] = max(wo[i] - 0.0, 0.0)
    source = "image"
    if poly is not None and np.median(w) < 5.0 and np.nanmedian(wo) >= 15.0:      # no bright sand found: fall back on the mapped polygon
        w, source = np.nan_to_num(wo), "map"
    keep = np.ones(sc.size, bool)
    if poly is None:                                              # point beach: the sandy run nearest the point
        rr = [r for r in runs(w >= 15.0, maxgap=1) if r[1] - r[0] + 1 >= 4]
        if not rr:
            return None, "no sandy shore near the point"
        d = [np.hypot(xc[a:b_ + 1] - b["px"], yc[a:b_ + 1] - b["py"]).min() for a, b_ in rr]
        a, b_ = rr[int(np.argmin(d))]; keep[:] = False; keep[a:b_ + 1] = True
    else:                                                         # trim transects without sand at the two ends
        ok = np.flatnonzero((w >= 5.0) | (np.nan_to_num(wo) >= 10.0))
        if ok.size < 4:
            return None, "no sand found on the transects"
        keep[:] = False; keep[ok[0]:ok[-1] + 1] = True
    if keep.sum() < 4:
        return None, "shorter than 200 m"
    az = float(np.degrees(np.arctan2(nx[keep].mean(), ny[keep].mean())) % 360.0)
    if not (0.0 < az < 180.0):
        return None, 'not facing the East Sea (lagoon or river shore)'
    return dict(id=b["id"], name=b["name"], lat=b["lat"], lon=b["lon"], kinds=b["kinds"], n=int(keep.sum()), length=float(keep.sum() * SP), normal_azimuth_deg=az,
                x=xc[keep].tolist(), y=yc[keep].tolist(), nx=nx[keep].tolist(), ny=ny[keep].tolist(), width=w[keep].tolist(), width_osm=wo[keep].tolist(),
                green_threshold=gthr, threshold_fallback=bool(fallback), width_source=source, green_sand=g_sand, green_back=g_back, mndwi_threshold=thr, n_scenes=int(len(z["dates"]))), "ok"


if __name__ == "__main__":
    B = json.load(open("out/beaches.json"))
    out, why = [], {}
    for b in B:
        r, msg = one(b)
        why[msg] = why.get(msg, 0) + 1
        if r:
            out.append(r)
    json.dump(out, open("out/reg_geometry.json", "w"), ensure_ascii=False)
    print(why)
    for r in out:
        w, wo = np.array(r["width"]), np.array(r["width_osm"])
        print("%s %-22s lat %.3f n %3d az %5.1f | width med %3.0f min %3.0f | map med %s | thr %.2f%s" % (r["id"], r["name"][:22] or "-", r["lat"], r["n"], r["normal_azimuth_deg"], np.median(w), w.min(),
              ("%3.0f" % np.nanmedian(wo)) if np.isfinite(wo).any() else "  -", r["green_threshold"], ("*" if r["threshold_fallback"] else "") + (" [map]" if r["width_source"] == "map" else "")))
