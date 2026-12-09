"""Shared helpers of the salient measurements: 10 m transects of a beach, straightened images, sub-pixel waterline."""
import json
import numpy as np
from scipy.ndimage import map_coordinates

DS = 10.0                                    # transect spacing along the shore [m]
P = np.arange(-100.0, 420.0, 2.5)           # cross-shore coordinate, seaward positive, 0 = smoothed reference waterline
_R = None


def geometry(bid):
    """Transects every 10 m along the smoothed waterline of out/reg_geometry.json (given there every 50 m)."""
    global _R
    if _R is None:
        _R = {r["id"]: r for r in json.load(open("out/reg_geometry.json"))}
    r = _R[bid]
    s50 = (np.arange(r["n"]) + 0.5) * 50.0
    s = np.arange(DS / 2, r["n"] * 50.0, DS)
    x, y, nx, ny = (np.interp(s, s50, np.array(r[k])) for k in ("x", "y", "nx", "ny"))
    nr = np.hypot(nx, ny)
    return dict(s=s, x=x, y=y, nx=nx / nr, ny=ny / nr, lat=r["lat"], name=r["name"], az=r["normal_azimuth_deg"], n50=r["n"])


def straighten(img, tr, g, order=1):
    """Image resampled on (transect, cross-shore) coordinates: rows = transects, columns = P."""
    X = g["x"][:, None] + P[None, :] * g["nx"][:, None]; Y = g["y"][:, None] + P[None, :] * g["ny"][:, None]
    return map_coordinates(img, [(Y - tr[5]) / tr[4] - 0.5, (X - tr[2]) / tr[0] - 0.5], order=order, mode="nearest")


def ndwi(green, nir):
    return (green - nir) / np.maximum(green + nir, 1e-6)


def waterline(w, thr, ref=None, reach=60.0):
    """Cross-shore position of the land -> water crossing of the index w (transects x P) nearest to ref (default 0)."""
    n = w.shape[0]; out = np.full(n, np.nan)
    ref = np.zeros(n) if ref is None else ref
    for i in range(n):
        a = w[i] - thr
        k = np.flatnonzero((a[:-1] < 0) & (a[1:] >= 0))
        if k.size == 0 or not np.isfinite(ref[i]):
            continue
        pos = P[k] + 2.5 * (-a[k]) / (a[k + 1] - a[k])
        j = int(np.argmin(np.abs(pos - ref[i])))
        if abs(pos[j] - ref[i]) <= reach:
            out[i] = pos[j]
    return out
