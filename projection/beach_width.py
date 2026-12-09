"""Present dry-beach width along the Mangsang-Okgye transects from Sentinel-2 composites.

Width = distance from the median waterline (co-registered Sentinel-2 series) to the landward edge of bare sand.
The sand edge is the first place, going landward from the waterline, where the green reflectance of the
clear-scene median falls below a threshold between the sand and the backshore level (per-beach Otsu).
Writes out/width_mangsang.json and fig/w01_width_map.png."""
import glob, json, sys
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter1d
from skimage.filters import threshold_otsu

CAL = "../calibration"
T = json.load(open(f"{CAL}/out_mangsang/transects.json"))
d = np.load(f"{CAL}/out_mangsang/sds_s2.npz", allow_pickle=True)
x0, y0, nx, ny, s = (np.array(T[k]) for k in ("x0", "y0", "nx", "ny", "s"))


def composite(maxcloud=5.0, maxn=40):
    files = sorted(glob.glob(f"{CAL}/data/s2_mangsang/*.npz"))
    sel = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        if float(z["cloud"]) <= maxcloud:
            sel.append(f)
    sel = sel[:: max(1, len(sel) // maxn)]
    G, N, S_, tr = [], [], [], None
    for f in sel:
        z = np.load(f, allow_pickle=True)
        scl = z["SCL"]
        if np.isin(scl, (3, 8, 9, 10)).mean() > 0.01 or (z["B03"] == 0).any():
            continue
        off = float(z["boa_offset"])
        G.append((z["B03"].astype(float) - off) / 1e4); N.append((z["B08"].astype(float) - off) / 1e4); S_.append((z["B11"].astype(float) - off) / 1e4)
        tr = z["transform"]
    return np.median(G, axis=0), np.median(N, axis=0), np.median(S_, axis=0), tr, len(G)


def sample(img, tr, X, Y):
    col = (X - tr[2]) / tr[0] - 0.5
    row = (Y - tr[5]) / tr[4] - 0.5
    return map_coordinates(img, [row, col], order=1, mode="nearest")


if __name__ == "__main__":
    G, N, S_, tr, n = composite()
    p = np.arange(-250.0, 260.0, 2.5)                       # transect coordinate, seaward positive, origin = transect origin
    X = x0[:, None] + p[None, :] * nx[:, None]; Y = y0[:, None] + p[None, :] * ny[:, None]
    g, nir, sw = sample(G, tr, X, Y), sample(N, tr, X, Y), sample(S_, tr, X, Y)
    wl = np.nanmedian(d["pos_reg"], axis=0)                 # median waterline position on each transect
    wl_sd = np.nanstd(d["pos_reg"], axis=0)
    # sand / backshore threshold from the land side of all transects
    land = p[None, :] < (wl[:, None] - 5.0)
    thr = float(threshold_otsu(g[land & (p[None, :] > wl[:, None] - 150.0)]))
    width = np.full(s.size, np.nan); back = np.full(s.size, np.nan); gmax = np.full(s.size, np.nan)
    for i in range(s.size):
        if not np.isfinite(wl[i]):
            continue
        k0 = int(np.searchsorted(p, wl[i]))                 # first sample seaward of the waterline
        gi = uniform_filter1d(g[i], 3)
        # go landward; skip the wet zone next to the waterline (darker), start once sand is found
        k = k0 - 1; found = False
        while k > 0 and (wl[i] - p[k]) < 40.0 and not found:
            found = gi[k] >= thr; k -= 0 if found else 1
        if not found:
            width[i] = 0.0; back[i] = wl[i]; continue
        gmax[i] = gi[max(k - 8, 0):k + 1].max()
        while k > 0 and gi[k] >= thr:
            k -= 1
        # sub-sample crossing
        f = (thr - gi[k]) / max(gi[k + 1] - gi[k], 1e-9)
        back[i] = p[k] + np.clip(f, 0, 1) * 2.5
        width[i] = wl[i] - back[i]
    out = dict(s=s.tolist(), width=width.tolist(), back=back.tolist(), waterline=wl.tolist(), waterline_sd=wl_sd.tolist(), threshold_green=thr, n_scenes=n,
               x_back=(x0 + back * nx).tolist(), y_back=(y0 + back * ny).tolist(), x_wl=(x0 + wl * nx).tolist(), y_wl=(y0 + wl * ny).tolist())
    json.dump(out, open("out/width_mangsang.json", "w"), indent=1)
    np.savez("out/width_profiles_mangsang.npz", p=p, g=g, nir=nir, sw=sw, wl=wl, back=back, thr=thr)
    ok = np.isfinite(width)
    print("composite of %d scenes | green threshold %.3f | width: median %.0f m, 10-90 %%: %.0f-%.0f, min %.0f max %.0f | transects %d" % (
        n, thr, np.nanmedian(width), *np.nanquantile(width, [.1, .9]), np.nanmin(width), np.nanmax(width), ok.sum()))
    print("width by transect:", np.round(width).astype(int).tolist())
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 8.2))
    ext = [tr[2], tr[2] + tr[0] * G.shape[1], tr[5] + tr[4] * G.shape[0], tr[5]]
    rgb = np.clip(np.dstack([S_, N, G]) / 0.45, 0, 1)
    ax.imshow(rgb, extent=ext)
    ax.plot(out["x_wl"], out["y_wl"], color="cyan", lw=0.8, label="median waterline")
    ax.plot(out["x_back"], out["y_back"], color="yellow", lw=0.8, label="landward edge of sand")
    ax.set_xlim(x0.min() - 500, x0.max() + 700); ax.set_ylim(y0.min() - 400, y0.max() + 400)
    ax.legend(loc="lower left", fontsize=8); ax.set_xlabel("UTM 52N easting (m)"); ax.set_ylabel("northing (m)")
    fig.savefig("fig/w01_width_map.png", dpi=220, bbox_inches="tight")
