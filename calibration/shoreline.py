"""Shoreline extraction from the downloaded image windows.
  build_reference(): median water index of clear Landsat 8/9 scenes -> smoothed reference shoreline -> transects
  extract():         per scene, Otsu threshold of MNDWI near the reference, sub-pixel crossing on each transect
Positions are cross-shore distances (m, positive seaward) from the transect origin on the landward side."""
import glob, json, os
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.signal import savgol_filter
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
import sitecfg as st

SPACING = 50.0          # alongshore transect spacing [m]
LAND, SEA = 150.0, 250.0  # transect extent landward / seaward of the reference [m]
STEP = 2.0              # sampling step along a transect [m]
SEARCH = 110.0 if st.SENSOR == "landsat" else 80.0     # accepted distance of a crossing from the reference [m]


def load(fn):
    d = np.load(fn, allow_pickle=True)
    tr = d["transform"]                       # (a, b, c, d, e, f): x = a*col + b*row + c ; y = d*col + e*row + f
    if "B03" in d.files:                      # Sentinel-2 L2A: reflectance = (DN - offset) / 10000
        off = float(d["boa_offset"])
        fill = (d["B03"] == 0) | (d["B11"] == 0) | (d["B08"] == 0)
        g = np.clip((d["B03"].astype(np.float64) - off) / 1e4, 1e-3, None)
        s = np.clip((d["B11"].astype(np.float64) - off) / 1e4, 1e-3, None)
        nir = (d["B08"].astype(np.float64) - off) / 1e4
        cloud = np.isin(d["SCL"], (3, 8, 9, 10))
        tier = "T1"
    else:                                     # Landsat Collection 2 Level-2
        fill = (d["green"] == 0) | (d["swir16"] == 0)
        g = np.clip(d["green"].astype(np.float64) * 2.75e-5 - 0.2, 1e-3, None)
        s = np.clip(d["swir16"].astype(np.float64) * 2.75e-5 - 0.2, 1e-3, None)
        nir = d["nir08"].astype(np.float64) * 2.75e-5 - 0.2
        q = d["qa_pixel"].astype(np.uint16)
        cloud = ((q >> 3) & 1 | (q >> 4) & 1 | (q >> 1) & 1).astype(bool)
        tier = str(d["tier"])
    mndwi = (g - s) / (g + s)
    mndwi[fill] = np.nan
    return dict(mndwi=mndwi, nir=nir, cloud=cloud, fill=fill, tr=tr, time=str(d["datetime"]), platform=str(d["platform"]),
                cloudcover=float(d["cloud"]), tier=tier, id=os.path.basename(fn)[:-4])


def xy_to_rc(tr, x, y):
    a, b, c, d_, e, f = tr
    return (y - f) / e - 0.5, (x - c) / a - 0.5          # pixel centres at integer + 0.5


def rc_to_xy(tr, r, c_):
    a, b, c, d_, e, f = tr
    return a * (c_ + 0.5) + c, e * (r + 0.5) + f


def build_reference(pattern=None, maxcloud=5.0, out=None, maxn=60):
    pattern = st.C["ref_pattern"] if pattern is None else pattern
    out = f"{st.OUT}/transects.json" if out is None else out
    stack, nirs, tr = [], [], None
    files = sorted(glob.glob(pattern))
    if st.SENSOR == "s2":                     # the cloud cover is in the file; read it before loading everything
        files = [f for f in files if float(np.load(f, allow_pickle=True)["cloud"]) <= maxcloud]
        files = files[:: max(1, len(files) // maxn)]
    for fn in files:
        d = load(fn)
        if d["cloudcover"] > maxcloud or d["tier"] != "T1" or d["cloud"].mean() > 0.02 or np.isnan(d["mndwi"]).any():
            continue
        if tr is None:
            tr = d["tr"]
        if not np.allclose(tr, d["tr"]) or d["mndwi"].shape != (stack[0].shape if stack else d["mndwi"].shape):
            continue
        stack.append(d["mndwi"]); nirs.append(d["nir"])
    med = np.median(np.array(stack), axis=0)
    np.savez_compressed(f"{st.OUT}/reference.npz", mndwi=med, nir=np.median(np.array(nirs), axis=0), transform=tr)
    thr = threshold_otsu(med[np.isfinite(med)])
    best, bestd = None, 1e18
    for c in find_contours(med, thr):
        x, y = rc_to_xy(tr, c[:, 0], c[:, 1])
        d1 = np.hypot(x - st.END_NW[0], y - st.END_NW[1]).min()
        d2 = np.hypot(x - st.END_SE[0], y - st.END_SE[1]).min()
        if d1 + d2 < bestd:
            best, bestd = (x, y), d1 + d2
    x, y = best
    i1 = int(np.hypot(x - st.END_NW[0], y - st.END_NW[1]).argmin())
    i2 = int(np.hypot(x - st.END_SE[0], y - st.END_SE[1]).argmin())
    if i1 > i2:
        x, y, i1, i2 = x[::-1], y[::-1], len(x) - 1 - i1, len(x) - 1 - i2
    x, y = x[i1:i2 + 1], y[i1:i2 + 1]
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    su = np.arange(0, s[-1], 5.0)
    xu, yu = np.interp(su, s, x), np.interp(su, s, y)
    win = 141                                                  # 700 m smoothing window
    xs, ys = savgol_filter(xu, win, 3, mode="interp"), savgol_filter(yu, win, 3, mode="interp")
    ss = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
    sc = np.arange(SPACING / 2, ss[-1], SPACING)
    xc, yc = np.interp(sc, ss, xs), np.interp(sc, ss, ys)
    tx, ty = np.gradient(xs, ss), np.gradient(ys, ss)
    txc, tyc = np.interp(sc, ss, tx), np.interp(sc, ss, ty)
    nrm = np.hypot(txc, tyc)
    txc, tyc = txc / nrm, tyc / nrm
    nx, ny = tyc, -txc                                         # normal; flip so that it points seaward
    r, c_ = xy_to_rc(tr, xc + 60 * nx, yc + 60 * ny)
    sea = map_coordinates(np.nan_to_num(med), [r, c_], order=1) > thr
    if sea.mean() < 0.5:
        nx, ny = -nx, -ny
    T = dict(x0=(xc - LAND * nx).tolist(), y0=(yc - LAND * ny).tolist(), nx=nx.tolist(), ny=ny.tolist(),
             s=sc.tolist(), ref=[LAND] * len(sc), n_scenes=len(stack), threshold=float(thr),
             length=float(ss[-1]), normal_azimuth_deg=float(np.degrees(np.arctan2(nx.mean(), ny.mean())) % 360))
    T["controls"] = build_controls(med, tr, T, thr) if st.SENSOR == "landsat" else dict(x0=[], y0=[], nx=[], ny=[], ref=[])
    json.dump(T, open(out, "w"))
    return T, med, tr


def build_controls(med, tr, T, thr, clear=350.0, margin=120.0, spacing=40.0):
    """Control transects on the rocky coast away from the beach: their apparent motion measures the image shift."""
    xb = np.asarray(T["x0"]) + LAND * np.asarray(T["nx"]); yb = np.asarray(T["y0"]) + LAND * np.asarray(T["ny"])
    a, b, c, d_, e, f = tr
    xmin, xmax = c + margin, c + a * med.shape[1] - margin
    ymin, ymax = f + e * med.shape[0] + margin, f - margin
    X0, Y0, NX, NY = [], [], [], []
    for cn in find_contours(med, thr):
        x, y = rc_to_xy(tr, cn[:, 0], cn[:, 1])
        ss = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        if ss[-1] < 400.0:
            continue
        su = np.arange(0, ss[-1], 5.0)
        xu, yu = np.interp(su, ss, x), np.interp(su, ss, y)
        win = min(41, (len(su) // 2) * 2 - 1)
        xs, ys = savgol_filter(xu, win, 2), savgol_filter(yu, win, 2)
        tx, ty = np.gradient(xs, su), np.gradient(ys, su)
        for k in range(int(spacing / 5) // 2, len(su), int(spacing / 5)):
            if np.hypot(xb - xs[k], yb - ys[k]).min() < clear or not (xmin < xs[k] < xmax and ymin < ys[k] < ymax):
                continue
            n = np.hypot(tx[k], ty[k]); nx, ny = ty[k] / n, -tx[k] / n
            r, c_ = xy_to_rc(tr, xs[k] + 60 * nx, ys[k] + 60 * ny)
            if map_coordinates(np.nan_to_num(med), [[r], [c_]], order=1)[0] <= thr:
                nx, ny = -nx, -ny
            r1, c1 = xy_to_rc(tr, xs[k] + 60 * nx, ys[k] + 60 * ny); r2, c2 = xy_to_rc(tr, xs[k] - 60 * nx, ys[k] - 60 * ny)
            v = map_coordinates(np.nan_to_num(med), [[r1, r2], [c1, c2]], order=1)
            if v[0] > thr and v[1] < thr:                      # water 60 m seaward and land 60 m landward
                X0.append(xs[k] - LAND * nx); Y0.append(ys[k] - LAND * ny); NX.append(nx); NY.append(ny)
    return dict(x0=X0, y0=Y0, nx=NX, ny=NY, ref=[LAND] * len(X0))


def image_shift(cdev, C, min_n=8, tol=12.0):
    """Robust least-squares image shift (dx, dy) from control-transect deviations; None if poorly determined."""
    nx, ny = np.asarray(C["nx"]), np.asarray(C["ny"])
    ok = np.isfinite(cdev)
    for _ in range(4):
        if ok.sum() < min_n:
            return None
        A = np.column_stack([nx[ok], ny[ok]])
        if np.linalg.cond(A) > 6.0:
            return None
        sol = np.linalg.lstsq(A, cdev[ok], rcond=None)[0]
        res = cdev - (nx * sol[0] + ny * sol[1])
        new = np.isfinite(cdev) & (np.abs(res) < tol)
        if new.sum() == ok.sum():
            break
        ok = new
    return sol[0], sol[1], int(ok.sum()), float(np.sqrt(np.mean(res[ok] ** 2)))


def profile_positions(mndwi, tr, T, thr, ref):
    """Cross-shore position of the land -> water crossing nearest to ref on each transect (NaN if none)."""
    x0, y0, nx, ny = (np.asarray(T[k]) for k in ("x0", "y0", "nx", "ny"))
    dist = np.arange(0.0, LAND + SEA + STEP, STEP)
    prof = np.zeros((x0.size, dist.size)); cnt = np.zeros_like(prof)
    for off in (-st.PIX / 2, 0.0, st.PIX / 2):                 # average three parallel lines
        xo, yo = x0 - off * ny, y0 + off * nx
        X, Y = xo[:, None] + dist[None, :] * nx[:, None], yo[:, None] + dist[None, :] * ny[:, None]
        r, c_ = xy_to_rc(tr, X, Y)
        v = map_coordinates(mndwi, [r, c_], order=1, mode="constant", cval=np.nan)
        ok = np.isfinite(v)
        prof += np.where(ok, v, 0.0); cnt += ok
    prof = np.where(cnt == 3, prof / 3.0, np.nan)
    pos = np.full(x0.size, np.nan)
    for i in range(x0.size):
        p = prof[i]
        lo = (p[:-1] < thr) & (p[1:] >= thr)                   # land -> water going seaward
        k = np.where(lo)[0]
        if k.size == 0:
            continue
        cr = dist[k] + STEP * (thr - p[k]) / (p[k + 1] - p[k])
        j = np.abs(cr - ref[i]).argmin()
        w = (dist > cr[j] - 60) & (dist < cr[j] + 60)
        if abs(cr[j] - ref[i]) <= SEARCH and np.isfinite(p[w]).all():
            pos[i] = cr[j]
    return pos


def highpass(img, sigma=4.0):
    return img - gaussian_filter(img, sigma)


def patch_slices(tr, box):
    """Row and column slices of a map box (xmin, ymin, xmax, ymax)."""
    a, b, c, d_, e, f = tr
    return slice(int(round((f - box[3]) / -e)), int(round((f - box[1]) / -e))), slice(int(round((box[0] - c) / a)), int(round((box[2] - c) / a)))


def image_offset(refs, d, tr, min_corr=0.5, max_shift=3.0):
    """Displacement (east, north) [pixels] of the scene content relative to the reference image, from phase
    correlation of high-passed patches (refs = list of (slices, band, reference patch)). The patches are far
    apart and are used as independent estimates: returns their mean, the number used and their spread."""
    from skimage.registration import phase_cross_correlation
    est = []
    for sl, band, ref_hp in refs:
        img = d[band][sl]
        if band == "mndwi":
            img = np.nan_to_num(img)
        if not np.isfinite(img).all():
            continue
        hp = highpass(img)
        sh = phase_cross_correlation(ref_hp, hp, upsample_factor=50)[0]      # shift that registers the scene
        cc = np.corrcoef(ref_hp.ravel(), hp.ravel())[0, 1]
        if np.isfinite(cc) and cc >= min_corr and np.abs(sh).max() <= max_shift:
            est.append((-sh[1], sh[0]))        # scene features lie at (col - sh_c, row - sh_r): east = -sh_c, north = +sh_r
    if not est:
        return np.nan, np.nan, 0, np.nan
    est = np.array(est)
    return est[:, 0].mean(), est[:, 1].mean(), len(est), float(np.hypot(*est.std(axis=0))) if len(est) > 1 else np.nan


def extract(T, pattern=None, maxwin_cloud=0.25, ref=None, C=None, cref=None, reg=None):
    """reg = reference images (dict with "nir" and "mndwi"): also returns the image offset of every accepted scene."""
    pattern = f"{st.IMG}/*.npz" if pattern is None else pattern
    offs, ref_hp = [], None
    x0, y0, nx, ny = (np.asarray(T[k]) for k in ("x0", "y0", "nx", "ny"))
    ref = np.asarray(T["ref"]) if ref is None else ref
    rows, crow, meta, buf = [], [], [], None
    for fn in sorted(glob.glob(pattern)):
        d = load(fn)
        if d["tier"] != "T1":
            meta.append((d["id"], d["time"], d["platform"], "tier")); continue
        m, tr = d["mndwi"], d["tr"]
        if buf is None or buf[0].shape != m.shape or not np.allclose(buf[1], tr):
            rr, cc = np.mgrid[0:m.shape[0], 0:m.shape[1]]
            X, Y = rc_to_xy(tr, rr, cc)
            xr, yr = x0 + ref * nx, y0 + ref * ny
            dmin = np.min(np.hypot(X[..., None] - xr, Y[..., None] - yr), axis=-1)
            buf = (dmin < 150.0, tr, dmin < 400.0)
        near, _, wide = buf
        far_cloud = d["cloud"][~near & ~d["fill"]].mean() if (~near & ~d["fill"]).any() else 1.0
        vals = m[near & np.isfinite(m)]
        if far_cloud > maxwin_cloud or vals.size < 0.5 * near.sum():
            meta.append((d["id"], d["time"], d["platform"], "cloud")); continue
        thr = threshold_otsu(vals)
        sep = vals[vals >= thr].mean() - vals[vals < thr].mean()
        if sep < 0.5 or not (0.1 < (vals >= thr).mean() < 0.9):
            meta.append((d["id"], d["time"], d["platform"], "contrast")); continue
        pos = profile_positions(m, tr, T, thr, ref)
        rows.append(pos); meta.append((d["id"], d["time"], d["platform"], "ok"))
        if reg is not None:
            if ref_hp is None:
                ref_hp = [(patch_slices(tr, box), band, highpass(np.nan_to_num(reg[band][patch_slices(tr, box)]))) for box, band in st.C["reg_patches"]]
            offs.append(image_offset(ref_hp, d, tr))
        if C is not None:
            crow.append(profile_positions(m, tr, C, thr, np.asarray(C["ref"]) if cref is None else cref))
    if reg is not None:
        return np.array(rows), meta, np.array(offs)
    if C is not None:
        return np.array(rows), meta, np.array(crow)
    return np.array(rows), meta
