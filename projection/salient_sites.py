"""Shore-parallel structures (detached and submerged breakwaters) in front of the East Coast beaches of
out/reg_geometry.json, found in the Sentinel-2 composites of data/reg.

An emerged breakwater is a small land patch in the sea (near-infrared above 0.07). A submerged breakwater shows in
clear water as a dark strip: green reflectance lower than the water around it (anomaly against a 210 m median).
Kept: patches 30-400 m seaward of the waterline, at least 50 m long, at most 70 m wide, long axis within 30 degrees
of the shoreline. Natural rocks pass the same test, so the list was checked by eye (SITES below).
Writes out/salient_candidates.json (all hits) when run."""
import json
import numpy as np
from scipy.ndimage import label, median_filter, binary_opening, distance_transform_edt

DARK = -0.006


def detect(bid, R):
    r = R[bid]; z = np.load(f"data/reg/{bid}.npz"); tr = z["transform"]
    G, N = np.nan_to_num(z["green"]), np.nan_to_num(z["nir"])
    land = N > 0.07
    lab, n = label(land); sizes = np.bincount(lab.ravel()); main = lab == (np.argmax(sizes[1:]) + 1)
    dist = distance_transform_edt(~main) * 10.0
    water = ~land
    Gw = np.where(water, G, np.nan)
    med = median_filter(np.where(water, G, np.nanmedian(Gw)), size=21)
    dark = water & (G - med < DARK) & (dist > 30.0) & (dist < 400.0)
    dark = binary_opening(dark, np.ones((2, 2)))
    isl = land & ~main & (dist < 400.0)
    xc, yc, nx, ny = (np.array(r[k]) for k in ("x", "y", "nx", "ny"))
    out = []
    for kind, mask in (("submerged", dark), ("emerged", isl)):
        lb, m = label(mask, structure=np.ones((3, 3)))
        for c in range(1, m + 1):
            rr, cc = np.nonzero(lb == c)
            if rr.size < 4:
                continue
            X = tr[2] + (cc + 0.5) * 10.0; Y = tr[5] - (rr + 0.5) * 10.0
            d = np.hypot(xc - X.mean(), yc - Y.mean()); k = int(np.argmin(d))
            if d[k] > 420.0:
                continue
            tx, ty = -ny[k], nx[k]                                    # unit vector along the shore (transect order)
            al = (X - xc[k]) * tx + (Y - yc[k]) * ty; off = (X - xc[k]) * nx[k] + (Y - yc[k]) * ny[k]
            P = np.c_[X - X.mean(), Y - Y.mean()]; ev, evec = np.linalg.eigh(np.cov(P.T) + 1e-9 * np.eye(2))
            u = evec[:, 1]; v = evec[:, 0]
            length = np.ptp(P @ u) + 10.0; width = np.ptp(P @ v) + 10.0
            ang = float(np.degrees(np.arccos(min(1.0, abs(u[0] * tx + u[1] * ty)))))
            if length < 50.0 or width > 70.0 or ang > 30.0 or not (30.0 < off.mean() < 400.0) or length / width < 1.8:
                continue
            out.append(dict(id=bid, kind=kind, s1=float((k + 0.5) * 50 + al.min() - 5), s2=float((k + 0.5) * 50 + al.max() + 5), length=float(length), width=float(width),
                            offshore=float(off.mean()), angle=ang, x=float(X.mean()), y=float(Y.mean()), contrast=float((G - med)[rr, cc].mean())))
    return out


if __name__ == "__main__":
    R = {r["id"]: r for r in json.load(open("out/reg_geometry.json"))}
    hits = [h for b in R for h in detect(b, R)]
    json.dump(hits, open("out/salient_candidates.json", "w"))
    for b in R:
        hb = [h for h in hits if h["id"] == b]
        if hb:
            print(b, R[b]["name"][:16], R[b]["lat"], "|", " ".join("%s%d@%d" % (h["kind"][0], h["length"], h["offshore"]) for h in sorted(hb, key=lambda h: h["s1"])))


# Structures kept after the check by eye, read from the straightened composites (kind, s1, s2, X): alongshore start
# and end on the 10 m transects of salient_core.geometry and distance seaward of the smoothed reference waterline [m].
# refine() below replaces these first readings by the extent measured in the image. "sub" = dark strip (submerged),
# "em" = bright in the near-infrared (crest at or above the water level).
SITES = {
    "B015": dict(name="Banam", st=[("sub", 250, 390, 115), ("sub", 420, 540, 110)]),
    "B024": dict(name="Cheonjin", st=[("sub", 235, 420, 125), ("sub", 495, 665, 140), ("sub", 735, 945, 130)]),
    "B027": dict(name="Sokcho", st=[("sub", 100, 260, 150), ("sub", 330, 490, 160), ("sub", 530, 665, 165)]),
    "B039": dict(name="Namhangjin", st=[("sub", 405, 545, 125), ("sub", 630, 745, 130), ("sub", 820, 895, 140)]),
    "B059": dict(name="Wonpyeong", st=[("sub", 270, 455, 145), ("sub", 470, 630, 185), ("sub", 655, 800, 185), ("em", 890, 1075, 240), ("em", 1120, 1270, 235)]),
    "B075": dict(name="Deoksin", st=[("em", 100, 200, 45), ("em", 230, 340, 65), ("em", 350, 450, 60)]),
    "B078": dict(name="Gusan", st=[("em", 190, 290, 40), ("em", 320, 400, 55), ("em", 420, 530, 55), ("em", 540, 660, 85), ("sub", 790, 920, 125)]),
    "B101": dict(name="Songdo", st=[("sub", 205, 585, 350), ("sub", 670, 1020, 380), ("sub", 1095, 1495, 350)]),
    "B109": dict(name="Najeong", st=[("sub", 170, 530, 125), ("sub", 555, 800, 130)]),
}


def contrast(sg, sn, g, kind, X, half=40.0):
    """Per transect: strength of the structure signal near the distance X and the distance where it is strongest."""
    import salient_core as sc
    Xa = np.broadcast_to(np.asarray(X, float), g["s"].shape)
    c = np.full(g["s"].size, np.nan); px = np.full(g["s"].size, np.nan)
    for i in range(g["s"].size):
        m = np.abs(sc.P - Xa[i]) <= half
        if kind == "sub":
            k = int(np.argmin(sg[i][m])); edge = 0.5 * (np.interp(Xa[i] - half - 20, sc.P, sg[i]) + np.interp(Xa[i] + half + 20, sc.P, sg[i]))
            c[i] = edge - sg[i][m][k]
        else:
            k = int(np.argmax(sn[i][m])); c[i] = sn[i][m][k] - 0.03
        px[i] = sc.P[m][k]
    return c, px


def refine(bid, sg, sn, g, slack=30.0):
    """Extent of every structure of a site in the straightened green (sg) and near-infrared (sn) images: the ends
    move by at most `slack` from the first reading, to where the signal falls below 60 % of its median."""
    out = []
    for kind, s1, s2, X in SITES[bid]["st"]:
        c, px = contrast(sg, sn, g, kind, X, half=30.0 if kind == "sub" else 20.0)
        core = (g["s"] >= s1 + 20) & (g["s"] <= s2 - 20)
        on = c > 0.6 * np.nanmedian(c[core])
        a = int(np.argmin(np.abs(g["s"] - (s1 + slack + 5)))); b = int(np.argmin(np.abs(g["s"] - (s2 - slack - 5))))
        while a > 0 and on[a - 1] and g["s"][a - 1] > s1 - slack: a -= 1
        while b < on.size - 1 and on[b + 1] and g["s"][b + 1] < s2 + slack: b += 1
        out.append(dict(kind=kind, s1=float(g["s"][a] - 5), s2=float(g["s"][b] + 5), X=float(np.median(px[a:b + 1])), contrast=float(np.nanmedian(c[a:b + 1])), read=[s1, s2, X]))
    for p, q in zip(out[:-1], out[1:]):                      # neighbours must not overlap
        if q["s1"] < p["s2"] + 20:
            mid = 0.5 * (p["s2"] + q["s1"]); p["s2"], q["s1"] = float(np.floor(mid / 10) * 10 - 10), float(np.ceil(mid / 10) * 10 + 10)
    return out


# Structures that were built inside the Sentinel-2 record (read from the yearly images, salient_measure.py signal
# table): indices of the new structures, last years before the first of them shows, years after the last is complete.
# Reported works: Wonpyeong phase 1 (3 submerged breakwaters 120 m x 40 m and 80,000 m3 of sand, finished Nov 2016;
# Kangwon Ilbo 2016-11-24), phase 2 (2 detached breakwaters, 3 groynes; G1 2022-03-03; about 86,000 m3 of sand
# according to a news search summary, original not read). Sokcho: plan of 2013 with 40,000 m3 of sand (Kangwon Ilbo
# 2013-08-18); a second project next to it (Oeongchi) shows from 2026, so 2026 is left out there.
# Alongshore ranges where the waterline is a sandy beach (outside them it runs along piers, groynes, rocks or a river
# mouth, read from the straightened images); only these transects are used.
VALID = {
    "B015": [(250, 560), (590, 1300)], "B024": [(50, 950)], "B027": [(0, 1050)], "B039": [(100, 900)], "B059": [(260, 815), (875, 1330)],
    "B075": [(60, 450)], "B078": [(60, 950)], "B101": [(0, 1650)], "B109": [(100, 900)],
}

EVENTS = {
    "B027": dict(new=[0, 1, 2], pre=(2017, 2018), post=(2022, 2025), built=2020),
    "B015": dict(new=[0, 1], pre=(2017, 2020), post=(2024, 2026), built=2023),
    "B024": dict(new=[0, 1], pre=(2017, 2017), post=(2021, 2026), built=2019),
    "B059": dict(new=[3, 4], pre=(2018, 2020), post=(2023, 2026), built=2022),
}
