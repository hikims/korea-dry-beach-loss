"""Reference shoreline, transects and the satellite-derived shoreline series (Landsat 5/7/8/9, 1984-2025).
Writes out/transects.json, out/sds_landsat.npz, fig/site_transects.png."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shoreline as sh

T, med, tr = sh.build_reference(maxcloud=10.0)
print({k: T[k] for k in ("n_scenes", "threshold", "length", "normal_azimuth_deg")}, len(T["s"]), "transects")
C = T["controls"]
print("control transects", len(C["x0"]))
pos, meta, cpos = sh.extract(T, C=C)
# second pass: search around the per-transect median position
ref, cref = np.nanmedian(pos, axis=0), np.nanmedian(cpos, axis=0)
pos, meta, cpos = sh.extract(T, ref=ref, C=C, cref=cref)
ok = [m for m in meta if m[3] == "ok"]
# image shift from the rocky-coast controls, removed from the beach positions
cdev = cpos - np.nanmedian(cpos, axis=0)
nxb, nyb = np.array(T["nx"]), np.array(T["ny"])
shift = np.full((len(pos), 4), np.nan); pos_ctrl = pos.copy()
for k in range(len(pos)):          # tested and NOT used: the controls carry a seasonal artefact (see README_KO.md)
    r_ = sh.image_shift(cdev[k], C)
    if r_ is not None:
        shift[k] = r_
        pos_ctrl[k] = pos[k] - (r_[0] * nxb + r_[1] * nyb)
print("scenes with a shift estimate", int(np.isfinite(shift[:, 0]).sum()), "of", len(pos),
      "| shift sd (m): dx %.1f dy %.1f | control residual rms %.1f m" % (np.nanstd(shift[:, 0]), np.nanstd(shift[:, 1]), np.nanmean(shift[:, 3])))
from collections import Counter
print(Counter(m[3] for m in meta))
t = np.array([np.datetime64(m[1][:19]) for m in ok])
plat = np.array([m[2] for m in ok]); ids = np.array([m[0] for m in ok])
o = np.argsort(t)
np.savez_compressed("out/sds_landsat.npz", time=t[o], platform=plat[o], id=ids[o], pos=pos[o], pos_ctrl=pos_ctrl[o],
                    shift=shift[o], cpos=cpos[o], s=np.array(T["s"]), ref=ref)
print("scenes with shoreline", len(o), "valid share", np.isfinite(pos).mean().round(3))

fig, ax = plt.subplots(figsize=(6.4, 5.6))
a, b, c, d, e, f = tr
ax.imshow(med, extent=[c, c + a * med.shape[1], f + e * med.shape[0], f], cmap="RdBu", vmin=-0.8, vmax=0.8)
x0, y0, nx, ny = (np.array(T[k]) for k in ("x0", "y0", "nx", "ny"))
for i in range(len(x0)):
    ax.plot([x0[i] + 60 * nx[i], x0[i] + 300 * nx[i]], [y0[i] + 60 * ny[i], y0[i] + 300 * ny[i]], "k-", lw=0.5)
ax.plot(x0 + ref * nx, y0 + ref * ny, color="gold", lw=1.2)
cx, cy, cnx, cny = (np.array(C[k]) for k in ("x0", "y0", "nx", "ny"))
for i in range(len(cx)):
    ax.plot([cx[i] + 90 * cnx[i], cx[i] + 230 * cnx[i]], [cy[i] + 90 * cny[i], cy[i] + 230 * cny[i]], "-", color="limegreen", lw=0.8)
ax.set_xlabel("UTM 52N easting (m)"); ax.set_ylabel("northing (m)")
ax.ticklabel_format(style="plain", useOffset=False); ax.tick_params(labelsize=7)
plt.savefig("fig/site_transects.png", dpi=160, bbox_inches="tight")
