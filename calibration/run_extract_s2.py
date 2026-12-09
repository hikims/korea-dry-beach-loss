"""Sentinel-2 waterline series of the active site (COAST_SITE=mangsang): reference shoreline and transects,
sub-pixel waterline on every transect, image co-registration on a land patch.
Writes <out>/transects.json, <out>/reference.npz, <out>/sds_s2.npz and <fig>/site_transects.png."""
import json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sitecfg as st
import shoreline as sh

T, med, tr = sh.build_reference(maxcloud=3.0)
print({k: T[k] for k in ("n_scenes", "threshold", "length", "normal_azimuth_deg")}, len(T["s"]), "transects", flush=True)
R = np.load(f"{st.OUT}/reference.npz")
reg = dict(nir=R["nir"], mndwi=R["mndwi"])
pos, meta, offs = sh.extract(T, reg=reg)
ref = np.nanmedian(pos, axis=0)                                   # second pass around the median position
pos, meta, offs = sh.extract(T, ref=ref, reg=reg)
print(Counter(m[3] for m in meta))
ok = [m for m in meta if m[3] == "ok"]
nx, ny = np.array(T["nx"]), np.array(T["ny"])
dx, dy = offs[:, 0] * st.PIX, offs[:, 1] * st.PIX                 # metres east, north
pos_reg = pos - (dx[:, None] * nx[None, :] + dy[:, None] * ny[None, :])
print("offset estimated for %d of %d scenes | sd (m): east %.2f north %.2f | patches used (median) %d | spread between patches (median) %.2f m" % (
      np.isfinite(dx).sum(), len(dx), np.nanstd(dx), np.nanstd(dy), np.nanmedian(offs[:, 2]), np.nanmedian(offs[:, 3]) * st.PIX))
t = np.array([np.datetime64(m[1][:19]) for m in ok])
o = np.argsort(t)
np.savez_compressed(st.SDS, time=t[o], platform=np.array([m[2] for m in ok])[o], id=np.array([m[0] for m in ok])[o], pos=pos[o],
                    pos_reg=pos_reg[o], dx=dx[o], dy=dy[o], n_patch=offs[o, 2], patch_spread=offs[o, 3] * st.PIX, s=np.array(T["s"]), ref=ref)
print("scenes with waterline", len(o), "valid share", np.isfinite(pos).mean().round(3))

fig, ax = plt.subplots(figsize=(6.4, 6.8))
a, b, c, d, e, f = tr
ax.imshow(med, extent=[c, c + a * med.shape[1], f + e * med.shape[0], f], cmap="RdBu", vmin=-0.8, vmax=0.8)
x0, y0 = np.array(T["x0"]), np.array(T["y0"])
for i in range(0, len(x0), 2):
    ax.plot([x0[i] + 60 * nx[i], x0[i] + 300 * nx[i]], [y0[i] + 60 * ny[i], y0[i] + 300 * ny[i]], "k-", lw=0.5)
ax.plot(x0 + ref * nx, y0 + ref * ny, color="gold", lw=1.2)
for bx, _ in st.C["reg_patches"]:
    ax.plot([bx[0], bx[2], bx[2], bx[0], bx[0]], [bx[1], bx[1], bx[3], bx[3], bx[1]], color="limegreen", lw=1)
ax.set_xlabel("UTM 52N easting (m)"); ax.set_ylabel("northing (m)")
ax.ticklabel_format(style="plain", useOffset=False); ax.tick_params(labelsize=7)
plt.savefig(f"{st.FIG}/site_transects.png", dpi=160, bbox_inches="tight")
