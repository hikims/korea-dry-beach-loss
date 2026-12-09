"""Figures of the structure study at Mangsang-Okgye: fig/s01-s06 (pdf + png), one panel and one chart form each.
Plotting only: the numbers come from the C++ drivers (cpp/bin/projection_struct_mangsang, projection_struct_vuln),
the satellite composite of s01 from the Sentinel-2 scenes of the calibration."""
import json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CAL = "../calibration"


def composite(maxcloud=5.0, maxn=40):
    """Median Sentinel-2 composite (green, NIR, SWIR) of the clear scenes at Mangsang (as beach_width.composite)."""
    files = sorted(glob.glob(f"{CAL}/data/s2_mangsang/*.npz"))
    sel = [f for f in files if float(np.load(f, allow_pickle=True)["cloud"]) <= maxcloud]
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


G, B, R_, P, Y = "#6c757d", "#2a6f97", "#c1440e", "#7b2d8e", "#d4a017"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4), "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False})
WJ = json.load(open("out/width_mangsang.json"))
s, W0 = np.array(WJ["s"]), np.array(WJ["width"])
V = np.zeros(W0.size, bool); V[3:W0.size - 3] = True; V &= W0 > 0        # vuln.VALID (EDGE = 3)
META = json.load(open("out/struct/meta.json")); J = json.load(open("out/struct_mangsang.json")); MS = json.load(open("out/measures_mangsang.json"))
ZONE = META["zone"]
NAMES = {"detached": "detached breakwaters", "submerged": "submerged breakwaters", "reef": "submerged, long segments", "groynes": "groynes 100 m", "groynes200": "groynes 200 m"}
T = json.load(open("../calibration/out_mangsang/transects.json")); Wj = json.load(open("out/width_mangsang.json"))
xw, yw, nx, ny = np.array(Wj["x_wl"]), np.array(Wj["y_wl"]), np.array(T["nx"]), np.array(T["ny"])


def save(name):
    plt.savefig(f"fig/{name}.pdf"); plt.savefig(f"fig/{name}.png"); plt.close()


def to_map(y, off):
    """Map coordinates of the point at alongshore y, `off` metres seaward of the local waterline."""
    k = int(np.clip(round((y - 25.0) / 50.0), 0, s.size - 1))
    tx, ty = ny[k], -nx[k]
    return xw[k] + (y - s[k]) * tx + off * nx[k], yw[k] + (y - s[k]) * ty + off * ny[k]


# s01 plan view of the north-western stretch with the layout of the detached breakwaters and the groynes
Gc, Nc, Sc_, tr, n = composite()
ext = [tr[2], tr[2] + tr[0] * Gc.shape[1], tr[5] + tr[4] * Gc.shape[0], tr[5]]
fig, ax = plt.subplots(figsize=(6.0, 6.0))
ax.imshow(np.clip(np.dstack([Nc, Nc, Nc]) / 0.32, 0, 1) * 0.8 + 0.12, extent=ext)
for st in META["layouts"]["detached"]:
    (xa, ya), (xb, yb) = to_map(st[1], st[3]), to_map(st[2], st[3])
    ax.plot([xa, xb], [ya, yb], color="#ffd166", lw=3.2, solid_capstyle="butt")
for st in META["layouts"]["groynes"]:
    (xa, ya), (xb, yb) = to_map(st[1], 0.0), to_map(st[1], st[3])
    ax.plot([xa, xb], [ya, yb], color="#06d6a0", lw=2.2, solid_capstyle="butt")
ax.plot([], [], color="#ffd166", lw=3.2, label="detached or submerged breakwaters (200 m, 150 m offshore)"); ax.plot([], [], color="#06d6a0", lw=2.2, label="groynes (100 m, every 400 m)")
ax.plot(505690, 4163975, "o", mfc="none", mec="#ef476f", mew=1.6, ms=11); ax.text(505760, 4164010, "tip of the Okgye\nport breakwater", color="white", fontsize=8, va="bottom")
ax.set_xlim(504900, 507300); ax.set_ylim(4161700, 4164500); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(False)
ax.plot([506700, 507200], [4164300] * 2, color="white", lw=2); ax.text(506950, 4164340, "500 m", color="white", ha="center", fontsize=8)
leg = ax.legend(loc="lower left", fontsize=7.5, labelcolor="white", frameon=True, facecolor="black", edgecolor="none", framealpha=0.65)
save("s01_layout_map")

# s02 energy-weighted sheltering coefficient of the two harbour breakwaters: stem chart
K = np.array(META["K_mean_existing"])
fig, ax = plt.subplots()
ml, sl, bl = ax.stem(s[::2] / 1000, 100 * (1 - K[::2] ** 2), basefmt=" ")
plt.setp(sl, color=B, lw=1.0); plt.setp(ml, color=B, ms=3.5)
ax.set_xlabel("alongshore distance from Okgye port (km)"); ax.set_ylabel("wave energy removed by the\nharbour breakwaters (%)"); ax.set_ylim(0, None)
save("s02_existing_sheltering")

# s03 change of the loss probability when the harbour breakwaters are included: diverging bars along the beach
fig, ax = plt.subplots()
d = 100 * (np.array(J["P"]["ssp585|idealised|existing"], float) - np.array(J["P"]["ssp585|idealised|without"], float))
ax.bar(s[V] / 1000, d[V], width=0.05, color=np.where(d[V] > 0, R_, B), lw=0)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("alongshore distance from Okgye port (km)"); ax.set_ylabel("change of the loss probability by 2100\n(percentage points)")
ax.text(0.62, 0.06, "strong-response parameters,\nSSP5-8.5", transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color=G)
save("s03_existing_effect_bars")

# s04 mean shoreline change in 2100 caused by each measure (mean-preserving variant): ridgeline
fig, ax = plt.subplots(figsize=(5.4, 4.0))
keys = list(NAMES); off = 30.0
for k, mk in enumerate(keys):
    m = np.load(f"out/struct/calibrated_{mk}_mp.npz")["mean"][-1] - np.load("out/struct/calibrated_existing.npz")["mean"][-1]
    y0 = (len(keys) - 1 - k) * off
    ax.fill_between(s / 1000, y0, y0 + m, where=m >= 0, color=B, alpha=0.55, lw=0, step="mid"); ax.fill_between(s / 1000, y0, y0 + m, where=m < 0, color=R_, alpha=0.55, lw=0, step="mid")
    ax.plot(s / 1000, y0 + m, color="k", lw=0.6, drawstyle="steps-mid"); ax.axhline(y0, color=G, lw=0.4)
    ax.text(5.65, y0 + 3, NAMES[mk], ha="right", va="bottom", fontsize=8)
ax.plot([4.6, 4.6], [-22, -12], color="k", lw=1.5, clip_on=False); ax.text(4.68, -17, "10 m", fontsize=8, va="center")
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, 5.65); ax.set_xlabel("alongshore distance from Okgye port (km)")
ax.set_title("mean shoreline change in 2100 (blue: advance, red: retreat)", fontsize=9, loc="left")
save("s04_planform_ridgeline")

# s05 share of the length lost by 2100: annotated matrix (measures x parameter set and scenario)
cols = [("calibrated", "ssp245"), ("calibrated", "ssp585"), ("rotation", "ssp245"), ("rotation", "ssp585"), ("idealised", "ssp245"), ("idealised", "ssp585")]
rows = [("no measure", lambda n_, sc: J["part2"][f"{n_}|{sc}|none"]["frac_2100"])]
for mk in NAMES:
    rows.append((NAMES[mk], lambda n_, sc, mk=mk: J["part2"][f"{n_}|{sc}|{mk}|mp"]["frac_2100"]))
for key, lab in (("nourishment +20 m once", "nourishment +20 m, once"), ("detached + 20 m once", "detached + nourishment 20 m, once"), ("nourishment +20 m every 10 yr", "nourishment +20 m every 10 yr")):
    rows.append((lab, lambda n_, sc, key=key: J["part4"][f"{n_}|{sc}"][key]["frac_2100"]))
A = np.array([[100 * f(n_, sc) for n_, sc in cols] for _, f in rows])
fig, ax = plt.subplots(figsize=(6.6, 4.0))
cm = LinearSegmentedColormap.from_list("w", ["#f1faee", "#f4a261", "#9d0208"])
ax.imshow(A, cmap=cm, vmin=0, vmax=40, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        ax.text(j, i, "%.1f" % A[i, j], ha="center", va="center", fontsize=8.5, color="white" if A[i, j] > 26 else "k")
ax.set_xticks(range(6)); ax.set_xticklabels(["calibrated\nSSP2-4.5", "calibrated\nSSP5-8.5", "rotation\nSSP2-4.5", "rotation\nSSP5-8.5", "strong\nSSP2-4.5", "strong\nSSP5-8.5"], fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_title("share of beach length lost by 2100 (%)", fontsize=9, loc="left")
save("s05_measure_matrix")

# s06 where the loss goes: loss probability along the beach with and without the detached breakwaters (step lines)
fig, ax = plt.subplots()
p0 = 100 * np.array(J["P"]["ssp585|calibrated|none"], float); p1 = 100 * np.array(J["P"]["ssp585|calibrated|detached|mp"], float); p2 = 100 * np.array(J["P"]["ssp585|calibrated|groynes|mp"], float)
ax.step(s / 1000, p0, where="mid", color=G, lw=1.4, label="no measure"); ax.step(s / 1000, p1, where="mid", color=R_, lw=1.2, label="detached breakwaters"); ax.step(s / 1000, p2, where="mid", color=B, lw=1.0, label="groynes 100 m")
for st in META["layouts"]["detached"]:
    ax.plot([st[1] / 1000, st[2] / 1000], [-4, -4], color=R_, lw=3, solid_capstyle="butt", clip_on=False)
ax.set_xlim(0, 3.0); ax.set_ylim(-6, 100); ax.set_xlabel("alongshore distance from Okgye port (km)"); ax.set_ylabel("probability of loss by 2100 (%)\nSSP5-8.5, calibrated"); ax.legend(loc="upper right", fontsize=8)
save("s06_loss_profile_steps")
print("done")
