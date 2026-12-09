"""Figures of the Mangsang-Okgye projection: fig/p01-p08 (pdf + png), one panel and one chart form each.
Plotting only: the numbers come from the C++ drivers (cpp/bin/projection_vuln, projection_measures, projection_figdata),
the satellite composite of p04 from the Sentinel-2 scenes of the calibration."""
import json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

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


WJ = json.load(open("out/width_mangsang.json"))
FD = np.load("out/figdata_proj.npz")
WARMING = list(FD["p02_T"])

G, B, R_, P = "#6c757d", "#2a6f97", "#c1440e", "#7b2d8e"
SC = {"ssp126": B, "ssp245": "#d4a017", "ssp585": R_}
SCN = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4), "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False})
s, W0 = np.array(WJ["s"]), np.array(WJ["width"])
V = np.zeros(W0.size, bool); V[3:W0.size - 3] = True; V &= W0 > 0        # vuln.VALID (EDGE = 3)


def save(name):
    plt.savefig(f"fig/{name}.pdf"); plt.savefig(f"fig/{name}.png"); plt.close()


# p01 sea level at Mukho: fan chart
yr = FD["p01_years"]
fig, ax = plt.subplots()
for sc in ("ssp585", "ssp245", "ssp126"):
    q = FD["p01_" + sc]
    ax.fill_between(yr, q[0], q[2], color=SC[sc], alpha=0.18, lw=0); ax.plot(yr, q[1], color=SC[sc], lw=1.6, label=SCN[sc])
ax.set_xlabel("year"); ax.set_ylabel("sea-level rise at Mukho since 2021 (m)"); ax.legend(loc="upper left", title="median and 17–83 %", title_fontsize=8, fontsize=9)
save("p01_sea_level_fan")

# p02 sea level in 2100 against the global warming level: point-range chart
fig, ax = plt.subplots()
for T_, q in zip(WARMING, FD["p02_q"]):
    ax.plot([T_, T_], [q[0], q[4]], color=G, lw=1.0); ax.plot([T_, T_], [q[1], q[3]], color=B, lw=4.0, solid_capstyle="butt"); ax.plot(T_, q[2], "o", color="white", mec=B, mew=1.5, ms=6, zorder=3)
ax.plot([], [], color=B, lw=4, label="17–83 %"); ax.plot([], [], color=G, lw=1, label="5–95 %")
ax.set_xlabel("global warming in 2081–2100 above 1850–1900 (K)"); ax.set_ylabel("sea-level rise at Mukho, 2021–2100 (m)"); ax.set_xticks(WARMING); ax.set_ylim(0, None); ax.legend(loc="upper left", fontsize=9)
save("p02_sea_level_vs_warming")

# p03 present width along the beach: area chart
fig, ax = plt.subplots()
ax.fill_between(s[V] / 1000, 0, W0[V], step="mid", color="#e9c46a", lw=0); ax.step(s[V] / 1000, W0[V], where="mid", color="#8d6e1f", lw=0.9)
ax.axhline(5, color=R_, lw=0.8, ls="--"); ax.text(5.6, 8, "loss criterion 5 m", color=R_, fontsize=8, ha="right")
ax.set_xlabel("alongshore distance from Okgye port (km)"); ax.set_ylabel("present dry-beach width (m)"); ax.set_ylim(0, None)
save("p03_width_profile")

# p04 plan-view vulnerability map: probability of loss by 2100 on the satellite composite
Gc, Nc, Sc_, tr, n = composite()
Wj = WJ
xw, yw = np.array(Wj["x_wl"])[V], np.array(Wj["y_wl"])[V]
Pm = FD["p04_P"]
fig, ax = plt.subplots(figsize=(6.2, 6.4))
ext = [tr[2], tr[2] + tr[0] * Gc.shape[1], tr[5] + tr[4] * Gc.shape[0], tr[5]]
ax.imshow(np.clip(np.dstack([Gc, Gc, Gc]) / 0.35, 0, 1) * 0.85 + 0.1, extent=ext)
cmap = ListedColormap(["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#9d0208"]); bn = BoundaryNorm([0, 0.01, 0.1, 0.33, 0.66, 1.0], 5)
sc_ = ax.scatter(xw, yw, c=Pm, cmap=cmap, norm=bn, s=16, edgecolor="none", zorder=3)
cb = fig.colorbar(sc_, ax=ax, shrink=0.6, pad=0.02, ticks=[0, 0.01, 0.1, 0.33, 0.66, 1.0]); cb.set_label("probability of loss by 2100, SSP2-4.5")
ax.set_xlim(xw.min() - 500, xw.max() + 900); ax.set_ylim(yw.min() - 500, yw.max() + 500); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(False)
ax.plot([xw.max() - 400, xw.max() + 600], [yw.min() - 300] * 2, color="white", lw=2); ax.text(xw.max() + 100, yw.min() - 230, "1 km", color="white", ha="center", fontsize=8)
ax.text(xw.min() + 150, yw.max() + 250, "Okgye port", color="white", fontsize=8); ax.text(xw.max() + 150, yw.min() + 150, "Daejin", color="white", fontsize=8)
save("p04_vulnerability_map")

# p05 space-time heat map of the cumulative loss probability (SSP5-8.5)
Pf = FD["p05_P"]
fig, ax = plt.subplots()
im = ax.pcolormesh(FD["years"], s[V] / 1000, Pf.T, cmap="magma_r", vmin=0, vmax=1, shading="nearest")
fig.colorbar(im, ax=ax, label="cumulative probability of loss (SSP5-8.5)")
ax.set_xlabel("year"); ax.set_ylabel("alongshore distance from Okgye port (km)")
save("p05_loss_probability_heatmap")

# p06 share of the beach length lost by 2100 against the warming level: grouped bars for the three parameter sets
fig, ax = plt.subplots()
Ts = WARMING; wbar = 0.26; p06 = json.load(open("out/figures_proj.json"))["p06"]
for j, (name, col, lab) in enumerate((("calibrated", B, "calibrated"), ("rotation", P, "rotation-matched"), ("idealised", R_, "idealised (strong response)"))):
    v = p06[name]
    ax.bar(np.arange(len(Ts)) + (j - 1) * wbar, v, wbar * 0.94, color=col, label=lab)
ax.set_xticks(np.arange(len(Ts))); ax.set_xticklabels(["%.1f" % t for t in Ts]); ax.set_xlabel("global warming in 2081–2100 above 1850–1900 (K)"); ax.set_ylabel("share of beach length lost by 2100 (%)"); ax.legend(loc="upper left", fontsize=8, title="wave-response parameters", title_fontsize=8)
save("p06_loss_vs_warming")

# p07 one factor at a time: tornado chart
J = json.load(open("out/vuln_mangsang.json"))["one_at_a_time"]; base = 100 * J["baseline"]["frac_2100"]
groups = [("emission pathway", "scenario ssp126", "scenario ssp585", "SSP1-2.6", "SSP5-8.5"), ("sea-level quantile", "sea-level quantile 17 %", "sea-level quantile 83 %", "17 %", "83 %"),
          ("Bruun factor", "Bruun factor 40", "Bruun factor 80", "40", "80"), ("measured width", "width +10 m (measurement)", "width -10 m (measurement)", "+10 m", "−10 m"),
          ("wave response", "no wave variability", "parameters idealised", "none", "idealised")]
groups.sort(key=lambda g: (100 * J[g[2]]["frac_2100"] - 100 * J[g[1]]["frac_2100"]))
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for k, (lab, lo, hi, tlo, thi) in enumerate(groups):
    a, b_ = 100 * J[lo]["frac_2100"], 100 * J[hi]["frac_2100"]
    ax.barh(k, a - base, left=base, color=B, height=0.6); ax.barh(k, b_ - base, left=base, color=R_, height=0.6)
    ax.text(a - 0.4, k, tlo, ha="right", va="center", fontsize=8, color=B); ax.text(b_ + 0.4, k, thi, ha="left", va="center", fontsize=8, color=R_)
ax.axvline(base, color="k", lw=0.8); ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups]); ax.set_xlim(-6, 30)
ax.set_xlabel("share of beach length lost by 2100 (%)\n(baseline: SSP2-4.5, Bruun factor 60, calibrated)")
save("p07_tornado")

# p08 measures: dot plot
M = json.load(open("out/measures_mangsang.json"))
rows = [("no measure", "no measure"), ("whole beach +10 m in 2030", "nourish whole beach +10 m, once"), ("whole beach +30 m in 2030", "nourish whole beach +30 m, once"), ("NW stretch +20 m once", "nourish NW 1.85 km +20 m, once"),
        ("NW stretch +20 m every 10 yr", "nourish NW 1.85 km +20 m, every 10 yr"), ("setback to 60 m", "setback to a 60 m width"), ("setback to 80 m", "setback to an 80 m width"), ("no sea-level rise", "reference: no sea-level rise")]
fig, ax = plt.subplots(figsize=(5.8, 3.4))
for k, (key, lab) in enumerate(rows[::-1]):
    a, b_ = 100 * M["calibrated|ssp245"][key]["frac_2100"], 100 * M["calibrated|ssp585"][key]["frac_2100"]
    ax.plot([a, b_], [k, k], color="#ced4da", lw=2, zorder=1); ax.plot(a, k, "o", color=SC["ssp245"], ms=7, zorder=2); ax.plot(b_, k, "o", color=SC["ssp585"], ms=7, zorder=2)
ax.plot([], [], "o", color=SC["ssp245"], label="SSP2-4.5"); ax.plot([], [], "o", color=SC["ssp585"], label="SSP5-8.5")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows[::-1]], fontsize=8.5); ax.set_xlabel("share of beach length lost by 2100 (%)"); ax.legend(loc="lower right", fontsize=8); ax.set_xlim(-1, None)
save("p08_measures_dotplot")
print("done", p06)
