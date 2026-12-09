"""Figures of the East Coast extension: fig/r01-r04 (pdf + png).
Plotting only: out/reg_ranking.csv, out/reg_summary.json, out/figdata_reg.json (beaches in the order of the ranking,
inland ones left out) and out/figdata_coast.json (merged OSM coastline) are written by cpp/bin/projection_figdata."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

G, B, R_, P = "#6c757d", "#2a6f97", "#c1440e", "#7b2d8e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4), "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False})
for fam in ("Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    try:
        matplotlib.font_manager.findfont(fam, fallback_to_default=False); plt.rcParams["font.family"] = fam; break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False
V = json.load(open("out/figdata_reg.json"))
key = "ssp245|calibrated"


def save(name):
    plt.savefig(f"fig/{name}.pdf"); plt.savefig(f"fig/{name}.png"); plt.close()


sh = np.array([v["res"][key]["share_2100"] for v in V]); lat = np.array([v["lat"] for v in V]); lon = np.array([v["lon"] for v in V])
wm = np.array([v["width_median"] for v in V]); Lb = np.array([v["length"] for v in V])
# r01 map: beaches along the coast coloured by the share of length lost by 2100
cmap = ListedColormap(["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#9d0208"]); bn = BoundaryNorm([0, 0.02, 0.10, 0.25, 0.50, 1.0], 5)
fig, ax = plt.subplots(figsize=(4.2, 7.4))
XL, YL = (128.0, 129.9), (35.1, 38.75)
if os.path.exists("out/figdata_coast.json"):
    # land of the East Coast from the OpenStreetMap coastline (natural=coastline, Overpass API, ODbL), merged into lines by
    # projection_figdata: the mainland line is closed along the west side of the frame, closed lines are islands
    parts = json.load(open("out/figdata_coast.json"))["lines"]
    main = [tuple(q) for q in parts[0]]
    if main[0][1] > main[-1][1]:
        main = main[::-1]                                                  # south end first
    land = [np.array(main + [(127.0, main[-1][1]), (127.0, main[0][1])])] + [np.array(g) for g in parts[1:] if g[0] == g[-1] and len(g) > 3]
    ax.set_facecolor("#dcebf3")
    for g in land:
        ax.fill(g[:, 0], g[:, 1], facecolor="#efeee9", edgecolor="#7d8a91", linewidth=0.4, zorder=1)
    ax.text(129.62, 37.35, "East Sea", ha="center", va="center", fontsize=10, style="italic", color="#5b7f95")
    if os.path.exists("data/naturalearth/ne_50m_land.geojson"):
        # locator inset: the Korean peninsula (Natural Earth 1:50m land, public domain) with the frame of this map
        IX, IY = (124.0, 131.0), (33.0, 43.2)
        ia = ax.inset_axes([0.655, 0.735, 0.33, 0.255]); ia.set_facecolor("#dcebf3")
        for ft in json.load(open("data/naturalearth/ne_50m_land.geojson"))["features"]:
            gm = ft["geometry"]
            for poly in (gm["coordinates"] if gm["type"] == "MultiPolygon" else [gm["coordinates"]]):
                r = np.array(poly[0])
                if r[:, 0].max() >= IX[0] and r[:, 0].min() <= IX[1] and r[:, 1].max() >= IY[0] and r[:, 1].min() <= IY[1]:
                    ia.fill(r[:, 0], r[:, 1], facecolor="#efeee9", edgecolor="#7d8a91", linewidth=0.3)
        ia.plot([XL[0], XL[1], XL[1], XL[0], XL[0]], [YL[0], YL[0], YL[1], YL[1], YL[0]], color="#c1440e", lw=1.1)
        ia.set_xlim(*IX); ia.set_ylim(*IY); ia.set_aspect(1.0 / np.cos(np.radians(38.0))); ia.set_xticks([]); ia.set_yticks([])
        for sp in ia.spines.values():
            sp.set_visible(True); sp.set_color("#3d464c"); sp.set_linewidth(0.6)
    km = 50.0 / (111.32 * np.cos(np.radians(35.3)))                        # 50 km in degrees of longitude at the bar
    ax.plot([128.08, 128.08 + km], [35.22, 35.22], color="k", lw=1.5, solid_capstyle="butt", zorder=3); ax.text(128.08 + km / 2, 35.25, "50 km", ha="center", va="bottom", fontsize=7.5)
o = np.argsort(sh)
sc = ax.scatter(lon[o], lat[o], c=sh[o], cmap=cmap, norm=bn, s=18 + 60 * np.sqrt(Lb[o] / 5000.0), edgecolor="k", linewidth=0.3, zorder=4)
cb = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.03, ticks=[0, 0.02, 0.10, 0.25, 0.50, 1.0]); cb.set_label("expected share of beach length lost by 2100 (SSP2-4.5)")
for nm, la, lo in (("Sokcho", 38.207, 128.594), ("Gangneung", 37.77, 128.92), ("Mukho", 37.55, 129.116), ("Uljin", 36.99, 129.40), ("Pohang", 36.047, 129.384), ("Ulsan", 35.50, 129.39)):
    ax.text(lo - 0.08, la, nm, ha="right", va="center", fontsize=8, color="#3d464c", zorder=5)
ax.set_aspect(1.0 / np.cos(np.radians(37.0))); ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)"); ax.set_xlim(*XL); ax.set_ylim(*YL)
save("r01_east_coast_map")

# r02 ranking: horizontal bars of the 25 most exposed beaches, with the strong-response estimate as a marker
top = V[:25][::-1]
fig, ax = plt.subplots(figsize=(5.6, 6.6))
ax.barh(range(len(top)), [100 * v["res"][key]["share_2100"] for v in top], color=B, height=0.7, label="calibrated response")
ax.plot([100 * v["res"]["ssp245|idealised"]["share_2100"] for v in top], range(len(top)), "|", color=R_, ms=9, mew=2, label="strong response")
ax.plot([100 * v["res"]["none|calibrated"]["share_2100"] for v in top], range(len(top)), "o", color="white", mec="k", ms=4, label="no sea-level rise")
ax.set_yticks(range(len(top))); ax.set_yticklabels(["%s (%.2f°N)" % (v["label"], v["lat"]) for v in top], fontsize=8)
ax.set_xlabel("expected share of beach length lost by 2100, SSP2-4.5 (%)"); ax.legend(loc="lower right", fontsize=8)
save("r02_ranking_bars")

# r03 bubble scatter: present width against the share lost
fig, ax = plt.subplots()
st = np.array([v["station"] for v in V])
for s_, col in (("sokcho", B), ("mukho", "#2a9d8f"), ("pohang", R_), ("ulsan", P), ("busan", G)):
    m = st == s_
    if m.any():
        ax.scatter(np.array([v["width_p10"] for v in V])[m], 100 * sh[m], s=10 + 50 * np.sqrt(Lb[m] / 5000.0), color=col, alpha=0.75, edgecolor="none", label=s_.capitalize())
ax.set_xlabel("present width of the narrowest tenth of the beach (m)"); ax.set_ylabel("share of length lost by 2100 (%)"); ax.legend(title="tide gauge", fontsize=8, title_fontsize=8)
save("r03_width_vs_loss")

# r04 cumulative count of beaches that have lost a tenth of their length, by scenario (step curves)
fig, ax = plt.subplots()
yrs = np.arange(2026, 2101)
for sc_, col, lab in (("ssp585", R_, "SSP5-8.5"), ("ssp245", "#d4a017", "SSP2-4.5"), ("ssp126", B, "SSP1-2.6"), ("none", G, "no sea-level rise")):
    y10 = np.array([v["res"][f"{sc_}|calibrated"]["year_10"] or 9999 for v in V])
    ax.step(yrs, [(y10 <= y).sum() for y in yrs], where="post", color=col, lw=1.6, label=lab)
ax.set_xlabel("year"); ax.set_ylabel("number of beaches (of %d) with a tenth\nof their length expected lost" % len(V)); ax.legend(loc="upper left", fontsize=8)
save("r04_cumulative_beaches")
summ = json.load(open("out/reg_summary.json"))
print(json.dumps(summ, ensure_ascii=False))
print("beaches", len(V), "| top 10:", [(v["label"], round(v["res"][key]["share_2100"], 2)) for v in V[:10]])
