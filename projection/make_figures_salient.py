"""Figures of the measurements behind existing shore-parallel structures: fig/s07-s11 (pdf + png), one panel each."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import salient_core as sa

G, B, R_, P, Y = "#6c757d", "#2a6f97", "#c1440e", "#7b2d8e", "#d4a017"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4), "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False})
S = json.load(open("out/salient_structures.json")); J = json.load(open("out/salient_compare.json")); O = json.load(open("out/salient_obs.json")); Z = np.load("out/salient_profiles.npz")
YEARS = list(range(2017, 2027))


def save(name):
    plt.savefig(f"fig/{name}.pdf"); plt.savefig(f"fig/{name}.png"); plt.close()


# s07 straightened image of Sokcho beach in 2024 with the submerged breakwaters and the year each first shows
bid = "B027"; g = sa.geometry(bid); d = np.load(f"data/salient/{bid}_2024.npz"); tr = d["transform"]
f = lambda a: np.nanmedian(np.where(a < 0, np.nan, a / 1e4), axis=0)
sg, sn = sa.straighten(np.nan_to_num(f(d["green"].astype(float))), tr, g), sa.straighten(np.nan_to_num(f(d["nir"].astype(float))), tr, g)
wat = sn < 0.05; lo, hi = np.nanpercentile(np.where(wat, sg, np.nan), [2, 98])
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.imshow(np.where(wat, np.clip((sg - lo) / (hi - lo), 0, 1), np.nan).T, origin="lower", extent=[0, g["s"][-1] + 5, sa.P[0], sa.P[-1]], aspect="auto", cmap="gray", interpolation="nearest")
ax.set_facecolor("#e9dcc3")
first = []
for k, q in enumerate(S[bid]["st"]):
    sig = np.array(O[bid]["signal"])[:, k]; y1 = YEARS[int(np.argmax(sig >= 0.6 * np.median(sig[-4:])))]
    ax.plot([q["s1"], q["s2"]], [q["X"] + 38] * 2, color="#ffd166", lw=2); ax.text(0.5 * (q["s1"] + q["s2"]), q["X"] + 48, f"first seen {y1}", color="white", ha="center", va="bottom", fontsize=7.5)
ax.text(1090, -22, "beach", ha="right", va="center", fontsize=8, color="#5b4a2a")
ax.set_ylim(-35, 300); ax.set_xlabel("distance along the shore (m)"); ax.set_ylabel("distance seaward (m)")
save("s07_sokcho_structures_image")

# s08 Wonpyeong: change of the waterline after the detached breakwaters (bars) and the two model variants (lines)
bid = "B059"; s = Z[f"{bid}|s"]; ev = J["events"][bid]
fig, ax = plt.subplots(figsize=(5.6, 3.5))
ax.bar(s, Z[f"{bid}|obs"], width=10, color=G, alpha=0.55, lw=0, label="measured, %d-%d minus %d-%d" % (*ev["post"], *ev["pre"]))
ax.plot(s, Z[f"{bid}|calibrated|mp"], color=B, lw=1.6, label="model, sand only moved alongshore")
ax.plot(s, Z[f"{bid}|idealised|full"], color=R_, lw=1.6, label="model, sand gained from the shoreface")
for k, q in enumerate(S[bid]["st"]):
    new = k in (3, 4)
    ax.plot([q["s1"], q["s2"]], [-27, -27], color=P if new else "0.6", lw=4, solid_capstyle="butt")
ax.text(1085, -24.5, "new detached breakwaters", color=P, fontsize=7.5, ha="center"); ax.text(530, -24.5, "older submerged breakwaters", color="0.4", fontsize=7.5, ha="center")
ax.set_xlim(200, 1400)
ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-30, 52)
ax.set_xlabel("distance along the shore (m)"); ax.set_ylabel("change of the waterline (m)"); ax.legend(loc="upper left", fontsize=7.5)
save("s08_wonpyeong_change_profile")

# s09 change of the mean waterline (structure field and the 300 m next to it): measured against model and fill
fig, ax = plt.subplots(figsize=(5.4, 4.4))
rows = [(b, J["events"][b]) for b in ("B027", "B015", "B024", "B059")]
h_lo, h_hi = J["songdo"]["h_eff"], 10.0
for i, (b, r) in enumerate(rows):
    y = len(rows) + 4 - i
    m, se = r["obs"]["both"][:2]
    if r.get("fill"):
        L = r["length"]["both"]; ax.plot([r["fill"] / (L * h_hi), r["fill"] / (L * h_lo)], [y - 0.28] * 2, color=Y, lw=5, solid_capstyle="butt", label="advance expected from the reported fill" if i == 0 else None)
    ax.errorbar(m, y, xerr=se, fmt="o", color="k", ms=5, capsize=2.5, label="measured (bar: standard error)" if i == 0 else None)
    ax.plot(r["model"]["calibrated|mp"]["both"], y, "D", mfc="none", mec=B, ms=6, label="model, sand only moved alongshore" if i == 0 else None)
    ax.plot(r["model"]["idealised|full"]["both"], y, "s", mfc="none", mec=R_, ms=6, label="model, sand gained from the shoreface" if i == 0 else None)
ctr = [("B039", J["controls"]["B039"]), ("B075", J["controls"]["B075"]), ("B078", J["controls"]["B078"]), ("B109", J["controls"]["B109"])]
for i, (b, r) in enumerate(ctr):
    y = 3 - i; ax.errorbar(r["both"][0], y, xerr=r["both"][1], fmt="o", color="k", mfc="white", ms=5, capsize=2.5, label="measured, no new structure" if i == 0 else None)
ax.axvline(0, color="k", lw=0.6); ax.axhline(4, color=G, lw=0.5, ls=":")
ax.set_yticks([8, 7, 6, 5, 3, 2, 1, 0]); ax.set_yticklabels([r["name"] for _, r in rows] + [r["name"] for _, r in ctr], fontsize=8.5)
ax.set_xlabel("change of the mean waterline (m)"); ax.set_xlim(-4, 20); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.42, -0.16), ncol=2); ax.tick_params(axis="y", length=0)
ax.text(19.8, 8.45, "structures built 2019-2023", ha="right", fontsize=7.5, color=G); ax.text(19.8, 3.45, "no new structure", ha="right", fontsize=7.5, color=G)
save("s09_net_change_dots")

# s10 advance behind each structure against its length over its distance from the shore: scatter
fig, ax = plt.subplots()
A = J["advance"]
for kind, col, lab in (("sub", B, "submerged"), ("em", R_, "crest at or above the water")):
    r = [a for a in A if a["kind"] == kind]
    ax.errorbar([a["B"] / a["X"] for a in r], [a["A"] for a in r], yerr=[a["sd_years"] for a in r], fmt="o", color=col, ms=4.5, lw=0.8, capsize=0, label="measured, " + lab)
ax.plot([a["B"] / a["X"] for a in A], [a["mp"] for a in A], "x", color="k", ms=5, label="model")
ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("structure length / distance from the shore"); ax.set_ylabel("advance behind the structure (m)")
ax.legend(fontsize=7.5, loc="upper right")
save("s10_advance_scatter")

# s11 Songdo: mean waterline by year around the nourishment behind older submerged breakwaters
fig, ax = plt.subplots()
yy = np.array(YEARS[1:]); z = np.array(J["songdo"]["both"][1:], float)
ax.axvspan(2019.6, 2021.4, color=Y, alpha=0.25, lw=0); ax.text(2020.5, 21.0, "sand fill\n145,000 m$^3$", ha="center", va="bottom", fontsize=8, color="#7a5c00")
ax.plot(yy, z - z[:3].mean(), "-o", color=B, ms=4.5, lw=1.4)
ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("year"); ax.set_ylabel("mean waterline (m)\nrelative to 2018-2020"); ax.set_ylim(-6, 26)
save("s11_songdo_fill_series")
print("done")

# s12 share of length lost by 2100 at Mangsang with the earlier closures and with the closures moved towards the
# measurements: dumbbell chart (SSP2-4.5, weak and strong wave response)
M_ = json.load(open("out/struct_matched.json")); O_ = json.load(open("out/struct_mangsang.json"))
rows = [("detached breakwaters", "detached", "detached"), ("submerged breakwaters", "submerged", "submerged"), ("groynes 100 m", "groynes", "groynes"), ("groynes 200 m", "groynes200", "groynes200")]
fig, ax = plt.subplots(figsize=(5.4, 3.8))
y = 0; ticks = []
for name, lab in (("calibrated", "weak wave response"), ("idealised", "strong wave response")):
    none = 100 * M_["part1"][f"{name}|ssp245|none"]["frac_2100"]
    ax.plot([none, none], [y - 0.5, y + 3.5], color=G, lw=1.0, ls="--")
    ax.text(none + 0.15, y - 0.75, "no measure", color=G, fontsize=7.5, ha="left", va="center")
    ax.text(18.3 if name == "calibrated" else 3.7, y - 0.75, lab, fontsize=7.5, ha="right" if name == "calibrated" else "left", va="center", color="k")
    for lab2, old, new in rows:
        a = 100 * O_["part2"][f"{name}|ssp245|{old}|mp"]["frac_2100"]; b = 100 * M_["part1"][f"{name}|ssp245|{new}"]["frac_2100"]
        ax.plot([a, b], [y, y], color="0.6", lw=1.5, zorder=1)
        ax.plot(a, y, "o", mfc="white", mec=B, ms=6, zorder=2, label="closures of section 4" if y == 0 else None)
        ax.plot(b, y, "o", color=R_, ms=6, zorder=2, label="closures moved towards the measurements" if y == 0 else None)
        ticks.append((y, lab2)); y += 1
    y += 1.6
ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=8.5); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
ax.set_xlim(3.5, 18.5); ax.set_xlabel("share of beach length lost by 2100, SSP2-4.5 (%)"); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=1)
save("s12_matched_closures_dumbbell")
print("s12 done")
