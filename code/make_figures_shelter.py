"""Figures and plan-view images for the sheltering study (fig24-fig31, anim_storm_shelter.gif). Plotting only.
Reads out/shelter.npz, out/shelter.json, out/ensemble.npz and out/shelter_figdata.npz/.json
(the K_d heat map and the plan-view shoreline runs are made by cpp/bin/code_shelter_figdata)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import planview as pv
from planview import p, Y0, W0, W_CRIT, N, L, dy, yc

d = np.load("out/shelter.npz")
res = json.load(open("out/shelter.json"))
ens = np.load("out/ensemble.npz")
fd = np.load("out/shelter_figdata.npz")
fdj = json.load(open("out/shelter_figdata.json"))
t = ens["t_yr"]
HOURS_PER_YEAR = 8766.0
END = Y0 + 75.0
C = {"base": "#6c757d", "E": "#2a6f97", "EG": "#c1440e", "EG1": "#7b2d8e"}
LAB = {"base": "no sheltering", "E": "sheltered waves", "EG": "sheltered waves + gradient transport",
       "EG1": "the same, $K_2/K_1=1$"}
RC = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4),
      "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False}
summary = {}


def save(name):
    plt.savefig(f"fig/{name}.pdf")
    plt.savefig(f"fig/{name}.png")
    plt.close()


with plt.rc_context(RC):
    # Fig 24: energy factor K_d^2 along the beach against the breaker angle, storm waves (heat map)
    yy, ang, Z = fd["fig24_yy"], fd["fig24_ang"], fd["fig24_Z"]                    # ell = 300 m, Hs = 5 m
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    im = ax.pcolormesh(yy, ang, Z, cmap="YlGnBu_r", vmin=0.0, vmax=1.0, shading="nearest", rasterized=True)
    cs_ = ax.contour(yy, ang, Z, levels=[0.5, 0.7, 0.9], colors="k", linewidths=0.6)
    ax.clabel(cs_, fmt="%.1f", fontsize=7)
    ax.set_xlabel("Alongshore position $y$ (m)")
    ax.set_ylabel("Breaker angle $\\phi$ (deg)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(True)
    fig.colorbar(im, pad=0.02).set_label("Energy factor $K_d^2$")
    save("fig24_shelter_energy_factor_heatmap")

    # Fig 25: stationary mean planform with its standard deviation (lines with bands)
    y = d["y"]
    for k in ("base", "E", "EG"):
        m, s = d["prof_mean_" + k], d["prof_sd_" + k]
        plt.fill_between(y, m - s, m + s, color=C[k], alpha=0.13, lw=0)
        plt.plot(y, m, color=C[k], lw=1.5, label=LAB[k])
    plt.axhline(0.0, color="k", lw=0.6)
    plt.xlabel("Alongshore position $y$ (m)")
    plt.ylabel("Shoreline, mean $\\pm$ s.d. (m)")
    plt.xlim(0, L); plt.ylim(-12, 20)
    plt.legend(loc="upper center", fontsize=8)
    save("fig25_shelter_mean_planform")

    # Fig 26: where the first loss happens, high warming, W0 = 60 m (grouped bars over the distance from the nearer structure)
    edges = np.arange(0, 651, 50)
    xb = np.arange(edges.size - 1)
    wbar = 0.28
    for j, k in enumerate(("base", "E", "EG")):
        loc = d["loc60_high_" + k]
        dist = np.minimum(loc, N - 1 - loc) * dy + dy / 2
        h = np.histogram(dist, bins=edges)[0] / 1000.0 * 100          # per cent of all 1000 members
        plt.bar(xb + (j - 1) * wbar, h, wbar, color=C[k], label=LAB[k])
        summary[f"loc_hist_percent_{k}"] = np.round(h, 1).tolist()
    plt.xticks(xb[::2], ["%d-%d" % (edges[i], edges[i + 1]) for i in xb[::2]], fontsize=8)
    plt.xlabel("Distance of the first loss from the nearer structure (m)")
    plt.ylabel("Members (%)")
    plt.yscale("symlog", linthresh=10); plt.ylim(0, 150)
    plt.yticks([0, 5, 10, 50, 100], ["0", "5", "10", "50", "100"])
    plt.legend(loc="upper right", fontsize=8)
    save("fig26_shelter_first_loss_location_bars")

    # Fig 27: fraction of members with beach loss by 2100 (grouped bars)
    cases = ("base", "E", "EG", "EG1")
    wbar = 0.2
    for j, k in enumerate(cases):
        v = [res[k][f"frac_2100_{sk}"] * 100 for sk in ("none", "low", "high")]
        bars = plt.bar(np.arange(3) + (j - 1.5) * wbar, v, wbar, color=C[k], label=LAB[k])
        for bb, vv in zip(bars, v):
            plt.text(bb.get_x() + bb.get_width() / 2, vv + 1.5, "%.0f" % vv if vv >= 10 else "%.1f" % vv, ha="center", fontsize=6.5)
    plt.xticks(np.arange(3), ["no sea-level rise", "low warming", "high warming"])
    plt.ylabel("Members with beach loss by 2100 (%)")
    plt.ylim(0, 112)
    plt.legend(loc="upper left", fontsize=7.5)
    save("fig27_shelter_fraction_lost_bars")

    # Fig 28: first-loss distance against structure length; marker area = share lost by 2100, high warming (bubble chart)
    ells, dist, frac = [], [], []
    for k in ("EG_100", "EG_150", "EG", "EG_450", "EG_600"):
        ells.append(res[k]["ell"]); dist.append(res[k]["loc_dist_median_m_high"]); frac.append(res[k]["frac_2100_high"])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.plot([0, 700], [0, 700], color="0.6", lw=0.8, label="distance = structure length")
    sc = ax.scatter(ells, dist, s=[900 * f for f in frac], c=frac, cmap="YlOrRd", vmin=0, vmax=1, edgecolor="k", lw=0.6, zorder=3)
    for x_, y_, f_ in zip(ells, dist, frac):
        ax.annotate("%.0f %%" % (100 * f_), (x_, y_), xytext=(9, -14), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Structure length $\\ell$ (m)")
    ax.set_ylabel("Median distance of the first loss (m)")
    ax.set_xlim(0, 700); ax.set_ylim(0, 700)
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(sc, pad=0.02).set_label("Share lost by 2100, high warming")
    save("fig28_shelter_length_bubbles")
    summary["length_sweep"] = dict(ell=ells, first_loss_distance=dist, frac_high=frac)

    # Fig 29: year of first loss, high warming, W0 = 60 m (box plot: 10, 25, 50, 75, 90 %)
    fig, ax = plt.subplots()
    for i, k in enumerate(cases):
        fp = np.sort(d["fp60_high_" + k])
        q = [Y0 + t[fp[int(f * fp.size)]] if fp[int(f * fp.size)] < t.size else np.nan for f in (0.1, 0.25, 0.5, 0.75, 0.9)]
        qc = [END if np.isnan(v) else v for v in q]
        ax.plot([qc[0], qc[4]], [i, i], color=C[k], lw=1.2, zorder=1)
        for v in (q[0], q[4]):
            if not np.isnan(v):
                ax.plot([v, v], [i - 0.14, i + 0.14], color=C[k], lw=1.2)
        ax.add_patch(Rectangle((qc[1], i - 0.3), qc[3] - qc[1], 0.6, fc=C[k], ec=C[k], lw=1.2, zorder=2))
        if not np.isnan(q[2]):
            ax.plot([q[2], q[2]], [i - 0.3, i + 0.3], color="w", lw=1.6, zorder=3)
        summary[f"quantiles_high_{k}"] = [None if np.isnan(v) else round(float(v), 1) for v in q]
    ax.axvline(END, color="0.4", lw=0.8, ls=":")
    ax.text(END - 0.8, -0.55, "end of run", fontsize=7.5, color="0.3", ha="right", va="top")
    ax.set_yticks(range(len(cases))); ax.set_yticklabels([LAB[k] for k in cases], fontsize=8)
    ax.set_xlim(Y0, END + 3); ax.set_ylim(-0.7, len(cases) - 0.4); ax.invert_yaxis()
    ax.set_xlabel("Year of first beach loss (10, 25, 50, 75, 90 % of members)")
    save("fig29_shelter_first_loss_year_boxes")

# ---------------------------------------------------------------- plan views
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False})
PCASE = ("base", "E", "EG")
# one oblique storm on a straight beach, the storm of fig18, same b for the three cases (hourly shoreline)
DT, T_PRE, t_peak, t_end = (float(fd[k]) for k in ("storm_dt", "storm_t_pre", "storm_t_peak", "storm_t_end"))
storm = {k: fd["storm"][i] for i, k in enumerate(PCASE)}
ns = storm["base"].shape[0]
at = lambda hours: min(int(round(hours / DT)) - 1, ns - 1)
pv.strip([storm[k][at(t_end)] for k in PCASE], [LAB[k] + ", storm end" for k in PCASE],
         "fig30_shelter_storm_planview", "shelter_storm_end")
hrs = np.concatenate([np.arange(T_PRE - 6.0, t_end, 3.0), t_end + np.geomspace(3.0, 8766.0, 48)])


def lab_storm(k, i):
    dt_d = (hrs[i] - t_peak) / 24.0
    return LAB[PCASE[k]] + (", %+.1f d" % dt_d if abs(dt_d) < 10 else ", %+.0f d" % dt_d)


pv.gif([[storm[k][at(h)] for h in hrs] for k in PCASE], lab_storm, "anim_storm_shelter", 140)
summary["storm"] = fdj["storm"]
# the ensemble member of fig21 under the high scenario, each case with its own centred b, at the first loss of the base case
i_loss = int(fd["i_loss"])
yr_of = lambda i: Y0 + (i + 1) * p["dtf"] / HOURS_PER_YEAR
pv.strip([fd["cent_loss"][i] for i in range(len(PCASE))], [LAB[k] + ", %.1f" % yr_of(i_loss) for k in PCASE],
         "fig31_shelter_firstloss_planview", "shelter_firstloss")
summary["century"] = fdj["century"]
json.dump(summary, open("out/figures_shelter_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
