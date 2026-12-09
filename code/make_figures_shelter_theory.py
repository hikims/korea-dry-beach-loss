"""Figures for the sheltered first-passage theory (fig32-fig39). Plotting only.
Reads out/shelter.npz, out/shelter.json, out/shelter_theory.npz, out/shelter_theory.json, out/shelter_theory_diag.json
and out/shelter_theory_modes.npz (generalised modes of the EG case), all written by the C++ drivers."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

meta = json.load(open("out/params.json"))
p, W_MAIN, YEAR0 = meta["params"], meta["W_MAIN"], meta["YEAR0"]
sim = np.load("out/shelter.npz")
sh = json.load(open("out/shelter.json"))
th = np.load("out/shelter_theory.npz")
res = json.load(open("out/shelter_theory.json"))
dg = json.load(open("out/shelter_theory_diag.json"))
N, L = p["N"], p["L"]
dy = L / N
yc = (np.arange(N) + 0.5) * dy
widths = th["widths"]
CASES = [str(c) for c in th["cases"]]
C = {"base": "#6c757d", "E": "#2a6f97", "EG": "#c1440e", "EG_600": "#7b2d8e"}
NAME = {"base": "no sheltering", "E": "sheltered waves", "EG": "sheltered waves + gradient transport",
        "EG1": "gradient transport, $K_2/K_1=1$", "EG_smooth": "smoothed diffraction law",
        "EG_100": "structure 100 m", "EG_150": "structure 150 m", "EG_450": "structure 450 m", "EG_600": "structure 600 m"}
RC = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4),
      "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False}
summary = {}


def save(name):
    plt.savefig(f"fig/{name}.pdf")
    plt.savefig(f"fig/{name}.png")
    plt.close()


with plt.rc_context(RC):
    # Fig 32: generalised alongshore modes of the sheltered beach (heat map, one row per mode)
    c = sh["EG"]
    md = np.load("out/shelter_theory_modes.npz")
    nshow = 12
    V = md["V_EG"][:, :nshow].copy()
    V *= np.sign(V[0])[None, :]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    im = ax.imshow(V.T * np.sqrt(N), aspect="auto", cmap="RdBu_r", vmin=-2.6, vmax=2.6, extent=[0, L, nshow - 0.5, -0.5])
    ax.set_xlabel("alongshore position $y$ (m)"); ax.set_ylabel("mode number $k$")
    ax.set_yticks(range(0, nshow, 2))
    for xs in (c["ell"], L - c["ell"]):
        ax.axvline(xs, color="k", lw=0.6, ls=":")
    plt.colorbar(im, ax=ax, label="mode shape $\\sqrt{N}\\,v_k(y)$", pad=0.02)
    save("fig32_shelter_modes")
    cosm = np.cos(np.outer(yc, np.arange(nshow)) * np.pi / L)
    cosm /= np.linalg.norm(cosm, axis=0)
    summary["mode_overlap_with_cosine"] = [float(abs(V[:, k] @ cosm[:, k])) for k in range(nshow)]
    summary["mode_decay_ratio_to_cosine"] = [float(md["lam_EG"][k] / ((k * np.pi / L) ** 2)) for k in range(1, nshow)]

    # Fig 33: single storms, theory against the PDE (parity scatter of the most landward displacement)
    r = th["storm_rows"]
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for i, nm in enumerate(("base", "E", "EG")):
        q = r[r[:, 0] == i]
        big = np.abs(q[:, 3]) > 5.0
        ax.scatter(-q[~big, 4], -q[~big, 5], s=16, color=C[nm], alpha=0.8, lw=0, label=NAME[nm])
        ax.scatter(-q[big, 4], -q[big, 5], s=20, facecolors="none", edgecolors=C[nm], lw=0.9)
        summary[f"storm_{nm}_rel_err_max"] = float(np.abs(q[:, 5] / q[:, 4] - 1).max())
        summary[f"storm_{nm}_rel_err_median"] = float(np.median(np.abs(q[:, 5] / q[:, 4] - 1)))
        summary[f"storm_{nm}_bias_m_mean"] = float((q[:, 5] - q[:, 4]).mean())
        summary[f"storm_{nm}_abs_err_max_m"] = float(np.abs(q[:, 5] - q[:, 4]).max())
        summary[f"storm_{nm}_accretion_abs_err_max_m"] = float(np.abs(q[:, 10] - q[:, 9]).max())
        summary[f"storm_{nm}_accretion_rel_err_max_over_10m"] = float(np.abs(q[q[:, 9] > 10, 10] / q[q[:, 9] > 10, 9] - 1).max()) if (q[:, 9] > 10).any() else None
        dist = lambda y: np.minimum(y, L - y)
        qq = q[(q[:, 3] != 0.0) | (i > 0)]
        e = np.abs(dist(qq[:, 6]) - dist(qq[:, 7]))
        summary[f"storm_{nm}_location_err_median_m"] = float(np.median(e))
        summary[f"storm_{nm}_location_within_50m_share"] = float((e <= 50).mean())
    lim = [0, 125]
    ax.plot(lim, lim, color="k", lw=0.7)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("largest retreat after one storm, PDE (m)"); ax.set_ylabel("storm map of the theory (m)")
    ax.scatter([], [], s=20, facecolors="none", edgecolors="k", lw=0.9, label="storm direction beyond 5°")
    ax.legend(fontsize=8, loc="upper left")
    save("fig33_shelter_storm_parity")

    # Fig 34: stationary shoreline, theory band against simulation points (error-bar plot)
    fig, ax = plt.subplots()
    m_t, s_t = th["prof_mean_EG"], th["prof_sd_EG"]
    ax.fill_between(yc, m_t - s_t, m_t + s_t, color=C["EG"], alpha=0.18, lw=0, label="theory, mean ± 1 s.d.")
    ax.plot(yc, m_t, color=C["EG"], lw=1.4)
    ax.errorbar(yc[::2], sim["prof_mean_EG"][::2], yerr=sim["prof_sd_EG"][::2], fmt="o", ms=3.2, color="k", lw=0.8, capsize=2,
                label="simulation, mean ± 1 s.d.")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("alongshore position $y$ (m)"); ax.set_ylabel("shoreline position (m)")
    ax.set_ylim(-9, 19)
    ax.legend(fontsize=8, loc="upper center")
    save("fig34_shelter_profile_theory")
    for nm in CASES:
        summary[f"profile_{nm}_mean_max_diff_m"] = res[nm]["prof_mean_max_diff_m"]
        summary[f"profile_{nm}_sd_max_diff_m"] = res[nm]["prof_sd_max_diff_m"]

    # Fig 35: fraction of members with first loss by 2100, simulation against theory (dumbbell chart)
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    order = ["base", "E", "EG_100", "EG_150", "EG", "EG_smooth", "EG1", "EG_450", "EG_600"]
    for i, nm in enumerate(order):
        for sk, col, off in (("low", "#2a6f97", 0.16), ("high", "#c1440e", -0.16)):
            s_, c_, r_ = (res[nm][f"frac_2100_{sk}_{k}"] * 100 for k in ("sim", "clump", "raw"))
            y = len(order) - 1 - i + off
            ax.plot([s_, c_], [y, y], color=col, lw=1.2, alpha=0.6)
            ax.plot(s_, y, "o", ms=6, color=col)
            ax.plot(c_, y, "D", ms=5, mfc="white", mec=col, mew=1.3)
            ax.plot(r_, y, "|", ms=8, color=col, mew=1.2)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[n] for n in order[::-1]], fontsize=8)
    ax.set_xlabel("members with first loss by 2100 (%)"); ax.set_xlim(-2, 102)
    h = [plt.Line2D([], [], marker="o", ls="", color="0.3", ms=6, label="simulation"),
         plt.Line2D([], [], marker="D", ls="", mfc="white", mec="0.3", mew=1.3, ms=5, label="theory"),
         plt.Line2D([], [], marker="|", ls="", color="0.3", ms=8, mew=1.2, label="theory without clump correction"),
         plt.Line2D([], [], color="#c1440e", lw=2, label="high scenario"), plt.Line2D([], [], color="#2a6f97", lw=2, label="low scenario")]
    ax.legend(handles=h, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.32, 1.01), ncol=3, columnspacing=1.2, handletextpad=0.5)
    save("fig35_shelter_fraction_dumbbell")
    d_c = np.array([res[n][f"frac_2100_{sk}_clump"] - res[n][f"frac_2100_{sk}_sim"] for n in CASES for sk in ("none", "low", "high")])
    d_r = np.array([res[n][f"frac_2100_{sk}_raw"] - res[n][f"frac_2100_{sk}_sim"] for n in CASES for sk in ("none", "low", "high")])
    summary["frac_2100_theory_minus_sim_mean"] = float(d_c.mean()); summary["frac_2100_theory_minus_sim_min"] = float(d_c.min())
    summary["frac_2100_theory_minus_sim_max"] = float(d_c.max()); summary["frac_2100_theory_minus_sim_rms"] = float(np.sqrt((d_c ** 2).mean()))
    summary["frac_2100_raw_minus_sim_mean"] = float(d_r.mean()); summary["frac_2100_raw_minus_sim_min"] = float(d_r.min())
    summary["frac_2100_raw_minus_sim_max"] = float(d_r.max()); summary["frac_2100_raw_minus_sim_rms"] = float(np.sqrt((d_r ** 2).mean()))

    # Fig 36: where the first loss occurs, theory against simulation (mirrored histogram)
    fig, ax = plt.subplots()
    loc = sim["loc60_high_EG"].astype(int)
    hs = np.bincount(loc, minlength=N) / loc.size
    ht = th["locdist_high_EG"] / th["locdist_high_EG"].sum()
    ax.bar(yc, hs * 100, width=dy * 0.9, color="0.35", label="simulation (%d members)" % loc.size)
    ax.bar(yc, -ht * 100, width=dy * 0.9, color=C["EG"], label="theory")
    ax.axhline(0, color="k", lw=0.6)
    for xs in (c["ell"], L - c["ell"]):
        ax.axvline(xs, color="k", lw=0.6, ls=":")
    ax.set_xlabel("alongshore position of the first loss (m)"); ax.set_ylabel("share of first losses (%)")
    ax.set_yticks([-30, -20, -10, 0, 10, 20, 30]); ax.set_yticklabels([30, 20, 10, 0, 10, 20, 30])
    ax.legend(fontsize=8, loc="upper right")
    save("fig36_shelter_location_theory")
    summary["location_EG_high_tv_distance"] = float(0.5 * np.abs(hs - ht).sum())
    fold = lambda h: h[: N // 2] + h[::-1][: N // 2]
    summary["location_EG_high_tv_distance_folded"] = float(0.5 * np.abs(fold(hs) - fold(ht)).sum())
    for nm in CASES:
        for sk in ("low", "high"):
            summary[f"loc_median_m_{nm}_{sk}_sim_theory"] = [res[nm].get(f"loc_dist_median_m_{sk}_sim"), res[nm].get(f"loc_dist_median_m_{sk}_theory")]

    # Fig 37: what is active when the simulated shoreline crosses a level (stacked bars)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    bars = np.array(dg["bars"])
    cs_ = ("base", "E", "EG")
    wd = 0.26
    for i, nm in enumerate(cs_):
        a0, a1, a2 = (np.array(dg[nm][k]) * 100 for k in ("share_no_storm", "share_one_storm", "share_two_or_more"))
        x = np.arange(bars.size) + (i - 1) * wd
        ax.bar(x, a1, wd * 0.92, color=C[nm], alpha=0.35)
        ax.bar(x, a2, wd * 0.92, bottom=a1, color=C[nm], alpha=0.75)
        ax.bar(x, a0, wd * 0.92, bottom=a1 + a2, color="white", edgecolor=C[nm], hatch="////", lw=0.6)
    ax.set_xticks(range(bars.size)); ax.set_xticklabels(["%g" % b for b in bars])
    ax.set_xlabel("retreat level (m)"); ax.set_ylabel("share of down-crossings (%)"); ax.set_ylim(0, 100)
    h = [plt.Rectangle((0, 0), 1, 1, color="0.4", alpha=0.35, label="one storm active"),
         plt.Rectangle((0, 0), 1, 1, color="0.4", alpha=0.75, label="two or more storms active"),
         plt.Rectangle((0, 0), 1, 1, fc="white", ec="0.4", hatch="////", label="no storm active")]
    h += [plt.Line2D([], [], color=C[nm], lw=3, label=NAME[nm]) for nm in cs_]
    ax.legend(handles=h, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    save("fig37_shelter_crossing_types")

    # Fig 38: stationary first-passage rate, theory over simulation (lollipop chart on a log axis)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    cs4 = ("base", "E", "EG", "EG_600")
    for i, nm in enumerate(cs4):
        fh = np.array(dg[nm]["first_hits"]); ok = fh >= 30
        ratio = np.array(dg[nm]["ratio_first_passage"])
        x = np.arange(bars.size)[ok] + (i - 1.5) * 0.19
        se = ratio[ok] / np.sqrt(fh[ok])
        ax.vlines(x, 1.0, ratio[ok], color=C[nm], lw=1.4)
        ax.errorbar(x, ratio[ok], yerr=se, fmt="o", ms=5, color=C[nm], lw=0.8, capsize=2, label=NAME[nm])
        summary[f"fp_rate_ratio_{nm}"] = [float(v) if o else None for v, o in zip(ratio, ok)]
        summary[f"rate_ratio_{nm}"] = [float(v) for v in dg[nm]["ratio_rate"]]
    ax.axhline(1.0, color="k", lw=0.7)
    ax.set_yscale("log"); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0, 1.2]); ax.set_yticklabels(["0.6", "0.7", "0.8", "0.9", "1", "1.2"])
    ax.minorticks_off(); ax.set_ylim(0.55, 1.35)
    ax.set_xticks(range(bars.size)); ax.set_xticklabels(["%g" % b for b in bars])
    ax.set_xlabel("retreat level (m)"); ax.set_ylabel("first-passage rate, theory / simulation")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    save("fig38_shelter_rate_ratio")

    # Fig 39: quartiles of the first-loss year at W0 = 60 m, theory against simulation (parity scatter with ranges)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    dq = []
    for nm in CASES:
        for sk, mk in (("low", "s"), ("high", "o")):
            for q, al in (("q25", 0.45), ("q50", 1.0), ("q75", 0.45)):
                a, b_ = res[nm][f"{q}_{sk}_sim"], res[nm][f"{q}_{sk}_clump"]
                if a is not None and b_ is not None:
                    ax.plot(a, b_, mk, ms=5 if q == "q50" else 4, color=C.get(nm, "#b08900"), alpha=al, mec="none")
                    dq.append(b_ - a)
    lim = [2050, 2102]
    ax.plot(lim, lim, color="k", lw=0.7)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("first-loss year, simulation"); ax.set_ylabel("first-loss year, theory")
    h = [plt.Line2D([], [], marker="o", ls="", color="0.3", ms=5, label="high scenario"),
         plt.Line2D([], [], marker="s", ls="", color="0.3", ms=5, label="low scenario"),
         plt.Line2D([], [], marker="o", ls="", color="0.3", ms=5, alpha=0.45, label="quartiles (pale), median (solid)")]
    h += [plt.Line2D([], [], marker="o", ls="", color=C[n], ms=5, label=NAME[n]) for n in ("base", "E", "EG")]
    h += [plt.Line2D([], [], marker="o", ls="", color="#b08900", ms=5, label="other sheltered cases")]
    ax.legend(handles=h, fontsize=7, loc="upper left")
    save("fig39_shelter_year_parity")
    dq = np.array(dq)
    summary["year_quantiles_n"] = int(dq.size)
    summary["year_theory_minus_sim_mean"] = float(dq.mean()); summary["year_theory_minus_sim_max"] = float(dq.max())
    summary["year_theory_minus_sim_min"] = float(dq.min()); summary["year_theory_minus_sim_rms"] = float(np.sqrt((dq ** 2).mean()))

json.dump(summary, open("out/figures_shelter_theory_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
