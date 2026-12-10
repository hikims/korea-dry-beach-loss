"""Figures 1-7 of the manuscript (EPS and PDF in paper/figures), drawn at printed size with the fonts of the paper.

Plotting only: every number comes from the saved outputs of the C++ drivers (projection/out, calibration/out_mangsang);
the Sentinel-2 composite of Fig. 1b is the median of the clear scenes in calibration/data/s2_mangsang.
Figure numbers used in the text are written to figures/figure_numbers.json.

    cd paper && python make_paper_figures.py [1 2 ...]
"""
import glob
import json
import os
import sys

import numpy as np

from figstyle import plt, save, TEXTWIDTH_IN

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PRJ, CAL = os.path.join(ROOT, "projection"), os.path.join(ROOT, "calibration")
OUTP, OUTC = os.path.join(PRJ, "out"), os.path.join(CAL, "out_mangsang")

# palette (opaque colours only: the EPS has no transparency)
GREY, BLUE, RED, PURPLE, GOLD, TEAL = "#6c757d", "#2a6f97", "#c1440e", "#7b2d8e", "#d4a017", "#2a9d8f"
LIGHT = "#ced4da"
SC = {"ssp126": BLUE, "ssp245": GOLD, "ssp585": RED}
SCN = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}
NUM = {}


def jload(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, r"\textbf{(%s)}" % s, transform=ax.transAxes, ha="right", va="bottom")


def mangsang_width():
    WJ = jload(OUTP, "width_mangsang.json")
    s, W0 = np.array(WJ["s"]), np.array(WJ["width"])
    V = np.zeros(W0.size, bool)
    V[3:W0.size - 3] = True
    V &= W0 > 0                                    # vuln.VALID (EDGE = 3)
    return WJ, s, W0, V


def composite(maxcloud=5.0, maxn=40):
    """Median Sentinel-2 green and NIR composite of the clear scenes at Mangsang (as projection/beach_width.composite)."""
    files = sorted(glob.glob(os.path.join(CAL, "data", "s2_mangsang", "*.npz")))
    sel = [f for f in files if float(np.load(f, allow_pickle=True)["cloud"]) <= maxcloud]
    sel = sel[:: max(1, len(sel) // maxn)]
    G, N, tr = [], [], None
    for f in sel:
        z = np.load(f, allow_pickle=True)
        if np.isin(z["SCL"], (3, 8, 9, 10)).mean() > 0.01 or (z["B03"] == 0).any():
            continue
        off = float(z["boa_offset"])
        G.append((z["B03"].astype(float) - off) / 1e4)
        N.append((z["B08"].astype(float) - off) / 1e4)
        tr = z["transform"]
    return np.median(G, axis=0), np.median(N, axis=0), tr, len(G)


# ------------------------------------------------------------------------------------------------- Fig. 1 study area
def fig1():
    V = jload(OUTP, "figdata_reg.json")
    coast = jload(OUTP, "figdata_coast.json")["lines"]
    WJ, s, W0, Vm = mangsang_width()
    gauges = (("Sokcho", 38.207, 128.594), ("Mukho", 37.550, 129.116), ("Pohang", 36.047, 129.384),
              ("Ulsan", 35.501, 129.387), ("Busan", 35.096, 129.035))
    era5 = sorted(tuple(float(v) for v in os.path.basename(f)[5:-4].split("_"))
                  for f in glob.glob(os.path.join(PRJ, "data", "waves", "era5_*.csv")))

    fig = plt.figure(figsize=(TEXTWIDTH_IN - 0.19, 4.6))
    ax = fig.add_axes([0.0, 0.13, 0.40, 0.87])
    XL, YL = (128.2, 129.9), (35.05, 38.7)
    main = [tuple(q) for q in coast[0]]
    if main[0][1] > main[-1][1]:
        main = main[::-1]
    land = [np.array(main + [(127.0, main[-1][1]), (127.0, main[0][1])])] + \
        [np.array(g) for g in coast[1:] if g[0] == g[-1] and len(g) > 3]
    ax.set_facecolor("#dcebf3")
    for g in land:
        ax.fill(g[:, 0], g[:, 1], facecolor="#efeee9", edgecolor="#7d8a91", linewidth=0.4, zorder=1)
    lat, lon = np.array([v["lat"] for v in V]), np.array([v["lon"] for v in V])
    ax.plot(lon, lat, "o", ms=2.6, mfc=GOLD, mec="k", mew=0.3, zorder=4, label="beaches (98)")
    ax.plot([g[2] for g in gauges], [g[1] for g in gauges], "^", ms=5.5, mfc=RED, mec="k", mew=0.4, zorder=5,
            label="tide gauges")
    ax.plot([e[1] for e in era5], [e[0] for e in era5], "s", ms=4.0, mfc=BLUE, mec="k", mew=0.4, zorder=5,
            label="ERA5 points")
    for nm, la, lo in gauges:
        if nm == "Busan":
            ax.text(lo + 0.08, la + 0.02, nm, ha="left", va="center", fontsize=7.5, zorder=6)
        else:
            ax.text(lo - 0.07, la, nm, ha="right", va="center", fontsize=7.5, zorder=6)
    ax.annotate("Mangsang--\nOkgye", xy=(129.07, 37.61), xytext=(128.25, 37.80), fontsize=7.5, ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="k"), zorder=6)
    km = 50.0 / (111.32 * np.cos(np.radians(35.3)))
    ax.plot([128.3, 128.3 + km], [35.2, 35.2], color="k", lw=1.4, solid_capstyle="butt", zorder=6)
    ax.text(128.3 + km / 2, 35.24, "50 km", ha="center", va="bottom", fontsize=7.5)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(1.0 / np.cos(np.radians(37.0)))
    ax.set_xticks([128.5, 129.0, 129.5]); ax.set_xticklabels([r"128.5$^\circ$E", r"129$^\circ$E", r"129.5$^\circ$E"])
    ax.set_yticks([35.5, 36.5, 37.5, 38.5]); ax.set_yticklabels([r"%.1f$^\circ$N" % y for y in (35.5, 36.5, 37.5, 38.5)])
    ax.tick_params(labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=1, fontsize=7, handletextpad=0.3, borderaxespad=0.0)
    label(ax, "a", x=0.0)

    # (b) Mangsang: composite with the waterline coloured by the present width
    G, N, tr, n_sc = composite()
    xw, yw = np.array(WJ["x_wl"])[Vm], np.array(WJ["y_wl"])[Vm]
    bx = fig.add_axes([0.44, 0.16, 0.56, 0.80])
    ext = [tr[2], tr[2] + tr[0] * G.shape[1], tr[5] + tr[4] * G.shape[0], tr[5]]
    img = np.clip(N / 0.32, 0, 1) * 0.75 + 0.15
    bx.imshow(img, extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(["#9d0208", "#e76f51", "#f4a261", "#e9c46a", "#2a9d8f"])
    bn = BoundaryNorm([20, 40, 60, 80, 100, 160], 5)
    sc = bx.scatter(xw, yw, c=W0[Vm], cmap=cmap, norm=bn, s=7, edgecolor="none", zorder=3)
    bx.set_xlim(xw.min() - 300, xw.max() + 1300); bx.set_ylim(yw.min() - 400, yw.max() + 500)
    bx.set_xticks([]); bx.set_yticks([])
    for sp in bx.spines.values():
        sp.set_visible(False)
    x0, y0 = xw.max() + 100, yw.max() + 150
    bx.plot([x0, x0 + 1000], [y0, y0], color="white", lw=1.8, solid_capstyle="butt")
    bx.text(x0 + 500, y0 + 60, "1 km", color="white", ha="center", va="bottom", fontsize=7.5)
    bx.text(xw[0] + 200, yw[0] + 200, "Okgye harbour", color="white", ha="left", va="bottom", fontsize=7.5)
    bx.text(xw[-1] + 350, yw[-1] + 420, "Daejin harbour", color="white", ha="center", va="bottom", fontsize=7.5)
    cax = fig.add_axes([0.56, 0.085, 0.32, 0.022])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[20, 40, 60, 80, 100, 160])
    cb.set_label("present dry-beach width $W_0$ (m)", fontsize=8); cb.ax.tick_params(labelsize=7.5)
    label(bx, "b", x=0.0)
    NUM["fig1"] = dict(n_beaches=len(V), n_scenes_composite=n_sc, width_median=float(np.median(W0[Vm])),
                       width_min=float(W0[Vm].min()), n_transects=int(Vm.sum()))
    save(fig, "fig1_map", check=False)


# ------------------------------------------------------------------------------------------- Fig. 2 calibration test
def fig2():
    fd = np.load(os.path.join(OUTC, "figdata.npz"))
    pl = jload(OUTC, "placebo.json"); cb = jload(OUTC, "calibration_base.json")
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 4.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    ty, Ro = fd["ty"], fd["Ro"]; ok = np.isfinite(Ro)
    TB = float(fd["T_BOUND"])
    ax.axvspan(TB, 2026.1, color="#eef1f4", lw=0, zorder=0)
    ax.plot(ty[ok], Ro[ok], ".", color="#a9b1b8", ms=2.5, zorder=1, label="Sentinel-2 scenes")
    ax.plot(fd["m07_quarters"] + 0.125, fd["m07_quarter_mean"], "o-", color=BLUE, ms=2.8, lw=0.9, zorder=2,
            label="observed, quarterly mean")
    ax.plot(fd["m07_tfy"], fd["m07_rot_model"], color=RED, lw=1.1, zorder=3, label="model, calibrated")
    ax.axhline(0, color="k", lw=0.4)
    ax.text(TB + 0.08, 23, "blind period", fontsize=8, va="top", color=GREY)
    ax.set_xlim(2016.9, 2026.1); ax.set_ylim(-28, 28)
    ax.set_xlabel("year"); ax.set_ylabel("rotation (m)")
    ax.legend(ncol=3, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5)
    label(ax, "a", x=-0.07)

    bx = fig.add_subplot(gs[1, 0])
    v = np.array([pl["shifts"][k]["val"]["r_rot"] for k in pl["shifts"]])
    bx.hist(v, bins=np.arange(-0.6, 0.61, 0.1), color="#c9ccd1", edgecolor="white", linewidth=0.6)
    rt = pl["true"]["val"]["r_rot"]
    bx.axvline(rt, color=RED, lw=1.6)
    bx.text(rt - 0.03, bx.get_ylim()[1] * 0.99, "actual\nwaves", color=RED, fontsize=7.5, va="top", ha="right")
    bx.set_xlabel("blind-period correlation of rotation"); bx.set_ylabel("number of wave shifts")
    label(bx, "b", x=-0.24)

    cx = fig.add_subplot(gs[1, 1])
    ks = pl["kappa_scan"]; K = np.array([k["K"] for k in ks])
    cx.axvspan(0.2, 0.39, color="#eef1f4", lw=0, zorder=0)
    cx.plot(K, [k["cal_rmse_rot"] for k in ks], "o-", color=BLUE, ms=3, lw=1.0, label="calibration")
    cx.plot(K, [k["val_rmse_rot"] for k in ks], "s-", color=RED, ms=3, lw=1.0, label="blind")
    cx.set_xscale("log"); cx.set_ylim(0, 20)
    cx.text(0.28, 1.0, "usual $K$", ha="center", va="bottom", fontsize=7, color=GREY, rotation=90)
    cx.set_xlabel("transport coefficient $K$"); cx.set_ylabel("rotation RMSE (m)")
    cx.legend(loc="upper left", fontsize=7.5)
    label(cx, "c", x=-0.24)
    NUM["fig2"] = dict(r_rot_true=rt, r_rot_placebo_median=float(np.median(v)), r_rot_placebo_max=float(v.max()),
                       n_shifts=int(v.size), val_rmse_rot_model=cb["model_val"]["rmse_rot"],
                       val_rmse_rot_setup=cb["setup_val"]["rmse_rot"])
    save(fig, "fig2_calibration")


# --------------------------------------------------------------------------------------- Fig. 3 Mangsang projection
def fig3():
    FD = np.load(os.path.join(OUTP, "figdata_proj.npz"))
    p06 = jload(OUTP, "figures_proj.json")["p06"]
    WJ, s, W0, V = mangsang_width()
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 5.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.55, 0.85], hspace=0.5, wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    yr = FD["p01_years"]
    for sc in ("ssp585", "ssp245", "ssp126"):
        q = FD["p01_" + sc]
        ax.plot(yr, q[0], color=SC[sc], lw=0.6, ls=":"); ax.plot(yr, q[2], color=SC[sc], lw=0.6, ls=":")
        ax.plot(yr, q[1], color=SC[sc], lw=1.4, label=SCN[sc])
    ax.set_xlabel("year"); ax.set_ylabel("sea-level rise since 2021 (m)")
    ax.set_xlim(2021, 2100); ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=7.5, handlelength=1.4)
    label(ax, "a", x=-0.36)

    bx = fig.add_subplot(gs[0, 1])
    T = list(FD["p02_T"]); w = 0.27
    for j, (name, col, lab) in enumerate((("calibrated", BLUE, "calibrated"), ("rotation", PURPLE, "rotation-matched"),
                                          ("idealised", RED, "strong response"))):
        bx.bar(np.arange(len(T)) + (j - 1) * w, p06[name], w * 0.92, color=col, label=lab)
    bx.set_xticks(np.arange(len(T))); bx.set_xticklabels(["%.1f" % t for t in T])
    bx.set_xlabel("global warming level (K)"); bx.set_ylabel(r"length lost by 2100 (\%)")
    bx.legend(loc="upper left", fontsize=7.5, handlelength=1.0)
    label(bx, "b", x=-0.3)

    km = s[V] / 1000.0
    cx = fig.add_subplot(gs[1, :])
    cx.fill_between(km, 0, W0[V], step="mid", color="#e9c46a", lw=0)
    cx.step(km, W0[V], where="mid", color="#8d6e1f", lw=0.7)
    cx.axvspan(0.15, 2.0, color="#eef1f4", lw=0, zorder=0)
    cx.text(1.075, 135, "north-western segment", ha="center", va="top", fontsize=7.5, color=GREY)
    cx.set_ylabel("$W_0$ (m)"); cx.set_xlim(0, 5.7); cx.set_ylim(0, 150); cx.set_xticklabels([])
    label(cx, "c", x=-0.15)

    dx = fig.add_subplot(gs[2, :])
    P45, P85 = FD["p04_P"], FD["p05_P"][-1]
    dx.axvspan(0.15, 2.0, color="#eef1f4", lw=0, zorder=0)
    dx.step(km, 100 * P85, where="mid", color=SC["ssp585"], lw=1.1, label="SSP5-8.5")
    dx.step(km, 100 * P45, where="mid", color=SC["ssp245"], lw=1.1, label="SSP2-4.5")
    dx.set_xlim(0, 5.7); dx.set_ylim(0, 100)
    dx.set_xlabel("alongshore distance from Okgye harbour (km)"); dx.set_ylabel(r"loss by 2100 (\%)")
    dx.legend(loc="upper right", fontsize=7.5, ncol=2)
    label(dx, "d", x=-0.15)
    NUM["fig3"] = dict(p06=p06, n_P45_above_10=int((P45 > 0.1).sum()), n_P85_above_10=int((P85 > 0.1).sum()))
    save(fig, "fig3_mangsang")


# ------------------------------------------------------------------------------------------- Fig. 4 one at a time
def fig4():
    J = jload(OUTP, "vuln_mangsang.json")["one_at_a_time"]
    base = 100 * J["baseline"]["frac_2100"]
    groups = [("emission pathway", "scenario ssp126", "scenario ssp585", "SSP1-2.6", "SSP5-8.5"),
              ("sea-level quantile", "sea-level quantile 17 %", "sea-level quantile 83 %", r"17\%", r"83\%"),
              ("Bruun coefficient $F$", "Bruun factor 40", "Bruun factor 80", "40", "80"),
              ("present width", "width +10 m (measurement)", "width -10 m (measurement)", "+10 m", r"$-10$ m"),
              ("wave response", "no wave variability", "parameters idealised", "none", "strong")]
    groups.sort(key=lambda g: 100 * (J[g[2]]["frac_2100"] - J[g[1]]["frac_2100"]))
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 2.5))
    for k, (lab, lo, hi, tlo, thi) in enumerate(groups):
        a, b = 100 * J[lo]["frac_2100"], 100 * J[hi]["frac_2100"]
        ax.barh(k, a - base, left=base, color=BLUE, height=0.58)
        ax.barh(k, b - base, left=base, color=RED, height=0.58)
        ax.text(a - 0.5, k, tlo, ha="right", va="center", fontsize=7.5, color=BLUE)
        ax.text(b + 0.5, k, thi, ha="left", va="center", fontsize=7.5, color=RED)
    ax.axvline(base, color="k", lw=0.7)
    ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-5, 30); ax.set_xlabel(r"share of beach length lost by 2100 (\%)")
    NUM["fig4"] = {g[0]: [100 * J[g[1]]["frac_2100"], 100 * J[g[2]]["frac_2100"]] for g in groups}
    NUM["fig4"]["baseline"] = base
    save(fig, "fig4_sensitivity")


# ---------------------------------------------------------------------------------------------- Fig. 5 measures
def fig5():
    M = jload(OUTP, "measures_mangsang.json"); J = jload(OUTP, "struct_mangsang.json")
    rowsA = [("no measure", "no measure"), ("whole beach +10 m, once", "whole beach +10 m in 2030"),
             ("whole beach +30 m, once", "whole beach +30 m in 2030"), ("NW segment +20 m, once", "NW stretch +20 m once"),
             ("NW segment +20 m, every 10 yr", "NW stretch +20 m every 10 yr"), ("setback to 60 m width", "setback to 60 m"),
             ("setback to 80 m width", "setback to 80 m")]
    rowsB = [("no measure", "none"), ("offshore breakwaters", "detached"), ("submerged breakwaters", "submerged"),
             ("groins 100 m", "groynes"), ("groins 200 m", "groynes200")]
    rowsC = [("NW +10 m every 10 yr", "nourishment +10 m every 10 yr"),
             ("offshore br. + NW +10 m every 10 yr", "detached + 10 m every 10 yr")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN - 1.05, 3.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    ylabels, out = [], {}
    for j, (ax, ps, title) in enumerate(zip(axes, ("calibrated", "idealised"), ("calibrated", "strong response"))):
        y = 0; ticks = []
        out[ps] = {}
        for blk, rows, getter in (("A", rowsA, lambda sc, key: M[f"{ps}|{sc}"][key]["frac_2100"]),
                                  ("B", rowsB, lambda sc, key: J["part2"][f"{ps}|{sc}|{key}" + ("" if key == "none" else "|mp")]["frac_2100"]),
                                  ("C", rowsC, lambda sc, key: J["part4"][f"{ps}|{sc}"][key]["frac_2100"])):
            for lab, key in rows:
                a, b = 100 * getter("ssp245", key), 100 * getter("ssp585", key)
                ax.plot([a, b], [y, y], color=LIGHT, lw=1.6, zorder=1)
                ax.plot(a, y, "o", color=SC["ssp245"], ms=4.5, zorder=2)
                ax.plot(b, y, "o", color=SC["ssp585"], ms=4.5, zorder=2)
                out[ps][blk + ":" + lab] = [a, b]
                ticks.append((y, lab)); y += 1
            y += 0.8
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-2, 42); ax.set_xlabel(r"length lost by 2100 (\%)")
        ax.tick_params(axis="y", length=0)
        if j == 0:
            ylabels = ticks
    axes[0].set_yticks([t[0] for t in ylabels]); axes[0].set_yticklabels([t[1] for t in ylabels], fontsize=7.5)
    axes[0].invert_yaxis()
    yA, yB = len(rowsA) - 0.1, len(rowsA) + 0.8 + len(rowsB) - 0.1
    for ax in axes:
        for yy in (yA, yB):
            ax.axhline(yy + 0.5, color=GREY, lw=0.4, ls=":")
    axes[1].plot([], [], "o", color=SC["ssp245"], ms=4.5, label="SSP2-4.5")
    axes[1].plot([], [], "o", color=SC["ssp585"], ms=4.5, label="SSP5-8.5")
    axes[1].legend(loc="lower right", fontsize=7.5)
    NUM["fig5"] = out
    save(fig, "fig5_measures")


# ------------------------------------------------------------------------------------- Fig. 6 existing structures
def fig6():
    J = jload(OUTP, "salient_compare.json")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 3.4), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1.15]))
    A = J["advance"]
    for kind, col, mk, lab in (("sub", BLUE, "o", "submerged"), ("em", RED, "s", "emerged")):
        r = [a for a in A if a["kind"] == kind]
        ax.errorbar([a["B"] / a["X"] for a in r], [a["A"] for a in r], yerr=[a["sd_years"] for a in r], fmt=mk,
                    color=col, ms=3.2, lw=0.6, capsize=0, label="measured, " + lab)
    ax.plot([a["B"] / a["X"] for a in A], [a["mp"] for a in A], "x", color="k", ms=3.5, mew=0.8, label="model")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("length / distance from shore"); ax.set_ylabel("advance behind structure (m)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, handletextpad=0.3)
    label(ax, "a", x=-0.25)

    rows = [(b, J["events"][b]) for b in ("B027", "B015", "B024", "B059")]
    h_lo, h_hi = J["songdo"]["h_eff"], 10.0
    for i, (b, r) in enumerate(rows):
        y = len(rows) + 4 - i
        m, se = r["obs"]["both"][:2]
        if r.get("fill"):
            L = r["length"]["both"]
            bx.plot([r["fill"] / (L * h_hi), r["fill"] / (L * h_lo)], [y - 0.3] * 2, color=GOLD, lw=4,
                    solid_capstyle="butt", label="from reported fill" if i == 0 else None)
        bx.errorbar(m, y, xerr=se, fmt="o", color="k", ms=3.5, capsize=2, lw=0.8, label="measured" if i == 0 else None)
        bx.plot(r["model"]["calibrated|mp"]["both"], y, "D", mfc="white", mec=BLUE, ms=4.2,
                label="model, mean-conserving" if i == 0 else None)
        bx.plot(r["model"]["calibrated|full"]["both"], y, "s", mfc="white", mec=RED, ms=4.2,
                label="model, equilibrium shift" if i == 0 else None)
    ctr = [(b, J["controls"][b]) for b in ("B039", "B075", "B078", "B109")]
    for i, (b, r) in enumerate(ctr):
        bx.errorbar(r["both"][0], 3 - i, xerr=r["both"][1], fmt="o", color="k", mfc="white", ms=3.5, capsize=2, lw=0.8,
                    label="measured, no new structure" if i == 0 else None)
    bx.axvline(0, color="k", lw=0.5); bx.axhline(4, color=GREY, lw=0.4, ls=":")
    bx.set_yticks([8, 7, 6, 5, 3, 2, 1, 0]); bx.set_yticklabels([r["name"] for _, r in rows] + [r["name"] for _, r in ctr])
    bx.tick_params(axis="y", length=0)
    bx.set_xlim(-4, 20); bx.set_ylim(-0.6, 9.4); bx.set_xlabel("change of mean shoreline (m)")
    bx.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.35, -0.2), ncol=2, handletextpad=0.3, columnspacing=0.8)
    label(bx, "b", x=-0.42)
    NUM["fig6"] = dict(n_structures=len(A))
    save(fig, "fig6_salient")


# --------------------------------------------------------------------------------------------- Fig. 7 east coast
def fig7():
    V = jload(OUTP, "figdata_reg.json")
    R = {r["id"]: r for r in jload(OUTP, "reg_vuln.json")}
    key = "ssp245|calibrated"
    sh = 100 * np.array([v["res"][key]["share_2100"] for v in V])
    s0 = 100 * np.array([v["res"]["none|calibrated"]["share_2100"] for v in V])
    wp = np.array([v["width_p10"] for v in V]); Lb = np.array([v["length"] for v in V])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.9), gridspec_kw=dict(wspace=0.38))
    narrow = s0 >= 10
    sz = 6 + 30 * np.sqrt(Lb / 5000.0)
    ax.scatter(wp[~narrow], sh[~narrow], s=sz[~narrow], color=BLUE, edgecolor="none", label="little loss without rise")
    ax.scatter(wp[narrow], sh[narrow], s=sz[narrow], facecolor="white", edgecolor=RED, linewidth=0.8,
               label=r"$\geq$10\% lost without rise")
    ax.set_xlabel("width of narrowest tenth (m)"); ax.set_ylabel(r"length lost by 2100 (\%)")
    ax.set_ylim(-3, 103); ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=1, handletextpad=0.2, frameon=False)
    label(ax, "a", x=-0.2)

    pairs = [(100 * v["res"][key]["share_2100"], 100 * R[v["id"]]["res"]["ssp245map|calibrated"]["share_2100"])
             for v in V if v["id"] in R and "ssp245map|calibrated" in R[v["id"]]["res"]]
    a, b = np.array(pairs).T
    bx.plot([0, 100], [0, 100], color=GREY, lw=0.6, ls="--")
    bx.plot(a, b, "o", ms=3.2, mfc=TEAL, mec="none")
    bx.set_xlim(-3, 103); bx.set_ylim(-3, 103); bx.set_aspect("equal")
    bx.set_xlabel(r"lost, width from Sentinel-2 (\%)"); bx.set_ylabel(r"lost, width from OSM (\%)")
    label(bx, "b", x=-0.25)
    from scipy.stats import spearmanr
    NUM["fig7"] = dict(n_narrow_now=int(narrow.sum()), n_pairs=int(a.size), mean_s2=float(a.mean()), mean_map=float(b.mean()),
                       spearman=float(spearmanr(a, b)[0]), spearman_width=float(spearmanr(wp, sh)[0]))
    save(fig, "fig7_regional")


if __name__ == "__main__":
    which = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 5, 6, 7]
    path = os.path.join(HERE, "figures", "figure_numbers.json")
    if os.path.exists(path):
        NUM.update(json.load(open(path)))
    for k in which:
        globals()["fig%d" % k]()
    with open(path, "w") as f:
        json.dump(NUM, f, indent=1)
    print(json.dumps({k: NUM[k] for k in ("fig%d" % i for i in which) if k in NUM}, indent=1)[:3000])
