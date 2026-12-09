"""Figures of the calibration test (c02-c10; c01 = fig/site_transects.png from run_extract.py).
Plotting only: every computed quantity comes from the C++ drivers (cpp/bin/calibration_*):
reads out/figdata.npz (calibration_figdata), out/calibration_base.json, out/calibration_sun.json, out/uncertainty.*,
out/twin.json; writes fig/c02-c10 and out/figures_summary.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ("a", "c_ero", "c_acc", "kappa", "delta_deg")
cb = json.load(open("out/calibration_base.json"))
cs_ = json.load(open("out/calibration_sun.json"))
fd = np.load("out/figdata.npz")
un = json.load(open("out/uncertainty.json"))
ub = np.load("out/uncertainty.npz")
tw = json.load(open("out/twin.json"))
L = float(fd["L"])
w, mon, ty = fd["w"], fd["month"], fd["ty"]
pre = fd["pre"]
Ao, Ro, Ap, Rp = fd["Ao"], fd["Ro"], fd["Ap"], fd["Rp"]
M = {"cal": fd["m_cal"], "val": fd["m_val"], "post": fd["m_post"]}
G, B, R_, P = "#6c757d", "#2a6f97", "#c1440e", "#7b2d8e"
PER = (("cal", "calibration 1984–2001", B), ("val", "blind test 2002–2009", R_), ("post", "after works 2010–2025", G))
RC = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4),
      "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False}
summary = {}


def save(name):
    plt.savefig(f"fig/{name}.pdf")
    plt.savefig(f"fig/{name}.png")
    plt.close()


with plt.rc_context(RC):
    # c02: annual median of the observed waterline deviation (heat map, year x alongshore distance)
    H = fd["c02_H"]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    im = ax.imshow(H.T, aspect="auto", cmap="RdBu", vmin=-40, vmax=40, origin="lower", extent=[1983.5, 2025.5, 0, L])
    for x in (2002, 2010):
        ax.axvline(x - 0.5, color="k", lw=0.8, ls="--")
    ax.text(1992.5, L * 1.02, "calibration", ha="center", fontsize=8)
    ax.text(2005.5, L * 1.02, "blind test", ha="center", fontsize=8)
    ax.text(2017.5, L * 1.02, "after works", ha="center", fontsize=8)
    ax.set_xlabel("year"); ax.set_ylabel("alongshore distance from Gungchon (m)")
    fig.colorbar(im, label="annual median waterline deviation (m)")
    save("c02_hovmoller_annual")
    summary["c02_max_advance_m"] = float(fd["c02_max_advance_m"]); summary["c02_max_retreat_m"] = float(fd["c02_max_retreat_m"])

    # c03: alongshore-mean waterline against the wave set-up scale at image time (scatter)
    ok, winter = fd["c03_ok"], fd["winter"]
    slope, icpt, r = (float(v) for v in fd["c03_fit"])
    fig, ax = plt.subplots()
    ax.scatter(w[ok & winter], Ao[ok & winter], s=10, color=B, alpha=0.7, label="October–March", lw=0)
    ax.scatter(w[ok & ~winter], Ao[ok & ~winter], s=10, color=R_, alpha=0.7, label="April–September", lw=0)
    xx = np.array([0, float(fd["c03_wmax"])])
    ax.plot(xx, np.polyval([slope, icpt], xx), color="k", lw=1)
    ax.text(0.97, 0.95, f"r = {r:.2f}\nslope = {slope:.2f}", transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel(r"$\sqrt{H_0 L_0}$ at image time (m)"); ax.set_ylabel("alongshore-mean waterline (m)")
    ax.legend(loc="lower left")
    save("c03_setup_scatter")
    summary["c03_r"] = r; summary["c03_slope"] = slope; summary["c03_n"] = int(ok.sum())

    # c04: seasonal cycle left after the set-up term (box plot by month) against the model and the sun term
    res = fd["c04_res"]
    fig, ax = plt.subplots()
    ax.boxplot([res[ok & (mon == m)] for m in range(12)], positions=np.arange(1, 13), widths=0.55, showfliers=False,
               medianprops=dict(color="k"), boxprops=dict(color=G), whiskerprops=dict(color=G), capprops=dict(color=G))
    ax.plot(np.arange(1, 13), fd["c04_model_monthly_mean"], "o-", color=B, ms=4, label="calibrated PDE")
    ax.plot(np.arange(1, 13), fd["c04_sun_monthly_mean"], "s--", color=R_, ms=4, label="sun-elevation term")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(np.arange(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_xlabel("month"); ax.set_ylabel("waterline after set-up correction (m)")
    ax.legend(loc="lower center", ncol=2)
    save("c04_monthly_residual")
    summary["c04_obs_monthly_median"] = [float(x) for x in fd["c04_obs_monthly_median"]]
    summary["c04_model_monthly_mean"] = [float(x) for x in fd["c04_model_monthly_mean"]]
    summary["c04_sun_monthly_mean"] = [float(x) for x in fd["c04_sun_monthly_mean"]]

    # c05: alongshore-mean waterline, observed scenes and hindcast (time series)
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    okk = np.isfinite(Ao) & np.isfinite(Ap)
    for key, lab, col in PER:
        m = M[key] & okk
        ax.scatter(ty[m], Ao[m], s=7, color=col, alpha=0.55, lw=0, label=lab)
    ax.plot(ty[okk], Ap[okk], color="k", lw=0.5, label="PDE + set-up term (at image times)")
    for x in (2002, 2010):
        ax.axvline(x, color="k", lw=0.6, ls="--")
    ax.set_xlabel("year"); ax.set_ylabel("alongshore-mean waterline (m)")
    ax.set_ylim(-58, 45)
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.14), columnspacing=1.0, handletextpad=0.4)
    save("c05_mean_timeseries")

    # c06: field RMSE by predictor and period (grouped bars)
    rows = (("trend only", [cb[f"trend_{k}"]["rmse_field"] for k, _, _ in PER]),
            ("trend + set-up", [cb[f"setup_{k}"]["rmse_field"] for k, _, _ in PER]),
            ("PDE + set-up", [cb[f"model_{k}"]["rmse_field"] for k, _, _ in PER]),
            ("trend + set-up + sun", [cb[f"sun_setup_{k}"]["rmse_field"] for k, _, _ in PER]),
            ("PDE + set-up + sun", [cs_[f"model_{k}"]["rmse_field"] for k, _, _ in PER]))
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    cols = ("#c9ccd1", "#8fb3cc", B, "#e2a58c", R_)
    x = np.arange(3)
    for i, (lab, v) in enumerate(rows):
        bars = ax.bar(x + (i - 2) * 0.16, v, 0.15, color=cols[i], label=lab)
        for b_, vv in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv + 0.2, f"{vv:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([p[1].replace(" 19", "\n19").replace(" 20", "\n20") for p in PER])
    ax.set_ylabel("RMSE of the waterline position (m)"); ax.set_ylim(0, 24)
    ax.legend(fontsize=7.5, loc="upper left")
    save("c06_skill_bars")
    summary["c06"] = {lab: v for lab, v in rows}

    # c07: beach rotation, annual means of the observations (bars) and of the hindcast (line)
    ys, ro, rp = fd["c07_years"], fd["c07_obs"], fd["c07_model"]
    cc = [B if y < 2002 else (R_ if y < 2010 else G) for y in ys]
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    ax.bar(ys, ro, 0.8, color=cc, alpha=0.8)
    ax.plot(ys, rp, "k-o", ms=3, lw=1, label="calibrated PDE")
    ax.bar([np.nan], [np.nan], color=B, label="observed, calibration"); ax.bar([np.nan], [np.nan], color=R_, label="observed, blind test")
    ax.bar([np.nan], [np.nan], color=G, label="observed, after works")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("year"); ax.set_ylabel("rotation: SE end minus NW end (m)")
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0.02, 0.02))
    save("c07_rotation_annual")
    summary["c07_sd_obs_annual_pre2010"] = float(fd["c07_sd_obs_annual_pre2010"])
    summary["c07_sd_model_annual_pre2010"] = float(fd["c07_sd_model_annual_pre2010"])
    summary["c07_r_annual_pre2010"] = float(fd["c07_r_annual_pre2010"])
    summary["c07_obs_annual_range_post"] = [float(x) for x in fd["c07_obs_annual_range_post"]]

    # c08: bootstrap intervals of the parameters relative to the values of the idealised study (interval plot)
    labs = (r"$a$ (equilibrium slope)", r"$c^-$ (erosion rate)", r"$c^+$ (accretion rate)", r"$\kappa$ (longshore)")
    Q, best = fd["boot_ratio_q"], fd["best_ratio"]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for i in range(4):
        q = Q[i]
        ax.plot([q[0], q[4]], [i, i], color=B, lw=1.2)
        ax.plot([q[1], q[3]], [i, i], color=B, lw=5, solid_capstyle="butt")
        ax.plot(q[2], i, "o", color="w", mec="k", ms=5, zorder=3)
        ax.plot(best[i], i, "x", color=R_, ms=6, zorder=4)
        summary[f"c08_ratio_{NAMES[i]}"] = [float(x) for x in q]
    ax.plot([], [], color=B, lw=5, label="bootstrap 25–75 %"); ax.plot([], [], color=B, lw=1.2, label="5–95 %")
    ax.plot([], [], "x", color=R_, label="best fit")
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yticks(range(4)); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlabel("calibrated value / value used in the idealised study")
    ax.legend(fontsize=7.5, loc="lower right")
    save("c08_parameter_intervals")

    # c09: blind-test RMSE with and without the dynamic model, real data against the twin experiments (dumbbell)
    sm = tw["summary"]
    items = [("Landsat, real data", [cb["setup_val"]["rmse_field"]], [cb["model_val"]["rmse_field"]], None)]
    for key, lab in (("idealised_noise1.0", "synthetic, strong response,\nLandsat-level error"),
                     ("idealised_noise0.5", "synthetic, strong response,\nhalf the error"),
                     ("weak_noise1.0", "synthetic, weak response,\nLandsat-level error"),
                     ("weak_noise0.5", "synthetic, weak response,\nhalf the error")):
        items.append((lab, sm[key]["val_rmse_no_dynamics"], sm[key]["val_rmse_model"], sm[key]["val_rmse_truth"]))
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    for i, (lab, nd, md, tr) in enumerate(items):
        a_, b_ = np.mean(nd), np.mean(md)
        ax.plot([a_, b_], [i, i], color="#b0b4ba", lw=2, zorder=1)
        ax.plot(a_, i, "o", color=G, ms=7, zorder=2); ax.plot(b_, i, "o", color=R_, ms=7, zorder=3)
        if tr is not None:
            ax.plot(np.mean(tr), i, "|", color="k", ms=12, mew=1.4, zorder=4)
        summary[f"c09_{i}"] = dict(label=lab.replace("\n", " "), no_dynamics=float(a_), model=float(b_), truth=None if tr is None else float(np.mean(tr)))
    ax.plot([], [], "o", color=G, label="trend + set-up, no dynamics"); ax.plot([], [], "o", color=R_, label="PDE + set-up")
    ax.plot([], [], "|", color="k", ms=10, mew=1.4, label="true parameters (error floor)")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([it[0] for it in items], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("RMSE in the blind period 2002–2009 (m)")
    ax.legend(fontsize=7.5, loc="lower right")
    save("c09_twin_dumbbell")

    # c10: profile of the calibration cost over the longshore coefficient (line)
    K = np.array(un["profile_K_cerc"]); cost = np.array(un["profile_cost"])
    fig, ax = plt.subplots()
    ax.plot(K, cost, "o-", color=B, ms=4)
    kb = ub["boot"][:, 3] / 25780.0
    ax.plot(kb, np.full(kb.size, cost.min() - 0.25), "|", color=R_, ms=7, alpha=0.6)
    ax.text(0.075, cost.min() - 0.25, "bootstrap estimates", color=R_, fontsize=8, va="center")
    ax.axvspan(0.2, 0.39, color="#e9ecef", zorder=0)
    ax.text(0.28, cost.max(), "textbook\nrange", ha="center", va="top", fontsize=8, color=G)
    ax.set_xscale("log"); ax.set_xlabel("CERC coefficient $K$ implied by $\\kappa$"); ax.set_ylabel("calibration cost (m$^2$)")
    save("c10_kappa_profile")
    summary["c10_cost_min"] = float(cost.min()); summary["c10_K_at_min"] = float(K[cost.argmin()])
    summary["c10_cost_at_K0.2"] = float(fd["c10_cost_at_K02"])

json.dump(summary, open("out/figures_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
