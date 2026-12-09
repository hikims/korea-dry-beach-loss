"""Figures of the Sentinel-2 calibration test (run with COAST_SITE=mangsang): m02-m11 in <fig>/
(m01 = site_transects.png from run_extract_s2.py). Plotting only: every computed quantity comes from the C++
drivers (cpp/bin/calibration_*): reads <out>/figdata.npz (calibration_figdata), <sds>, calibration_base.json,
placebo.json, uncertainty.*, twin.json; writes <out>/figures_summary.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sitecfg as st

fd = np.load(f"{st.OUT}/figdata.npz")
d = np.load(st.SDS, allow_pickle=True)
cb = json.load(open(f"{st.OUT}/calibration_base.json"))
pl = json.load(open(f"{st.OUT}/placebo.json"))
un = json.load(open(f"{st.OUT}/uncertainty.json"))
tw = json.load(open(f"{st.OUT}/twin.json"))
N, L = int(fd["N"]), float(fd["L"])
Ao, Ro = fd["Ao"], fd["Ro"]
ty, mon, w = fd["ty"], fd["month"], fd["w"]
m_cal, m_val = fd["m_cal"], fd["m_val"]
G, B, R_, P = "#6c757d", "#2a6f97", "#c1440e", "#7b2d8e"
NAMES = st.C["period_names"]
RC = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (5.2, 3.4),
      "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False}
summary = dict(n_scenes=int(ty.size), n_cal=int(m_cal.sum()), n_val=int(m_val.sum()), n_transects=N,
               beach_length_m=L, theta=cb["theta"], K_cerc=cb["K_cerc"], setup_coef=cb["linear"]["setup"])
T_BOUND = float(fd["T_BOUND"])


def save(name):
    plt.savefig(f"{st.FIG}/{name}.pdf")
    plt.savefig(f"{st.FIG}/{name}.png")
    plt.close()


with plt.rc_context(RC):
    # m02: north-south image offset by month (box plot)
    dy = d["dy"]
    mo = fd["sds_month"]
    okd = np.isfinite(dy)
    fig, ax = plt.subplots()
    ax.boxplot([dy[okd & (mo == m)] for m in range(12)], positions=np.arange(1, 13), widths=0.55, showfliers=False,
               medianprops=dict(color=R_), boxprops=dict(color=G), whiskerprops=dict(color=G), capprops=dict(color=G))
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(np.arange(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_xlabel("month"); ax.set_ylabel("northward image offset (m)")
    save("m02_offset_by_month")
    summary["registration"] = dict(n=int(fd["reg_n"]), sd_east=float(fd["reg_sd_east"]), sd_north=float(fd["reg_sd_north"]),
                                   monthly_mean_north=[float(x) for x in fd["reg_monthly_mean_north"]],
                                   patch_spread_median=float(fd["reg_patch_spread_median"]))

    # m03: seasonal cycle of the waterline after the set-up term, before and after co-registration (two lines)
    fig, ax = plt.subplots()
    c0, c1 = fd["m03_monthly_raw"], fd["m03_monthly_reg"]
    ax.plot(np.arange(1, 13), c0, "s--", color=G, ms=4, label="as delivered")
    ax.plot(np.arange(1, 13), c1, "o-", color=B, ms=4, label="after co-registration")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(np.arange(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_xlabel("month"); ax.set_ylabel("waterline after set-up correction (m)")
    ax.legend(loc="upper left")
    save("m03_seasonal_before_after")
    ba = lambda k: float(fd["ba_" + k])
    summary["before_after"] = dict(
        monthly_raw=[float(x) for x in c0], monthly_reg=[float(x) for x in c1], setup_coef_raw=ba("setup_coef_raw"),
        setup_coef_reg=ba("setup_coef_reg"), sd_mean_raw=ba("sd_mean_raw"), sd_mean_reg=ba("sd_mean_reg"),
        sd_after_setup_raw=ba("sd_after_setup_raw"), sd_after_setup_reg=ba("sd_after_setup_reg"),
        pair_noise_mean_raw=ba("pair_noise_mean_raw"), pair_noise_mean_reg=ba("pair_noise_mean_reg"), n_pairs=int(fd["ba_n_pairs"]),
        pair_noise_rot_raw=ba("pair_noise_rot_raw"), pair_noise_rot_reg=ba("pair_noise_rot_reg"), sd_rot_reg=ba("sd_rot_reg"),
        r_mean_setup_reg=ba("r_mean_setup_reg"))

    # m04: half-yearly median waterline deviation (heat map, time x alongshore distance)
    H = fd["m04_H"]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    im = ax.imshow(H.T, aspect="auto", cmap="RdBu", vmin=-25, vmax=25, origin="lower", extent=[2017, 2026, 0, L])
    ax.axvline(T_BOUND, color="k", lw=0.8, ls="--")
    ax.text(0.5 * (2017 + T_BOUND), L * 1.02, "calibration", ha="center", fontsize=8)
    ax.text(0.5 * (T_BOUND + 2026), L * 1.02, "blind test", ha="center", fontsize=8)
    ax.set_xlabel("year"); ax.set_ylabel(f"alongshore distance from {st.C['origin_name']} (m)")
    fig.colorbar(im, label="half-yearly median deviation (m)")
    save("m04_hovmoller")

    # m05: alongshore-mean waterline against the set-up scale (scatter)
    ok, winter = fd["m05_ok"], fd["winter"]
    slope, icpt, r = (float(v) for v in fd["m05_fit"])
    fig, ax = plt.subplots()
    ax.scatter(w[ok & winter], Ao[ok & winter], s=10, color=B, alpha=0.7, lw=0, label="October–March")
    ax.scatter(w[ok & ~winter], Ao[ok & ~winter], s=10, color=R_, alpha=0.7, lw=0, label="April–September")
    xx = np.array([0, float(fd["m05_wmax"])])
    ax.plot(xx, np.polyval([slope, icpt], xx), color="k", lw=1)
    ax.text(0.97, 0.95, f"r = {r:.2f}\nslope = {slope:.2f}", transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel(r"$\sqrt{H_0 L_0}$ at image time (m)"); ax.set_ylabel("alongshore-mean waterline (m)")
    ax.legend(loc="lower left")
    save("m05_setup_scatter")
    summary["setup_scatter"] = dict(r=r, slope=slope, n=int(ok.sum()))

    # m06: errors of the three predictors in the blind period, by signal (grouped horizontal bars)
    rows = (("mean position only", "mean"), ("set-up term, no dynamics", "setup"), ("PDE + set-up term", "model"))
    keys = (("rmse_field", "all transects"), ("rmse_mean", "alongshore mean"), ("rmse_rot", "rotation"))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    cols = ("#c9ccd1", "#8fb3cc", R_)
    y = np.arange(len(keys))
    for i, (lab, key) in enumerate(rows):
        v = [cb[f"{key}_val"][k] for k, _ in keys]
        bars = ax.barh(y + (i - 1) * 0.26, v, 0.24, color=cols[i], label=lab)
        for b_, vv in zip(bars, v):
            ax.text(vv + 0.15, b_.get_y() + b_.get_height() / 2, f"{vv:.1f}", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([k[1] for k in keys]); ax.invert_yaxis()
    ax.set_xlabel(f"RMSE in the {NAMES[1]} (m)"); ax.set_xlim(0, 15.5)
    ax.legend(fontsize=7.5, loc="lower right")
    save("m06_blind_skill_bars")
    summary["skill"] = {per: {key: {k: cb[f"{key}_{per}"][k] for k in ("rmse_field", "rmse_mean", "r_mean", "rmse_rot", "r_rot")} for _, key in rows}
                        for per in ("cal", "val")}

    # m07: beach rotation, scenes and hindcast (time series)
    tfy, rot_model = fd["m07_tfy"], fd["m07_rot_model"]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    okr = np.isfinite(Ro)
    ax.scatter(ty[okr], Ro[okr], s=7, color=G, alpha=0.5, lw=0, label="Sentinel-2 scenes")
    ax.plot(fd["m07_quarters"] + 0.125, fd["m07_quarter_mean"], "o-", color=B, ms=3.5, lw=1, label="observed, quarterly mean")
    ax.plot(tfy, rot_model, color=R_, lw=1.2, label="calibrated PDE")
    ax.axvline(T_BOUND, color="k", lw=0.6, ls="--")
    ax.set_xlim(2016.9, 2026.1); ax.set_ylim(-28, 28)
    ax.set_xlabel("year"); ax.set_ylabel(f"rotation: {st.C['end_names'][1]} end minus {st.C['end_names'][0]} end (m)")
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    save("m07_rotation_timeseries")

    # m08: placebo test, rotation correlation in the blind period (histogram)
    v = np.array([pl["shifts"][k]["val"]["r_rot"] for k in pl["shifts"]])
    fig, ax = plt.subplots()
    ax.hist(v, bins=np.arange(-0.6, 0.61, 0.1), color="#c9ccd1", edgecolor="w")
    ax.axvline(pl["true"]["val"]["r_rot"], color=R_, lw=2)
    ax.text(pl["true"]["val"]["r_rot"] + 0.02, ax.get_ylim()[1] * 0.92, "waves of the\ntrue years", color=R_, fontsize=8, va="top")
    ax.set_xlabel(f"correlation of modelled and observed rotation, {NAMES[1]}"); ax.set_ylabel("number of year shifts")
    ax.xaxis.label.set_size(8.5)
    save("m08_placebo_rotation")
    summary["placebo"] = {k: pl[k] for k in pl if k.startswith(("val_", "cal_", "all_"))}
    summary["placebo"]["n_shifts"] = len(pl["shifts"])

    # m09: rotation error against the longshore coefficient, both periods (two lines)
    ks = pl["kappa_scan"]
    K = np.array([k["K"] for k in ks])
    fig, ax = plt.subplots()
    ax.plot(K, [k["cal_rmse_rot"] for k in ks], "o-", color=B, ms=4, label=NAMES[0])
    ax.plot(K, [k["val_rmse_rot"] for k in ks], "s-", color=R_, ms=4, label=NAMES[1])
    ax.axhline(cb["setup_cal"]["rmse_rot"], color=B, lw=0.8, ls=":"); ax.axhline(cb["setup_val"]["rmse_rot"], color=R_, lw=0.8, ls=":")
    ax.text(K[0], cb["setup_cal"]["rmse_rot"] + 0.3, "no dynamics", color=B, fontsize=7.5)
    ax.text(K[0], cb["setup_val"]["rmse_rot"] - 1.2, "no dynamics", color=R_, fontsize=7.5)
    ax.axvspan(0.2, 0.39, color="#e9ecef", zorder=0)
    ax.text(0.45, 9.0, "textbook\nrange", ha="left", va="center", fontsize=8, color=G)
    ax.set_xscale("log"); ax.set_ylim(0, 20)
    ax.set_xlabel("CERC coefficient $K$ implied by $\\kappa$"); ax.set_ylabel("RMSE of the rotation (m)")
    ax.legend(loc="upper left", fontsize=8)
    save("m09_rotation_vs_kappa")
    summary["kappa_scan"] = ks

    # m10: blind-test RMSE with and without the dynamic model, real data against the twin experiments (dumbbell)
    sm = tw["summary"]
    items = [("Sentinel-2, real data", [cb["setup_val"]["rmse_field"]], [cb["model_val"]["rmse_field"]], None)]
    for key, lab in (("idealised_noise1.0", "synthetic, strong response,\nSentinel-2-level error"),
                     ("idealised_noise0.5", "synthetic, strong response,\nhalf the error"),
                     ("weak_noise1.0", "synthetic, fitted response,\nSentinel-2-level error"),
                     ("weak_noise0.5", "synthetic, fitted response,\nhalf the error")):
        items.append((lab, sm[key]["val_rmse_no_dynamics"], sm[key]["val_rmse_model"], sm[key]["val_rmse_truth"]))
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    for i, (lab, nd, md, tr) in enumerate(items):
        a_, b_ = np.mean(nd), np.mean(md)
        ax.plot([a_, b_], [i, i], color="#b0b4ba", lw=2, zorder=1)
        ax.plot(a_, i, "o", color=G, ms=7, zorder=2); ax.plot(b_, i, "o", color=R_, ms=7, zorder=3)
        if tr is not None:
            ax.plot(np.mean(tr), i, "|", color="k", ms=12, mew=1.4, zorder=4)
        summary[f"twin_{i}"] = dict(label=lab.replace("\n", " "), no_dynamics=float(a_), model=float(b_), truth=None if tr is None else float(np.mean(tr)))
    ax.plot([], [], "o", color=G, label="set-up term, no dynamics"); ax.plot([], [], "o", color=R_, label="PDE + set-up term")
    ax.plot([], [], "|", color="k", ms=10, mew=1.4, label="true parameters (error floor)")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([it[0] for it in items], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel(f"RMSE in the {NAMES[1]} (m)")
    ax.legend(fontsize=7.5, loc="lower right")
    save("m10_twin_dumbbell")
    summary["twin"] = sm

    # m11: bootstrap intervals of the parameters relative to the idealised study (interval plot)
    labs = (r"$a$ (equilibrium slope)", r"$c^-$ (erosion rate)", r"$c^+$ (accretion rate)", r"$\kappa$ (longshore)")
    Q, best = fd["boot_ratio_q"], fd["best_ratio"]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for i in range(4):
        q5 = Q[i]
        ax.plot([q5[0], q5[4]], [i, i], color=B, lw=1.2)
        ax.plot([q5[1], q5[3]], [i, i], color=B, lw=5, solid_capstyle="butt")
        ax.plot(q5[2], i, "o", color="w", mec="k", ms=5, zorder=3)
        ax.plot(best[i], i, "x", color=R_, ms=6, zorder=4)
    ax.plot([], [], color=B, lw=5, label="bootstrap 25–75 %"); ax.plot([], [], color=B, lw=1.2, label="5–95 %")
    ax.plot([], [], "x", color=R_, label="best fit")
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yticks(range(4)); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlabel("calibrated value / value used in the idealised study")
    ax.legend(fontsize=7.5, loc="lower right")
    save("m11_parameter_intervals")
    summary["bootstrap"] = {k: un[k] for k in ("n_boot", "quantiles_5_25_50_75_95", "share_at_bound", "val_rmse_model", "val_rmse_no_dynamics",
                                               "val_rmse_difference", "share_model_better", "profile_K_cerc", "profile_cost")}

json.dump(summary, open(f"{st.OUT}/figures_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k in ("registration", "before_after", "setup_scatter", "skill")}, indent=1))
