"""Measured shoreline behind existing shore-parallel structures against the model in its two variants.

Part 1  structures built inside the Sentinel-2 record (salient_sites.EVENTS): change of the mean waterline from the
        years before to the years after, for the structure field, the 300 m next to it and both together; the
        model with the same layout at the same age, mean-preserving (mp) and with sand gained from the shoreface
        (full), calibrated (weak response) and idealised (strong response) parameters.
Part 2  advance A behind each structure that is at least four years old (operator of salient_measure.advance),
        measured 2023-2026, against the model.
Part 3  beaches without new structures in the record: the same change over 2017-2019 -> 2022-2025 (background).
Part 4  Songdo: mean waterline by year around the 2020-2021 nourishment behind older submerged breakwaters, and
        the sand volume per metre of advance that it implies. Volumes of the measured changes are given for an
        active height of 10 m (closure depth 8 m + berm 2 m) and for the Songdo value, against reported fills.

Seasonal cycle: one annual harmonic of the beach-mean waterline (fitted with year effects) is removed from every
scene before yearly medians are taken. Writes out/salient_compare.json and out/salient_profiles.npz."""
import json
import numpy as np
import salient_core as sa, salient_sites as ss, salient_measure as sm, salient_model as mo

YEARS = sm.YEARS
H_ACT = 10.0                                   # active height (closure depth 8 m + berm 2 m) for volumes [m]
# reported nourishment [m3]: Wonpyeong phase 2 (news search summary, original not read), Sokcho (plan of 2013,
# Kangwon Ilbo 2013-08-18), Songdo 2020-2021 (Kyongbuk Maeil, as given in a news search summary)
FILL = dict(B059=86000.0, B027=40000.0, B101=145000.0)
VARIANTS = [("calibrated", "mp"), ("idealised", "mp"), ("idealised", "full"), ("calibrated", "full")]


def zones(s, st, valid):
    """Transects of the structure field, of the 300 m next to it, and of both (sandy shore only)."""
    f = (s >= st[0]["s1"]) & (s <= st[-1]["s2"])
    near = ~f & (s >= st[0]["s1"] - 300.0) & (s <= st[-1]["s2"] + 300.0)
    return dict(field=f & valid, near=near & valid, both=(f | near) & valid)


def yearly(Z, bid, core):
    """Seasonally adjusted yearly median waterline (years x transects) and scene-level beach means."""
    wl, year, date = Z[f"{bid}|wl"], Z[f"{bid}|year"], Z[f"{bid}|date"]
    t = np.array([(np.datetime64(d) - np.datetime64(d[:4] + "-01-01")).astype(float) / 365.25 for d in date])
    m = np.nanmean(wl[:, core], axis=1); ok = np.isfinite(m)
    ys = sorted(set(year[ok]))
    X = np.c_[np.array([[1.0 if y == yy else 0.0 for yy in ys] for y in year]), np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]
    beta = np.linalg.lstsq(X[ok], m[ok], rcond=None)[0]
    seas = beta[-2] * np.sin(2 * np.pi * t) + beta[-1] * np.cos(2 * np.pi * t)
    adj = wl - seas[:, None]
    Y = np.full((len(YEARS), wl.shape[1]), np.nan); nsc = np.zeros(len(YEARS), int); sd = np.full(len(YEARS), np.nan)
    for i, y in enumerate(YEARS):
        k = year == y
        if k.sum() >= 3:
            Y[i] = np.nanmedian(adj[k], axis=0); nsc[i] = k.sum(); sd[i] = np.nanstd(np.nanmean(adj[k][:, core], axis=1))
    return Y, nsc, sd, float(np.hypot(beta[-2], beta[-1]))


def change(Y, mask, pre, post, nsc, sd):
    """Change of the zone-mean waterline from the pre to the post years and its standard error."""
    z = np.nanmean(Y[:, mask], axis=1); yr = np.array(YEARS)
    a = z[(yr >= pre[0]) & (yr <= pre[1])]; b = z[(yr >= post[0]) & (yr <= post[1])]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    dof = a.size + b.size - 2
    s_year = np.sqrt((((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / dof) if dof >= 1 else 0.0
    s_scene = np.nanmean(sd / np.sqrt(np.maximum(nsc, 1)))                      # scatter of a yearly value from its scenes
    s = max(s_year, s_scene)
    return float(b.mean() - a.mean()), float(s * np.sqrt(1.0 / a.size + 1.0 / b.size)), int(a.size), int(b.size)


def on_transects(d, s):
    """Model profile (25 m cells) on the 10 m transects."""
    return np.interp(s, (np.arange(d.size) + 0.5) * mo.DY, d)


if __name__ == "__main__":
    S = json.load(open("out/salient_structures.json")); Z = np.load("out/salient_obs.npz", allow_pickle=True); O = json.load(open("out/salient_obs.json"))
    out = dict(events={}, advance=[], songdo={}, sites={}); prof = {}
    forcing = {}
    def F_of(bid):
        if bid not in forcing:
            g = sa.geometry(bid); forcing[bid] = (mo.Forcing(g["lat"], g["az"]), int(round(g["n50"] * 50.0 / mo.DY)))
        return forcing[bid]

    print("== Part 1. structures built 2018-2023: change of the mean waterline, after minus before [m]")
    for bid, ev in ss.EVENTS.items():
        st = S[bid]["st"]; s = Z[f"{bid}|s"]; zn = zones(s, st, Z[f"{bid}|valid"])
        Y, nsc, sd, amp = yearly(Z, bid, zn["both"])
        yr = np.array(YEARS); pre = (yr >= ev["pre"][0]) & (yr <= ev["pre"][1]); post = (yr >= ev["post"][0]) & (yr <= ev["post"][1])
        dprof = np.nanmean(Y[post], axis=0) - np.nanmean(Y[pre], axis=0)
        r = dict(name=S[bid]["name"], pre=ev["pre"], post=ev["post"], built=ev["built"], seasonal_amplitude=amp, obs={}, model={},
                 length={k: float(m.sum() * 10.0) for k, m in zn.items()})
        for k, m in zn.items():
            r["obs"][k] = change(Y, m, ev["pre"], ev["post"], nsc, sd)
        r["obs_volume_m3"] = {k: float(np.nansum(dprof[m]) * 10.0 * H_ACT) for k, m in zn.items()}
        F, N = F_of(bid)
        st_pre = [q for i, q in enumerate(st) if i not in ev["new"]]
        a1, a2 = max(ev["post"][0] - ev["built"], 1), ev["post"][1] - ev["built"]
        prof[f"{bid}|s"] = s; prof[f"{bid}|obs"] = dprof; prof[f"{bid}|Y"] = Y
        for pset, var in VARIANTS:
            d, xs = mo.effect(F, N, mo.layout(st_pre), mo.layout(st), pset, var)
            dm = on_transects(d[a1 - 1:a2].mean(axis=0), s)
            r["model"][f"{pset}|{var}"] = {k: float(dm[m].mean()) for k, m in zn.items()}
            r["model"][f"{pset}|{var}"]["xs_shift_max"] = float(xs.max())
            prof[f"{bid}|{pset}|{var}"] = dm
        out["events"][bid] = r
        print("%s %-10s built %d | before %d-%d (%d yr) after %d-%d (%d yr), model age %d-%d | seasonal amplitude %.1f m" % (bid, r["name"], ev["built"], *ev["pre"], r["obs"]["field"][2], *ev["post"], r["obs"]["field"][3], a1, a2, amp))
        for k in ("field", "near", "both"):
            print("   %-5s (%4.0f m) measured %+5.1f +- %.1f | " % (k, r["length"][k], *r["obs"][k][:2]) + " | ".join("%s-%s %+5.1f" % (p[:3], v, r["model"][f"{p}|{v}"][k]) for p, v in VARIANTS)
                  + " | volume of the measured change %+.0f m3" % r["obs_volume_m3"][k])

    print("\n== Part 2. advance A behind structures at least four years old, 2023-2026 [m]: measured | model mp (calibrated, K2/K1 0 / 0.5 / 1) | mp idealised | full idealised")
    for bid in S:
        if bid == "B015":
            continue
        st = S[bid]["st"]; s = Z[f"{bid}|s"]; lo, hi = O[bid]["lo"], O[bid]["hi"]
        F, N = F_of(bid)
        age = slice(4, 8) if bid in ss.EVENTS else slice(20, 41)
        cols = {}
        for lab, pset, var, kk in (("mp0", "calibrated", "mp", 0.0), ("mp", "calibrated", "mp", 0.5), ("mp1", "calibrated", "mp", 1.0), ("mpi", "idealised", "mp", 0.5), ("fulli", "idealised", "full", 0.5)):
            d, _ = mo.effect(F, N, [], mo.layout(st), pset, var, kk)
            dm = on_transects(d[age].mean(axis=0), s)
            cols[lab] = sm.advance(s, dm, st, lo, hi); prof[f"{bid}|static|{lab}"] = dm
        Y, nsc, sd, amp = yearly(Z, bid, Z[f"{bid}|valid"])
        prof[f"{bid}|s"] = s; prof[f"{bid}|Y"] = Y; prof[f"{bid}|late"] = np.nanmean(Y[-4:], axis=0)
        for i, q in enumerate(st):
            row = dict(id=bid, name=S[bid]["name"], kind=q["kind"], B=q["s2"] - q["s1"], X=q["X"], s1=q["s1"], s2=q["s2"], A=O[bid]["A_late_mean"][i], se=O[bid]["A_late_se"][i],
                       A_by_year=O[bid]["A_year"], old=bid not in ss.EVENTS, **{k: float(v[i]) for k, v in cols.items()})
            row["A_by_year"] = [r_[i] for r_ in O[bid]["A_year"]]
            ya = np.array(row["A_by_year"], float); row["sd_years"] = float(np.nanstd(ya))
            out["advance"].append(row)
            print("%s %-10s %s B %3.0f X %3.0f B/X %.1f | %+5.1f +- %.1f (sd between years %.1f) | %+5.1f %+5.1f %+5.1f | %+5.1f | %+5.1f"
                  % (bid, row["name"], q["kind"], row["B"], row["X"], row["B"] / row["X"], row["A"], row["se"], row["sd_years"], row["mp0"], row["mp"], row["mp1"], row["mpi"], row["fulli"]))
    A = np.array([r["A"] for r in out["advance"]]); keep = np.isfinite(A)
    for lab, m in (("all", keep), ("submerged", keep & np.array([r["kind"] == "sub" for r in out["advance"]])), ("emerged", keep & np.array([r["kind"] == "em" for r in out["advance"]]))):
        print("   %-9s n %2d | measured median %+5.1f mean %+5.1f share positive %.2f | model median: %s"
              % (lab, m.sum(), np.median(A[m]), A[m].mean(), (A[m] > 0).mean(), " ".join("%s %+5.1f" % (k, np.nanmedian([r[k] for r, kk in zip(out["advance"], m) if kk])) for k in ("mp0", "mp", "mp1", "mpi", "fulli"))))
        out.setdefault("advance_summary", {})[lab] = dict(n=int(m.sum()), median=float(np.median(A[m])), mean=float(A[m].mean()), share_positive=float((A[m] > 0).mean()),
                                                         model={k: float(np.nanmedian([r[k] for r, kk in zip(out["advance"], m) if kk])) for k in ("mp0", "mp", "mp1", "mpi", "fulli")})

    print("\n== Part 3. beaches without new structures: change 2017-2019 -> 2022-2025 [m]")
    out["controls"] = {}
    for bid in ("B039", "B075", "B078", "B109"):
        st = S[bid]["st"]; s = Z[f"{bid}|s"]; zn = zones(s, st, Z[f"{bid}|valid"]); Y, nsc, sd, amp = yearly(Z, bid, zn["both"])
        out["controls"][bid] = dict(name=S[bid]["name"], **{k: change(Y, m, (2017, 2019), (2022, 2025), nsc, sd)[:2] for k, m in zn.items()})
        print("   %s %-10s " % (bid, S[bid]["name"]) + " | ".join("%s %+5.1f +- %.1f" % (k, *out["controls"][bid][k]) for k in ("field", "near", "both")))

    print("\n== Part 4. Songdo: seasonally adjusted mean waterline by year [m] (submerged breakwaters older than the record; jump = nourishment)")
    bid = "B101"; st = S[bid]["st"]; s = Z[f"{bid}|s"]; zn = zones(s, st, Z[f"{bid}|valid"])
    Y, nsc, sd, amp = yearly(Z, bid, zn["both"])
    for k in ("field", "near", "both"):
        z = np.nanmean(Y[:, zn[k]], axis=1); out["songdo"][k] = [None if not np.isfinite(x) else float(x) for x in z]
        print("   %-5s %s" % (k, " ".join("%+6.1f" % x if np.isfinite(x) else "     -" for x in z)))
    dj, se, _, _ = change(Y, zn["both"], (2018, 2020), (2021, 2026), nsc, sd)
    h_eff = FILL[bid] / (dj * zn["both"].sum() * 10.0)
    zb = np.nanmean(Y[:, zn["both"]], axis=1)
    out["songdo"].update(jump=dj, jump_se=se, length=float(zn["both"].sum() * 10.0), fill=FILL[bid], h_eff=float(h_eff), trend_after=float(np.polyfit(np.arange(6), zb[4:], 1)[0]))
    print("   advance 2018-2020 -> 2021-2026: %+.1f +- %.1f m over %.0f m; reported fill %.0f m3 -> %.1f m3 per metre of beach and metre of advance; trend 2021-2026 %+.2f m/yr"
          % (dj, se, zn["both"].sum() * 10.0, FILL[bid], h_eff, out["songdo"]["trend_after"]))
    print("\n== volume of the measured change (field + next 300 m) against the reported fill [m3]")
    for bid, r in out["events"].items():
        v10 = r["obs_volume_m3"]["both"]; r["volume_low"] = v10 * h_eff / H_ACT; r["fill"] = FILL.get(bid)
        print("   %s %-10s %+8.0f (height 10 m) %+8.0f (height %.1f m, Songdo) | reported fill %s" % (bid, r["name"], v10, r["volume_low"], h_eff, "%.0f" % FILL[bid] if bid in FILL else "not found"))
    json.dump(out, open("out/salient_compare.json", "w"), indent=1); np.savez_compressed("out/salient_profiles.npz", **prof)
