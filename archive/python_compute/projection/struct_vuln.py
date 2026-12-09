"""First loss of the dry beach at Mangsang-Okgye with structures (ensembles of struct_mangsang.py).

Part 1: does it matter that the two harbour breakwaters were left out of the earlier projection?
Part 2: structural measures built in 2030 on the north-western stretch, in two variants (mp, full)."""
import json, os
import numpy as np
import vuln as vu, climate as cl

HERE = vu.HERE
OUT = f"{HERE}/out/struct"
META = json.load(open(f"{OUT}/meta.json"))
S = vu.S_AL
ZONE = META["zone"]
INZ = (S >= ZONE[0]) & (S <= ZONE[1])
SETS = ("calibrated", "rotation", "idealised")
KEYS = ("frac_2050", "frac_2100", "any_2050", "any_2100", "any_median_year", "n10_2100", "n50_2100")


def load(tag):
    z = np.load(f"{OUT}/{tag}.npz")
    return z["smin"].astype(np.float32) / 100.0, z["mean"]


def res(first):
    r = vu.summary(first)
    o = {k: r[k] for k in KEYS}
    P = np.full(S.size, np.nan); P[vu.VALID] = r["P"][-1]
    o["frac_zone_2100"] = float(np.nanmean(P[INZ])); o["frac_outside_2100"] = float(np.nanmean(P[~INZ]))
    o["worst_P_2100"] = float(np.nanmax(P)); o["worst_s"] = float(S[np.nanargmax(P)])
    return o, P


if __name__ == "__main__":
    out = dict(part1={}, part2={}, P={})
    print("== Part 1. share of length lost by 2100 (F = 60, Wc = 5): no structures -> with the two harbour breakwaters | P(any) | median first year")
    for sc in ("none", "ssp126", "ssp245", "ssp585"):
        for name in SETS:
            kw = dict(scenario="ssp245", F=0.0) if sc == "none" else dict(scenario=sc)
            r0, P0 = res(vu.first_loss(name, **kw))
            sm, _ = load(f"{name}_existing")
            r1, P1 = res(vu.first_loss(name, smin=sm, **kw))
            out["part1"][f"{sc}|{name}"] = dict(without=r0, existing=r1)
            out["P"][f"{sc}|{name}|without"] = P0.tolist(); out["P"][f"{sc}|{name}|existing"] = P1.tolist()
            print("%-7s %-10s %.3f -> %.3f | %.2f -> %.2f | %s -> %s | zone %.3f -> %.3f | worst s %.0f -> %.0f"
                  % (sc, name, r0["frac_2100"], r1["frac_2100"], r0["any_2100"], r1["any_2100"], r0["any_median_year"], r1["any_median_year"], r0["frac_zone_2100"], r1["frac_zone_2100"], r0["worst_s"], r1["worst_s"]))
    print("\n== Part 2. measures built in %d on s = %.0f-%.0f m. Columns: share lost by 2100 (all | inside the stretch | outside) | P(any) 2100 | median first year | worst transect" % (META["build"], *ZONE))
    for name in SETS:
        for sc in ("ssp245", "ssp585"):
            print(f"--- {name}, {sc}")
            sm, _ = load(f"{name}_existing")
            r, P = res(vu.first_loss(name, smin=sm, scenario=sc)); out["part2"][f"{name}|{sc}|none"] = r; out["P"][f"{sc}|{name}|none"] = P.tolist()
            print("%-22s %.3f | %.3f | %.3f | %.2f | %s | P %.2f at s %.0f" % ("no measure", r["frac_2100"], r["frac_zone_2100"], r["frac_outside_2100"], r["any_2100"], r["any_median_year"], r["worst_P_2100"], r["worst_s"]))
            for mk in META["measures"]:
                for var in ("mp", "full"):
                    sm, mean = load(f"{name}_{mk}_{var}")
                    r, P = res(vu.first_loss(name, smin=sm, scenario=sc)); out["part2"][f"{name}|{sc}|{mk}|{var}"] = r; out["P"][f"{sc}|{name}|{mk}|{var}"] = P.tolist()
                    print("%-22s %.3f | %.3f | %.3f | %.2f | %s | P %.2f at s %.0f" % (f"{mk} ({var})", r["frac_2100"], r["frac_zone_2100"], r["frac_outside_2100"], r["any_2100"], r["any_median_year"], r["worst_P_2100"], r["worst_s"]))
    json.dump(out, open(f"{HERE}/out/struct_mangsang.json", "w"), indent=1)
    # Part 3: sensitivity of the detached-breakwater result (calibrated, mean-preserving) and one combination
    import measures as ms
    print("\n== Part 3. detached breakwaters, calibrated, mean-preserving: share lost by 2100 (all | stretch | outside), SSP2-4.5 then SSP5-8.5; salient = largest mean advance in 2100")
    sens = {}
    ex = {0.5: load("calibrated_existing"), 0.0: load("x_calibrated_existing_k2k1_0"), 1.0: load("x_calibrated_existing_k2k1_1")}
    rows = [("baseline layout and closures", "calibrated_detached_mp", 0.5), ("no wave-height-gradient transport (K2/K1 = 0)", "x_calibrated_k2k1_0", 0.0), ("K2/K1 = 1", "x_calibrated_k2k1_1", 1.0),
            ("100 m offshore", "x_calibrated_x100", 0.5), ("250 m offshore", "x_calibrated_x250", 0.5),
            ("segments 300 m, gaps 100 m", "x_calibrated_long", 0.5), ("along the whole beach (14 segments)", "x_calibrated_wholebeach", 0.5)]
    for lab, tag, kk in rows:
        sm, mean = load(tag); d = mean[-1] - ex[kk][1][-1]
        o = {}
        for sc in ("ssp245", "ssp585"):
            r0, _ = res(vu.first_loss("calibrated", smin=ex[kk][0], scenario=sc)); r, _ = res(vu.first_loss("calibrated", smin=sm, scenario=sc))
            o[sc] = dict(none=r0["frac_2100"], frac=r["frac_2100"], zone=r["frac_zone_2100"], outside=r["frac_outside_2100"])
        o["salient_max"] = float(d.max()); o["retreat_max"] = float(d.min()); sens[lab] = o
        print("%-46s none %.3f -> %.3f | %.3f | %.3f || none %.3f -> %.3f | %.3f | %.3f || salient %+.1f, largest retreat %+.1f m"
              % (lab, o["ssp245"]["none"], o["ssp245"]["frac"], o["ssp245"]["zone"], o["ssp245"]["outside"], o["ssp585"]["none"], o["ssp585"]["frac"], o["ssp585"]["zone"], o["ssp585"]["outside"], d.max(), d.min()))
    out["part3"] = sens
    print("\n== Part 4. structure and nourishment together (nourishment added as in measures.py; the structure does not hold the fill in this sum)")
    comb = {}
    for name in SETS:
        D = ms.diffusivity(dict(calibrated=469.0, rotation=1289.0, idealised=5000.0)[name])
        zone = (S >= ZONE[0]) & (S <= ZONE[1])
        for sc in ("ssp245", "ssp585"):
            sm0, _ = load(f"{name}_existing"); sm1, _ = load(f"{name}_detached_mp")
            o = {}
            for lab, sm_, X, ev in (("no measure", sm0, 0.0, 0), ("detached breakwaters", sm1, 0.0, 0), ("nourishment +20 m once", sm0, 20.0, 0), ("detached + 20 m once", sm1, 20.0, 0),
                                    ("nourishment +20 m every 10 yr", sm0, 20.0, 10), ("detached + 20 m every 10 yr", sm1, 20.0, 10), ("nourishment +10 m every 10 yr", sm0, 10.0, 10), ("detached + 10 m every 10 yr", sm1, 10.0, 10)):
                extra = ms.nourishment(zone, X, 2030, ev, D) if X > 0 else None
                r, _ = res(vu.first_loss(name, smin=sm_, scenario=sc, extra=extra)); o[lab] = r
            comb[f"{name}|{sc}"] = o
            print("%-10s %s: " % (name, sc) + " | ".join("%s %.3f" % (k, v["frac_2100"]) for k, v in o.items()))
    out["part4"] = comb
    json.dump(out, open(f"{HERE}/out/struct_mangsang.json", "w"), indent=1)
