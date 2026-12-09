"""First loss at Mangsang-Okgye with the closures moved towards the measurements at existing structures
(struct_mangsang.py matched: K2/K1 = 1, transmission 0.8 for submerged breakwaters; mean-preserving variant).
Share of length lost by 2100 for every measure, next to the earlier closures (K2/K1 = 0.5, Kt = 0.6), and the
combinations with nourishment. Writes out/struct_matched.json."""
import json
import numpy as np
import vuln as vu, measures as ms
from struct_vuln import load, res, S, ZONE, SETS, OUT, HERE

OLD = json.load(open(f"{HERE}/out/struct_mangsang.json"))
MEAS = [("detached", "detached breakwaters (Kt 0)", "detached"), ("submerged06", "submerged, Kt 0.6", "submerged"), ("submerged", "submerged, Kt 0.8", None),
        ("reef", "submerged long segments, Kt 0.8", None), ("groynes", "groynes 100 m", "groynes"), ("groynes200", "groynes 200 m", "groynes200")]

if __name__ == "__main__":
    out = dict(part1={}, part2={}, P={}, meta=json.load(open(f"{OUT}/meta_matched.json")))
    zone = (S >= ZONE[0]) & (S <= ZONE[1])
    print("== share of length lost by 2100 [%]: closures of section 4 (K2/K1 0.5, Kt 0.6) -> matched (K2/K1 1, Kt 0.8) | inside the stretch | outside | largest advance in 2100")
    for name in SETS:
        for sc in ("ssp245", "ssp585"):
            print(f"--- {name}, {sc}")
            sm0, mean0 = load(f"m_{name}_existing")
            r0, P0 = res(vu.first_loss(name, smin=sm0, scenario=sc)); out["part1"][f"{name}|{sc}|none"] = r0; out["P"][f"{sc}|{name}|none"] = P0.tolist()
            print("%-34s %5.1f -> %5.1f | %5.1f | %5.1f" % ("no measure", 100 * OLD["part2"][f"{name}|{sc}|none"]["frac_2100"], 100 * r0["frac_2100"], 100 * r0["frac_zone_2100"], 100 * r0["frac_outside_2100"]))
            for mk, lab, oldkey in MEAS:
                sm, mean = load(f"m_{name}_{mk}")
                r, P = res(vu.first_loss(name, smin=sm, scenario=sc)); r["advance_max"] = float((mean[-1] - mean0[-1]).max())
                out["part1"][f"{name}|{sc}|{mk}"] = r; out["P"][f"{sc}|{name}|{mk}"] = P.tolist()
                old = "%5.1f" % (100 * OLD["part2"][f"{name}|{sc}|{oldkey}|mp"]["frac_2100"]) if oldkey else "    -"
                print("%-34s %s -> %5.1f | %5.1f | %5.1f | %+5.1f m" % (lab, old, 100 * r["frac_2100"], 100 * r["frac_zone_2100"], 100 * r["frac_outside_2100"], r["advance_max"]))
    print("\n== with nourishment (added as in measures.py; the structure does not hold the fill in this sum) [%]")
    for name in SETS:
        D = ms.diffusivity(dict(calibrated=469.0, rotation=1289.0, idealised=5000.0)[name])
        for sc in ("ssp245", "ssp585"):
            sm0, _ = load(f"m_{name}_existing"); smd, _ = load(f"m_{name}_detached"); sms, _ = load(f"m_{name}_submerged")
            o = {}
            for lab, sm_, X, ev in (("no measure", sm0, 0.0, 0), ("detached", smd, 0.0, 0), ("submerged", sms, 0.0, 0), ("20 m once", sm0, 20.0, 0), ("detached + 20 m once", smd, 20.0, 0), ("submerged + 20 m once", sms, 20.0, 0),
                                    ("10 m every 10 yr", sm0, 10.0, 10), ("detached + 10 m every 10 yr", smd, 10.0, 10), ("submerged + 10 m every 10 yr", sms, 10.0, 10), ("20 m every 10 yr", sm0, 20.0, 10)):
                extra = ms.nourishment(zone, X, 2030, ev, D) if X > 0 else None
                r, _ = res(vu.first_loss(name, smin=sm_, scenario=sc, extra=extra)); o[lab] = r
            out["part2"][f"{name}|{sc}"] = o
            print("%-10s %s: " % (name, sc) + " | ".join("%s %.1f" % (k, 100 * v["frac_2100"]) for k, v in o.items()))
    json.dump(out, open(f"{HERE}/out/struct_matched.json", "w"), indent=1)
