"""Where the sheltered first-passage theory loses accuracy: stationary crossing statistics of long simulations.
For each case 240 members x 30 yr without sea-level rise are run and the down-crossings of the alongshore minimum
are (i) counted, (ii) merged when closer than 3 or 10 days, (iii) classified by the number of storms active at the
crossing time, and (iv) reduced to a first-passage rate (first hits per year of exposure).
Reads out/shelter.json, out/shelter_theory.npz; writes out/shelter_theory_diag.json."""
import json
import numpy as np
import coastpde as cp
import coastshelter as cs

meta = json.load(open("out/params.json"))
p = meta["params"]
sh = json.load(open("out/shelter.json"))
th = np.load("out/shelter_theory.npz")
N, L, dtf = p["N"], p["L"], p["dtf"]
dy = L / N
w = cp.wave_vector(p)
spy = int(cp.HOURS_PER_YEAR / dtf)
M, NY, SP = 240, 30, 2
bars = np.array([20.0, 25.0, 30.0, 35.0, 40.0])
GAPS = (0.0, 3.0, 10.0)
res = dict(bars=bars.tolist(), years=M * NY, gaps_days=GAPS)
for name in ("base", "E", "EG", "EG_600"):
    c = sh[name]
    cnt = np.zeros((len(GAPS), bars.size)); nact = np.zeros((bars.size, 3))
    first = np.zeros(bars.size); expo = np.zeros(bars.size)
    for m in range(M):
        ns = (NY + SP) * spy
        E, phi, cat = cp.make_forcing(ns, dtf, 20000 + m, w, np.ones(ns), np.ones(ns), 0.0)
        o = cs.solve_single_sh(np.zeros(N), E, phi, np.zeros(ns + 1), dtf, dy, p["Dc"], p["kappa"], p["a"], c["b"],
                               p["c_ero"], p["c_acc"], 0.4, 1, c["ell"], p["tan_beta"], c["mode"], c["eps2"])
        Mn = o.min(axis=1)
        for j, bj in enumerate(bars):
            k = np.where((Mn[1:] < -bj) & (Mn[:-1] >= -bj))[0] + 1
            k = k[k >= SP * spy]
            if k.size:
                for g, gd in enumerate(GAPS):
                    cnt[g, j] += 1 + (np.diff(k) * dtf / 24.0 > gd).sum()
                first[j] += 1; expo[j] += (k[0] - SP * spy) * dtf / cp.HOURS_PER_YEAR
                for kk in k:                                  # storms within three widths of their peak
                    z = ((kk + 1) * dtf - cat[:, 0]) / cat[:, 2]
                    nact[j, min(int(((z > -3.0) & (z < 3.0)).sum()), 2)] += 1
            else:
                expo[j] += NY
    r = dict(rate_all=(cnt[0] / (M * NY)).tolist(), rate_merged_3d=(cnt[1] / (M * NY)).tolist(),
             rate_merged_10d=(cnt[2] / (M * NY)).tolist(), count_all=cnt[0].tolist(),
             first_passage_rate=(first / expo).tolist(), first_hits=first.tolist(),
             share_no_storm=(nact[:, 0] / np.maximum(nact.sum(axis=1), 1)).tolist(),
             share_one_storm=(nact[:, 1] / np.maximum(nact.sum(axis=1), 1)).tolist(),
             share_two_or_more=(nact[:, 2] / np.maximum(nact.sum(axis=1), 1)).tolist(),
             theory_rate=np.interp(bars, th["bgrid"], th[f"haz_{name}"]).tolist(),
             theory_first_passage_rate=np.interp(bars, th["bgrid"], th[f"hazc_{name}"]).tolist(),
             theory_nu=np.interp(bars, th["bar_c"], th[f"nu_{name}"]).tolist())
    r["ratio_rate"] = (np.array(r["theory_rate"]) / np.array(r["rate_all"])).tolist()
    r["ratio_first_passage"] = (np.array(r["theory_first_passage_rate"]) / np.array(r["first_passage_rate"])).tolist()
    res[name] = r
    print(name, json.dumps(r), flush=True)
json.dump(res, open("out/shelter_theory_diag.json", "w"), indent=1)
print("finished")
