"""Relative sea level at East Coast tide gauges from the IPCC AR6 projections (medium confidence), as served by
the NASA sea level projection tool (files in data/ar6, one per PSMSL station). Scenarios: ssp119 ... ssp585 and the
warming-level families tlim1.5 ... tlim5.0 (global warming of 1.5 ... 5.0 K in 2081-2100 relative to 1850-1900).
Heights are relative to 1995-2014; quantiles 5, 17, 50, 83, 95 % every ten years."""
import json, os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
STATIONS = dict(sokcho=1365, mukho=1108, pohang=1324, ulsan=997, busan=955)
STATION_LAT = dict(sokcho=38.207, mukho=37.550, pohang=36.047, ulsan=35.502, busan=35.096)
SSP = ("ssp119", "ssp126", "ssp245", "ssp370", "ssp585")
WARMING = {1.5: "tlim1.5win0.25", 2.0: "tlim2.0win0.25", 3.0: "tlim3.0win0.25", 4.0: "tlim4.0win0.25", 5.0: "tlim5.0win0.25"}
Q = np.array([0.05, 0.17, 0.50, 0.83, 0.95])
ZQ = norm.ppf(Q)
_cache = {}


def table(station, scenario, process="total"):
    """(years, heights[5 quantiles, n years]) in metres."""
    if station not in _cache:
        _cache[station] = json.load(open(f"{HERE}/data/ar6/psmsl_{STATIONS[station]}.json"))
    for r in _cache[station]:
        if r["process"] == process and r["confidence"] == "medium" and r["scenario"] == scenario:
            return np.array(r["year"]), np.array([r[f"height_{q}"] for q in (5, 17, 50, 83, 95)])
    raise KeyError((station, scenario, process))


def rise(station, scenario, years, u=0.5, base=2021.0):
    """Sea-level rise [m] since `base` along the quantile path u (scalar or array, one path per value) at the
    given years. Between the tabulated quantiles the height is interpolated linearly in the normal score and
    extrapolated with the end slopes (u clipped to 1-99 %)."""
    yr, h = table(station, scenario)
    z = norm.ppf(np.clip(np.atleast_1d(np.asarray(u, float)), 0.01, 0.99))
    hz = np.empty((z.size, yr.size))
    for k in range(yr.size):
        hz[:, k] = np.interp(z, ZQ, h[:, k])
        lo, hi = z < ZQ[0], z > ZQ[-1]
        hz[lo, k] = h[0, k] + (z[lo] - ZQ[0]) * (h[1, k] - h[0, k]) / (ZQ[1] - ZQ[0])
        hz[hi, k] = h[-1, k] + (z[hi] - ZQ[-1]) * (h[-1, k] - h[-2, k]) / (ZQ[-1] - ZQ[-2])
    f = PchipInterpolator(yr, hz, axis=1)
    out = f(np.asarray(years, float)) - f(base)[:, None]
    return out[0] if np.ndim(u) == 0 else out


if __name__ == "__main__":
    yrs = np.array([2030, 2050, 2070, 2100.0])
    for sc in SSP + tuple(WARMING.values()):
        print("%-16s" % sc, " ".join("%d: %.2f (%.2f-%.2f)" % (y, *rise("mukho", sc, [y], np.array([.5, .17, .83]))[:, 0]) for y in yrs))
