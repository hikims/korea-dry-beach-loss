"""Compare the outputs of the C++ drivers of code/ (code/out) with the outputs of the former Python/numba scripts
(archive/reference_outputs/code/out).

  deterministic outputs (numba RNG reproduced exactly): exact equality of every array / JSON value
  Monte Carlo outputs of the sheltered theory (numpy default_rng normals are not reproduced): differences, optionally
  set against the spread between two C++ runs with different seeds (--spread DIR, a run of
  cpp/bin/code_shelter_theory --seed-offset K --outdir DIR)

Run from the project folder:  python3 cpp/tests/check_code.py [--spread DIR]"""
import argparse
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NEW = os.path.join(ROOT, "code", "out")
REF = os.path.join(ROOT, "archive", "reference_outputs", "code", "out")
ap = argparse.ArgumentParser()
ap.add_argument("--spread", help="folder with a second C++ run of code_shelter_theory (other seeds)")
args = ap.parse_args()
TIMING = {"seconds"}


def jl(folder, name):
    return json.load(open(os.path.join(folder, name)))


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def walk(a, b, path, bad, skip=TIMING):
    """Exact comparison of two JSON trees; collects the paths that differ."""
    if isinstance(b, dict):
        if not isinstance(a, dict) or list(a) != list(b):
            bad.append((path, "keys differ"))
            return
        for k in b:
            if k not in skip:
                walk(a[k], b[k], f"{path}/{k}", bad, skip)
    elif isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            bad.append((path, "length differs"))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", bad, skip)
    elif not same(a, b):
        bad.append((path, f"{a!r} vs {b!r}"))


def npz_exact(name, keys=None):
    a, r = np.load(os.path.join(NEW, name)), np.load(os.path.join(REF, name))
    bad = []
    if keys is None and a.files != r.files:
        bad.append(f"key list differs: {set(a.files) ^ set(r.files)}")
    for k in keys or r.files:
        if a[k].dtype != r[k].dtype or a[k].shape != r[k].shape:
            bad.append(f"{k}: dtype/shape {a[k].dtype}{a[k].shape} vs {r[k].dtype}{r[k].shape}")
        elif not np.array_equal(a[k], r[k], equal_nan=a[k].dtype.kind == "f"):
            bad.append(f"{k}: max diff {np.nanmax(np.abs(a[k].astype(float) - r[k].astype(float))):.3e}")
    return bad


def report(title, bad, n=None):
    print(f"  {title:52s} {'bit-identical' if not bad else 'DIFFERS'}" + (f"  ({n} items)" if n else ""))
    for b in bad[:12]:
        print("      ", b)
    if len(bad) > 12:
        print(f"       ... {len(bad) - 12} more")


print("=" * 100)
print("Deterministic outputs (exact equality)")
for name in ("ensemble.npz", "shelter.npz"):
    report(name, npz_exact(name), len(np.load(os.path.join(REF, name)).files))
for name in ("params.json", "shelter.json", "erosion_images.json", "figures_shelter_summary.json"):
    bad = []
    walk(jl(NEW, name), jl(REF, name), "", bad)
    report(name + (" (timing fields ignored)" if name == "shelter.json" else ""), bad)
# diagnostic simulations: every field that does not come from the theory
bad = []
dn, dr = jl(NEW, "shelter_theory_diag.json"), jl(REF, "shelter_theory_diag.json")
walk(dn, dr, "", bad, skip={"theory_rate", "theory_first_passage_rate", "theory_nu", "ratio_rate", "ratio_first_passage"})
report("shelter_theory_diag.json, simulation fields", bad)
# single-storm PDE runs of run_shelter_theory (columns of storm_rows that come from the PDE)
sr_n = np.load(os.path.join(NEW, "shelter_theory.npz"))["storm_rows"]
sr_r = np.load(os.path.join(REF, "shelter_theory.npz"))["storm_rows"]
pde_cols = [0, 1, 2, 3, 4, 6, 9]
report("shelter_theory.npz storm_rows, PDE columns", [] if np.array_equal(sr_n[:, pde_cols], sr_r[:, pde_cols]) else
       [f"max diff {np.abs(sr_n[:, pde_cols] - sr_r[:, pde_cols]).max():.3e}"])

print("=" * 100)
print("Deterministic theory (no random numbers; eigenvectors from a different eigen solver)")
th_cols = [5, 8, 10]
print(f"  storm_rows theory columns (storm map): max |diff| {np.abs(sr_n[:, th_cols] - sr_r[:, th_cols]).max():.2e} m")
loc_ok = (sr_n[:, 7] == sr_r[:, 7]) | (np.abs(np.minimum(sr_n[:, 7], 2000 - sr_n[:, 7]) - np.minimum(sr_r[:, 7], 2000 - sr_r[:, 7])) == 0)
print(f"  storm_rows theory location: equal or mirror image (flat/symmetric profiles) in {loc_ok.mean() * 100:.0f} % of rows")
tn, tr = jl(NEW, "shelter_theory.json"), jl(REF, "shelter_theory.json")
d = max(abs(tn[k] - tr[k]) for k in tr if k.startswith("A_"))
print(f"  shelter_theory.json A_* (single-storm statistics): max |diff| {d:.2e}")

print("=" * 100)
print("Monte Carlo theory (code_shelter_theory): C++ - Python reference" + ("   [C++ seed spread]" if args.spread else ""))
sp = jl(args.spread, "shelter_theory.json") if args.spread else None
cases = [k for k in tr if not k.startswith("A_")]
groups = {
    "profile mean, max |theory - sim| (m)": ["prof_mean_max_diff_m"],
    "profile s.d., max |theory - sim| (m)": ["prof_sd_max_diff_m"],
    "clump excess nu(30 m), nu(40 m)": ["nu_30", "nu_40"],
    "frac lost by 2100, clump (none/low/high)": [f"frac_2100_{s}_clump" for s in ("none", "low", "high")],
    "frac lost by 2100, raw (none/low/high)": [f"frac_2100_{s}_raw" for s in ("none", "low", "high")],
    "quartile years, clump (yr)": [f"q{q}_{s}_clump" for q in (25, 50, 75) for s in ("none", "low", "high")],
    "first-loss distance median, theory (m)": [f"loc_dist_median_m_{s}_theory" for s in ("none", "low", "high")],
    "share within 100 m, theory": [f"loc_within_100m_{s}_theory" for s in ("none", "low", "high")],
}


def diffs(a, b, keys):
    out = []
    for c in cases:
        for k in keys:
            x, y = a[c].get(k), b[c].get(k)
            if x is None or y is None:
                continue
            if isinstance(x, float) and isinstance(y, float) and (math.isnan(x) or math.isnan(y)):
                continue
            out.append(x - y)
    return np.array(out)


print(f"  {'quantity':44s} {'n':>4s} {'mean diff':>10s} {'max |diff|':>10s} {'rms diff':>10s}" +
      (f" {'rms spread':>11s} {'max spread':>11s}" if sp else ""))
for g, keys in groups.items():
    dd = diffs(tn, tr, keys)
    line = f"  {g:44s} {dd.size:4d} {dd.mean():10.4f} {np.abs(dd).max():10.4f} {np.sqrt((dd ** 2).mean()):10.4f}"
    if sp:
        ds = diffs(tn, sp, keys)
        line += f" {np.sqrt((ds ** 2).mean()):11.4f} {np.abs(ds).max():11.4f}"
    print(line)
nn = np.load(os.path.join(NEW, "shelter_theory.npz"))
rr = np.load(os.path.join(REF, "shelter_theory.npz"))
ss = np.load(os.path.join(args.spread, "shelter_theory.npz")) if args.spread else None
print(f"  shelter_theory.npz keys and shapes identical: {nn.files == rr.files and all(nn[k].shape == rr[k].shape for k in rr.files)}")
print("  down-crossing rate haz(b) [1/yr], relative difference at b = 20, 30, 40, 50 m:")
ib = [np.argmin(np.abs(nn["bgrid"] - b)) for b in (20, 30, 40, 50)]
for c in [str(x) for x in nn["cases"]]:
    rel = nn["haz_" + c][ib] / rr["haz_" + c][ib] - 1
    line = f"    {c:10s} vs Python " + " ".join(f"{v:+7.3f}" for v in rel)
    if ss is not None:
        rel2 = nn["haz_" + c][ib] / ss["haz_" + c][ib] - 1
        line += "    C++ seed spread " + " ".join(f"{v:+7.3f}" for v in rel2)
    print(line)
print("  first-passage fraction by 2100 at W0 = 60 m (frac_clump_*), max |diff| over widths and scenarios:")
for c in [str(x) for x in nn["cases"]]:
    k = [f"frac_clump_{s}_{c}" for s in ("none", "low", "high")]
    d1 = max(np.abs(nn[x] - rr[x]).max() for x in k)
    line = f"    {c:10s} vs Python {d1:.4f}"
    if ss is not None:
        line += f"    C++ seed spread {max(np.abs(nn[x] - ss[x]).max() for x in k):.4f}"
    print(line)

print("=" * 100)
print("shelter_theory_diag.json theory fields (from the Monte Carlo theory): relative difference of theory_first_passage_rate")
for c in ("base", "E", "EG", "EG_600"):
    a, b = np.array(dn[c]["theory_first_passage_rate"]), np.array(dr[c]["theory_first_passage_rate"])
    print(f"    {c:8s} " + " ".join(f"{v:+7.3f}" for v in a / b - 1))
print("=" * 100)
print("figures_shelter_theory_summary.json (summary of the theory figures)")
fn, fr = jl(NEW, "figures_shelter_theory_summary.json"), jl(REF, "figures_shelter_theory_summary.json")
for k in ("frac_2100_theory_minus_sim_mean", "frac_2100_theory_minus_sim_rms", "year_theory_minus_sim_mean",
          "year_theory_minus_sim_rms", "location_EG_high_tv_distance", "storm_EG_rel_err_max"):
    print(f"    {k:40s} C++ {fn[k]:10.4f}   Python {fr[k]:10.4f}")
ov = np.array(fn["mode_overlap_with_cosine"]) - np.array(fr["mode_overlap_with_cosine"])
print(f"    mode_overlap_with_cosine max |diff| {np.abs(ov).max():.2e}, mode_decay_ratio max |diff| "
      f"{np.abs(np.array(fn['mode_decay_ratio_to_cosine']) - np.array(fr['mode_decay_ratio_to_cosine'])).max():.2e}")
