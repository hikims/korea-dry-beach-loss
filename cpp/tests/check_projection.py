"""Compare the outputs of the C++ projection drivers (projection/out) with the archived Python results
(archive/reference_outputs/projection/out). Run from anywhere:  python3 cpp/tests/check_projection.py [names...]

Arrays: exact equality (NaN == NaN), otherwise the number of differing elements and the largest difference.
JSON: every number compared; exact, or the largest absolute / relative difference and the leaf with it.
CSV: line by line. The reasons expected for non-identical files are listed in REASON.

The Mangsang drivers (ensemble, struct) read the calibrated parameters from calibration/out_mangsang/calibration_base.json.
To compare against the archive when that file has been recomputed, run them with
COAST_CALIBRATION_BASE=archive/reference_outputs/calibration/out_mangsang/calibration_base.json (absolute path)."""
import csv, glob, json, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NEW = os.path.join(ROOT, "projection", "out")
REF = os.path.join(ROOT, "archive", "reference_outputs", "projection", "out")

# outputs written by the C++ drivers (inputs written by the image-processing scripts are not listed)
FILES = (["ens_calibrated.npz", "ens_rotation.npz", "ens_idealised.npz", "ensemble_meta.json", "vuln_mangsang.json",
          "vuln_mangsang.npz", "measures_mangsang.json", "struct_mangsang.json", "struct_matched.json", "reg_vuln.json",
          "reg_summary.json", "reg_ranking.csv", "figures_proj.json", "salient_compare.json", "salient_profiles.npz",
          "salient_model.npz", "struct/meta.json", "struct/meta_matched.json"]
         + sorted(os.path.relpath(p, REF) for p in glob.glob(os.path.join(REF, "struct", "*.npz"))))

REASON = {
    "salient_compare.json": "least squares by LAPACK gelsd (numpy) vs Householder QR (C++) for the seasonal fit and the quadratic trend",
    "salient_profiles.npz": "same as salient_compare.json (seasonally adjusted yearly medians)",
    "salient_model.npz": "the archived file predates the last refinement of out/salient_structures.json (the current "
                         "Python salient_model.py gives the C++ values)",
}


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, x


def cmp_json(a, b):
    fa, fb = dict(flat(a)), dict(flat(b))
    if list(fa) != list(fb):
        miss = set(fb) - set(fa); extra = set(fa) - set(fb)
        if miss or extra:
            return False, f"keys differ: missing {sorted(miss)[:4]} extra {sorted(extra)[:4]}"
        return False, "key order differs"
    nd, worst, wk, worst_rel, nflip = 0, 0.0, "", 0.0, 0
    for k in fa:
        x, y = fa[k], fb[k]
        if isinstance(x, bool) or isinstance(y, bool) or isinstance(x, str) or isinstance(y, str) or x is None or y is None:
            if x != y:
                nd += 1; nflip += 1; wk = wk or k
            continue
        if type(x) != type(y):
            nd += 1; wk = wk or f"{k} (type {type(x).__name__} vs {type(y).__name__})"
            continue
        if x == y or (x != x and y != y):
            continue
        nd += 1
        d = abs(x - y); r = d / max(abs(x), abs(y))
        if d > worst:
            worst, wk = d, k
        worst_rel = max(worst_rel, r)
    if nd == 0:
        return True, f"identical ({len(fa)} values)"
    return False, f"{nd} of {len(fa)} values differ, max abs {worst:.3g} rel {worst_rel:.3g} at {wk}" + (f", {nflip} non-numeric" if nflip else "")


def cmp_npz(a, b):
    ka, kb = set(a.files), set(b.files)
    if ka != kb:
        return False, f"keys differ: missing {sorted(kb - ka)[:4]} extra {sorted(ka - kb)[:4]}"
    bad, tot, msg = 0, 0, []
    for k in b.files:
        x, y = a[k], b[k]
        tot += 1
        if x.dtype != y.dtype or x.shape != y.shape:
            bad += 1; msg.append(f"{k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}"); continue
        if np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            continue
        bad += 1
        if x.dtype.kind in "fiu":
            d = np.abs(x.astype(float) - y.astype(float)); n = int((d > 0).sum() + (np.isnan(x) != np.isnan(y)).sum()) if x.dtype.kind == "f" else int((d > 0).sum())
            msg.append(f"{k}: {n}/{x.size} differ, max {np.nanmax(d):.3g}")
        else:
            msg.append(f"{k}: differs")
    if bad == 0:
        return True, f"identical ({tot} arrays, {sum(b[k].size for k in b.files)} values)"
    return False, f"{bad} of {tot} arrays differ: " + "; ".join(msg[:4])


def cmp_csv(pa, pb):
    la, lb = open(pa, encoding="utf-8-sig").read().splitlines(), open(pb, encoding="utf-8-sig").read().splitlines()
    if la == lb:
        return True, f"identical ({len(lb)} lines)"
    nd = sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb))
    return False, f"{nd} of {len(lb)} lines differ"


def main(names):
    rows = []
    for f in names:
        pa, pb = os.path.join(NEW, f), os.path.join(REF, f)
        if not os.path.exists(pb):
            rows.append((f, "-", "no reference")); continue
        if not os.path.exists(pa):
            rows.append((f, "MISSING", "")); continue
        if f.endswith(".npz"):
            ok, m = cmp_npz(np.load(pa), np.load(pb))
        elif f.endswith(".json"):
            ok, m = cmp_json(json.load(open(pa)), json.load(open(pb)))
            if ok and open(pa, "rb").read() != open(pb, "rb").read():
                m += ", text differs"
        else:
            ok, m = cmp_csv(pa, pb)
        rows.append((f, "OK" if ok else "DIFF", m + ("" if ok or f not in REASON else f"  [{REASON[f]}]")))
    w = max(len(r[0]) for r in rows)
    for r in rows:
        print(f"{r[0]:<{w}}  {r[1]:<7} {r[2]}")
    print(f"\n{sum(r[1] == 'OK' for r in rows)} identical, {sum(r[1] == 'DIFF' for r in rows)} differing, {sum(r[1] == 'MISSING' for r in rows)} missing")


if __name__ == "__main__":
    main(sys.argv[1:] or FILES)
