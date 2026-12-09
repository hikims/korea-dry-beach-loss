"""Comparison of the C++ calibration drivers with the outputs of the former Python/numba code
(archive/reference_outputs/calibration).

  python cpp/tests/check_calibration.py            # all checks
  python cpp/tests/check_calibration.py --no-run   # only compare existing files (no re-evaluation runs)

A. random streams: numpy default_rng standard_normal (ziggurat) and rng.choice of the bootstrap   -> bit for bit
B. deterministic re-evaluation with the reference parameters (scratch copy of the reference outputs in
   cpp/tests/out/calibration_root, run with COAST_CAL_ROOT): calibration_calibrate --eval for every tag,
   calibration_placebo, calibration_check_empirical, calibration_figdata + figure scripts
   -> model fields, observations, set-up scale, sun term bit for bit; least-squares results (LAPACK SVD there,
      Householder QR here) to ~1e-12; PNG figures pixel for pixel
C. the production outputs in calibration/out*/ (new optimiser runs): optimiser results within tolerances, and the
   parts of twin.json and uncertainty.json that do not depend on the optimiser path.
Needs: cpp/bin/calibration_* built (cmake ... -DCOAST_AREAS=calibration)."""
import json, os, shutil, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CAL = os.path.join(ROOT, "calibration")
REF = os.path.join(ROOT, "archive", "reference_outputs", "calibration")
BIN = os.path.join(ROOT, "cpp", "bin")
SCR = os.path.join(ROOT, "cpp", "tests", "out", "calibration_root")
PY = sys.executable
SITES = {"gungchon": ("out", "fig", ("base", "sun", "free")), "mangsang": ("out_mangsang", "fig_mangsang", ("base", "sun", "trend"))}
FAIL = []


def report(name, ok, msg):
    print("  %-58s %-4s %s" % (name, "ok" if ok else "FAIL", msg))
    if not ok:
        FAIL.append(name)


def flat(j, p=""):
    if isinstance(j, dict):
        for k, v in j.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(j, list):
        for i, v in enumerate(j):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, j


def num_diff(a, b):
    """(max relative difference, max absolute difference, n differing, n) over the common numeric leaves."""
    A, B = dict(flat(a)), dict(flat(b))
    rel = ab = 0.0
    nd = n = 0
    for k, y in B.items():
        x = A.get(k)
        if isinstance(y, bool) or not isinstance(y, (int, float)) or not isinstance(x, (int, float)):
            if x != y and not (k.endswith("seconds")):
                nd += 1; rel = ab = np.inf
            continue
        n += 1
        if x == y or (x != x and y != y):
            continue
        nd += 1
        ab = max(ab, abs(x - y)); rel = max(rel, abs(x - y) / max(abs(y), 1e-300))
    return rel, ab, nd, n, set(B) - set(A) - {"/seconds"}


def cmp_json(name, a, b, atol, rtol, skip=()):
    A, B = json.load(open(a)), json.load(open(b))
    for k in skip:
        A.pop(k, None); B.pop(k, None)
    bad = []
    missing = set(dict(flat(B))) - set(dict(flat(A)))
    FA = dict(flat(A))
    for k, y in flat(B):
        x = FA.get(k)
        if isinstance(y, (int, float)) and not isinstance(y, bool) and isinstance(x, (int, float)):
            if not (x == y or (x != x and y != y) or abs(x - y) <= atol + rtol * abs(y)):
                bad.append((k, x, y))
        elif x != y:
            bad.append((k, x, y))
    rel, ab, nd, n, _ = num_diff(A, B)
    report(name, not bad and not missing, f"{n} numbers, {nd} not bitwise, max rel {rel:.1e}, max abs {ab:.1e}"
           + (f"; {len(bad)} beyond tolerance, e.g. {bad[0]}" if bad else "") + (f"; missing {sorted(missing)[:3]}" if missing else ""))


def cmp_npz(name, a, b, exact=(), rtol=1e-11):
    A, B = np.load(a), np.load(b)
    msgs, ok = [], True
    for k in B.files:
        if k not in A.files or A[k].dtype != B[k].dtype or A[k].shape != B[k].shape:
            ok = False; msgs.append(f"{k}: key/dtype/shape"); continue
        x, y = A[k], B[k]
        if np.array_equal(x, y, equal_nan=y.dtype.kind == "f"):
            msgs.append(f"{k}=")
            continue
        if k in exact or y.dtype.kind != "f":
            ok = False; msgs.append(f"{k}: NOT bitwise"); continue
        same_nan = np.array_equal(np.isnan(x), np.isnan(y))
        r = np.nanmax(np.abs(x - y)) / max(np.nanmax(np.abs(y)), 1e-300)
        ok &= bool(same_nan and r <= rtol)
        msgs.append(f"{k}~{r:.0e}")
    report(name, ok, " ".join(msgs))


def cmp_png(name, a, b):
    import matplotlib.image as mi
    A, B = mi.imread(a), mi.imread(b)
    same = A.shape == B.shape and np.array_equal(A, B)
    frac = 1.0 if A.shape != B.shape else float((np.abs(A - B).max(axis=-1) > 0).mean())
    report(name, same, "pixel-identical" if same else f"{100 * frac:.3f} % of pixels differ")


def run(cmd, env=None, cwd=None):
    r = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout)
        raise SystemExit(f"failed: {cmd}")
    return r.stdout


def part_a():
    print("A. random streams (numpy default_rng)")
    run([os.path.join(BIN, "calibration_selftest")])
    d = np.load(os.path.join(ROOT, "cpp", "tests", "out", "calibration_selftest.npz"))
    for s in (10, 13, 20261208):
        report(f"standard_normal seed {s} (200000 values)", np.array_equal(d[f"normal_{s}"], np.random.default_rng(s).standard_normal(200000)), "bitwise")
    ok = all(np.array_equal(d[f"choice{n}_{s}"], np.random.default_rng(1000 + s).choice(np.arange(n), n, replace=True))
             for s in (0, 1, 63, 79) for n in (36, 18))
    report("bootstrap rng.choice streams", ok, "identical")


def part_b():
    print("B. deterministic re-evaluation with the reference parameters (scratch root)")
    if os.path.exists(SCR):
        shutil.rmtree(SCR)
    os.makedirs(SCR)
    os.symlink(os.path.join(CAL, "data"), os.path.join(SCR, "data"))
    for site, (out, fig, tags) in SITES.items():
        shutil.copytree(os.path.join(REF, out), os.path.join(SCR, out))
        os.makedirs(os.path.join(SCR, fig))
    env = dict(os.environ, COAST_CAL_ROOT=SCR)
    for site, (out, fig, tags) in SITES.items():
        for tag in tags:
            log = run([os.path.join(BIN, "calibration_calibrate"), "--site", site, tag, "--eval"], env)
            line = [l for l in log.splitlines() if l.startswith("eval:")][0]
            st, rc = float(line.split()[3].rstrip(",")), float(line.split()[-1])
            report(f"{site} calibration_{tag}: cost at the stored theta", abs(rc - st) <= 1e-13 * abs(st), f"stored {st!r}, C++ {rc!r}")
            cmp_npz(f"{site} calibration_{tag}.npz", os.path.join(SCR, out, f"calibration_{tag}.npz"), os.path.join(REF, out, f"calibration_{tag}.npz"),
                    exact=("theta", "S", "obs", "s", "w", "sun", "t"))
            cmp_json(f"{site} calibration_{tag}.json", os.path.join(SCR, out, f"calibration_{tag}.json"), os.path.join(REF, out, f"calibration_{tag}.json"),
                     1e-10, 1e-10)
        # the evaluation rewrote calibration_*; restore the reference files for the downstream drivers
        for f in os.listdir(os.path.join(REF, out)):
            shutil.copy(os.path.join(REF, out, f), os.path.join(SCR, out, f))
    run([os.path.join(BIN, "calibration_placebo"), "--site", "mangsang"], env)
    cmp_json("mangsang placebo.json", os.path.join(SCR, "out_mangsang", "placebo.json"), os.path.join(REF, "out_mangsang", "placebo.json"), 1e-10, 1e-10)
    run([os.path.join(BIN, "calibration_check_empirical"), "--site", "mangsang"], env)
    cmp_json("mangsang empirical_check.json", os.path.join(SCR, "out_mangsang", "empirical_check.json"),
             os.path.join(REF, "out_mangsang", "empirical_check.json"), 1e-10, 1e-10)
    for site, (out, fig, tags) in SITES.items():
        run([os.path.join(BIN, "calibration_figdata"), "--site", site], env)
        script = "make_figures.py" if site == "gungchon" else "make_figures_s2.py"
        run([PY, os.path.join(CAL, script)], dict(env, COAST_SITE=site), cwd=SCR)
        cmp_json(f"{site} figures_summary.json", os.path.join(SCR, out, "figures_summary.json"), os.path.join(REF, out, "figures_summary.json"), 1e-10, 1e-10)
        for f in sorted(os.listdir(os.path.join(SCR, fig))):
            if f.endswith(".png"):
                cmp_png(f"{site} {fig}/{f}", os.path.join(SCR, fig, f), os.path.join(REF, fig, f))


def part_c():
    print("C. production outputs in calibration/out*/ against the reference (optimiser results)")
    for site, (out, fig, tags) in SITES.items():
        for tag in tags:
            a, b = json.load(open(os.path.join(CAL, out, f"calibration_{tag}.json"))), json.load(open(os.path.join(REF, out, f"calibration_{tag}.json")))
            rc = (a["cost"] - b["cost"]) / b["cost"]
            th = max(abs(a["theta"][k] - b["theta"][k]) / max(abs(b["theta"][k]), 1e-12) for k in b["theta"])
            report(f"{site} calibration_{tag}: cost (C++ - ref)/ref", rc <= 1e-3, f"{rc:+.1e}; max rel theta diff {th:.1e}")
            rel, ab, nd, n, _ = num_diff(a, b)
            print(f"      calibration_{tag}.json: {nd} of {n} numbers not bitwise, max rel diff {rel:.1e}")
        # uncertainty: bootstrap weights are numpy's stream, the refits use the C++ differential evolution
        a, b = json.load(open(os.path.join(CAL, out, "uncertainty.json"))), json.load(open(os.path.join(REF, out, "uncertainty.json")))
        pc = np.array(a["profile_cost"]); pr = np.array(b["profile_cost"])
        report(f"{site} uncertainty: kappa profile cost (Nelder-Mead from same starts)", bool(np.all(pc <= pr * (1 + 1e-3))),
               f"max rel diff {np.max(np.abs(pc - pr) / pr):.1e}, C++ lower at {int(np.sum(pc < pr - 1e-9))} of {pc.size} points")
        qa, qb = a["quantiles_5_25_50_75_95"], b["quantiles_5_25_50_75_95"]
        med = {k: (qa[k][2], qb[k][2]) for k in qb}
        print("      bootstrap medians C++/ref: " + ", ".join(f"{k} {x:.4g}/{y:.4g}" for k, (x, y) in med.items())
              + f"; share model better {a['share_model_better']:.2f}/{b['share_model_better']:.2f}"
              + f"; val RMSE diff median {a['val_rmse_difference'][2]:+.2f}/{b['val_rmse_difference'][2]:+.2f}")
        # twin: synthetic data are bit for bit the same, so the truth-based quantities must agree
        a, b = json.load(open(os.path.join(CAL, out, "twin.json"))), json.load(open(os.path.join(REF, out, "twin.json")))
        keys = ("cost_truth", "val_rmse_no_dynamics", "val_rmse_truth", "sd_true_mean", "sd_true_rot")
        worst = max(abs(x[k] - y[k]) / abs(y[k]) for x, y in zip(a["runs"], b["runs"]) for k in keys)
        report(f"{site} twin: truth/noise-only quantities of 16 runs", worst < 1e-10, f"max rel diff {worst:.1e}")
        cf = [(x["cost_fit"] - y["cost_fit"]) / y["cost_fit"] for x, y in zip(a["runs"], b["runs"])]
        report(f"{site} twin: fitted cost (C++ - ref)/ref per run", max(cf) <= 1e-2,
               f"min {min(cf):+.1e} max {max(cf):+.1e}, C++ lower in {sum(c < 0 for c in cf)} of 16")
        vm = [(x["val_rmse_model"] - y["val_rmse_model"]) for x, y in zip(a["runs"], b["runs"])]
        print(f"      twin blind RMSE of the fitted model, C++ - ref: max |diff| {max(map(abs, vm)):.2f} m")
        if site == "mangsang":
            for f in ("placebo.json", "empirical_check.json"):
                cmp_json(f"{site} {f} (production)", os.path.join(CAL, out, f), os.path.join(REF, out, f), 1e-6, 1e-6)


if __name__ == "__main__":
    part_a()
    if "--no-run" not in sys.argv:
        part_b()
    part_c()
    print("\nall checks passed" if not FAIL else f"\n{len(FAIL)} check(s) failed: {FAIL}")
    sys.exit(1 if FAIL else 0)
