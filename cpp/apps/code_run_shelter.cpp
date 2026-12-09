// Sheltering by the end structures: verification and ensembles (port of code/run_shelter.py).
// Reads code/out/params.json, code/out/ensemble.npz; writes code/out/shelter.json and code/out/shelter.npz.
//
// Cases (forcing seeds of code_run_ensemble, each re-centred so that the stationary mean shoreline is 0):
//   base no sheltering; E sheltered energy and angle (ell 300 m, K2/K1 0); EG ... plus the wave-height-gradient
//   transport (K2/K1 0.5, main case); EG1 (K2/K1 1); EG_lee lee structure only; EG_smooth smoothed K_d;
//   EG_100 ... EG_600 other structure lengths.
#include <chrono>
#include <cmath>
#include <cstdio>

#include "coast/code/npfun.hpp"
#include "coast/code/shelter_fast.hpp"
#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/npy.hpp"
#include "coast/paths.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::code;

int main() {
  const std::string od = project_root() + "/code/out";
  const Json meta = Json::load(od + "/params.json");
  const Params p = Params::from_json(meta.at("params"));
  const double W_CRIT = meta.at("W_CRIT").num(), W_MAIN = meta.at("W_MAIN").num();
  const int YEAR0 = int(meta.at("YEAR0").integer());
  const double b0 = p.at("b_centred"), L = p.at("L"), dtf = p.at("dtf"), tb = p.at("tan_beta");
  const int N = int(p.at("N"));
  const double dy = L / N;
  const WaveVec w = wave_vector(p);
  NpzMap ens0 = load_npz(od + "/ensemble.npz");
  const std::vector<double> t = ens0.at("t_yr").as<double>(), widths = ens0.at("widths").as<double>();
  const size_t nt = t.size();
  const std::vector<std::pair<std::string, std::vector<double>>> Bs = {
      {"none", std::vector<double>(nt, 0.0)}, {"low", ens0.at("B_low").as<double>()}, {"high", ens0.at("B_high").as<double>()}};
  auto EPS = [&](double r) { return std::sqrt(2.0) * r / tb; };
  struct Case { std::string name; int mode; double ell, ratio; };
  const std::vector<Case> CASES = {{"base", 0, 300.0, 0.0},     {"E", 1, 300.0, 0.0},      {"EG", 1, 300.0, 0.5},
                                   {"EG1", 1, 300.0, 1.0},      {"EG_lee", 2, 300.0, 0.5}, {"EG_smooth", 3, 300.0, 0.5},
                                   {"EG_100", 1, 100.0, 0.5},   {"EG_600", 1, 600.0, 0.5}, {"EG_150", 1, 150.0, 0.5},
                                   {"EG_450", 1, 450.0, 0.5}};
  auto coefs = [&](double b, double ce, double ca) {
    return Coefs{p.at("Dc"), p.at("kappa"), p.at("a"), b, ce, ca};
  };
  const Coefs cb0 = coefs(b0, p.at("c_ero"), p.at("c_acc"));
  Json res = Json::object();
  Npz z;
  z.add("widths", widths);
  std::vector<double> y(N);
  for (int i = 0; i < N; ++i) y[i] = (i + 0.5) * dy;
  z.add("y", y);
  auto T0 = std::chrono::steady_clock::now();
  {  // the faster sheltered solver of this area must agree bit for bit with the core solver
    for (int mode : {0, 1, 2, 3}) {
      const Coefs c = coefs(b0, p.at("c_ero"), p.at("c_acc"));
      auto a = run_ensemble_sh(6, 2, 1, 900, N, L, c, dtf, w, 0.4, 300.0, tb, mode, EPS(0.5));
      auto f = run_ensemble_sh_fast(6, 2, 1, 900, N, L, c, dtf, w, 0.4, 300.0, tb, mode, EPS(0.5));
      if (a.mean.v != f.mean.v || a.smin.v != f.smin.v || a.imin.v != f.imin.v || a.prof.v != f.prof.v ||
          a.prof2.v != f.prof2.v) {
        std::fprintf(stderr, "run_ensemble_sh_fast differs from the core solver (mode %d)\n", mode);
        return 1;
      }
    }
    std::printf("fast sheltered solver: bit-identical to the core solver\n");
  }

  // ---------------------------------------------------------------- verification
  Json ver = Json::object();
  const int steps_y = int(HOURS_PER_YEAR / dtf);
  {  // V2 sand conservation of the transport terms (cross-shore term off)
    Forcing f = make_forcing(3 * steps_y, dtf, 11, w, nullptr, nullptr, 0.0);
    auto o = solve_single_sh_fast(std::vector<double>(N, 0.0), f.E, f.phi, std::vector<double>(f.E.size() + 1, 0.0), dtf, dy,
                             coefs(b0, 0.0, 0.0), 0.4, 8, 300.0, tb, 1, EPS(0.5));
    double mx = 0.0;
    for (size_t r = 0; r < o.dim(0); ++r) mx = std::max(mx, std::abs(np_sum(o.row(r), N) / N));
    ver["V2_mean_drift_no_cross_shore_m"] = mx;
    ver["V2_shoreline_range_m"] = ptp(o.data(), o.size());
  }
  {  // V3 steady planform under constant normal waves: 2 sin(ang) = eps2 dH/dy, ang = -arctan S_y
    const double Ec = 0.25, eps = EPS(0.5);
    const int ns = 40000;
    auto oo = solve_single_sh_fast(std::vector<double>(N, 0.0), std::vector<double>(ns, Ec), std::vector<double>(ns, 0.0),
                              std::vector<double>(ns + 1, 0.0), dtf, dy, coefs(b0, 0.0, 0.0), 0.4, ns, 300.0, tb, 1, eps);
    std::vector<double> psi0, psiL, Kd(N, 1.0);
    ray_angles(N, L, 300.0, psi0, psiL);
    kd_profile(Kd.data(), N, Ec, 0.0, psi0.data(), psiL.data(), 300.0, tb, 1);
    std::vector<double> S_an(N, 0.0);
    double cum = 0.0;
    for (int j = 0; j < N - 1; ++j) {
      const double dH = 4.0 * std::sqrt(Ec) * (Kd[j + 1] - Kd[j]) / dy;
      const double slope = -std::tan(std::asin(0.5 * eps * dH));
      cum += slope * dy;
      S_an[j + 1] = cum;
    }
    const double mS = np_mean(S_an);
    double err = 0.0;
    for (int i = 0; i < N; ++i) {
      S_an[i] -= mS;
      err = std::max(err, std::abs(oo(0, i) - S_an[i]));
    }
    ver["V3_steady_planform_max_err_m"] = err;
    ver["V3_steady_planform_range_m"] = ptp(S_an.data(), N);
  }
  Forcing f12 = make_forcing(10 * steps_y, dtf, 12, w, nullptr, nullptr, 0.0);
  {  // V4 grid convergence of 50 m segment means (10 yr, stochastic forcing)
    std::vector<Nd<double>> seg;
    for (int n_ : {40, 80, 160}) {
      auto o = solve_single_sh_fast(std::vector<double>(n_, 0.0), f12.E, f12.phi, std::vector<double>(f12.E.size() + 1, 0.0), dtf,
                               L / n_, cb0, 0.4, 8, 300.0, tb, 1, EPS(0.5));
      const int k = n_ / 40;
      const size_t T = o.dim(0) - 365;
      Nd<double> s({T, 40});
      for (size_t r = 0; r < T; ++r)
        for (int c = 0; c < 40; ++c) {
          double acc = -0.0;
          for (int q = 0; q < k; ++q) acc += o(r + 365, c * k + q);
          s(r, c) = acc / k;
        }
      seg.push_back(s);
    }
    double m40 = 0.0, m80 = 0.0;
    for (size_t i = 0; i < seg[0].size(); ++i) {
      m40 = std::max(m40, std::abs(seg[0].v[i] - seg[2].v[i]));
      m80 = std::max(m80, std::abs(seg[1].v[i] - seg[2].v[i]));
    }
    ver["V4_segment_mean_max_diff_N40_N160_m"] = m40;
    ver["V4_segment_mean_max_diff_N80_N160_m"] = m80;
    std::vector<double> d2;  // seg[:, [0, -1]] is F-ordered in numpy
    for (int c : {0, 39})
      for (size_t r = 0; r < seg[0].dim(0); ++r) {
        const double d = seg[0](r, c) - seg[2](r, c);
        d2.push_back(d * d);
      }
    ver["V4_end_segment_rms_diff_N40_N160_m"] = std::sqrt(np_mean(d2));
  }
  {  // V5 superposition with sea-level rise
    auto Barr = linspace(0.0, 30.0, f12.E.size() + 1);
    for (auto& x : Barr) x = std::pow(x, 1.0);
    auto o1 = solve_single_sh_fast(std::vector<double>(N, 0.0), f12.E, f12.phi, Barr, dtf, dy, cb0, 0.4, 8, 300.0, tb, 1, EPS(0.5));
    auto o0 = solve_single_sh_fast(std::vector<double>(N, 0.0), f12.E, f12.phi, std::vector<double>(f12.E.size() + 1, 0.0), dtf,
                              dy, cb0, 0.4, 8, 300.0, tb, 1, EPS(0.5));
    double e = 0.0;
    for (size_t r = 0; r < o1.dim(0); ++r)
      for (int i = 0; i < N; ++i) e = std::max(e, std::abs(o1(r, i) - (o0(r, i) - Barr[8 + 8 * r])));
    ver["V5_superposition_max_err_m"] = e;
  }
  res["verify"] = ver;
  std::printf("%s\n", ver.dump(1).c_str());
  std::fflush(stdout);

  // ---------------------------------------------------------------- ensembles
  const int M = 1000, NY = 75, SPIN = 5;
  int iw60 = 0;
  while (widths[iw60] != W_MAIN) ++iw60;
  std::vector<int32_t> fp60_high_base;
  for (auto& cs : CASES) {
    auto t0 = std::chrono::steady_clock::now();
    const double eps2 = EPS(cs.ratio);
    auto run = [&](double b_, int M_, int ny, int seed) {
      return run_ensemble_sh_fast(M_, ny, SPIN, seed, N, L, coefs(b_, p.at("c_ero"), p.at("c_acc")), dtf, w, 0.4, cs.ell, tb,
                             cs.mode, eps2);
    };
    const double shift = mean32(run(b0, 256, 30, 900).mean.v);  // stationary mean shoreline with the base b
    const double b = b0 + p.at("a") * shift;                   // re-centre: S -> S - shift
    EnsembleShOut e = run(b, M, NY, 5000);
    Json r = Json::object();
    r["mode"] = cs.mode;
    r["ell"] = cs.ell;
    r["K2_over_K1"] = cs.ratio;
    r["eps2"] = eps2;
    r["mean_shift_m"] = shift;
    r["b"] = b;
    r["seconds"] = round1(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const std::vector<double> pm = mean_axis0(e.prof), pm2 = mean_axis0(e.prof2);
    std::vector<double> psd(N);
    for (int i = 0; i < N; ++i) psd[i] = std::sqrt(std::max(pm2[i] - pm[i] * pm[i], 0.0));
    z.add("prof_mean_" + cs.name, pm);
    z.add("prof_sd_" + cs.name, psd);
    r["residual_mean_m"] = double(mean32(e.mean.v));
    r["sd_mean_m"] = double(std32(e.mean.v));
    r["mean_profile_end_m"] = 0.5 * (pm[0] + pm[N - 1]);
    r["mean_profile_min_m"] = *std::min_element(pm.begin(), pm.end());
    r["mean_profile_min_at_m"] = (double(std::min_element(pm.begin(), pm.begin() + N / 2) - pm.begin()) + 0.5) * dy;
    r["sd_profile_end_m"] = 0.5 * (psd[0] + psd[N - 1]);
    r["sd_profile_centre_m"] = psd[N / 2];
    {
      std::vector<float> am;
      for (int m = 0; m < M; ++m)
        for (int yy = 0; yy < NY; ++yy) {
          float mn = e.smin(m, yy * 365);
          for (int d = 1; d < 365; ++d) mn = std::min(mn, e.smin(m, yy * 365 + d));
          am.push_back(mn);
        }
      r["annual_min_median_m"] = double(median32(am));
    }
    for (auto& [sk, Bk] : Bs) {
      std::vector<double> med, frac;
      for (size_t iw = 0; iw < widths.size(); ++iw) {
        const double thr = -(widths[iw] - W_CRIT);
        std::vector<int32_t> idx(M);
        for (int m = 0; m < M; ++m) {
          idx[m] = int32_t(nt + 1);
          for (size_t d = 0; d < nt; ++d)
            if (double(e.smin(m, d)) - Bk[d] <= thr) { idx[m] = int32_t(d); break; }
        }
        int nok = 0;
        for (auto v : idx) nok += v <= (int)nt;
        const double fr = double(nok) / M;
        std::vector<int32_t> srt = idx;
        std::sort(srt.begin(), srt.end());
        med.push_back(fr > 0.5 ? YEAR0 + t[srt[M / 2]] : std::nan(""));
        frac.push_back(fr);
        if ((int)iw == iw60) {
          z.add("fp60_" + sk + "_" + cs.name, idx);
          if (cs.name == "base" && sk == "high") fp60_high_base = idx;
          std::vector<int16_t> loc;
          for (int m = 0; m < M; ++m)
            if (idx[m] <= (int)nt) loc.push_back(e.imin(m, idx[m]));
          z.add("loc60_" + sk + "_" + cs.name, loc);
          r["frac_2100_" + sk] = fr;
          r["median_" + sk] = Json::num_or_null(med.back());
          r["q25_" + sk] = fr > 0.25 ? Json(YEAR0 + t[srt[M / 4]]) : Json();
          r["q75_" + sk] = fr > 0.75 ? Json(YEAR0 + t[srt[3 * M / 4]]) : Json();
          if (!loc.empty()) {
            std::vector<double> dist;
            int n100 = 0, nhalf = 0;
            for (auto l : loc) {
              const double d = double(std::min<int>(l, N - 1 - l)) * dy + dy / 2;
              dist.push_back(d);
              n100 += d <= 100;
              nhalf += l < N / 2;
            }
            r["loc_within_100m_" + sk] = double(n100) / loc.size();
            r["loc_dist_median_m_" + sk] = median(dist);
            r["loc_y_lt_half_" + sk] = double(nhalf) / loc.size();
          }
        }
      }
      z.add("median_" + sk + "_" + cs.name, med);
      z.add("frac_" + sk + "_" + cs.name, frac);
    }
    res[cs.name] = r;
    std::printf("%s %s\n", cs.name.c_str(), r.dump(0).c_str());
    std::fflush(stdout);
  }
  // consistency of the base case with code_run_ensemble
  {
    auto fp = ens0.at("fp_pde_high").as<int32_t>();
    const size_t Mm = ens0.at("fp_pde_high").dim(1);
    std::vector<int32_t> a, bb;
    for (auto v : fp60_high_base)
      if (v <= (int)nt) a.push_back(v);
    for (size_t m = 0; m < Mm; ++m)
      if (fp[iw60 * Mm + m] >= 0) bb.push_back(fp[iw60 * Mm + m]);
    res["base_matches_ensemble"] = a == bb;
  }
  z.save(od + "/shelter.npz");
  res.save(od + "/shelter.json");
  std::printf("base matches ensemble: %s\ntotal %.1f s\n", res.at("base_matches_ensemble").boolean() ? "True" : "False",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
  return 0;
}
