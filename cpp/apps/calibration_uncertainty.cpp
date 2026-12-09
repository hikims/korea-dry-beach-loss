// How well are the calibrated parameters constrained? (port of calibration/uncertainty.py)
//   A. block bootstrap over the calibration period (blocks of one year; shorter where set in the site
//      configuration), refit each time, score on the blind period
//   B. profile of the cost over the longshore coefficient kappa (other parameters refitted)
//   calibration_uncertainty [--site NAME] [NBOOT=80]     (NBOOT 0 reuses the stored bootstrap)
// Reads <out>/calibration_base.json; writes <out>/uncertainty.json and <out>/uncertainty.npz.
// Bootstrap replicates and profile points run as parallel TBB tasks; each replicate's differential evolution
// evaluates its population in parallel as well (nested).
#include <tbb/parallel_for.h>
#include <tbb/task_group.h>

#include <cmath>
#include <cstdio>
#include <set>
#include <string>

#include "coast/calibration/common.hpp"
#include "coast/calibration/site.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::cal;

int main(int argc, char** argv) {
  SiteCfg cfg = site_from_args(argc, argv);
  const int nb_arg = argc > 1 ? std::stoi(argv[1]) : 80;
  const double t0 = wall_seconds();
  const Site S(cfg);
  Json cb = Json::load(cfg.path(cfg.out + "/calibration_base.json"));
  std::vector<double> X0;
  for (int k = 0; k < 4; ++k) X0.push_back(cb.at("theta").at(NAMES[k]).num());
  const double BLOCK = cfg.boot_block_years;
  std::vector<int64_t> YEARS(S.nt());
  for (size_t i = 0; i < S.nt(); ++i) YEARS[i] = (int64_t)std::floor((2000.0 + S.ty[i]) / BLOCK);
  const Mat2 ZERO = S.zero();

  auto val_scores = [&](const std::vector<double>& x, const std::vector<double>* wts) {
    Mat2 Sm = S.run(S.theta(x));
    const double m = S.rmse(S.predict(Sm, S.linear(Sm, S.m_cal, wts)), S.m_val);
    const double b = S.rmse(S.predict(ZERO, S.linear(ZERO, S.m_cal, wts)), S.m_val);
    return std::pair<double, double>(m, b);
  };

  auto boot = [&](int seed) {
    Pcg64 rng(1000 + seed);
    std::set<int64_t> yset;
    for (size_t i = 0; i < S.nt(); ++i)
      if (S.m_cal[i]) yset.insert(YEARS[i]);
    std::vector<int64_t> ys(yset.begin(), yset.end());
    std::vector<int64_t> pick(ys.size());
    for (auto& p : pick) p = ys[rng.integers(0, (int64_t)ys.size())];  // rng.choice(ys, ys.size, replace=True)
    std::vector<double> wts(S.nt());
    for (size_t i = 0; i < S.nt(); ++i) {
      int c = 0;
      for (auto p : pick) c += p == YEARS[i];
      wts[i] = c;
    }
    auto f = [&](const std::vector<double>& x) { return S.cost(x, std::nullopt, &S.m_cal, 15.0, &wts); };
    OptResult res = de_fit(f, 4, 8, 30, 1e-4, (uint64_t)seed, &X0);
    OptResult best = nelder_mead(f, res.x, 300, 1e-4, 1e-5);
    std::vector<double> x = best.fun < res.fun ? best.x : res.x;
    auto [m, b] = val_scores(x, &wts);
    x.push_back(m);
    x.push_back(b);
    return x;
  };

  auto profile = [&](double kappa) {
    auto f = [&](const std::vector<double>& y) { return S.cost({y[0], y[1], y[2], kappa}); };
    OptResult best;
    bool have = false;
    for (auto start : {std::vector<double>(X0.begin(), X0.begin() + 3), std::vector<double>{-0.01, -0.5, -0.25},
                       std::vector<double>{-0.04, -0.02, -0.02}}) {
      OptResult r = nelder_mead(f, start, 250, 1e-4, 1e-5);
      if (!have || r.fun < best.fun) { best = r; have = true; }
    }
    std::vector<double> x{best.x[0], best.x[1], best.x[2], kappa};
    auto [m, b] = val_scores(x, nullptr);
    return std::vector<double>{x[0], x[1], x[2], x[3], best.fun, m, b};
  };

  const auto kap = logspace(std::log10(32.0), std::log10(30000.0), 13);
  Mat2 B, P({kap.size(), 7});
  tbb::task_group tg;
  if (nb_arg > 0) {
    B = Mat2({(size_t)nb_arg, 6});
    tg.run([&] {
      tbb::parallel_for(0, nb_arg, [&](int k) {
        auto r = boot(k);
        std::copy(r.begin(), r.end(), B.row(k));
      });
    });
  } else {
    NpzMap old = load_npz(cfg.path(cfg.out + "/uncertainty.npz"));
    B = Mat2::from(old.at("boot"));
  }
  tg.run([&] {
    tbb::parallel_for(size_t(0), kap.size(), [&](size_t k) {
      auto r = profile(kap[k]);
      std::copy(r.begin(), r.end(), P.row(k));
    });
  });
  tg.wait();
  const size_t nb = B.dim(0);
  auto col = [&](const Mat2& M, size_t j) {
    std::vector<double> v(M.dim(0));
    for (size_t i = 0; i < v.size(); ++i) v[i] = M(i, j);
    return v;
  };
  auto q = [](const std::vector<double>& v) {
    Json j = Json::array();
    for (double p : {0.05, 0.25, 0.5, 0.75, 0.95}) j.push(quantile(v, p));
    return j;
  };
  Json out = Json::object();
  out["n_boot"] = (long long)nb;
  Json best = Json::object();
  for (int k = 0; k < 4; ++k) best[NAMES[k]] = X0[k];
  out["best"] = best;
  Json qq = Json::object(), sb = Json::object();
  for (int i = 0; i < 4; ++i) qq[NAMES[i]] = q(col(B, i));
  for (int i = 0; i < 4; ++i) {
    std::vector<double> v(nb);
    for (size_t r = 0; r < nb; ++r)
      v[r] = (std::abs(B(r, i) - LO[i]) < 1e-3 * std::abs(LO[i])) || (std::abs(B(r, i) - HI[i]) < 2e-2 * std::abs(HI[i]));
    sb[NAMES[i]] = np_mean(v);
  }
  out["quantiles_5_25_50_75_95"] = qq;
  out["share_at_bound"] = sb;
  std::vector<double> vm = col(B, 4), vn = col(B, 5), vd(nb), better(nb);
  for (size_t r = 0; r < nb; ++r) {
    vd[r] = vm[r] - vn[r];
    better[r] = vm[r] < vn[r];
  }
  out["val_rmse_model"] = q(vm);
  out["val_rmse_no_dynamics"] = q(vn);
  out["val_rmse_difference"] = q(vd);
  out["share_model_better"] = np_mean(better);
  std::vector<double> K(kap.size());
  for (size_t k = 0; k < kap.size(); ++k) K[k] = kap[k] / 25780.0;
  out["profile_kappa"] = floats(kap);
  out["profile_K_cerc"] = floats(K);
  out["profile_cost"] = floats(col(P, 4));
  out["profile_val_rmse"] = floats(col(P, 5));
  out["seconds"] = py_round(wall_seconds() - t0, 1);
  out.save(cfg.path(cfg.out + "/uncertainty.json"));
  Npz z;
  npz_add(z, "boot", B);
  npz_add(z, "profile", P);
  z.add("kappa", kap);
  z.save(cfg.path(cfg.out + "/uncertainty.npz"));
  std::printf("%s\n", out.dump(1).c_str());
  return 0;
}
